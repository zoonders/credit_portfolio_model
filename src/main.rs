//! # Credit Portfolio Model
//! 
//! This crate provides a binary for simulation of a credit portfolio model.
//! The credit portfolio model is a factor-based model including asset correlations
//! and migration-mode changes in loan valuations.
//!
//! The binary of the code takes the input data
//! * Covariance Matrix
//! * Borrower information (rating, correlation to external factors and groups of connected
//! clients)
//! * Migration probabilities of borrowers
//! * Borrower dependency on external risk factors
//! * Exposure information
//! * Valuation of each exposure for all possible rating classes
//!
//! Based on this input, simulations are calculated and the total loss distribution is output

use clap::Parser;
use csv::Writer;
use std::error::Error;
use std::io::IsTerminal;
use std::path::Path;
use std::time::Instant;
use chrono::Local;

use credit_portfolio_model::input;
use credit_portfolio_model::portfolio::{CalibrationConfig, MeanShift, SimulationConfig};
use credit_portfolio_model::progress::ProgressBar;
use credit_portfolio_model::report::{ContributionSummary, Contributor, Report, RunInfo};

// Arguments
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Input path
    #[arg(short, long)]
    input: String,

    /// Output path
    #[arg(short, long)]
    output: String,

    /// Number of simulated trials
    #[arg(short, long, default_value_t = 10)]
    num_trials: usize,

    /// Number of simulated trials per thread
    #[arg(short, long, default_value_t = 10_000)]
    chunk_size: usize,

    /// Seed of the random number generator. The same input, seed, number of trials and chunk
    /// size always give the same loss distribution
    #[arg(short, long, default_value_t = 0)]
    seed: u64,

    /// Confidence levels of value at risk and expected shortfall (comma separated)
    #[arg(long, value_delimiter = ',', default_values_t = vec![0.9, 0.99, 0.999])]
    levels: Vec<f64>,

    /// Confidence level of the expected shortfall contributions and the incremental value at risk
    /// per borrower. Writes `risk_contributions.csv`; costs two more simulations with the same
    /// random numbers
    #[arg(long)]
    contribution_level: Option<f64>,

    /// Use importance sampling (mean shift of the systematic factors calibrated by the
    /// cross-entropy method) for more accurate tail measures
    #[arg(long)]
    importance_sampling: bool,

    /// Confidence level the importance sampling is tuned for (default: contribution level or
    /// the highest of `--levels`)
    #[arg(long)]
    is_level: Option<f64>,

    /// Trials per pilot run of the importance sampling calibration
    #[arg(long, default_value_t = 100_000)]
    is_pilot_trials: usize,

    /// Maximum number of pilot runs of the importance sampling calibration
    #[arg(long, default_value_t = 4)]
    is_iterations: usize,

    /// Share of unshifted trials of the importance sampling (defensive mixture)
    #[arg(long, default_value_t = MeanShift::DEFAULT_DEFENSIVE)]
    is_defensive: f64,

    /// Number of borrowers listed in the top risk contributors of the result overview
    #[arg(long, default_value_t = 10)]
    top: usize,

    /// No progress bars and status messages on stderr (the result overview is still printed).
    /// Progress bars are also left out if stderr is not a terminal
    #[arg(short, long)]
    quiet: bool,
}

fn check_level(name: &str, q: f64) -> Result<(), Box<dyn Error>> {
    if q > 0.0 && q < 1.0 { Ok(()) } else { Err(format!("{name} {q} must be in (0, 1)").into()) }
}

fn main() {
    if let Err(e) = run(Args::parse()) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    for &q in &args.levels {
        check_level("Confidence level", q)?;
    }
    if let Some(q) = args.contribution_level {
        check_level("Contribution level", q)?;
    }
    if args.num_trials == 0 {
        return Err("Number of trials must be positive".into());
    }

    let show_bars = !args.quiet && std::io::stderr().is_terminal();
    let status = |msg: String| {
        if !args.quiet {
            eprintln!("{msg}");
        }
    };

    let (pf, ids) = input::read_portfolio_with_ids(Path::new(&args.input)).map_err(|e| format!("reading input: {e}"))?;
    status(format!(
        "Finished initialization {}: {} borrowers, {} trials on {} threads",
        Local::now().format("%Y-%m-%d %H:%M:%S"),
        pf.num_borrower(),
        args.num_trials,
        rayon::current_num_threads()
    ));
    let start = Instant::now();

    let mut cfg = SimulationConfig::new(args.num_trials, args.chunk_size, args.seed);
    let mut is_info = None;
    if args.importance_sampling {
        let level = args
            .is_level
            .or(args.contribution_level)
            .unwrap_or_else(|| {
                let highest = args.levels.iter().copied().fold(f64::NAN, f64::max);
                if highest.is_nan() { 0.999 } else { highest }
            });
        check_level("Importance sampling level", level)?;
        let bar = ProgressBar::start("IS calibration", (args.is_pilot_trials * args.is_iterations) as u64, show_bars);
        let cal = CalibrationConfig {
            pilot_trials: args.is_pilot_trials,
            level,
            iterations: args.is_iterations,
            defensive: args.is_defensive,
            seed: args.seed ^ CalibrationConfig::default().seed,
            progress: Some(bar.progress()),
            ..Default::default()
        };
        let shift = pf.calibrate_shift(&cal, args.chunk_size);
        bar.finish();
        let norm = shift.mu().iter().map(|x| x * x).sum::<f64>().sqrt();
        status(format!("Importance sampling shift for level {level}: |mu| = {norm:.3} ({:.3} s)", start.elapsed().as_secs_f64()));
        is_info = Some((level, norm));
        cfg = cfg.with_shift(shift);
    }

    let sim_start = Instant::now();
    let bar = ProgressBar::start("Simulation", args.num_trials as u64, show_bars);
    let sim = pf.run(&cfg.clone().with_progress(bar.progress()));
    bar.finish();
    let simulation_secs = sim_start.elapsed().as_secs_f64();
    status(format!("Simulation done after {:.3} s", start.elapsed().as_secs_f64()));

    let contributions = match args.contribution_level {
        Some(q) => {
            let bar = ProgressBar::start("Contributions", args.num_trials as u64, show_bars);
            let c = pf.es_contributions(&cfg.clone().with_progress(bar.progress()), &sim, q);
            bar.finish();
            status(format!("ES contributions ({:.1}%) done after {:.3} s", 100.0 * q, start.elapsed().as_secs_f64()));
            let bar = ProgressBar::start("Incremental VaR", args.num_trials as u64, show_bars);
            let incremental = pf.incremental_var(&cfg.clone().with_progress(bar.progress()), &sim, q);
            bar.finish();
            status(format!("Incremental VaR ({:.1}%) done after {:.3} s", 100.0 * q, start.elapsed().as_secs_f64()));
            Some((c, incremental))
        }
        None => None,
    };

    let dist = sim.distribution();
    let mut measures: Vec<(&str, Option<f64>, f64)> = vec![
        ("expected_loss", None, pf.expected_loss()),
        ("mean", None, dist.mean()),
        ("std_dev", None, dist.std_dev()),
    ];
    if sim.weights.is_some() {
        measures.push(("total_weight", None, dist.total_mass()));
        measures.push(("effective_sample_size", None, dist.effective_sample_size()));
    }
    measures.push(("median", Some(0.5), dist.value_at_risk(0.5)));
    for &q in &args.levels {
        measures.push(("value_at_risk", Some(q), dist.value_at_risk(q)));
        measures.push(("expected_shortfall", Some(q), dist.expected_shortfall(q)));
    }

    let report = Report {
        run: RunInfo {
            num_borrowers: pf.num_borrower(),
            num_trials: args.num_trials,
            chunk_size: args.chunk_size,
            seed: args.seed,
            threads: rayon::current_num_threads(),
            simulation_secs,
            total_secs: start.elapsed().as_secs_f64(),
            importance_sampling: is_info,
        },
        dist: &dist,
        expected_loss: pf.expected_loss(),
        levels: args.levels.clone(),
        contributions: contributions.as_ref().map(|(c, _)| ContributionSummary {
            level: c.tail.level,
            expected_shortfall: c.expected_shortfall,
            borrowers: ids
                .iter()
                .zip(sim.expected_loss.iter())
                .zip(c.borrower.iter())
                .map(|((id, &el), &es)| Contributor { id: id.clone(), expected_loss: el, es_contribution: es })
                .collect(),
            top: args.top,
        }),
    };
    print!("{}", report.render());
    drop(report);
    drop(dist);

    let outpath = Path::new(&args.output);
    let mut writer = Writer::from_path(outpath.join("risk_measures.csv")).map_err(|e| format!("output: {e}"))?;
    writer.write_record(["measure", "level", "value"])?;
    for (name, level, value) in &measures {
        writer.write_record([name.to_string(), level.map_or(String::new(), |q| q.to_string()), value.to_string()])?;
    }
    writer.flush()?;

    if let Some((c, incremental)) = &contributions {
        let mut writer = Writer::from_path(outpath.join("risk_contributions.csv"))?;
        writer.write_record(["borrower_id", "expected_loss", "es_contribution", "es_share", "incremental_var"])?;
        for (((id, el), es), iv) in ids.iter().zip(sim.expected_loss.iter()).zip(c.borrower.iter()).zip(incremental) {
            writer.write_record([id.clone(), el.to_string(), es.to_string(), (es / c.expected_shortfall).to_string(), iv.to_string()])?;
        }
        writer.flush()?;
    }

    // Loss distribution in trial order, with the likelihood ratio of every trial if importance
    // sampling is used
    let mut writer = Writer::from_path(outpath.join("loss_distribution.csv"))?;
    match &sim.weights {
        Some(w) => {
            writer.write_record(["Loss", "Weight"])?;
            for (l, w) in sim.losses.iter().zip(w) {
                writer.write_record([l.to_string(), w.to_string()])?;
            }
        }
        None => {
            writer.write_record(["Loss"])?;
            for l in &sim.losses {
                writer.write_record([l.to_string()])?;
            }
        }
    }
    writer.flush()?;
    Ok(())
}
