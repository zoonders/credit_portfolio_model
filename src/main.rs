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
use std::path::Path;
use std::time::Instant;
use chrono::Local;

use credit_portfolio_model::input;
use credit_portfolio_model::portfolio::{CalibrationConfig, MeanShift, SimulationConfig};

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

    /// Confidence level of the expected shortfall contributions per borrower. Writes
    /// `risk_contributions.csv`; costs a second simulation with the same random numbers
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

    let (pf, ids) = input::read_portfolio_with_ids(Path::new(&args.input)).map_err(|e| format!("reading input: {e}"))?;
    println!("Finished initialization {}", Local::now().format("%Y-%m-%d %H:%M:%S"));
    let start = Instant::now();

    let mut cfg = SimulationConfig::new(args.num_trials, args.chunk_size, args.seed);
    if args.importance_sampling {
        let level = args
            .is_level
            .or(args.contribution_level)
            .unwrap_or_else(|| {
                let highest = args.levels.iter().copied().fold(f64::NAN, f64::max);
                if highest.is_nan() { 0.999 } else { highest }
            });
        check_level("Importance sampling level", level)?;
        let cal = CalibrationConfig {
            pilot_trials: args.is_pilot_trials,
            level,
            iterations: args.is_iterations,
            defensive: args.is_defensive,
            seed: args.seed ^ CalibrationConfig::default().seed,
            ..Default::default()
        };
        let shift = pf.calibrate_shift(&cal, args.chunk_size);
        let norm = shift.mu().iter().map(|x| x * x).sum::<f64>().sqrt();
        println!("Importance sampling shift for level {level}: |mu| = {norm:.3} ({:.3} s)", start.elapsed().as_secs_f64());
        cfg = cfg.with_shift(shift);
    }

    let sim = pf.run(&cfg);
    println!("Done after {:.3} s", start.elapsed().as_secs_f64());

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
    drop(dist);

    println!("Exp Loss:     {:15.2}", pf.expected_loss());
    println!("Exp Loss Sim: {:15.2}", sim.expected_loss.sum());
    for (name, level, value) in &measures[1..] {
        match level {
            Some(q) => println!("{:<20} {:>7}: {value:15.2}", name, format!("({:.1}%)", 100.0 * q)),
            None => println!("{name:<29}: {value:15.2}"),
        }
    }

    let outpath = Path::new(&args.output);
    let mut writer = Writer::from_path(outpath.join("risk_measures.csv")).map_err(|e| format!("output: {e}"))?;
    writer.write_record(["measure", "level", "value"])?;
    for (name, level, value) in &measures {
        writer.write_record([name.to_string(), level.map_or(String::new(), |q| q.to_string()), value.to_string()])?;
    }
    writer.flush()?;

    if let Some(q) = args.contribution_level {
        let c = pf.es_contributions(&cfg, &sim, q);
        println!("ES contributions ({:.1}%): VaR {:.2}, ES {:.2} ({:.3} s)", 100.0 * q, c.tail.var, c.expected_shortfall, start.elapsed().as_secs_f64());
        let mut writer = Writer::from_path(outpath.join("risk_contributions.csv"))?;
        writer.write_record(["borrower_id", "expected_loss", "es_contribution", "es_share"])?;
        for ((id, el), es) in ids.iter().zip(sim.expected_loss.iter()).zip(c.borrower.iter()) {
            writer.write_record([id.clone(), el.to_string(), es.to_string(), (es / c.expected_shortfall).to_string()])?;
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
