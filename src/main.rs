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
use std::path::Path;
use statrs::statistics::{Data, Distribution, Median, OrderStatistics};
use chrono::Local;

use credit_portfolio_model::input;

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
}

fn main() {
    let args = Args::parse();

    let pf = input::read_portfolio(Path::new(&args.input)).unwrap_or_else(|e| {
        eprintln!("Error reading input: {e}");
        std::process::exit(1);
    });

    // Do simulation
    let start = Local::now();
    println!("Finished initialization {}", start.format("%Y-%m-%d %H:%M:%S"));

    // Simulation
    let (loss, el) = pf.simulate(args.num_trials, args.chunk_size, args.seed);
    
    let elapsed = Local::now() - start;
    println!("Done after {:.3} s", elapsed.num_milliseconds() as f64 / 1000.);

    let mut out = Data::new(loss);
    println!("Exp Loss:     {:15.2}", pf.expected_loss());
    println!("Exp Loss Sim: {:15.2}", el.sum());
    println!("Mean:         {:15.2}", out.mean().unwrap());
    println!("Median:       {:15.2}", out.median());
    println!("(90.0%):      {:15.2}", out.quantile(0.900));
    println!("(99.0%):      {:15.2}", out.quantile(0.990));
    println!("(99.9%):      {:15.2}", out.quantile(0.999));

    // Output
    let outpath = Path::new(&args.output);

    // Loss distribution
    let mut writer = Writer::from_path(outpath.join("loss_distribution.csv")).expect("Output path not found");
    writer.write_record(vec!["Loss"]).unwrap();
    out.iter().for_each(|row| writer.write_record(vec![row.to_string()]).unwrap());
}
