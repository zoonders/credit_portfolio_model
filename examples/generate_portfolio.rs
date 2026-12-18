//! Write a deterministic synthetic portfolio (see `credit_portfolio_model::synthetic`) as the six
//! input csv files, e.g. to run the binary or the benchmarks on the same data elsewhere.
//! `cargo run --release --example generate_portfolio -- OUTPUT_DIR [K] [G] [B] [factors per borrower] [seed]`
//!
//! The defaults (K=100 risk factors, G=5,000 risk groups, B=10,000 borrowers, 3 factors per
//! borrower, seed 42) are the portfolio of `examples/timing.rs`. The same arguments always give
//! the same files.
use credit_portfolio_model::input;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect(
        "usage: generate_portfolio OUTPUT_DIR [K] [G] [B] [factors per borrower] [seed]",
    ));
    let a: Vec<u64> = args.map(|s| s.parse().expect("arguments after OUTPUT_DIR must be integers")).collect();
    let d = SyntheticConfig::default();
    let cfg = SyntheticConfig {
        num_risk_factors: a.first().map_or(100, |&x| x as usize),
        num_risk_groups: a.get(1).map_or(5_000, |&x| x as usize),
        num_borrowers: a.get(2).map_or(10_000, |&x| x as usize),
        factors_per_borrower: a.get(3).map_or(d.factors_per_borrower, |&x| x as usize),
        seed: a.get(4).copied().unwrap_or(d.seed),
        ..d
    };
    let pf = synthetic::portfolio(&cfg);
    input::write_portfolio(&pf, &out).unwrap_or_else(|e| panic!("writing {}: {e}", out.display()));
    println!(
        "K={} G={} B={} F={} seed={}: wrote {} borrowers to {} (expected loss {:.0})",
        cfg.num_risk_factors, cfg.num_risk_groups, cfg.num_borrowers, cfg.factors_per_borrower, cfg.seed,
        pf.num_borrower(), out.display(), pf.expected_loss()
    );
}
