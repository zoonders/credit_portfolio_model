//! Wall-clock time of a run with and without the progress counter (and a drawn bar).
//! `cargo run --release --example progress_overhead -- [trials] [reps]`
use credit_portfolio_model::portfolio::SimulationConfig;
use credit_portfolio_model::progress::ProgressBar;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let trials = *a.first().unwrap_or(&20_000);
    let reps = *a.get(1).unwrap_or(&5);
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: 100, num_risk_groups: 5_000, num_borrowers: 10_000, factors_per_borrower: 3, ..Default::default() });
    let cfg = SimulationConfig::new(trials, 1_000, 1);
    let _ = pf.run(&SimulationConfig::new(2_000, 250, 1)); // warm-up
    let (mut plain, mut counted) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..reps {
        let t = Instant::now();
        let a = pf.run(&cfg);
        plain = plain.min(t.elapsed().as_secs_f64());
        let bar = ProgressBar::start("Simulation", trials as u64, true);
        let t = Instant::now();
        let b = pf.run(&cfg.clone().with_progress(bar.progress()));
        counted = counted.min(t.elapsed().as_secs_f64());
        bar.finish();
        assert_eq!(a.losses, b.losses);
    }
    println!("best of {reps}: without progress {plain:.3} s, with progress bar {counted:.3} s ({:+.2}%)", 100.0 * (counted / plain - 1.0));
}
