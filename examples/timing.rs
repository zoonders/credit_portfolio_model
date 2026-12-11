//! Wall-clock timing of `Portfolio::simulate` on synthetic portfolios.
//! `cargo run --release --example timing -- [trials] [K] [G] [B] [factors per borrower]`
use credit_portfolio_model::synthetic::{self, SyntheticConfig};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let trials = *a.first().unwrap_or(&20_000);
    let k = *a.get(1).unwrap_or(&100);
    let g = *a.get(2).unwrap_or(&5_000);
    let b = *a.get(3).unwrap_or(&10_000);
    let f = *a.get(4).unwrap_or(&3);
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: k, num_risk_groups: g, num_borrowers: b, factors_per_borrower: f, ..Default::default() });
    let _ = pf.simulate(1_000, 250, 1); // warm-up
    let mut best = f64::INFINITY;
    let mut mean = 0.0;
    for rep in 0..3 {
        let t = Instant::now();
        let (loss, _) = pf.simulate(trials, 1_000, rep);
        best = best.min(t.elapsed().as_secs_f64());
        mean = loss.iter().sum::<f64>() / trials as f64;
    }
    println!("K={k} G={g} B={b} F={f} trials={trials}: best {best:.3} s, {:.1} ns/(trial*borrower), mean {mean:.0} vs EL {:.0}",
        best * 1e9 / (trials * b) as f64, pf.expected_loss());
}
