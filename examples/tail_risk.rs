//! Expected shortfall, contributions and importance sampling on a synthetic portfolio, with
//! wall-clock times and the spread of the estimates over seeds.
//! `cargo run --release --example tail_risk -- [trials] [K] [G] [B] [level] [seeds]`
use credit_portfolio_model::portfolio::{CalibrationConfig, SimulationConfig};
use credit_portfolio_model::synthetic::{self, SyntheticConfig};
use std::time::Instant;

fn mean_sd(x: &[f64]) -> (f64, f64) {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    (m, (x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / (x.len() as f64 - 1.0).max(1.0)).sqrt())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: f64| a.get(i).map_or(d, |s| s.parse().unwrap());
    let (trials, k, g, b) = (arg(0, 50_000.) as usize, arg(1, 20.) as usize, arg(2, 1_000.) as usize, arg(3, 2_000.) as usize);
    let (level, seeds) = (arg(4, 0.999), arg(5, 5.) as u64);
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: k, num_risk_groups: g, num_borrowers: b, ..Default::default() });

    let t = Instant::now();
    let shift = pf.calibrate_shift(&CalibrationConfig { level, ..Default::default() }, 1_000);
    println!("calibration: {:.3} s, |mu| = {:.3}", t.elapsed().as_secs_f64(), shift.mu().iter().map(|x| x * x).sum::<f64>().sqrt());

    for is in [false, true] {
        let (mut var, mut es, mut t_run, mut t_contrib) = (vec![], vec![], 0.0, 0.0);
        for seed in 0..seeds {
            let mut cfg = SimulationConfig::new(trials, 1_000, seed);
            if is {
                cfg = cfg.with_shift(shift.clone());
            }
            let t = Instant::now();
            let sim = pf.run(&cfg);
            let d = sim.distribution();
            var.push(d.value_at_risk(level));
            es.push(d.expected_shortfall(level));
            t_run += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let c = pf.es_contributions(&cfg, &sim, level);
            t_contrib += t.elapsed().as_secs_f64();
            assert!((c.borrower.sum() - c.expected_shortfall).abs() < 1e-6 * c.expected_shortfall);
        }
        let ((vm, vs), (em, es_sd)) = (mean_sd(&var), mean_sd(&es));
        println!(
            "{}: run {:.3} s, contributions {:.3} s per seed; VaR {vm:.0} (sd {vs:.0}), ES {em:.0} (sd {es_sd:.0})",
            if is { "importance sampling" } else { "plain Monte Carlo  " },
            t_run / seeds as f64,
            t_contrib / seeds as f64
        );
    }
}
