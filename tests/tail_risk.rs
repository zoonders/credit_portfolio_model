//! Expected shortfall, risk contributions and importance sampling.
//!
//! * The contributions add up to the expected shortfall and agree with a brute-force allocation
//!   from the per-borrower losses of every trial.
//! * A zero shift reproduces plain Monte Carlo, and importance sampling estimates agree with a
//!   large plain run while having a smaller spread over seeds.

use credit_portfolio_model::normal::{seeded, SimRng};
use credit_portfolio_model::portfolio::{CalibrationConfig, MeanShift, Portfolio, SimulationConfig};
use credit_portfolio_model::risk_measures::LossDistribution;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};

fn small() -> Portfolio {
    synthetic::portfolio(&SyntheticConfig { num_risk_factors: 6, num_risk_groups: 30, num_borrowers: 120, ..Default::default() })
}

fn rel_diff(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// Streams of chunk `c` as the simulation uses them: chunk `c` starts `2 c` jumps after `seed`
fn chunk_streams(seed: u64, num_chunks: usize) -> Vec<(SimRng, SimRng)> {
    let mut base = seeded(seed);
    (0..num_chunks)
        .map(|_| {
            let a = base.clone();
            base.jump();
            let b = base.clone();
            base.jump();
            (a, b)
        })
        .collect()
}

#[test]
fn contributions_add_up_to_expected_shortfall() {
    let pf = small();
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        let mut cfg = SimulationConfig::new(20_000, 700, 3);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        for level in [0.9, 0.99, 0.999] {
            let c = pf.es_contributions(&cfg, &sim, level);
            let d = sim.distribution();
            assert_eq!(c.tail.var, d.value_at_risk(level));
            assert!(rel_diff(c.expected_shortfall, d.expected_shortfall(level)) < 1e-12);
            assert!(rel_diff(c.borrower.sum(), c.expected_shortfall) < 1e-9, "level {level}: {} vs {}", c.borrower.sum(), c.expected_shortfall);
        }
    }
}

#[test]
fn contributions_match_brute_force_allocation() {
    // With one trial per chunk, every trial is a single `Portfolio::trial` on its chunk streams,
    // which returns the loss of every borrower
    let pf = small();
    let n = 4_000;
    let cfg = SimulationConfig::new(n, 1, 17);
    let sim = pf.run(&cfg);
    let per_trial: Vec<_> = chunk_streams(17, n).into_iter().map(|(mut a, mut b)| pf.trial(&mut a, &mut b)).collect();
    for (t, l) in per_trial.iter().enumerate() {
        assert!(rel_diff(l.sum(), sim.losses[t]) < 1e-12 || (l.sum() - sim.losses[t]).abs() < 1e-6);
    }
    let level = 0.99;
    let c = pf.es_contributions(&cfg, &sim, level);
    let tail = LossDistribution::new(&sim.losses, None).tail_split(level);
    for b in 0..pf.num_borrower() {
        let brute: f64 = per_trial.iter().zip(&sim.losses).map(|(l, &total)| tail.indicator(total) * l[b]).sum::<f64>() / (n as f64 * (1.0 - level));
        assert!((brute - c.borrower[b]).abs() <= 1e-9 * c.expected_shortfall, "borrower {b}: {brute} vs {}", c.borrower[b]);
    }
}

#[test]
fn zero_shift_reproduces_plain_monte_carlo() {
    let pf = small();
    let plain = pf.run(&SimulationConfig::new(5_000, 300, 5));
    let shifted = pf.run(&SimulationConfig::new(5_000, 300, 5).with_shift(MeanShift::new(vec![0.0; 6])));
    assert!(plain.losses.iter().zip(&shifted.losses).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(shifted.weights.unwrap().iter().all(|&w| w == 1.0));
    assert!(plain.weights.is_none());
}

#[test]
fn importance_sampling_is_unbiased_and_reduces_variance() {
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: 8, num_risk_groups: 100, num_borrowers: 400, ..Default::default() });
    let level = 0.999;
    let shift = pf.calibrate_shift(&CalibrationConfig { pilot_trials: 20_000, level, ..Default::default() }, 1_000);
    assert!(shift.mu().iter().any(|m| m.abs() > 0.1), "shift {:?}", shift.mu());

    let reference = pf.run(&SimulationConfig::new(1_000_000, 1_000, 1_000)).distribution();
    let (ref_var, ref_es) = (reference.value_at_risk(level), reference.expected_shortfall(level));

    let n = 20_000;
    let spread = |shift: Option<&MeanShift>| {
        let (mut var, mut es, mut mass, mut mean) = (Vec::new(), Vec::new(), 0.0, 0.0);
        for seed in 0..8 {
            let mut cfg = SimulationConfig::new(n, 1_000, seed);
            cfg.shift = shift.cloned();
            let sim = pf.run(&cfg);
            let d = sim.distribution();
            assert!(rel_diff(sim.expected_loss.sum(), d.mean()) < 1e-9);
            mass += d.total_mass() / 8.0;
            mean += d.mean() / 8.0;
            var.push(d.value_at_risk(level));
            es.push(d.expected_shortfall(level));
        }
        let stats = |x: &[f64]| {
            let m = x.iter().sum::<f64>() / x.len() as f64;
            (m, (x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt())
        };
        // Likelihood ratios average to one and the expected loss stays unbiased
        assert!((mass - 1.0).abs() < 0.05, "mass {mass}");
        assert!(rel_diff(mean, pf.expected_loss()) < 0.03, "mean {mean} vs {}", pf.expected_loss());
        (stats(&var), stats(&es))
    };
    let ((_, var_sd_mc), (_, es_sd_mc)) = spread(None);
    let ((var_is, var_sd_is), (es_is, es_sd_is)) = spread(Some(&shift));

    // Means over 8 seeds within 4 standard errors (plus the error of the reference)
    assert!((var_is - ref_var).abs() < 4.0 * var_sd_is / 8f64.sqrt() + 0.01 * ref_var, "VaR {var_is} vs {ref_var}");
    assert!((es_is - ref_es).abs() < 4.0 * es_sd_is / 8f64.sqrt() + 0.01 * ref_es, "ES {es_is} vs {ref_es}");
    assert!(es_sd_is < 0.5 * es_sd_mc, "ES spread {es_sd_is} (IS) vs {es_sd_mc} (MC)");
    assert!(var_sd_is < 0.7 * var_sd_mc, "VaR spread {var_sd_is} (IS) vs {var_sd_mc} (MC)");
}

#[test]
fn incremental_var_matches_leaving_out_each_borrower() {
    let pf = small();
    let (n, seed) = (1_500, 11);
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        // One trial per chunk, so the loss of every borrower in every trial is a run of its own
        let mut cfg = SimulationConfig::new(n, 1, seed);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        let borrower: Vec<Vec<f64>> = (0..n)
            .map(|t| {
                let one = SimulationConfig { num_trials: 1, ..cfg.clone().with_first_chunk(t) };
                let run = pf.run(&one);
                // `expected_loss` is weighted with the likelihood ratio
                let w = run.weights.map_or(1.0, |w| w[0]);
                run.expected_loss.iter().map(|l| l / w).collect()
            })
            .collect();
        for level in [0.5, 0.99, 0.999, 0.99999] {
            let var = sim.distribution().value_at_risk(level);
            let incremental = pf.incremental_var(&cfg, &sim, level);
            assert!(incremental.iter().any(|x| *x > 0.0));
            for b in 0..pf.num_borrower() {
                let without: Vec<f64> = sim.losses.iter().zip(&borrower).map(|(l, x)| l - x[b]).collect();
                let expected = var - LossDistribution::new(&without, sim.weights.as_deref()).value_at_risk(level);
                assert!((incremental[b] - expected).abs() < 1e-6, "borrower {b} at {level}: {} instead of {expected}", incremental[b]);
            }
        }
    }
}

#[test]
fn cancelled_runs_end_early() {
    let pf = small();
    let progress = credit_portfolio_model::progress::Progress::new();
    progress.cancel();
    pf.run(&SimulationConfig::new(1_000_000, 1_000, 0).with_progress(progress.clone()));
    assert_eq!(progress.get(), 0);
}
