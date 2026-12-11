//! Checks of the optimized simulation against a straightforward, borrower-by-borrower
//! implementation of the factor model.
//!
//! * With the same random numbers, a single trial must give the same losses as the reference.
//! * The two ways to compute the systematic factors (sparse and dense) must agree.
//! * The result must not depend on the number of threads.
//! * Statistically, the loss distribution must match the reference implementation with its own,
//!   independent random numbers (the former `Pcg64` streams) and the analytical expected loss.

use ndarray::Array1;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg64;

use credit_portfolio_model::normal::{seeded, SimRng};
use credit_portfolio_model::portfolio::Portfolio;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};

/// Reference trial: one borrower at a time using the public `Borrower` methods. The systematic
/// normals are drawn from `rng_sys`, the group and borrower variables from `rng_idio` (group
/// variable first, then its borrowers).
fn reference_trial<R1: Rng, R2: Rng>(pf: &Portfolio, rng_sys: &mut R1, rng_idio: &mut R2) -> Array1<f64> {
    let mut out = Array1::zeros(pf.num_borrower());
    let n = Array1::from_iter((0..pf.lower().ncols()).map(|_| StandardNormal.sample(rng_sys)));
    let rf = pf.lower().dot(&n);
    let mut index = 0;
    for rg in pf.iter_risk_group() {
        let e2: f64 = StandardNormal.sample(rng_idio);
        for borr in rg.iter_borrower() {
            let e1: f64 = StandardNormal.sample(rng_idio);
            let y = borr.risk_factor(&rf);
            let z = borr.asset_value(&y, &e1, &e2);
            out[index] = *borr.get_loss(&borr.migration(&z));
            index += 1;
        }
    }
    out
}

/// Reference loss distribution with the former random numbers (one `Pcg64` stream)
fn reference_losses(pf: &Portfolio, num_trials: usize, seed: u64) -> Vec<f64> {
    let mut rng = Pcg64::seed_from_u64(seed);
    let mut rng2 = Pcg64::seed_from_u64(seed ^ 0x5eed);
    (0..num_trials).map(|_| reference_trial(pf, &mut rng, &mut rng2).sum()).collect()
}

fn medium() -> Portfolio {
    synthetic::portfolio(&SyntheticConfig { num_risk_factors: 12, num_risk_groups: 40, num_borrowers: 300, ..Default::default() })
}

#[test]
fn single_trial_matches_reference() {
    let pf = medium();
    let (mut a_sys, mut a_idio) = (seeded(3), seeded(4));
    let (mut b_sys, mut b_idio) = (seeded(3), seeded(4));
    let mut mismatches = 0;
    for _ in 0..200 {
        let a = pf.trial(&mut a_sys, &mut a_idio);
        let b = reference_trial(&pf, &mut b_sys, &mut b_idio);
        // Rounding differs (factor loadings are combined in another order), so a borrower whose
        // asset value is within ~1e-15 of a threshold could migrate differently
        mismatches += a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    }
    assert!(mismatches <= 1, "{mismatches} borrower losses differ");
}

#[test]
fn sparse_and_dense_factors_agree() {
    let pf = medium();
    let (sparse, el_s) = pf.simulate_with(3_000, 500, 9, Some(false));
    let (dense, el_d) = pf.simulate_with(3_000, 500, 9, Some(true));
    let mismatches = sparse.iter().zip(&dense).filter(|(a, b)| (*a - *b).abs() > 1e-6 * a.abs().max(1.0)).count();
    assert!(mismatches <= 3, "{mismatches} of 3000 trials differ");
    let rel = (el_s.sum() - el_d.sum()).abs() / el_s.sum();
    assert!(rel < 1e-3, "expected loss differs by {rel}");
}

#[test]
fn result_does_not_depend_on_threads() {
    let pf = medium();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| pf.simulate(2_000, 128, 11))
    };
    let (a, el_a) = run(1);
    let (b, el_b) = run(3);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    for (x, y) in el_a.iter().zip(el_b.iter()) {
        assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0));
    }
}

#[test]
fn chunks_use_independent_streams() {
    // With one trial per chunk every trial uses its own streams, so no two trials coincide
    let pf = medium();
    let (loss, _) = pf.simulate(500, 1, 5);
    let mut sorted = loss.clone();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    assert!(sorted.len() > 450, "only {} distinct losses", sorted.len());
}

/// Two-sample Kolmogorov-Smirnov statistic
fn ks_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    let (mut i, mut j, mut d) = (0, 0, 0.0_f64);
    while i < a.len() && j < b.len() {
        let x = a[i].min(b[j]);
        while i < a.len() && a[i] <= x {
            i += 1;
        }
        while j < b.len() && b[j] <= x {
            j += 1;
        }
        d = d.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
    }
    d
}

#[test]
fn loss_distribution_matches_reference_statistically() {
    let pf = medium();
    let n = 20_000;
    let (loss, _) = pf.simulate(n, 1_000, 21);
    let reference = reference_losses(&pf, n, 22);
    let d = ks_distance(&loss, &reference);
    // Critical value at the 0.1% level: 1.95 * sqrt(2 / n)
    let crit = 1.95 * (2.0 / n as f64).sqrt();
    assert!(d < crit, "KS distance {d} >= {crit}");
}

#[test]
fn borrower_expected_losses_match_analytical_values() {
    let pf = medium();
    let n = 40_000;
    let (_, el) = pf.simulate(n, 1_000, 33);
    let mut index = 0;
    let mut chi2 = 0.0;
    for rg in pf.iter_risk_group() {
        for borr in rg.iter_borrower() {
            let p = borr.migration_probabilities();
            let l = borr.losses();
            let mean = borr.expected_loss();
            let var: f64 = p.iter().zip(l.iter()).map(|(p, l)| p * (l - mean).powi(2)).sum();
            let z = (el[index] - mean) / (var / n as f64).sqrt();
            assert!(z.abs() < 5.5, "borrower {index}: z = {z}");
            chi2 += z * z;
            index += 1;
        }
    }
    // The z values are (nearly) standard normal: chi^2 with B degrees of freedom
    let b = index as f64;
    assert!((chi2 - b).abs() < 5.0 * (2.0 * b).sqrt(), "chi2 {chi2} for {b} borrowers");
}

#[test]
fn simulated_mean_converges_to_expected_loss() {
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: 20, num_risk_groups: 400, num_borrowers: 1_000, ..Default::default() });
    for seed in [0, 1, 2] {
        let n = 10_000;
        let (loss, _) = pf.simulate(n, 1_000, seed);
        let mean = loss.iter().sum::<f64>() / n as f64;
        let sd = (loss.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        let z = (mean - pf.expected_loss()) / (sd / (n as f64).sqrt());
        assert!(z.abs() < 4.0, "seed {seed}: z = {z}");
    }
}

#[test]
fn rng_streams_are_reproducible() {
    let mut a: SimRng = seeded(1);
    let mut b: SimRng = seeded(1);
    assert!((0..100).all(|_| a.r#gen::<u64>() == b.r#gen::<u64>()));
}
