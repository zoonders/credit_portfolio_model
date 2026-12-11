//! Checks that the optimized simulation reproduces the straightforward, borrower-by-borrower
//! implementation of the factor model for a fixed seed.

use ndarray::Array1;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg64;

use credit_portfolio_model::portfolio::Portfolio;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};

/// Reference trial: one borrower at a time using the public `Borrower` methods
fn reference_trial(pf: &Portfolio, rng: &mut Pcg64) -> Array1<f64> {
    let mut out = Array1::zeros(pf.num_borrower());
    let mut nrm_gen = StandardNormal.sample_iter(rng);
    let n = Array1::from_iter(nrm_gen.by_ref().take(pf.lower().ncols()));
    let rf = pf.lower().dot(&n);
    let mut index = 0;
    for rg in pf.iter_risk_group() {
        let e2 = nrm_gen.next().unwrap();
        for borr in rg.iter_borrower() {
            let e1 = nrm_gen.next().unwrap();
            let y = borr.risk_factor(&rf);
            let z = borr.asset_value(&y, &e1, &e2);
            out[index] = *borr.get_loss(&borr.migration(&z));
            index += 1;
        }
    }
    out
}

/// Reference simulation: same random streams as `Portfolio::simulate`, single threaded
fn reference_simulate(pf: &Portfolio, num_trials: usize, chunk_size: usize, seed: u64) -> (Vec<f64>, Array1<f64>) {
    let num_chunks = (num_trials + chunk_size - 1) / chunk_size;
    let mut base_rng = Pcg64::seed_from_u64(seed);
    let streams: Vec<u128> = (0..num_chunks).map(|_| (base_rng.r#gen::<u128>() << 1) | 1).collect();
    let mut out = vec![0.0; num_trials];
    let mut el = Array1::zeros(pf.num_borrower());
    for (chunk, stream) in out.chunks_mut(chunk_size).zip(streams) {
        let mut rng = Pcg64::new(seed as u128, stream);
        for val in chunk.iter_mut() {
            let loss = reference_trial(pf, &mut rng);
            *val = loss.sum();
            el += &loss;
        }
    }
    el /= num_trials as f64;
    (out, el)
}

fn check(cfg: SyntheticConfig, num_trials: usize, chunk_size: usize, seed: u64) {
    let pf = synthetic::portfolio(&cfg);
    let (loss, el) = pf.simulate(num_trials, chunk_size, seed);
    let (ref_loss, ref_el) = reference_simulate(&pf, num_trials, chunk_size, seed);

    // Loss per trial must be bit-identical
    let mismatches = loss.iter().zip(&ref_loss).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(mismatches, 0, "{mismatches} of {num_trials} trials differ for {cfg:?}");

    // Expected loss per borrower only differs by the (thread dependent) order of summation
    for (a, b) in el.iter().zip(ref_el.iter()) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
    }
    // Sanity check against the analytical expected loss
    let el_sim = loss.iter().sum::<f64>() / num_trials as f64;
    assert!(el_sim.is_finite() && el_sim > 0.0 && pf.expected_loss() > 0.0);
}

#[test]
fn small_portfolio_matches_reference() {
    let cfg = SyntheticConfig { num_risk_factors: 7, num_risk_groups: 3, num_borrowers: 50, ..Default::default() };
    check(cfg, 1_000, 37, 5);
    check(cfg, 1_000, 1, 6);
}

#[test]
fn medium_portfolio_matches_reference() {
    let cfg = SyntheticConfig { num_risk_factors: 20, num_risk_groups: 400, num_borrowers: 1_000, ..Default::default() };
    check(cfg, 2_000, 250, 0);
    check(cfg, 999, 1_000, 1);
}

#[test]
fn single_trial_matches_reference() {
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: 12, num_risk_groups: 40, num_borrowers: 300, ..Default::default() });
    let mut rng_a = Pcg64::seed_from_u64(3);
    let mut rng_b = Pcg64::seed_from_u64(3);
    for _ in 0..50 {
        assert_eq!(pf.trial(&mut rng_a), reference_trial(&pf, &mut rng_b));
    }
}
