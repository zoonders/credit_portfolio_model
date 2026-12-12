//! Deterministic synthetic portfolios for benchmarks and regression tests.
//!
//! The generated portfolio is not meant to be realistic, it only exercises all parts of the
//! model (multiple risk factors, risk groups of different sizes, several rating classes and
//! exposures per borrower) in a reproducible way.

use ndarray::Array2;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg64;

use crate::borrower::Borrower;
use crate::exposure::Exposure;
use crate::portfolio::Portfolio;
use crate::risk_group::RiskGroup;

/// Size parameters of a synthetic portfolio
#[derive(Debug, Clone, Copy)]
pub struct SyntheticConfig {
    /// Number of systematic risk factors
    pub num_risk_factors: usize,
    /// Number of risk groups
    pub num_risk_groups: usize,
    /// Number of borrowers (distributed over the risk groups)
    pub num_borrowers: usize,
    /// Number of rating classes, the last one is default
    pub num_ratings: usize,
    /// Number of (randomly chosen, possibly repeated) risk factors each borrower depends on
    pub factors_per_borrower: usize,
    /// Seed used to generate the portfolio data
    pub seed: u64,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            num_risk_factors: 20,
            num_risk_groups: 1_000,
            num_borrowers: 2_000,
            num_ratings: 8,
            factors_per_borrower: 3,
            seed: 42,
        }
    }
}

/// Positive definite correlation matrix built from a random factor structure
pub fn correlation_matrix(n: usize, rng: &mut Pcg64) -> Array2<f64> {
    let m: Array2<f64> = Array2::from_shape_fn((n, n / 2 + 1), |_| StandardNormal.sample(rng));
    let mut cov = m.dot(&m.t());
    for i in 0..n {
        cov[[i, i]] += 1.0;
    }
    let d: Vec<f64> = (0..n).map(|i| cov[[i, i]].sqrt()).collect();
    for i in 0..n {
        for j in 0..n {
            cov[[i, j]] /= d[i] * d[j];
        }
    }
    cov
}

/// Migration probabilities for a borrower currently in `rating` (of `num_ratings` classes)
fn migration_probabilities(rating: usize, num_ratings: usize) -> Vec<f64> {
    let pd = 0.0005 * 2.5_f64.powi(rating as i32);
    let mut p: Vec<f64> = (0..num_ratings - 1)
        .map(|j| 0.25_f64.powi((j as i32 - rating as i32).abs()))
        .collect();
    let s: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x *= (1.0 - pd) / s);
    p.push(pd);
    p
}

/// Build a portfolio according to the configuration. The same configuration always yields the
/// same portfolio.
pub fn portfolio(cfg: &SyntheticConfig) -> Portfolio {
    assert!(cfg.num_ratings >= 2 && cfg.num_risk_groups >= 1 && cfg.num_borrowers >= cfg.num_risk_groups);
    let mut rng = Pcg64::seed_from_u64(cfg.seed);
    let k = cfg.num_risk_factors;

    let mut pf = Portfolio::new(correlation_matrix(k, &mut rng));

    // Assign borrowers to groups: every group gets one borrower, the rest is random
    let mut group_sizes = vec![1usize; cfg.num_risk_groups];
    for _ in cfg.num_risk_groups..cfg.num_borrowers {
        group_sizes[rng.gen_range(0..cfg.num_risk_groups)] += 1;
    }

    for size in group_sizes {
        let mut rg = RiskGroup::new();
        for _ in 0..size {
            // A few non-zero factor weights per borrower
            let mut w = vec![0.0; k];
            for _ in 0..cfg.factors_per_borrower {
                w[rng.gen_range(0..k)] += rng.gen_range(0.1..1.0);
            }
            let rating = rng.gen_range(0..cfg.num_ratings - 1);
            let rho = rng.gen_range(0.05..0.5);
            let eps = rng.gen_range(0.0..0.6);
            let p_mig = migration_probabilities(rating, cfg.num_ratings);

            let mut borr = Borrower::new(w, rating, rho, eps, p_mig);
            for _ in 0..rng.gen_range(1..4) {
                let notional: f64 = rng.gen_range(1e4..1e6);
                let lgd: f64 = rng.gen_range(0.2..0.8);
                let val: Vec<f64> = (0..cfg.num_ratings)
                    .map(|r| {
                        if r == cfg.num_ratings - 1 {
                            notional * (1.0 - lgd)
                        } else {
                            notional * (1.0 - 0.01 * r as f64)
                        }
                    })
                    .collect();
                borr.add_exposure(Exposure::new(val));
            }
            rg.add_borrower(borr);
        }
        pf.add_risk_group(rg);
    }
    pf
}
