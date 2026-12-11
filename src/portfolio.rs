use ndarray::{Array1, Array2, ArrayViewMut1};
use ndarray_linalg::{Cholesky, UPLO};
use rayon::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use rand_distr::{Distribution, StandardNormal};
use std::sync::{Arc, Mutex};

use crate::risk_group;

/// Upper bound of the scratch memory (in bytes) used per thread for batching trials
const BATCH_BYTES: usize = 8 << 20;
/// Upper bound of trials that are batched into one matrix product
const MAX_BATCH: usize = 256;

/// Defines a portfolio that handles the simulation and correlation structure
pub struct Portfolio {
    /// Number of risk factors used in the portfolio model
    risk_factors: usize,
    /// Covariance matrix (positive semi-definite)
    cov: Array2<f64>,
    /// Cholesky decomposition of covariance matrix
    lower: Array2<f64>,
    /// Container of all risk groups
    risk_group: Vec<risk_group::RiskGroup>,
    /// Number of borrowers within portfolio
    num_borrower: usize,
    /// Flattened borrower data used in the simulation hot loop
    flat: FlatBorrowers,
}

/// Structure-of-arrays copy of all data a trial needs, in portfolio order (risk group by risk
/// group). It is built incrementally when risk groups are added.
struct FlatBorrowers {
    /// Row-major `B x K` matrix of factor loadings `L^T\phi / \sqrt{\phi^T\Sigma\phi}`, such that
    /// the systematic factor of all borrowers is `loadings \cdot n` for iid standard normals `n`
    loadings: Vec<f64>,
    /// `\sqrt{\rho}`
    sqrt_rho: Vec<f64>,
    /// `\sqrt{1-\rho}`
    sqrt_1m_rho: Vec<f64>,
    /// `\sqrt{1-\epsilon}`
    sqrt_1m_eps: Vec<f64>,
    /// `\sqrt{\epsilon}`
    sqrt_eps: Vec<f64>,
    /// Concatenated migration thresholds, borrower `b` owns `thresholds[off[b] - b..off[b+1] - b - 1]`
    thresholds: Vec<f64>,
    /// Concatenated losses per rating class, borrower `b` owns `losses[off[b]..off[b+1]]`
    losses: Vec<f64>,
    /// Offsets into `losses` (length `B + 1`)
    off: Vec<usize>,
    /// Index of the first borrower of each risk group (length `G + 1`)
    group_start: Vec<usize>,
}

impl FlatBorrowers {
    fn new() -> Self {
        Self {
            loadings: Vec::new(),
            sqrt_rho: Vec::new(),
            sqrt_1m_rho: Vec::new(),
            sqrt_1m_eps: Vec::new(),
            sqrt_eps: Vec::new(),
            thresholds: Vec::new(),
            losses: Vec::new(),
            off: vec![0],
            group_start: vec![0],
        }
    }

    fn push_group(&mut self, rg: &risk_group::RiskGroup, lower: &Array2<f64>) {
        for borr in rg.iter_borrower() {
            let loading = lower.t().dot(borr.risk_factor_weights()) / borr.norm();
            self.loadings.extend(loading.iter());
            self.sqrt_rho.push(borr.rho().sqrt());
            self.sqrt_1m_rho.push((1. - borr.rho()).sqrt());
            self.sqrt_1m_eps.push((1. - borr.eps()).sqrt());
            self.sqrt_eps.push(borr.eps().sqrt());
            assert_eq!(borr.thresholds().len() + 1, borr.losses().len());
            self.thresholds.extend_from_slice(borr.thresholds());
            self.losses.extend(borr.losses().iter());
            self.off.push(self.losses.len());
        }
        self.group_start.push(self.sqrt_rho.len());
    }

    fn num_groups(&self) -> usize {
        self.group_start.len() - 1
    }
}

/// Per-thread scratch buffers for a batch of trials (allocated once per chunk)
struct Scratch {
    /// `T x K` iid standard normals for the systematic factors
    n: Array2<f64>,
    /// `T x B` systematic factor per borrower
    y: Array2<f64>,
    /// `T x B` borrower idiosyncratic risk
    e1: Array2<f64>,
    /// `T x G` risk group idiosyncratic risk
    e2: Array2<f64>,
}

impl Scratch {
    fn new(batch: usize, k: usize, b: usize, g: usize) -> Self {
        Self {
            n: Array2::zeros((batch, k)),
            y: Array2::zeros((batch, b)),
            e1: Array2::zeros((batch, b)),
            e2: Array2::zeros((batch, g)),
        }
    }
}

impl Portfolio {
    /// Create new instance with covariance matrix. The cholesky decomposition will be computed
    pub fn new(cov: Array2<f64>) -> Self {
        let lower: Array2<f64> = cov.cholesky(UPLO::Lower).expect("No Cholesky decomposition possible");

        Self {
            risk_factors: cov.ncols(),
            cov: cov,
            lower: lower,
            risk_group: Vec::new(),
            num_borrower: 0,
            flat: FlatBorrowers::new(),
        }
    }

    /// Add a risk group to the portfolio
    pub fn add_risk_group(&mut self, mut risk_group: risk_group::RiskGroup) {
        risk_group.set_norm(&self.cov);
        self.num_borrower += risk_group.num_borrower();
        self.flat.push_group(&risk_group, &self.lower);
        self.risk_group.push(risk_group);
    }

    /// Get iterator over the risk groups
    pub fn iter_risk_group(&self) -> impl Iterator<Item = &risk_group::RiskGroup> {
        self.risk_group.iter()
    }

    /// Lower triangular Cholesky factor of the covariance matrix
    pub fn lower(&self) -> &Array2<f64> {
        &self.lower
    }

    /// Number of borrowers within the portfolio
    pub fn num_borrower(&self) -> usize {
        self.num_borrower
    }

    /// Expected loss of portfolio
    pub fn expected_loss(&self) -> f64 {
        self.risk_group.iter().map(|rg| rg.iter_borrower().map(|borr| borr.expected_loss()).sum::<f64>()).sum()
    }

    /// Number of trials that are simulated together, limited by the scratch memory per thread
    fn batch_size(&self) -> usize {
        let per_trial = 8 * (2 * self.num_borrower + self.flat.num_groups() + self.risk_factors);
        (BATCH_BYTES / per_trial.max(1)).clamp(1, MAX_BATCH)
    }

    /// Draw the random numbers of `scratch.n.nrows()` trials (or fewer, given by `trials`) and
    /// compute the systematic factor of every borrower. The random numbers are consumed in the
    /// same order as trial by trial: risk factors first, then per risk group the group variable
    /// followed by the variables of its borrowers.
    fn draw_batch<R: Rng>(&self, trials: usize, rng: &mut R, scratch: &mut Scratch) {
        let fl = &self.flat;
        for t in 0..trials {
            for x in scratch.n.row_mut(t) {
                *x = StandardNormal.sample(rng);
            }
            let mut e1 = scratch.e1.row_mut(t);
            let e1 = e1.as_slice_mut().unwrap();
            let mut e2 = scratch.e2.row_mut(t);
            let e2 = e2.as_slice_mut().unwrap();
            for (g, w) in fl.group_start.windows(2).enumerate() {
                e2[g] = StandardNormal.sample(rng);
                for x in &mut e1[w[0]..w[1]] {
                    *x = StandardNormal.sample(rng);
                }
            }
        }

        // Y = N . A^T for the whole batch in one matrix product. The pure Rust kernel is used on
        // purpose: it runs single-threaded inside the rayon worker, whereas a threaded BLAS would
        // oversubscribe the cores.
        let (k, b) = (self.risk_factors, self.num_borrower);
        debug_assert!(scratch.n.is_standard_layout() && scratch.y.is_standard_layout());
        unsafe {
            matrixmultiply::dgemm(
                trials, k, b,
                1.0,
                scratch.n.as_ptr(), k as isize, 1,
                fl.loadings.as_ptr(), 1, k as isize,
                0.0,
                scratch.y.as_mut_ptr(), b as isize, 1,
            );
        }
    }

    /// Evaluate the migrations of one trial `t` of the batch and write the loss per borrower
    fn evaluate(&self, t: usize, scratch: &Scratch, mut out: ArrayViewMut1<f64>) {
        let fl = &self.flat;
        let y = scratch.y.row(t);
        let y = y.as_slice().unwrap();
        let e1 = scratch.e1.row(t);
        let e1 = e1.as_slice().unwrap();
        let e2 = scratch.e2.row(t);
        let e2 = e2.as_slice().unwrap();
        let out = out.as_slice_mut().unwrap();

        for (g, w) in fl.group_start.windows(2).enumerate() {
            let e2 = e2[g];
            for b in w[0]..w[1] {
                // Same formula and operation order as `Borrower::asset_value`
                let z = fl.sqrt_rho[b] * y[b] + fl.sqrt_1m_rho[b] * (fl.sqrt_1m_eps[b] * e1[b] + fl.sqrt_eps[b] * e2);

                // Rating class: number of (sorted) thresholds below z. This equals the binary
                // search of `Borrower::migration` but is branch-free, which is much faster for
                // the typical handful of rating classes.
                assert!(!z.is_nan(), "Only finite values should appear");
                let (lo, hi) = (fl.off[b], fl.off[b + 1]);
                let c = &fl.thresholds[lo - b..hi - b - 1];
                let rating = c.iter().map(|&a| (a < z) as usize).sum::<usize>();

                out[b] = fl.losses[lo + rating];
            }
        }
    }

    /// Calculate a trial, i.e. simulate the factor model for all entities within the portfolio
    /// given the correlation structure. A random number generator is provided to sample the random
    /// variables. The function returns the loss per borrower.
    pub fn trial(&self, rng: &mut rand_pcg::Pcg64) -> Array1<f64> {
        let mut scratch = Scratch::new(1, self.risk_factors, self.num_borrower, self.flat.num_groups());
        let mut out_borr: Array1<f64> = Array1::zeros(self.num_borrower);
        self.draw_batch(1, rng, &mut scratch);
        self.evaluate(0, &scratch, out_borr.view_mut());
        out_borr
    }

    /// Perform simulation of many trials in parallel
    pub fn simulate(&self, num_trials: usize, chunk_size: usize, seed: u64) -> (Vec<f64>, Array1<f64>) {
        // Create container of loss distribution
        let mut out = vec![0_f64; num_trials];
        let out_borr = Arc::new(Mutex::new(Array1::<f64>::zeros(self.num_borrower)));

        // Get number of chunks
        let num_chunks: usize = (num_trials + chunk_size - 1) / chunk_size;

        // Get streams
        let mut base_rng = Pcg64::seed_from_u64(seed);
        let streams: Vec<u128> = (0..num_chunks).map(|_| (base_rng.r#gen::<u128>() << 1) | 1).collect();

        let batch = self.batch_size().min(chunk_size.max(1));

        // Loop
        out.par_chunks_mut(chunk_size).zip(streams.par_iter()).for_each(|(chunk, stream)| {
            let mut rng = Pcg64::new(seed as u128, *stream);

            // Scratch buffers, reused for all trials of the chunk
            let mut scratch = Scratch::new(batch, self.risk_factors, self.num_borrower, self.flat.num_groups());
            let mut loss_borr: Array1<f64> = Array1::zeros(self.num_borrower);

            // local container for sum of all chunks
            let mut loc_borr: Array1<f64> = Array1::zeros(self.num_borrower);

            for vals in chunk.chunks_mut(batch) {
                self.draw_batch(vals.len(), &mut rng, &mut scratch);
                for (t, val) in vals.iter_mut().enumerate() {
                    self.evaluate(t, &scratch, loss_borr.view_mut());
                    *val = loss_borr.sum();
                    loc_borr += &loss_borr;
                }
            }

            // Lock and update output borr
            let mut share = out_borr.lock().unwrap();
            *share += &loc_borr;
        });

        // Get expected loss
        let mut el: Array1<f64> = Arc::try_unwrap(out_borr).expect("Multiple references encountered").into_inner().unwrap();
        el /= num_trials as f64;

        // return
        (out, el)
    }
}
