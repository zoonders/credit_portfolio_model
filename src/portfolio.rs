use ndarray::{Array1, Array2};
use crate::linalg::{Cholesky, UPLO};
use crate::normal::{normal, SimRng};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;

use crate::risk_group;

/// Target size (in bytes) of the per-thread systematic factors of a batch of trials
const BATCH_BYTES: usize = 2 << 20;
/// Bounds of the number of trials simulated together
const MIN_BATCH: usize = 8;
const MAX_BATCH: usize = 64;
/// The systematic factors are computed by a dense matrix product instead of sparse dot products
/// if the sparse representation needs more than this fraction of the dense operations
const DENSE_FRACTION: f64 = 0.25;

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

/// Per-borrower constants of the hot loop, stored together for cache locality
#[derive(Clone, Copy)]
struct BorrowerParams {
    /// `\sqrt{\rho}`
    sqrt_rho: f64,
    /// `\sqrt{1-\rho}\sqrt{1-\epsilon}`, weight of the idiosyncratic variable
    c1: f64,
    /// `\sqrt{1-\rho}\sqrt{\epsilon}`, weight of the risk group variable
    c2: f64,
    /// Index of the factor combination (unique normalised weight vector) of the borrower
    combo: u32,
    /// Index of the migration profile (unique vector of migration thresholds) of the borrower
    profile: u32,
}

/// Deduplicated storage of variable length `f64` vectors
struct Interner {
    start: Vec<usize>,
    data: Vec<f64>,
    map: HashMap<Vec<u64>, u32>,
}

impl Interner {
    fn new() -> Self {
        Self { start: vec![0], data: Vec::new(), map: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.start.len() - 1
    }

    fn get(&self, i: usize) -> &[f64] {
        &self.data[self.start[i]..self.start[i + 1]]
    }

    /// Index of `v`, compared bit by bit
    fn intern(&mut self, v: &[f64]) -> u32 {
        let next = u32::try_from(self.len()).expect("Too many distinct vectors");
        let key: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
        *self.map.entry(key).or_insert_with(|| {
            self.data.extend_from_slice(v);
            self.start.push(self.data.len());
            next
        })
    }
}

/// Structure-of-arrays copy of all data a trial needs, in portfolio order (risk group by risk
/// group). It is built incrementally when risk groups are added.
struct FlatBorrowers {
    params: Vec<BorrowerParams>,
    /// Losses per rating class, borrower `b` owns `losses[loss_start[b]..loss_start[b+1]]`
    losses: Vec<f64>,
    loss_start: Vec<usize>,
    /// Index of the first borrower of each risk group (length `G + 1`)
    group_start: Vec<usize>,
    /// Unique migration threshold vectors (typically one per rating)
    profiles: Interner,
    /// Unique normalised factor weight vectors `\phi / \sqrt{\phi^T\Sigma\phi}` in sparse form:
    /// combination `u` owns `combo_idx/combo_w[combo_start[u]..combo_start[u+1]]`
    combo_start: Vec<usize>,
    combo_idx: Vec<usize>,
    combo_w: Vec<f64>,
    /// Lookup of combinations by their exact (index, weight bits) content
    combo_map: HashMap<Vec<(usize, u64)>, u32>,
}

impl FlatBorrowers {
    fn new() -> Self {
        Self {
            params: Vec::new(),
            losses: Vec::new(),
            loss_start: vec![0],
            group_start: vec![0],
            profiles: Interner::new(),
            combo_start: vec![0],
            combo_idx: Vec::new(),
            combo_w: Vec::new(),
            combo_map: HashMap::new(),
        }
    }

    fn combo_id(&mut self, weights: &Array1<f64>, norm: f64) -> u32 {
        let key: Vec<(usize, u64)> = weights
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .map(|(k, w)| (k, (w / norm).to_bits()))
            .collect();
        let next = u32::try_from(self.num_combos()).expect("Too many factor combinations");
        *self.combo_map.entry(key).or_insert_with_key(|key| {
            for &(k, w) in key {
                self.combo_idx.push(k);
                self.combo_w.push(f64::from_bits(w));
            }
            self.combo_start.push(self.combo_idx.len());
            next
        })
    }

    fn push_group(&mut self, rg: &risk_group::RiskGroup) {
        for borr in rg.iter_borrower() {
            let combo = self.combo_id(borr.risk_factor_weights(), borr.norm());
            let (rho, eps) = (borr.rho(), borr.eps());
            assert_eq!(borr.thresholds().len() + 1, borr.losses().len());
            let profile = self.profiles.intern(borr.thresholds());
            self.params.push(BorrowerParams {
                sqrt_rho: rho.sqrt(),
                c1: (1. - rho).sqrt() * (1. - eps).sqrt(),
                c2: (1. - rho).sqrt() * eps.sqrt(),
                combo,
                profile,
            });
            self.losses.extend(borr.losses().iter());
            self.loss_start.push(self.losses.len());
        }
        self.group_start.push(self.params.len());
    }

    fn num_combos(&self) -> usize {
        self.combo_start.len() - 1
    }
}

/// Migration tables padded to the same number of thresholds `w` for all borrowers, built at the
/// start of a simulation. Padding thresholds are `+inf`, so they never count, which makes the
/// rating lookup a fixed length, branch-free loop.
struct Padded {
    w: usize,
    /// `P x w` thresholds of the migration profiles (small, stays in the L1 cache)
    thresholds: Vec<f64>,
    /// `B x (w + 1)` losses
    losses: Vec<f64>,
}

impl Padded {
    fn new(fl: &FlatBorrowers) -> Self {
        let pr = &fl.profiles;
        // Rounded up to a multiple of 4 for a remainder-free SIMD loop
        let w = (0..pr.len()).map(|p| pr.get(p).len()).max().unwrap_or(0).next_multiple_of(4);
        let mut thresholds = vec![f64::INFINITY; pr.len() * w];
        for p in 0..pr.len() {
            let c = pr.get(p);
            thresholds[p * w..p * w + c.len()].copy_from_slice(c);
        }
        let nb = fl.params.len();
        let mut losses = vec![0.0; nb * (w + 1)];
        for b in 0..nb {
            let l = &fl.losses[fl.loss_start[b]..fl.loss_start[b + 1]];
            losses[b * (w + 1)..b * (w + 1) + l.len()].copy_from_slice(l);
        }
        Self { w, thresholds, losses }
    }
}

/// How the systematic factor of each factor combination is computed from iid standard normals
enum Systematic {
    /// `F = L N^T` (correlated factors) followed by sparse combinations of its rows
    Sparse,
    /// `Y = A N^T` with the dense row-major `U x K` matrix `A` of loadings `L^T\phi/\|\phi\|`
    Dense(Vec<f64>),
}

/// Per-thread scratch buffers of a batch of `T` trials
struct Scratch {
    /// `T x K` iid standard normals (trial-major)
    n: Vec<f64>,
    /// `K x T` correlated risk factors (sparse mode only)
    f: Vec<f64>,
    /// `U x T` systematic factor of every factor combination, contiguous per combination
    y: Vec<f64>,
    /// `T` risk group variables of the current group
    e2: Vec<f64>,
    /// `T` idiosyncratic variables of the current borrower
    e1: Vec<f64>,
}

/// Everything a simulation needs besides the portfolio, built once per call
struct Plan {
    sys: Systematic,
    pad: Padded,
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
        self.flat.push_group(&risk_group);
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

    /// Number of distinct (normalised) risk factor weight vectors
    pub fn num_factor_combinations(&self) -> usize {
        self.flat.num_combos()
    }

    /// Expected loss of portfolio
    pub fn expected_loss(&self) -> f64 {
        self.risk_group.iter().map(|rg| rg.iter_borrower().map(|borr| borr.expected_loss()).sum::<f64>()).sum()
    }

    /// Choose the cheaper way to compute the systematic factors. `force_dense` is only used by
    /// tests to compare both ways.
    fn systematic(&self, force_dense: Option<bool>) -> Systematic {
        let (k, u) = (self.risk_factors, self.flat.num_combos());
        let dense = force_dense.unwrap_or((self.flat.combo_idx.len() as f64) > DENSE_FRACTION * (u * k) as f64);
        if !dense {
            return Systematic::Sparse;
        }
        let fl = &self.flat;
        let mut a = vec![0.0; u * k];
        for c in 0..u {
            let row = &mut a[c * k..(c + 1) * k];
            for j in fl.combo_start[c]..fl.combo_start[c + 1] {
                let (i, w) = (fl.combo_idx[j], fl.combo_w[j]);
                // (L^T \phi)_m = \sum_i L_{im} \phi_i, L lower triangular
                for m in 0..=i {
                    row[m] += self.lower[[i, m]] * w;
                }
            }
        }
        Systematic::Dense(a)
    }

    /// Number of trials simulated together. All per-borrower data is loaded once per batch,
    /// so larger batches reduce the memory traffic, bounded by the size of `U x T` factors.
    fn batch_size(&self) -> usize {
        let per_trial = 8 * (2 * self.risk_factors + self.flat.num_combos());
        (BATCH_BYTES / per_trial.max(1)).clamp(MIN_BATCH, MAX_BATCH)
    }

    fn plan(&self, force_dense: Option<bool>) -> Plan {
        Plan { sys: self.systematic(force_dense), pad: Padded::new(&self.flat) }
    }

    fn scratch(&self, batch: usize) -> Scratch {
        let (k, u) = (self.risk_factors, self.flat.num_combos());
        Scratch {
            n: vec![0.0; batch * k],
            f: vec![0.0; k * batch],
            y: vec![0.0; u * batch],
            e2: vec![0.0; batch],
            e1: vec![0.0; batch],
        }
    }

    /// Simulate `out.len()` trials. The systematic normals are drawn from `rng_sys` trial by
    /// trial. The idiosyncratic normals are drawn from `rng_idio` borrower by borrower: per risk
    /// group first the group variable of all trials of the batch, then for each of its borrowers
    /// the borrower variable of all trials. The loss of each trial is written to `out` and the
    /// loss of every borrower summed over the trials is added to `el`.
    fn simulate_batch(&self, plan: &Plan, rng_sys: &mut SimRng, rng_idio: &mut SimRng, s: &mut Scratch, out: &mut [f64], el: &mut [f64]) {
        let fl = &self.flat;
        let (k, u, t_len) = (self.risk_factors, fl.num_combos(), out.len());

        // Systematic part. The pure Rust GEMM kernel is used on purpose: it runs single-threaded
        // inside the rayon worker, whereas a threaded BLAS would oversubscribe the cores.
        let mut rng = rng_sys.clone();
        for x in &mut s.n[..t_len * k] {
            *x = normal(&mut rng);
        }
        *rng_sys = rng;
        match &plan.sys {
            Systematic::Dense(a) => unsafe {
                // Y (U x T) = A (U x K) . N^T (K x T)
                matrixmultiply::dgemm(
                    u, k, t_len, 1.0,
                    a.as_ptr(), k as isize, 1,
                    s.n.as_ptr(), 1, k as isize,
                    0.0,
                    s.y.as_mut_ptr(), t_len as isize, 1,
                );
            },
            Systematic::Sparse => {
                // F (K x T) = L (K x K) . N^T (K x T)
                unsafe {
                    matrixmultiply::dgemm(
                        k, k, t_len, 1.0,
                        self.lower.as_ptr(), k as isize, 1,
                        s.n.as_ptr(), 1, k as isize,
                        0.0,
                        s.f.as_mut_ptr(), t_len as isize, 1,
                    );
                }
                for c in 0..u {
                    let y = &mut s.y[c * t_len..(c + 1) * t_len];
                    y.fill(0.0);
                    for j in fl.combo_start[c]..fl.combo_start[c + 1] {
                        let (i, w) = (fl.combo_idx[j], fl.combo_w[j]);
                        for (y, f) in y.iter_mut().zip(&s.f[i * t_len..(i + 1) * t_len]) {
                            *y += w * f;
                        }
                    }
                }
            }
        }

        // Idiosyncratic part and migrations
        let pad = &plan.pad;
        let w = pad.w;
        let e2 = &mut s.e2[..t_len];
        let e1 = &mut s.e1[..t_len];
        // Local copy, so that the generator state stays in registers
        let mut rng = rng_idio.clone();
        out.fill(0.0);
        for gs in fl.group_start.windows(2) {
            for x in e2.iter_mut() {
                *x = normal(&mut rng);
            }
            for b in gs[0]..gs[1] {
                for x in e1.iter_mut() {
                    *x = normal(&mut rng);
                }
                let p = &fl.params[b];
                let y = &s.y[p.combo as usize * t_len..(p.combo as usize + 1) * t_len];
                let c = &pad.thresholds[p.profile as usize * w..(p.profile as usize + 1) * w];
                let losses = &pad.losses[b * (w + 1)..(b + 1) * (w + 1)];
                let mut el_b = 0.0;
                for t in 0..t_len {
                    let z = p.sqrt_rho * y[t] + p.c1 * e1[t] + p.c2 * e2[t];
                    debug_assert!(!z.is_nan(), "Only finite values should appear");
                    // Rating class: number of (sorted) thresholds below z, branch-free
                    let rating: usize = c.chunks_exact(4).map(|a| a.iter().map(|&a| (a < z) as usize).sum::<usize>()).sum();
                    let loss = losses[rating];
                    out[t] += loss;
                    el_b += loss;
                }
                el[b] += el_b;
            }
        }
        *rng_idio = rng;
    }

    /// Streams of every chunk: one for the systematic, one for the idiosyncratic random numbers.
    /// They are `2^128` steps apart within the xoshiro256++ sequence of `seed`.
    fn chunk_rngs(seed: u64, num_chunks: usize) -> Vec<(SimRng, SimRng)> {
        let mut base = crate::normal::seeded(seed);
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

    /// Calculate a single trial, i.e. simulate the factor model for all entities within the
    /// portfolio given the correlation structure. The function returns the loss per borrower.
    pub fn trial(&self, rng_sys: &mut SimRng, rng_idio: &mut SimRng) -> Array1<f64> {
        let mut s = self.scratch(1);
        let mut out = Array1::zeros(self.num_borrower);
        self.simulate_batch(&self.plan(None), rng_sys, rng_idio, &mut s, &mut [0.0], out.as_slice_mut().unwrap());
        out
    }

    /// Perform simulation of many trials in parallel. Every chunk of `chunk_size` trials has its
    /// own random number streams, so the result only depends on the seed, the number of trials
    /// and the chunk size, not on the number of threads.
    pub fn simulate(&self, num_trials: usize, chunk_size: usize, seed: u64) -> (Vec<f64>, Array1<f64>) {
        self.simulate_with(num_trials, chunk_size, seed, None)
    }

    /// [`Portfolio::simulate`] with a forced way to compute the systematic factors (`Some(true)`
    /// dense, `Some(false)` sparse, `None` automatic). Both give the same result up to rounding.
    pub fn simulate_with(&self, num_trials: usize, chunk_size: usize, seed: u64, force_dense: Option<bool>) -> (Vec<f64>, Array1<f64>) {
        let chunk_size = chunk_size.max(1);
        let mut out = vec![0_f64; num_trials];
        let out_borr = Mutex::new(vec![0_f64; self.num_borrower]);
        let rngs = Self::chunk_rngs(seed, num_trials.div_ceil(chunk_size));
        let plan = self.plan(force_dense);
        let batch = self.batch_size().min(chunk_size);

        out.par_chunks_mut(chunk_size).zip(rngs.into_par_iter()).for_each(|(chunk, (mut rng_sys, mut rng_idio))| {
            let mut s = self.scratch(batch);
            let mut loc_borr = vec![0_f64; self.num_borrower];
            for vals in chunk.chunks_mut(batch) {
                self.simulate_batch(&plan, &mut rng_sys, &mut rng_idio, &mut s, vals, &mut loc_borr);
            }
            let mut share = out_borr.lock().unwrap();
            share.iter_mut().zip(&loc_borr).for_each(|(a, b)| *a += b);
        });

        let mut el = Array1::from(out_borr.into_inner().unwrap());
        el /= num_trials as f64;
        (out, el)
    }
}
