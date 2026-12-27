use ndarray::{Array1, Array2};
use crate::linalg::{Cholesky, UPLO};
use crate::normal::{normal, NormalRng, SimRng};
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use crate::incremental::{Recorder, SortedTrials};
use crate::progress::Progress;
use crate::risk_group;
use crate::risk_measures::{LossDistribution, TailSplit};

/// Target size (in bytes) of the per-thread systematic factors of a batch of trials
const BATCH_BYTES: usize = 2 << 20;
/// Bounds of the number of trials simulated together
const MIN_BATCH: usize = 8;
const MAX_BATCH: usize = 64;
/// The systematic factors are computed by a dense matrix product instead of sparse dot products
/// if the sparse representation needs more than this fraction of the dense operations
const DENSE_FRACTION: f64 = 0.25;
/// Rating classes (2 bytes each) kept at once for the incremental value at risk. If more are
/// needed, the trials are simulated several times
const MAX_RECORDED: usize = 1 << 28;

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
    /// `\sqrt{1-\rho}\sqrt{1-\epsilon}`, weight of the idiosyncratic variable. For the only
    /// borrower of a risk group `\sqrt{1-\rho}`: its own and the group variable are merged into
    /// one standard normal variable, which has the same distribution.
    c1: f64,
    /// `\sqrt{1-\rho}\sqrt{\epsilon}`, weight of the risk group variable (`0` for the only
    /// borrower of a risk group)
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
        let single = rg.num_borrower() == 1;
        for borr in rg.iter_borrower() {
            let combo = self.combo_id(borr.risk_factor_weights(), borr.norm());
            let (rho, eps) = (borr.rho(), borr.eps());
            assert_eq!(borr.thresholds().len() + 1, borr.losses().len());
            assert!(borr.thresholds().windows(2).all(|c| c[0] <= c[1]), "Migration thresholds must be sorted");
            let profile = self.profiles.intern(borr.thresholds());
            let (c1, c2) = if single { ((1. - rho).sqrt(), 0.0) } else { ((1. - rho).sqrt() * (1. - eps).sqrt(), (1. - rho).sqrt() * eps.sqrt()) };
            self.params.push(BorrowerParams {
                sqrt_rho: rho.sqrt(),
                c1,
                c2,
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
/// start of a simulation. Padding thresholds are `+inf`, so they are never crossed.
///
/// The loss of a borrower with asset value `z` is written as the loss in the best rating plus
/// the loss increment of every threshold below `z`: `L(z) = L_0 + \sum_j 1{c_j < z} (L_{j+1} -
/// L_j)`. Unlike a table lookup by rating, this is evaluated for all trials of a batch with SIMD
/// instructions.
struct Padded {
    w: usize,
    /// `P x w` thresholds of the migration profiles (small, stays in the L1 cache)
    thresholds: Vec<f64>,
    /// `B` losses in the best rating
    base: Vec<f64>,
    /// `B x w` loss increments when crossing each threshold
    steps: Vec<f64>,
}

impl Padded {
    /// Number of thresholds per profile, rounded up to a multiple of 4 for a remainder-free SIMD
    /// loop
    fn width(fl: &FlatBorrowers) -> usize {
        let pr = &fl.profiles;
        (0..pr.len()).map(|p| pr.get(p).len()).max().unwrap_or(0).next_multiple_of(4)
    }

    fn new(fl: &FlatBorrowers) -> Self {
        let pr = &fl.profiles;
        let w = Self::width(fl);
        let mut thresholds = vec![f64::INFINITY; pr.len() * w];
        for p in 0..pr.len() {
            let c = pr.get(p);
            thresholds[p * w..p * w + c.len()].copy_from_slice(c);
        }
        let nb = fl.params.len();
        let mut base = vec![0.0; nb];
        let mut steps = vec![0.0; nb * w];
        for b in 0..nb {
            let l = &fl.losses[fl.loss_start[b]..fl.loss_start[b + 1]];
            base[b] = l[0];
            for (j, d) in steps[b * w..].iter_mut().zip(l.windows(2)) {
                *j = d[1] - d[0];
            }
        }
        Self { w, thresholds, base, steps }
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
    /// `T` asset values of the current borrower
    z: Vec<f64>,
    /// `T` losses of the current borrower
    loss: Vec<f64>,
    /// `T` weights of the trials in the per-borrower sums (likelihood ratio times tail indicator)
    acc: Vec<f64>,
}

/// Importance sampling by a mean shift `\mu` of the iid standard normals `N` behind the
/// systematic factors (`x = L N`). Idiosyncratic and risk group variables are not shifted, so
/// the model itself is unchanged.
///
/// The sampling density is the defensive mixture `g = \lambda \varphi(N) + (1-\lambda)
/// \varphi(N - \mu)`: a share `\lambda` of the trials of every chunk (spread evenly, chosen by
/// their position, so no extra random numbers are needed) is drawn without shift, the others
/// with shift. Every trial gets the likelihood ratio of the mixture
/// `w = 1 / (\lambda + (1-\lambda) \exp(\mu^T N - \mu^T\mu / 2))`, which is unbiased for a
/// deterministic mixture (balance heuristic) and bounded by `1 / \lambda`. Without the
/// defensive share a shift tuned to the far tail makes the weights in the body of the
/// distribution very volatile, so the mean and the expected loss per borrower get noisy.
#[derive(Clone, Debug, PartialEq)]
pub struct MeanShift {
    mu: Vec<f64>,
    half_norm2: f64,
    defensive: f64,
}

impl MeanShift {
    /// Default share of unshifted trials
    pub const DEFAULT_DEFENSIVE: f64 = 0.1;

    /// Shift of the iid systematic normals, one value per risk factor, with the default share
    /// [`MeanShift::DEFAULT_DEFENSIVE`] of unshifted trials
    pub fn new(mu: Vec<f64>) -> Self {
        Self::with_defensive(mu, Self::DEFAULT_DEFENSIVE)
    }

    /// Shift with share `defensive` in `[0, 1)` of unshifted trials (`0` is a pure mean shift
    /// with likelihood ratio `\exp(-\mu^T N + \mu^T\mu / 2)`)
    pub fn with_defensive(mu: Vec<f64>, defensive: f64) -> Self {
        assert!(mu.iter().all(|x| x.is_finite()), "Shift must be finite");
        assert!((0.0..1.0).contains(&defensive), "Defensive share {defensive} must be in [0, 1)");
        let half_norm2 = 0.5 * mu.iter().map(|x| x * x).sum::<f64>();
        Self { mu, half_norm2, defensive }
    }

    /// Shift per risk factor
    pub fn mu(&self) -> &[f64] {
        &self.mu
    }

    /// Share of unshifted trials
    pub fn defensive(&self) -> f64 {
        self.defensive
    }

    /// Whether the trial at position `i` of its chunk is drawn without shift
    #[inline]
    fn unshifted(&self, i: usize) -> bool {
        ((i + 1) as f64 * self.defensive).floor() > (i as f64 * self.defensive).floor()
    }

    /// Shift the normals `n` of the trial at position `i` of its chunk (unless it is a defensive
    /// trial) and return its likelihood ratio
    #[inline]
    fn apply(&self, i: usize, n: &mut [f64]) -> f64 {
        if !self.unshifted(i) {
            n.iter_mut().zip(&self.mu).for_each(|(x, m)| *x += m);
        }
        let dot: f64 = n.iter().zip(&self.mu).map(|(x, m)| x * m).sum();
        let lr = (dot - self.half_norm2).exp();
        if self.defensive == 0.0 { 1.0 / lr } else { 1.0 / (self.defensive + (1.0 - self.defensive) * lr) }
    }
}

/// Everything that determines the random numbers of a simulation. Running the same
/// configuration twice gives the same trials, which the risk contributions rely on.
#[derive(Clone, Debug)]
pub struct SimulationConfig {
    /// Number of trials
    pub num_trials: usize,
    /// Trials per chunk (each chunk has its own random number streams)
    pub chunk_size: usize,
    /// Seed of the random number generator
    pub seed: u64,
    /// Number of chunks of the same seed to skip, to continue an earlier run: a run of `n` chunks
    /// followed by one with `first_chunk = n` gives the trials of a single longer run
    pub first_chunk: usize,
    /// Optional importance sampling shift of the systematic normals
    pub shift: Option<MeanShift>,
    /// Force the dense (`Some(true)`) or sparse (`Some(false)`) systematic factors, for tests
    pub force_dense: Option<bool>,
    /// Counter of finished trials for a progress display (does not change the result)
    pub progress: Option<Progress>,
}

impl SimulationConfig {
    /// Plain Monte Carlo with `num_trials` trials in chunks of `chunk_size`
    pub fn new(num_trials: usize, chunk_size: usize, seed: u64) -> Self {
        Self { num_trials, chunk_size, seed, first_chunk: 0, shift: None, force_dense: None, progress: None }
    }

    /// Same configuration, continuing after the first `first_chunk` chunks of the seed
    pub fn with_first_chunk(mut self, first_chunk: usize) -> Self {
        self.first_chunk = first_chunk;
        self
    }

    /// Same configuration with an importance sampling shift
    pub fn with_shift(mut self, shift: MeanShift) -> Self {
        self.shift = Some(shift);
        self
    }

    /// Same configuration, counting finished trials in `progress`
    pub fn with_progress(mut self, progress: Progress) -> Self {
        self.progress = Some(progress);
        self
    }
}

/// Result of [`Portfolio::run`]
pub struct Simulation {
    /// Portfolio loss of every trial, in trial order
    pub losses: Vec<f64>,
    /// Likelihood ratio of every trial (only with importance sampling)
    pub weights: Option<Vec<f64>>,
    /// Simulated expected loss of every borrower, `1/N \sum_t w_t L_{b,t}`, in portfolio order
    pub expected_loss: Array1<f64>,
}

impl Simulation {
    /// Weighted loss distribution for VaR, expected shortfall and the like
    pub fn distribution(&self) -> LossDistribution {
        LossDistribution::new(&self.losses, self.weights.as_deref())
    }

    /// Append the trials of `next`, the continuation of this run (see
    /// [`SimulationConfig::first_chunk`])
    pub fn append(&mut self, next: Simulation) {
        assert_eq!(self.weights.is_some(), next.weights.is_some(), "Both runs need the same shift");
        let (n, m) = (self.losses.len() as f64, next.losses.len() as f64);
        if m == 0.0 {
            return;
        }
        self.expected_loss.zip_mut_with(&next.expected_loss, |a, b| *a = (*a * n + b * m) / (n + m));
        self.losses.extend(next.losses);
        if let (Some(w), Some(next)) = (&mut self.weights, next.weights) {
            w.extend(next);
        }
    }
}

/// Expected shortfall contributions of the borrowers at one confidence level
pub struct Contributions {
    /// Confidence level, value at risk and share of its atom in the tail
    pub tail: TailSplit,
    /// Expected shortfall of the portfolio
    pub expected_shortfall: f64,
    /// `ES_b = E[L_b | tail]` per borrower in portfolio order, they add up to `expected_shortfall`
    pub borrower: Array1<f64>,
}

/// Split of the expected shortfall contributions of the borrowers by risk factor.
///
/// Given the risk factors `F`, borrower `b` has the systematic factor `y = \sum_k \phi_k F_k`
/// (normalised weights) and the expected loss `l_b(y)`. In every trial, `l_b(y) - l_b(0)` is what
/// the factors add to the loss. It is split between them in proportion to `\phi_k F_k`, so a
/// factor that moves against the loss gets a negative part. (This is the Aumann-Shapley split of
/// `l_b` along the straight line from the average factors to `F`.) The parts are averaged over the
/// tail.
///
/// `ES_b` is the sum of the baseline, the parts of the factors and a rest, which is due to the
/// borrower itself and its risk group (see [`Portfolio::risk_group_contributions`]).
pub struct FactorContributions {
    /// Mean of every (correlated) risk factor in the tail
    pub factor_mean: Array1<f64>,
    /// Expected loss per borrower with all risk factors at their average, `l_b(0)`
    pub baseline: Array1<f64>,
    /// Contribution of every risk factor (columns) to `ES_b` (rows)
    pub borrower: Array2<f64>,
}

/// Settings of the cross-entropy calibration of the importance sampling shift
#[derive(Clone, Debug)]
pub struct CalibrationConfig {
    /// Trials of each pilot run
    pub pilot_trials: usize,
    /// Confidence level the shift is tuned for (e.g. `0.999`)
    pub level: f64,
    /// Maximum number of pilot runs
    pub iterations: usize,
    /// Share of the pilot trials used as tail while the target level is not yet reached (the
    /// `\rho` of the cross-entropy method)
    pub rare_fraction: f64,
    /// Seed of the pilot runs (use another seed than the main run)
    pub seed: u64,
    /// Share of unshifted trials of the resulting shift, see [`MeanShift`]
    pub defensive: f64,
    /// Counter of finished pilot trials (over all pilot runs) for a progress display
    pub progress: Option<Progress>,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self { pilot_trials: 100_000, level: 0.999, iterations: 4, rare_fraction: 0.05, seed: 0x9e37_79b9_7f4a_7c15, defensive: MeanShift::DEFAULT_DEFENSIVE, progress: None }
    }
}

/// Mutable per-chunk outputs of a run, `None` if not requested
struct ChunkOut<'a> {
    losses: &'a mut [f64],
    weights: Option<&'a mut [f64]>,
    normals: Option<&'a mut [f64]>,
    /// Losses of the same trials in an earlier run, to select the tail
    previous: Option<&'a [f64]>,
}

/// Trials whose borrower losses are summed up
#[derive(Clone, Copy)]
enum Count<'a> {
    /// All, weighted with their likelihood ratios
    All,
    /// Those in the tail, given the losses of the trials in an earlier run. The likelihood ratio
    /// is multiplied by the tail indicator
    Tail(&'a [f64], &'a TailSplit),
    /// Only the one at this position of the batch, without likelihood ratio
    One(usize),
}

/// Sums over the tail besides the losses of the borrowers
struct TailSums {
    /// Summed weights of the trials by rating class, see [`Observe::Tail`]
    migrations: Vec<f64>,
    /// Weighted losses by part of the tail (columns) per borrower (rows), and the summed weights of
    /// the parts in the last row. Empty without parts
    profile: Vec<f64>,
}

/// Part of the tail that every trial belongs to, and the number of parts
type Parts<'a> = (&'a [u16], usize);

/// What to keep of the rating migrations in a batch
enum Observe<'a> {
    Nothing,
    /// The rating classes in the bands of the borrowers, given with the ranks of the trials
    Classes(&'a Recorder<'a>, &'a [u32]),
    /// Migrations and profile of the trials with a weight. The migrations have `w + 1` values per
    /// borrower with the number of padded thresholds `w`
    Tail(&'a mut TailSums, Option<Parts<'a>>),
}

/// Everything a simulation needs besides the portfolio, built once per call
struct Plan {
    sys: Systematic,
    pad: Padded,
}

crate::simd::multiversion! {
    /// Risk group and idiosyncratic variables, migrations and losses of a batch of `T` trials:
    /// adds the loss of every trial to `out` (which is zeroed first) and the loss of every
    /// borrower weighted by `acc` to `el`. `y` holds the `U x T` systematic factors.
    #[allow(clippy::too_many_arguments)]
    fn idiosyncratic(
        fl: &FlatBorrowers,
        pad: &Padded,
        y: &[f64],
        acc: &[f64],
        rng: &mut NormalRng,
        e1: &mut [f64],
        e2: &mut [f64],
        z: &mut [f64],
        loss: &mut [f64],
        out: &mut [f64],
        el: &mut [f64],
        observe: Observe,
    ) => idiosyncratic_body
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn idiosyncratic_body(
    fl: &FlatBorrowers,
    pad: &Padded,
    y: &[f64],
    acc: &[f64],
    rng: &mut NormalRng,
    e1: &mut [f64],
    e2: &mut [f64],
    z: &mut [f64],
    loss: &mut [f64],
    out: &mut [f64],
    el: &mut [f64],
    mut observe: Observe,
) {
    let t_len = out.len();
    let w = pad.w;
    // The trials with a weight, usually a small part of them
    let counted: Vec<(usize, f64)> = match observe {
        Observe::Tail(..) => acc.iter().copied().enumerate().filter(|(_, a)| *a != 0.0).collect(),
        _ => Vec::new(),
    };
    assert!(acc.len() == t_len && e1.len() == t_len && e2.len() == t_len && z.len() == t_len && loss.len() == t_len);
    out.fill(0.0);
    if let Observe::Tail(sums, Some((part, parts))) = &mut observe {
        let weights = &mut sums.profile[fl.params.len() * *parts..];
        counted.iter().for_each(|&(t, a)| weights[usize::from(part[t])] += a);
    }
    for gs in fl.group_start.windows(2) {
        // The only borrower of a group has the group variable merged into its own (`c2 = 0`)
        if gs[1] - gs[0] > 1 {
            rng.fill(e2);
        }
        for b in gs[0]..gs[1] {
            rng.fill(e1);
            let p = &fl.params[b];
            let y = &y[p.combo as usize * t_len..][..t_len];
            for ((z, y), e1) in z.iter_mut().zip(y).zip(&*e1) {
                *z = p.sqrt_rho * y + p.c1 * e1;
            }
            if p.c2 != 0.0 {
                for (z, e2) in z.iter_mut().zip(&*e2) {
                    *z += p.c2 * e2;
                }
            }
            debug_assert!(z.iter().all(|z| !z.is_nan()), "Only finite values should appear");
            // Loss in the best rating plus the increment of every threshold below z
            let c = &pad.thresholds[p.profile as usize * w..][..w];
            let steps = &pad.steps[b * w..][..w];
            loss.fill(pad.base[b]);
            for (&c, &d) in c.iter().zip(steps) {
                if c == f64::INFINITY {
                    break;
                }
                for (l, &z) in loss.iter_mut().zip(&*z) {
                    *l += if c < z { d } else { 0.0 };
                }
            }
            for (o, l) in out.iter_mut().zip(&*loss) {
                *o += l;
            }
            match &mut observe {
                Observe::Nothing => (),
                Observe::Classes(recorder, ranks) => recorder.record(b, ranks, z, c),
                Observe::Tail(sums, parts) => {
                    let migrations = &mut sums.migrations[b * (w + 1)..][..w + 1];
                    for &(t, a) in &counted {
                        migrations[c.iter().map(|&c| usize::from(c < z[t])).sum::<usize>()] += a;
                    }
                    if let Some((part, parts)) = parts {
                        let profile = &mut sums.profile[b * *parts..][..*parts];
                        for &(t, a) in &counted {
                            profile[usize::from(part[t])] += a * loss[t];
                        }
                    }
                }
            }
            // Eight partial sums, so that the sum vectorizes
            let mut part = [0.0; 8];
            let (lc, lr) = loss.as_chunks::<8>();
            let (ac, ar) = acc.as_chunks::<8>();
            for (l, a) in lc.iter().zip(ac) {
                for k in 0..8 {
                    part[k] += l[k] * a[k];
                }
            }
            for (k, (l, a)) in lr.iter().zip(ar).enumerate() {
                part[k] += l * a;
            }
            el[b] += part.iter().sum::<f64>();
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
        self.flat.push_group(&risk_group);
        self.risk_group.push(risk_group);
    }

    /// Get iterator over the risk groups
    pub fn iter_risk_group(&self) -> impl Iterator<Item = &risk_group::RiskGroup> {
        self.risk_group.iter()
    }

    /// Correlation (covariance) matrix of the systematic risk factors
    pub fn cov(&self) -> &Array2<f64> {
        &self.cov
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

    /// Correlation of the asset value of borrower `index` (in portfolio order) with those of all
    /// borrowers, which is `1` for the borrower itself.
    ///
    /// With the systematic factors `y` of two borrowers it is `\sqrt{\rho_a \rho_b} Corr(y_a, y_b)`,
    /// `Corr(y_a, y_b) = \phi_a^T\Sigma\phi_b / (N_a N_b)`. For borrowers of the same risk group,
    /// `\sqrt{(1-\rho_a)(1-\rho_b)\epsilon_a\epsilon_b}` is added for their common variable.
    pub fn asset_correlation(&self, index: usize) -> Array1<f64> {
        let groups = self.risk_group.iter().enumerate();
        let all: Vec<_> = groups.flat_map(|(g, rg)| rg.iter_borrower().map(move |b| (g, b))).collect();
        let (group, a) = all[index];
        let covariance = self.cov.dot(a.risk_factor_weights()) / a.norm();
        all.iter()
            .enumerate()
            .map(|(i, &(g, b))| {
                if i == index {
                    return 1.0;
                }
                let factors = b.risk_factor_weights().dot(&covariance) / b.norm();
                let common = if g == group { ((1.0 - a.rho()) * (1.0 - b.rho()) * a.eps() * b.eps()).sqrt() } else { 0.0 };
                (a.rho() * b.rho()).sqrt() * factors + common
            })
            .collect()
    }

    /// Correlation of the asset value of risk group `index` (in portfolio order) with those of all
    /// risk groups, which is `1` for the group itself.
    ///
    /// The asset value of a group is the sum of those of its borrowers, weighted with their current
    /// value (all the same if no borrower has a value). The correlations of the borrowers are those
    /// of [`Portfolio::asset_correlation`]. Groups only have the systematic factors in common.
    pub fn risk_group_correlation(&self, index: usize) -> Array1<f64> {
        // Weights of the systematic factors and variance per group
        let groups: Vec<(Array1<f64>, f64)> = self.risk_group.iter().map(|rg| {
            let no_value = rg.iter_borrower().all(|b| b.value() == 0.0);
            let mut factors = Array1::zeros(self.risk_factors);
            let (mut common, mut idiosyncratic) = (0.0, 0.0);
            for b in rg.iter_borrower() {
                let size = if no_value { 1.0 } else { b.value() };
                factors.scaled_add(size * b.rho().sqrt() / b.norm(), b.risk_factor_weights());
                common += size * ((1.0 - b.rho()) * b.eps()).sqrt();
                idiosyncratic += size * size * (1.0 - b.rho()) * (1.0 - b.eps());
            }
            let variance = factors.dot(&self.cov.dot(&factors)) + common * common + idiosyncratic;
            (factors, variance)
        }).collect();
        let (factors, variance) = &groups[index];
        let covariance = self.cov.dot(factors);
        groups
            .iter()
            .enumerate()
            .map(|(i, (f, v))| match (variance * v).sqrt() {
                _ if i == index => 1.0,
                scale if scale > 0.0 => f.dot(&covariance) / scale,
                _ => 0.0,
            })
            .collect()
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
            z: vec![0.0; batch],
            loss: vec![0.0; batch],
            acc: vec![1.0; batch],
        }
    }

    /// Simulate `out.len()` trials. The systematic normals are drawn from `rng_sys` trial by
    /// trial. The idiosyncratic normals are drawn from `rng_idio` borrower by borrower: per risk
    /// group first the group variable of all trials of the batch (not for groups with a single
    /// borrower), then for each of its borrowers the borrower variable of all trials. The loss of each trial is written to `out` and the
    /// loss of every borrower, weighted per trial, summed over the trials is added to `el`.
    ///
    /// The trial weight is the likelihood ratio of the importance sampling `shift` (`1` without),
    /// written to `weights` if given. `count` restricts the trials that are added to `el`. `normals` receives the (shifted) iid systematic normals, trial-major.
    /// `observe` keeps the rating migrations.
    #[allow(clippy::too_many_arguments)]
    fn simulate_batch(
        &self,
        plan: &Plan,
        shift: Option<&MeanShift>,
        rng_sys: &mut SimRng,
        rng_idio: &mut NormalRng,
        s: &mut Scratch,
        out: &mut [f64],
        el: &mut [f64],
        weights: Option<&mut [f64]>,
        normals: Option<&mut [f64]>,
        count: Count,
        offset: usize,
        observe: Observe,
    ) {
        let fl = &self.flat;
        let (k, u, t_len) = (self.risk_factors, fl.num_combos(), out.len());

        // Systematic part. The pure Rust GEMM kernel is used on purpose: it runs single-threaded
        // inside the rayon worker, whereas a threaded BLAS would oversubscribe the cores.
        let mut rng = rng_sys.clone();
        for x in &mut s.n[..t_len * k] {
            *x = normal(&mut rng);
        }
        *rng_sys = rng;
        let acc = &mut s.acc[..t_len];
        match shift {
            Some(sh) => {
                for (t, a) in acc.iter_mut().enumerate() {
                    *a = sh.apply(offset + t, &mut s.n[t * k..(t + 1) * k]);
                }
            }
            None => acc.fill(1.0),
        }
        if let Some(w) = weights {
            w.copy_from_slice(acc);
        }
        if let Some(n) = normals {
            n.copy_from_slice(&s.n[..t_len * k]);
        }
        match count {
            Count::All => (),
            Count::Tail(previous, split) => {
                for (a, &l) in acc.iter_mut().zip(previous) {
                    *a *= split.indicator(l);
                }
            }
            Count::One(t) => {
                acc.fill(0.0);
                acc[t] = 1.0;
            }
        }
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
        idiosyncratic(fl, &plan.pad, &s.y[..u * t_len], &s.acc[..t_len], rng_idio, &mut s.e1[..t_len], &mut s.e2[..t_len], &mut s.z[..t_len], &mut s.loss[..t_len], out, el, observe);
        if let Count::Tail(previous, _) = count {
            debug_assert!(out.iter().zip(previous).all(|(a, b)| a.to_bits() == b.to_bits()), "Repeated run must reproduce the trials");
        }
    }

    /// Streams of every chunk: one for the systematic, one for the idiosyncratic random numbers.
    /// They are `2^128` steps apart within the xoshiro256++ sequence of `seed`. The idiosyncratic
    /// one seeds the [`NormalRng`] of the chunk.
    /// The streams of the first `first_chunk` chunks are skipped.
    fn chunk_rngs(seed: u64, first_chunk: usize, num_chunks: usize) -> Vec<(SimRng, SimRng)> {
        let mut base = crate::normal::seeded(seed);
        (0..2 * first_chunk).for_each(|_| base.jump());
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
    ///
    /// The idiosyncratic and risk group variables are drawn from a [`NormalRng`] seeded from
    /// `rng_idio`, as for a chunk of one trial in [`Portfolio::simulate`].
    pub fn trial(&self, rng_sys: &mut SimRng, rng_idio: &mut SimRng) -> Array1<f64> {
        let mut s = self.scratch(1);
        let mut out = Array1::zeros(self.num_borrower);
        let mut rng_idio = NormalRng::from_rng(rng_idio);
        self.simulate_batch(&self.plan(None), None, rng_sys, &mut rng_idio, &mut s, &mut [0.0], out.as_slice_mut().unwrap(), None, None, Count::All, 0, Observe::Nothing);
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
        let cfg = SimulationConfig { force_dense, ..SimulationConfig::new(num_trials, chunk_size, seed) };
        let sim = self.run(&cfg);
        (sim.losses, sim.expected_loss)
    }

    /// Simulate the trials of `cfg`, with importance sampling if `cfg.shift` is set
    pub fn run(&self, cfg: &SimulationConfig) -> Simulation {
        let (losses, weights, el, _) = self.run_inner(cfg, None, false, None, None);
        let mut expected_loss = Array1::from(el);
        expected_loss /= cfg.num_trials.max(1) as f64;
        Simulation { losses, weights, expected_loss }
    }

    /// Expected shortfall contributions at `level` of the trials of `sim`, which must be the
    /// result of [`Portfolio::run`] with the same `cfg`.
    ///
    /// The trials are simulated a second time with the same random numbers (so this costs about
    /// one more run), now summing per borrower `w_t c_t L_{b,t}` with the tail indicator `c_t`
    /// of [`TailSplit`]. The contributions `ES_b = 1/(N (1-q)) \sum_t w_t c_t L_{b,t}` add up to
    /// the expected shortfall of the portfolio (Euler allocation).
    pub fn es_contributions(&self, cfg: &SimulationConfig, sim: &Simulation, level: f64) -> Contributions {
        assert_eq!(sim.losses.len(), cfg.num_trials, "Simulation does not match the configuration");
        let dist = sim.distribution();
        let tail = dist.tail_split(level);
        let expected_shortfall = dist.expected_shortfall(level);
        drop(dist);
        let mut borrower = self.tail_losses(cfg, &sim.losses, &tail);
        borrower /= cfg.num_trials as f64 * (1.0 - level);
        Contributions { tail, expected_shortfall, borrower }
    }

    /// Sum of the losses of every borrower in the tail, `\sum_t w_t c_t L_{b,t}`, over the trials
    /// of `cfg`. `losses` are the losses of these trials in an earlier [`Portfolio::run`].
    ///
    /// The tail can come from a longer run that `cfg` is only a part of, so the contributions of
    /// a run can be summed up piece by piece.
    pub fn tail_losses(&self, cfg: &SimulationConfig, losses: &[f64], tail: &TailSplit) -> Array1<f64> {
        let (_, _, el, _) = self.run_inner(cfg, Some((losses, tail)), false, None, None);
        Array1::from(el)
    }

    /// [`Portfolio::tail_losses`], and the rating migrations of every borrower in the tail: the
    /// sum of `w_t c_t` over the trials in which it ends up in each rating class. One row per
    /// borrower, one column per class. Every row adds up to the same total, so divided by it they
    /// are the migration probabilities in the tail, and with the losses per class as weights the
    /// rows add up to the losses in the tail.
    pub fn tail_migrations(&self, cfg: &SimulationConfig, losses: &[f64], tail: &TailSplit) -> (Array1<f64>, Array2<f64>) {
        let (el, migrations, _) = self.tail_sums(cfg, losses, tail, None);
        (el, migrations)
    }

    /// [`Portfolio::tail_migrations`], and how the losses change over the tail. The trials of `cfg`
    /// are assigned to one of `parts` parts by `part`, e.g. by the rank of the portfolio loss. The
    /// profile has the mean loss of every borrower (rows) in every part (columns) as
    /// `profile[[b, i]] / weights[i]`, both are sums that can be added up like [`Portfolio::tail_losses`].
    ///
    /// Returns the losses, the migrations, the profile and the weights.
    pub fn tail_profile(&self, cfg: &SimulationConfig, losses: &[f64], tail: &TailSplit, part: &[u16], parts: usize) -> (Array1<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
        assert_eq!(part.len(), cfg.num_trials, "One part per trial needed");
        assert!(part.iter().all(|&i| usize::from(i) < parts), "Part out of range");
        let (el, migrations, mut profile) = self.tail_sums(cfg, losses, tail, Some((part, parts)));
        let weights = profile.split_off(self.num_borrower * parts);
        (el, migrations, Array2::from_shape_vec((self.num_borrower, parts), profile).expect("One row per borrower"), Array1::from(weights))
    }

    fn tail_sums(&self, cfg: &SimulationConfig, losses: &[f64], tail: &TailSplit, parts: Option<Parts>) -> (Array1<f64>, Array2<f64>, Vec<f64>) {
        let width = Padded::width(&self.flat) + 1;
        let sums = Mutex::new(TailSums {
            migrations: vec![0.0; self.num_borrower * width],
            profile: vec![0.0; parts.map_or(0, |(_, parts)| (self.num_borrower + 1) * parts)],
        });
        let (_, _, el, _) = self.run_inner(cfg, Some((losses, tail)), false, None, Some((&sums, parts)));
        let TailSums { migrations: sums, profile } = sums.into_inner().unwrap();
        let fl = &self.flat;
        let classes = |b: usize| fl.loss_start[b + 1] - fl.loss_start[b];
        let mut out = Array2::zeros((self.num_borrower, (0..self.num_borrower).map(classes).max().unwrap_or(0)));
        for (b, sums) in sums.chunks(width).enumerate() {
            // The other classes are padding
            for c in 0..classes(b) {
                out[[b, c]] = sums[c];
            }
        }
        (Array1::from(el), out, profile)
    }

    /// Indices of the trials in the tail, the largest loss first
    pub fn tail_trials(losses: &[f64], tail: &TailSplit) -> Vec<usize> {
        // Not the ones that are only partly in the tail due to rounding
        let mut trials: Vec<usize> = (0..losses.len()).filter(|&t| tail.indicator(losses[t]) > 1e-6).collect();
        trials.par_sort_unstable_by(|&a, &b| losses[b].total_cmp(&losses[a]).then(a.cmp(&b)));
        trials
    }

    /// Incremental value at risk of every borrower in portfolio order: the value at risk of the
    /// portfolio at `level` minus the one of the portfolio without the borrower. `sim` must be the
    /// result of [`Portfolio::run`] with the same `cfg`.
    ///
    /// Both use the same trials, which are simulated a second time for this (for small portfolios
    /// with very many trials several times, to limit the memory). The values do not add up to the value at risk.
    pub fn incremental_var(&self, cfg: &SimulationConfig, sim: &Simulation, level: f64) -> Array1<f64> {
        self.incremental_var_with_error(cfg, sim, level).0
    }

    /// [`Portfolio::incremental_var`] and its standard errors due to the limited number of trials.
    /// They are `NaN` if there are too few trials beyond `level` to estimate them.
    ///
    /// They are estimated from the trials around both values at risk and account for the fact that
    /// both use the same trials, so they are much smaller than the errors of two separate runs.
    pub fn incremental_var_with_error(&self, cfg: &SimulationConfig, sim: &Simulation, level: f64) -> (Array1<f64>, Array1<f64>) {
        assert_eq!(sim.losses.len(), cfg.num_trials, "Simulation does not match the configuration");
        let dist = sim.distribution();
        let var = dist.value_at_risk(level);
        // The slope of the quantile functions is taken between these levels
        let interval = dist.level_interval(level);
        let (low, high) = interval.unwrap_or((level, level));
        let (var_low, var_high) = (dist.value_at_risk(low), dist.value_at_risk(high));
        drop(dist);
        let trials = SortedTrials::new(&sim.losses, sim.weights.as_deref());
        let fl = &self.flat;
        let losses = |b: usize| &fl.losses[fl.loss_start[b]..fl.loss_start[b + 1]];
        assert!((0..self.num_borrower).all(|b| losses(b).len() <= usize::from(u16::MAX)), "Too many rating classes");
        let bands: Vec<_> = (0..self.num_borrower).map(|b| trials.band(var_low..=var_high, losses(b))).collect();

        let mut out = Vec::with_capacity(self.num_borrower);
        while out.len() < self.num_borrower && !cfg.progress.as_ref().is_some_and(Progress::is_cancelled) {
            // As many borrowers as fit into the memory limit, at least one
            let first = out.len();
            let mut size = 0;
            let count = bands[first..].iter().take_while(|b| {
                size += b.len();
                size <= MAX_RECORDED
            });
            let last = first + count.count().max(1);
            let recorder = Recorder::new(&trials, first, &bands[first..last]);
            self.run_inner(cfg, None, false, Some(&recorder), None);
            out.par_extend((first..last).into_par_iter().map(|b| {
                let [b_high, without, b_low] = trials.value_at_risk_without([high, level, low], bands[b].clone(), recorder.class(b), losses(b));
                let slopes = ((var_high - var_low) / (high - low), (b_high - b_low) / (high - low));
                let error = interval.map_or(f64::NAN, |_| trials.standard_error((var, without), slopes, bands[b].clone(), recorder.class(b), losses(b)));
                (var - without, error)
            }));
        }
        out.resize(self.num_borrower, (f64::NAN, f64::NAN));
        let (values, errors): (Vec<_>, Vec<_>) = out.into_iter().unzip();
        (Array1::from(values), Array1::from(errors))
    }

    /// The tail at `level` and at most about `max_trials` trials spread evenly over it
    fn tail_sample(cfg: &SimulationConfig, sim: &Simulation, level: f64, max_trials: usize) -> (TailSplit, Vec<usize>) {
        assert_eq!(sim.losses.len(), cfg.num_trials, "Simulation does not match the configuration");
        let split = sim.distribution().tail_split(level);
        let tail: Vec<usize> = (0..sim.losses.len()).filter(|&t| split.indicator(sim.losses[t]) > 0.0).collect();
        let step = tail.len().div_ceil(max_trials.max(1)).max(1);
        (split, tail.into_iter().step_by(step).collect())
    }

    /// Expected loss of borrower `b` if its asset value is normal with this mean and deviation
    fn expected_loss_given(&self, std_normal: &Normal, b: usize, mean: f64, deviation: f64) -> f64 {
        let (fl, deviation) = (&self.flat, deviation.max(1e-12));
        let l = &fl.losses[fl.loss_start[b]..fl.loss_start[b + 1]];
        let steps = fl.profiles.get(fl.params[b].profile as usize).iter().zip(l.windows(2));
        l[0] + steps.map(|(c, l)| (l[1] - l[0]) * std_normal.cdf((mean - c) / deviation)).sum::<f64>()
    }

    /// What the common variables of the risk groups add to the expected shortfall contributions at
    /// `level`, per borrower in portfolio order. `sim` must be the result of [`Portfolio::run`] with
    /// the same `cfg`.
    ///
    /// It is the expected loss of the borrower given the risk factors and the variable of its group,
    /// minus the one given the risk factors only, averaged over the tail. Together with
    /// [`FactorContributions`] this splits `ES_b` into the baseline, the risk factors, the risk
    /// group and a rest due to the borrower alone. The only borrower of a group has nothing in
    /// common with others, so its group adds nothing.
    ///
    /// At most about `max_trials` trials, the same as in [`Portfolio::factor_contributions`], are
    /// evaluated. The random numbers of their chunks are drawn again.
    pub fn risk_group_contributions(&self, cfg: &SimulationConfig, sim: &Simulation, level: f64, max_trials: usize) -> Array1<f64> {
        /// Parts of the chunks that are summed up in parallel, fixed for a reproducible result
        const PARTS: usize = 32;

        let (split, tail) = Self::tail_sample(cfg, sim, level, max_trials);
        let chunk_size = cfg.chunk_size.max(1);
        let batch = self.batch_size().min(chunk_size);
        let rngs = Self::chunk_rngs(cfg.seed, cfg.first_chunk, cfg.num_trials.div_ceil(chunk_size));
        let (k, fl) = (self.risk_factors, &self.flat);
        let std_normal = Normal::standard();
        let chunks: Vec<&[usize]> = tail.chunk_by(|a, b| a / chunk_size == b / chunk_size).collect();

        let sums: Vec<(f64, Vec<f64>)> = chunks
            .par_chunks(chunks.len().div_ceil(PARTS).max(1))
            .map(|chunks| {
                let (mut total, mut sums) = (0.0, vec![0.0; self.num_borrower]);
                let (mut n, mut e1, mut e2) = (vec![0.0; k], vec![0.0; batch], vec![0.0; batch]);
                for trials in chunks {
                    let chunk = trials[0] / chunk_size;
                    let (mut rng_sys, mut rng_idio) = rngs[chunk].clone();
                    let mut rng_idio = NormalRng::from_rng(&mut rng_idio);
                    // Position in the chunk, weight and systematic factors of the trials
                    let mut drawn = 0;
                    let wanted: Vec<(usize, f64, Vec<f64>)> = trials
                        .iter()
                        .map(|&t| {
                            let i = t % chunk_size;
                            while drawn <= i {
                                n.iter_mut().for_each(|x| *x = normal(&mut rng_sys));
                                drawn += 1;
                            }
                            let ratio = cfg.shift.as_ref().map_or(1.0, |s| s.apply(i, &mut n));
                            let f: Vec<f64> = (0..k).map(|r| (0..=r).map(|m| self.lower[[r, m]] * n[m]).sum()).collect();
                            let y = fl.combo_start.windows(2).map(|c| (c[0]..c[1]).map(|j| fl.combo_w[j] * f[fl.combo_idx[j]]).sum()).collect();
                            (i, ratio * split.indicator(sim.losses[t]), y)
                        })
                        .collect();
                    total += wanted.iter().map(|w| w.1).sum::<f64>();

                    // The same order of the random numbers as in `idiosyncratic`
                    let len = chunk_size.min(cfg.num_trials - chunk * chunk_size);
                    let mut rest = &wanted[..];
                    let mut start = 0;
                    while !rest.is_empty() {
                        let end = (start + batch).min(len);
                        let (here, later) = rest.split_at(rest.partition_point(|w| w.0 < end));
                        for gs in fl.group_start.windows(2) {
                            if gs[1] - gs[0] > 1 {
                                rng_idio.fill(&mut e2[..end - start]);
                            }
                            for b in gs[0]..gs[1] {
                                rng_idio.fill(&mut e1[..end - start]);
                                let p = &fl.params[b];
                                if p.c2 == 0.0 {
                                    continue;
                                }
                                for (i, weight, y) in here {
                                    let mean = p.sqrt_rho * y[p.combo as usize];
                                    let given_group = self.expected_loss_given(&std_normal, b, mean + p.c2 * e2[i - start], p.c1);
                                    sums[b] += weight * (given_group - self.expected_loss_given(&std_normal, b, mean, p.c1.hypot(p.c2)));
                                }
                            }
                        }
                        (rest, start) = (later, end);
                    }
                }
                (total, sums)
            })
            .collect();
        let total: f64 = sums.iter().map(|s| s.0).sum();
        let mut out = Array1::zeros(self.num_borrower);
        for (_, s) in sums {
            out += &(Array1::from(s) / total);
        }
        out
    }

    /// Split of the expected shortfall contributions at `level` by risk factor, see
    /// [`FactorContributions`]. `sim` must be the result of [`Portfolio::run`] with the same `cfg`.
    ///
    /// At most about `max_trials` trials, spread evenly over the tail, are evaluated.
    pub fn factor_contributions(&self, cfg: &SimulationConfig, sim: &Simulation, level: f64, max_trials: usize) -> FactorContributions {
        /// Weighted sums over trials, `split` has one value per borrower and factor of it
        struct Sums {
            total: f64,
            factors: Vec<f64>,
            split: Vec<f64>,
        }
        /// Parts of the tail that are summed up in parallel, fixed for a reproducible result
        const PARTS: usize = 32;

        let (split, tail) = Self::tail_sample(cfg, sim, level, max_trials);
        let chunk_size = cfg.chunk_size.max(1);
        let rngs = Self::chunk_rngs(cfg.seed, cfg.first_chunk, cfg.num_trials.div_ceil(chunk_size));
        let (k, fl) = (self.risk_factors, &self.flat);
        let std_normal = Normal::standard();
        let entries = |p: &BorrowerParams| fl.combo_start[p.combo as usize]..fl.combo_start[p.combo as usize + 1];
        // Expected loss of borrower `b` given its systematic factor `y`
        let expected = |b: usize, y: f64| {
            let p = &fl.params[b];
            self.expected_loss_given(&std_normal, b, p.sqrt_rho * y, p.c1.hypot(p.c2))
        };
        let baseline: Vec<f64> = (0..self.num_borrower).into_par_iter().map(|b| expected(b, 0.0)).collect();
        let size = fl.params.iter().map(|p| entries(p).len()).sum();

        let sums: Vec<Sums> = tail
            .par_chunks(tail.len().div_ceil(PARTS).max(1))
            .map(|trials| {
                let mut sums = Sums { total: 0.0, factors: vec![0.0; k], split: vec![0.0; size] };
                let (mut n, mut f) = (vec![0.0; k], vec![0.0; k]);
                for trials in trials.chunk_by(|a, b| a / chunk_size == b / chunk_size) {
                    let mut rng = rngs[trials[0] / chunk_size].0.clone();
                    let mut position = 0;
                    for &t in trials {
                        let i = t % chunk_size;
                        while position <= i {
                            n.iter_mut().for_each(|x| *x = normal(&mut rng));
                            position += 1;
                        }
                        let ratio = cfg.shift.as_ref().map_or(1.0, |s| s.apply(i, &mut n));
                        let weight = ratio * split.indicator(sim.losses[t]);
                        sums.total += weight;
                        for (r, f) in f.iter_mut().enumerate() {
                            *f = (0..=r).map(|m| self.lower[[r, m]] * n[m]).sum();
                        }
                        sums.factors.iter_mut().zip(&f).for_each(|(a, f)| *a += weight * f);
                        let mut out = sums.split.iter_mut();
                        for (b, p) in fl.params.iter().enumerate() {
                            let parts = entries(p).map(|j| fl.combo_w[j] * f[fl.combo_idx[j]]);
                            let y: f64 = parts.clone().sum();
                            let slope = if y.abs() > 1e-9 { weight * (expected(b, y) - baseline[b]) / y } else { 0.0 };
                            parts.zip(&mut out).for_each(|(part, out)| *out += slope * part);
                        }
                    }
                }
                sums
            })
            .collect();
        let total: f64 = sums.iter().map(|s| s.total).sum();
        let mut factor_mean = Array1::zeros(k);
        let mut borrower = Array2::zeros((self.num_borrower, k));
        for s in sums {
            factor_mean += &(Array1::from(s.factors) / total);
            let mut split = s.split.iter();
            for (b, p) in fl.params.iter().enumerate() {
                for (j, x) in entries(p).zip(&mut split) {
                    borrower[[b, fl.combo_idx[j]]] += x / total;
                }
            }
        }
        FactorContributions { factor_mean, baseline: Array1::from(baseline), borrower }
    }

    /// Loss of every borrower in single trials of `cfg`: one row per index in `trials`, one
    /// column per borrower in portfolio order. The losses are not weighted.
    ///
    /// Only the chunks with these trials are simulated again, so a few trials take much less
    /// time than the whole run.
    pub fn trial_losses(&self, cfg: &SimulationConfig, trials: &[usize]) -> Array2<f64> {
        assert!(trials.iter().all(|&t| t < cfg.num_trials), "Trial out of range");
        let chunk_size = cfg.chunk_size.max(1);
        let batch = self.batch_size().min(chunk_size);
        // Positions in `trials` by chunk, sorted by trial
        let mut chunks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut order: Vec<usize> = (0..trials.len()).collect();
        order.sort_unstable_by_key(|&i| trials[i]);
        for i in order {
            chunks.entry(trials[i] / chunk_size).or_default().push(i);
        }
        let num_chunks = chunks.last_key_value().map_or(0, |(c, _)| c + 1);
        let rngs = Self::chunk_rngs(cfg.seed, cfg.first_chunk, num_chunks);
        let plan = self.plan(cfg.force_dense);

        let rows: Vec<(usize, Vec<f64>)> = chunks
            .into_par_iter()
            .flat_map_iter(|(chunk, wanted)| {
                let (mut rng_sys, mut rng_idio) = rngs[chunk].clone();
                let mut rng_idio = NormalRng::from_rng(&mut rng_idio);
                let len = chunk_size.min(cfg.num_trials - chunk * chunk_size);
                let mut s = self.scratch(batch);
                let mut losses = vec![0.0; batch];
                let mut rows = Vec::with_capacity(wanted.len());
                let mut start = 0;
                while rows.len() < wanted.len() {
                    let end = (start + batch).min(len);
                    let before = (rng_sys.clone(), rng_idio.clone());
                    let mut run = |count, (rng_sys, rng_idio): (&mut SimRng, &mut NormalRng)| {
                        let mut row = vec![0.0; self.num_borrower];
                        self.simulate_batch(&plan, cfg.shift.as_ref(), rng_sys, rng_idio, &mut s, &mut losses[..end - start], &mut row, None, None, count, start, Observe::Nothing);
                        row
                    };
                    // Every wanted trial repeats its batch, the last one moves on to the next batch
                    let here: Vec<usize> = wanted[rows.len()..].iter().copied().take_while(|&i| trials[i] % chunk_size < end).collect();
                    if here.is_empty() {
                        run(Count::All, (&mut rng_sys, &mut rng_idio));
                    }
                    for i in here {
                        (rng_sys, rng_idio) = before.clone();
                        rows.push((i, run(Count::One(trials[i] % chunk_size - start), (&mut rng_sys, &mut rng_idio))));
                    }
                    start = end;
                }
                rows
            })
            .collect();
        let mut out = Array2::zeros((trials.len(), self.num_borrower));
        for (i, row) in rows {
            out.row_mut(i).assign(&Array1::from(row));
        }
        out
    }

    /// Cross-entropy calibration of the importance sampling shift for the tail at `cal.level`.
    ///
    /// Each pilot run (with the shift found so far) sets the threshold `\gamma` to the smaller of
    /// the estimated `VaR` at `cal.level` and the loss exceeded by `cal.rare_fraction` of the
    /// pilot trials. The new shift is the likelihood-ratio weighted mean of the iid systematic
    /// normals of the trials with a loss of at least `\gamma`, which is the member of the family
    /// `N(\mu, I)` closest (in Kullback-Leibler divergence) to the distribution of the normals
    /// conditional on `L >= \gamma`. It stops after the run in which `\gamma` reached the target.
    pub fn calibrate_shift(&self, cal: &CalibrationConfig, chunk_size: usize) -> MeanShift {
        assert!(cal.pilot_trials > 0 && cal.rare_fraction > 0.0 && cal.rare_fraction < 1.0);
        let k = self.risk_factors;
        let mut shift = MeanShift::with_defensive(vec![0.0; k], cal.defensive);
        for it in 0..cal.iterations {
            let seed = cal.seed.wrapping_add((it as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
            let mut cfg = SimulationConfig::new(cal.pilot_trials, chunk_size, seed).with_shift(shift.clone());
            cfg.progress = cal.progress.clone();
            let (losses, weights, _, normals) = self.run_inner(&cfg, None, true, None, None);
            let (weights, normals) = (weights.unwrap(), normals.unwrap());
            let target = LossDistribution::new(&losses, Some(&weights)).value_at_risk(cal.level);
            let raw = LossDistribution::new(&losses, None).value_at_risk(1.0 - cal.rare_fraction);
            let gamma = target.min(raw);

            let mut mu = vec![0.0; k];
            let mut total = 0.0;
            for (t, (&l, &w)) in losses.iter().zip(&weights).enumerate() {
                if l >= gamma {
                    total += w;
                    mu.iter_mut().zip(&normals[t * k..(t + 1) * k]).for_each(|(m, x)| *m += w * x);
                }
            }
            if total.is_nan() || total <= 0.0 {
                break;
            }
            mu.iter_mut().for_each(|m| *m /= total);
            shift = MeanShift::with_defensive(mu, cal.defensive);
            if gamma >= target {
                break;
            }
        }
        shift
    }

    /// Simulate all chunks of `cfg` in parallel. Returns the losses, the likelihood ratios (with
    /// a shift), the per-borrower sums and, if `want_normals`, the iid systematic normals. The
    /// sums of [`Observe::Tail`] are added to `sums`.
    #[allow(clippy::type_complexity)]
    fn run_inner(&self, cfg: &SimulationConfig, tail: Option<(&[f64], &TailSplit)>, want_normals: bool, record: Option<&Recorder>, sums: Option<(&Mutex<TailSums>, Option<Parts>)>) -> (Vec<f64>, Option<Vec<f64>>, Vec<f64>, Option<Vec<f64>>) {
        let num_trials = cfg.num_trials;
        let chunk_size = cfg.chunk_size.max(1);
        let k = self.risk_factors;
        if let Some(sh) = &cfg.shift {
            assert_eq!(sh.mu.len(), k, "Shift needs one value per risk factor");
        }
        if let Some((previous, _)) = tail {
            assert_eq!(previous.len(), num_trials);
        }
        let num_chunks = num_trials.div_ceil(chunk_size);
        let mut out = vec![0_f64; num_trials];
        let mut weights = cfg.shift.as_ref().map(|_| vec![0_f64; num_trials]);
        let mut normals = want_normals.then(|| vec![0_f64; num_trials * k]);
        let out_borr = Mutex::new(vec![0_f64; self.num_borrower]);
        let rngs = Self::chunk_rngs(cfg.seed, cfg.first_chunk, num_chunks);
        let plan = self.plan(cfg.force_dense);
        let batch = self.batch_size().min(chunk_size);

        fn split(v: Option<&mut Vec<f64>>, size: usize, n: usize) -> Vec<Option<&mut [f64]>> {
            match v {
                Some(v) => v.chunks_mut(size.max(1)).map(Some).collect(),
                None => (0..n).map(|_| None).collect(),
            }
        }
        let jobs: Vec<ChunkOut> = out
            .chunks_mut(chunk_size)
            .zip(split(weights.as_mut(), chunk_size, num_chunks))
            .zip(split(normals.as_mut(), chunk_size * k, num_chunks))
            .enumerate()
            .map(|(c, ((losses, weights), normals))| ChunkOut {
                losses,
                weights,
                normals,
                previous: tail.map(|(p, _)| &p[c * chunk_size..(c * chunk_size + chunk_size).min(num_trials)]),
            })
            .collect();

        jobs.into_par_iter().zip(rngs.into_par_iter()).enumerate().for_each(|(chunk, (job, (mut rng_sys, mut rng_idio)))| {
            let mut rng_idio = NormalRng::from_rng(&mut rng_idio);
            let ChunkOut { losses, mut weights, mut normals, previous } = job;
            let mut s = self.scratch(batch);
            let mut loc_borr = vec![0_f64; self.num_borrower];
            let mut loc_sums = sums.map(|(_, parts)| {
                let profile = vec![0_f64; parts.map_or(0, |(_, parts)| (self.num_borrower + 1) * parts)];
                (TailSums { migrations: vec![0_f64; self.num_borrower * (plan.pad.w + 1)], profile }, parts)
            });
            let len = losses.len();
            let mut start = 0;
            while start < len && !cfg.progress.as_ref().is_some_and(Progress::is_cancelled) {
                let end = (start + batch).min(len);
                self.simulate_batch(
                    &plan,
                    cfg.shift.as_ref(),
                    &mut rng_sys,
                    &mut rng_idio,
                    &mut s,
                    &mut losses[start..end],
                    &mut loc_borr,
                    weights.as_deref_mut().map(|w| &mut w[start..end]),
                    normals.as_deref_mut().map(|n| &mut n[start * k..end * k]),
                    tail.map_or(Count::All, |(_, split)| Count::Tail(&previous.unwrap()[start..end], split)),
                    start,
                    match (record, &mut loc_sums) {
                        (Some(r), _) => Observe::Classes(r, r.ranks(chunk * chunk_size + start..chunk * chunk_size + end)),
                        (None, Some((sums, parts))) => Observe::Tail(sums, parts.map(|(part, parts)| (&part[chunk * chunk_size + start..chunk * chunk_size + end], parts))),
                        (None, None) => Observe::Nothing,
                    },
                );
                if let Some(p) = &cfg.progress {
                    p.add(end - start);
                }
                start = end;
            }
            let mut share = out_borr.lock().unwrap();
            share.iter_mut().zip(&loc_borr).for_each(|(a, b)| *a += b);
            drop(share);
            if let (Some((total, _)), Some((sums, _))) = (sums, loc_sums) {
                let mut total = total.lock().unwrap();
                total.migrations.iter_mut().zip(&sums.migrations).for_each(|(a, b)| *a += b);
                total.profile.iter_mut().zip(&sums.profile).for_each(|(a, b)| *a += b);
            }
        });

        (out, weights, out_borr.into_inner().unwrap(), normals)
    }
}
