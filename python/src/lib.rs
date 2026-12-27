//! Python bindings of `credit_portfolio_model`, imported as `credit_portfolio_model._core`.
//!
//! The library reports invalid input by panicking. The bindings check everything that comes from
//! Python first and raise a `ValueError` instead. All long computations release the GIL.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use credit_portfolio_model::borrower::Borrower;
use credit_portfolio_model::exposure::Exposure;
use credit_portfolio_model::linalg::{Cholesky, UPLO};
use credit_portfolio_model::portfolio::{self, CalibrationConfig, SimulationConfig};
use credit_portfolio_model::progress::ProgressBar;
use credit_portfolio_model::risk_group::RiskGroup;
use credit_portfolio_model::risk_measures::{LossDistribution, TailSplit};
use credit_portfolio_model::scenario::Scenario;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};
use credit_portfolio_model::input;
use ndarray::Array2;
use numpy::ndarray::aview1;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayLikeDyn, PyArrayMethods};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::PyClass;
use pyo3::prelude::*;
use pyo3::types::PyDict;

// Written as literals in the signatures below, so that `help()` shows them
const _: () = assert!(portfolio::MeanShift::DEFAULT_DEFENSIVE == 0.1);

/// Allowed deviation of the sum of the transition probabilities from 1
const PROBABILITY_TOLERANCE: f64 = 1e-6;
/// Allowed difference of `cov[i, j]` and `cov[j, i]`
const SYMMETRY_TOLERANCE: f64 = 1e-9;

fn check(ok: bool, msg: impl FnOnce() -> String) -> PyResult<()> {
    if ok { Ok(()) } else { Err(PyValueError::new_err(msg())) }
}

fn check_level(name: &str, level: f64) -> PyResult<()> {
    check(level > 0.0 && level < 1.0, || format!("{name} must be in (0, 1), got {level}"))
}

fn check_trials(name: &str, trials: usize, chunk_size: usize) -> PyResult<()> {
    check(trials > 0, || format!("{name} must be positive"))?;
    check(chunk_size > 0, || "chunk_size must be positive".into())
}

fn check_correlation(cov: &Array2<f64>) -> PyResult<()> {
    check(cov.nrows() > 0, || "correlation must not be empty".into())?;
    check(cov.is_square(), || format!("correlation must be square, got shape ({}, {})", cov.nrows(), cov.ncols()))?;
    check(cov.iter().all(|x| x.is_finite()), || "correlation must be finite".into())?;
    for ((i, j), &c) in cov.indexed_iter() {
        check((c - cov[[j, i]]).abs() <= SYMMETRY_TOLERANCE, || format!("correlation must be symmetric, differs at ({i}, {j})"))?;
    }
    cov.cholesky(UPLO::Lower).map_err(|e| PyValueError::new_err(format!("correlation: {e}")))?;
    Ok(())
}

/// Checks of the borrower parameters, for borrowers from Python and from csv files
fn check_borrower(id: &str, rating: usize, r2: f64, eps: f64, p: &[f64], weights: &[f64], cov: &Array2<f64>) -> PyResult<()> {
    let sum: f64 = p.iter().sum();
    check(p.iter().all(|x| *x >= 0.0) && (sum - 1.0).abs() <= PROBABILITY_TOLERANCE, || {
        format!("borrower {id}: transition_probabilities must be non-negative and sum to 1, the sum is {sum}")
    })?;
    check(rating < p.len(), || format!("borrower {id}: rating {rating} is not one of the {} rating classes", p.len()))?;
    check((0.0..=1.0).contains(&r2), || format!("borrower {id}: r2 must be in [0, 1], got {r2}"))?;
    check((0.0..=1.0).contains(&eps), || format!("borrower {id}: eps must be in [0, 1], got {eps}"))?;
    check(weights.iter().all(|x| x.is_finite()) && weights.iter().any(|x| *x != 0.0), || {
        format!("borrower {id}: risk_factors must be finite and at least one weight must not be zero")
    })?;
    check(weights.len() == cov.ncols(), || {
        format!("borrower {id}: {} risk factor weights given, the correlation matrix has {} factors", weights.len(), cov.ncols())
    })
}

/// Weights per risk factor: `{factor: weight}` or one weight per factor
#[derive(FromPyObject)]
enum RiskFactors<'py> {
    Sparse(HashMap<usize, f64>),
    Dense(PyArrayLike1<'py, f64, AllowTypeChange>),
}

impl RiskFactors<'_> {
    fn to_dense(&self, id: &str, num_factors: usize) -> PyResult<Vec<f64>> {
        match self {
            Self::Dense(w) => Ok(w.as_array().to_vec()),
            Self::Sparse(map) => {
                let mut dense = vec![0.0; num_factors];
                for (&k, &w) in map {
                    check(k < num_factors, || format!("borrower {id}: risk factor {k} exceeds the correlation matrix with {num_factors} factors"))?;
                    dense[k] = w;
                }
                Ok(dense)
            }
        }
    }
}

/// Attributes of the Python dataclass `Borrower`
#[derive(FromPyObject)]
struct BorrowerInput<'py> {
    id: String,
    risk_group: String,
    rating: usize,
    r2: f64,
    eps: f64,
    transition_probabilities: PyArrayLike1<'py, f64, AllowTypeChange>,
    risk_factors: RiskFactors<'py>,
    valuations: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
}

impl BorrowerInput<'_> {
    fn build(&self, cov: &Array2<f64>) -> PyResult<Borrower> {
        let id = &self.id;
        let p = self.transition_probabilities.as_array().to_vec();
        let weights = self.risk_factors.to_dense(id, cov.ncols())?;
        check_borrower(id, self.rating, self.r2, self.eps, &p, &weights, cov)?;

        // One row per exposure, or a single exposure as a flat list
        let val = self.valuations.as_array();
        let ratings = val.shape().last().copied().unwrap_or(0);
        check((1..=2).contains(&val.ndim()) && ratings == p.len() && !val.is_empty(), || {
            format!("borrower {id}: valuations must have the shape (exposures, {}) or ({},), got {:?}", p.len(), p.len(), val.shape())
        })?;
        check(val.iter().all(|x| x.is_finite()), || format!("borrower {id}: valuations must be finite"))?;

        let mut borrower = Borrower::new(weights, self.rating, self.r2, self.eps, p);
        let val: Vec<f64> = val.iter().copied().collect();
        for row in val.chunks(ratings) {
            borrower.add_exposure(Exposure::new(row.to_vec()));
        }
        Ok(borrower)
    }
}

/// Zero-copy, read-only numpy view of `data`, which is owned by the frozen class `owner`
fn view<'py, T: PyClass>(owner: &Bound<'py, T>, data: &[f64]) -> Bound<'py, PyArray1<f64>> {
    // SAFETY: the array keeps `owner` alive. All classes are frozen and never change or move the
    // heap buffer of their vectors, and the array is made read-only before Python can see it.
    let array = unsafe { PyArray1::borrow_from_array(&aview1(data), owner.clone().into_any()) };
    array.readwrite().make_nonwriteable();
    array
}

/// Shift of the systematic factors for importance sampling
#[pyclass(frozen, module = "credit_portfolio_model")]
struct MeanShift(portfolio::MeanShift);

#[pymethods]
impl MeanShift {
    #[new]
    #[pyo3(signature = (mu, *, defensive = 0.1))]
    fn new(mu: PyArrayLike1<'_, f64, AllowTypeChange>, defensive: f64) -> PyResult<Self> {
        let mu = mu.as_array().to_vec();
        check(mu.iter().all(|x| x.is_finite()), || "mu must be finite".into())?;
        check_defensive(defensive)?;
        Ok(Self(portfolio::MeanShift::with_defensive(mu, defensive)))
    }

    #[getter]
    fn mu<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf, slf.get().0.mu())
    }

    #[getter]
    fn defensive(&self) -> f64 {
        self.0.defensive()
    }

    fn __repr__(&self) -> String {
        format!("MeanShift(mu={:?}, defensive={:?})", self.0.mu(), self.0.defensive())
    }
}

fn check_defensive(defensive: f64) -> PyResult<()> {
    check((0.0..1.0).contains(&defensive), || format!("defensive must be in [0, 1), got {defensive}"))
}

/// A portfolio with the ids of its borrowers and risk groups in portfolio order, shared with its
/// simulations
struct Model {
    portfolio: portfolio::Portfolio,
    ids: Vec<String>,
    risk_groups: Vec<String>,
}

#[pyclass(frozen, module = "credit_portfolio_model")]
struct Portfolio(Arc<Model>);

impl Portfolio {
    fn from_parts(portfolio: portfolio::Portfolio, ids: Vec<String>, risk_groups: Vec<String>) -> Self {
        Self(Arc::new(Model { portfolio, ids, risk_groups }))
    }

    fn index(&self, id: &str) -> PyResult<usize> {
        self.0.ids.iter().position(|x| x == id).ok_or_else(|| PyValueError::new_err(format!("unknown borrower {id}")))
    }

    /// Risk group of every borrower
    fn group_ids(&self) -> impl Iterator<Item = &String> {
        self.0.portfolio.iter_risk_group().zip(&self.0.risk_groups).flat_map(|(rg, id)| std::iter::repeat_n(id, rg.num_borrower()))
    }

    fn borrowers(&self) -> impl Iterator<Item = &Borrower> {
        self.0.portfolio.iter_risk_group().flat_map(|rg| rg.iter_borrower())
    }
}

#[pymethods]
impl Portfolio {
    #[new]
    fn new(correlation: PyArrayLike2<'_, f64, AllowTypeChange>, borrowers: Vec<BorrowerInput<'_>>) -> PyResult<Self> {
        let correlation = correlation.as_array();
        let cov = Array2::from_shape_vec(correlation.dim(), correlation.iter().copied().collect()).expect("Same number of elements");
        check_correlation(&cov)?;
        check(!borrowers.is_empty(), || "borrowers must not be empty".into())?;

        // Sorted by risk group like the csv input, so both give the same simulation
        let mut seen = HashSet::new();
        let mut groups: BTreeMap<&str, Vec<&BorrowerInput>> = BTreeMap::new();
        for b in &borrowers {
            check(seen.insert(b.id.as_str()), || format!("borrower {}: duplicate id", b.id))?;
            groups.entry(&b.risk_group).or_default().push(b);
        }
        let mut ids = Vec::with_capacity(borrowers.len());
        let mut risk_groups = Vec::with_capacity(groups.len());
        let group_ids = groups.keys().map(|id| id.to_string()).collect();
        for members in groups.into_values() {
            let mut rg = RiskGroup::new();
            for b in members {
                rg.add_borrower(b.build(&cov)?);
                ids.push(b.id.clone());
            }
            risk_groups.push(rg);
        }
        let mut pf = portfolio::Portfolio::new(cov);
        risk_groups.into_iter().for_each(|rg| pf.add_risk_group(rg));
        Ok(Self::from_parts(pf, ids, group_ids))
    }

    #[staticmethod]
    fn from_csv(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let files = [
            input::CORRELATION_FILE, input::BORROWER_FILE, input::RISK_FACTOR_FILE,
            input::TRANSITION_FILE, input::EXPOSURE_FILE, input::VALUATION_FILE,
        ];
        for file in files.map(|f| path.join(f)) {
            if !file.is_file() {
                return Err(PyFileNotFoundError::new_err(format!("input file {} not found", file.display())));
            }
        }
        // Inconsistent files (e.g. an indefinite matrix) make the library panic
        let result = py.detach(|| catch_unwind(AssertUnwindSafe(|| input::read_portfolio_with_names(&path).map_err(|e| e.to_string()))));
        let (pf, names) = result
            .unwrap_or_else(|panic| {
                let msg = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()));
                Err(msg.unwrap_or_else(|| "inconsistent data".into()))
            })
            .map_err(|e| PyValueError::new_err(format!("reading {}: {e}", path.display())))?;
        check_correlation(pf.cov())?;
        let pf = Self::from_parts(pf, names.borrowers, names.risk_groups);
        for (id, b) in pf.0.ids.iter().zip(pf.borrowers()) {
            let (p, w) = (b.migration_probabilities().to_vec(), b.risk_factor_weights().to_vec());
            check_borrower(id, b.rating(), b.rho(), b.eps(), &p, &w, pf.0.portfolio.cov())?;
        }
        Ok(pf)
    }

    #[staticmethod]
    #[pyo3(signature = (*, num_risk_factors = 20, num_risk_groups = 1_000, num_borrowers = 2_000, num_ratings = 8, factors_per_borrower = 3, seed = 42))]
    fn synthetic(
        py: Python<'_>,
        num_risk_factors: usize,
        num_risk_groups: usize,
        num_borrowers: usize,
        num_ratings: usize,
        factors_per_borrower: usize,
        seed: u64,
    ) -> PyResult<Self> {
        check(num_risk_factors > 0 && factors_per_borrower > 0, || "num_risk_factors and factors_per_borrower must be positive".into())?;
        check(num_risk_groups > 0 && num_borrowers >= num_risk_groups, || "at least one risk group and one borrower per risk group needed".into())?;
        check(num_ratings >= 2, || "num_ratings must be at least 2".into())?;
        let cfg = SyntheticConfig { num_risk_factors, num_risk_groups, num_borrowers, num_ratings, factors_per_borrower, seed };
        let pf = py.detach(|| synthetic::portfolio(&cfg));
        // Same ids as `input::write_portfolio`
        let ids = (1..=num_borrowers).map(|b| format!("B{b:07}")).collect();
        let risk_groups = (1..=num_risk_groups).map(|g| format!("RG{g:06}")).collect();
        Ok(Self::from_parts(pf, ids, risk_groups))
    }

    /// The Python dataclass `Borrower`
    fn borrower<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyAny>> {
        let index = self.index(id)?;
        let b = self.borrowers().nth(index).expect("One borrower per id");
        let kwargs = PyDict::new(py);
        kwargs.set_item("id", id)?;
        kwargs.set_item("risk_group", self.group_ids().nth(index))?;
        kwargs.set_item("rating", b.rating())?;
        kwargs.set_item("r2", b.rho())?;
        kwargs.set_item("eps", b.eps())?;
        kwargs.set_item("transition_probabilities", b.migration_probabilities().to_vec())?;
        let weights: BTreeMap<usize, f64> = b.risk_factor_weights().iter().copied().enumerate().filter(|(_, w)| *w != 0.0).collect();
        kwargs.set_item("risk_factors", weights)?;
        kwargs.set_item("valuations", b.exposures().iter().map(|e| e.valuations().to_vec()).collect::<Vec<_>>())?;
        py.import("credit_portfolio_model")?.getattr("Borrower")?.call((), Some(&kwargs))
    }

    fn asset_correlation<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let index = self.index(id)?;
        Ok(py.detach(|| self.0.portfolio.asset_correlation(index)).to_vec().into_pyarray(py))
    }

    fn risk_group_correlation<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let index = self.0.risk_groups.iter().position(|x| x == id).ok_or_else(|| PyValueError::new_err(format!("unknown risk group {id}")))?;
        Ok(py.detach(|| self.0.portfolio.risk_group_correlation(index)).to_vec().into_pyarray(py))
    }

    #[pyo3(signature = (*, scale = None, factor_shift = None, downgrade = 0))]
    fn scenario(
        &self,
        py: Python<'_>,
        scale: Option<HashMap<String, f64>>,
        factor_shift: Option<PyArrayLike1<'_, f64, AllowTypeChange>>,
        downgrade: usize,
    ) -> PyResult<Self> {
        let mut scenario = Scenario { downgrade, ..Default::default() };
        if let Some(scale) = scale {
            let index: HashMap<&str, usize> = self.0.ids.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();
            scenario.scale = vec![1.0; self.num_borrowers()];
            for (id, s) in scale {
                let i = *index.get(id.as_str()).ok_or_else(|| PyValueError::new_err(format!("unknown borrower {id}")))?;
                check(s.is_finite() && s >= 0.0, || format!("borrower {id}: scale must be finite and not negative, got {s}"))?;
                scenario.scale[i] = s;
            }
        }
        if let Some(shift) = factor_shift {
            scenario.factor_shift = shift.as_array().to_vec();
            check(scenario.factor_shift.iter().all(|x| x.is_finite()), || "factor_shift must be finite".into())?;
            check(scenario.factor_shift.len() == self.num_risk_factors(), || {
                format!("factor_shift has {} values, the portfolio has {} risk factors", scenario.factor_shift.len(), self.num_risk_factors())
            })?;
        }
        let pf = py.detach(|| self.0.portfolio.under(&scenario));
        Ok(Self::from_parts(pf, self.0.ids.clone(), self.0.risk_groups.clone()))
    }

    #[getter]
    fn borrower_risk_group(&self) -> Vec<String> {
        self.group_ids().cloned().collect()
    }

    #[getter]
    fn borrower_ids(&self) -> Vec<String> {
        self.0.ids.clone()
    }

    #[getter]
    fn risk_group_ids(&self) -> Vec<String> {
        self.0.risk_groups.clone()
    }

    #[getter]
    fn num_borrowers(&self) -> usize {
        self.0.portfolio.num_borrower()
    }

    #[getter]
    fn num_risk_groups(&self) -> usize {
        self.0.portfolio.iter_risk_group().count()
    }

    #[getter]
    fn num_risk_factors(&self) -> usize {
        self.0.portfolio.cov().ncols()
    }

    #[getter]
    fn correlation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let cov = self.0.portfolio.cov();
        PyArray1::from_iter(py, cov.iter().copied()).reshape(cov.dim())
    }

    #[getter]
    fn expected_loss(&self) -> f64 {
        self.0.portfolio.expected_loss()
    }

    #[getter]
    fn borrower_expected_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.borrowers().map(|b| b.expected_loss()).collect::<Vec<_>>().into_pyarray(py)
    }

    #[getter]
    fn borrower_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.borrowers().map(|b| b.value()).collect::<Vec<_>>().into_pyarray(py)
    }

    #[pyo3(signature = (num_trials, *, chunk_size = 10_000, seed = 0, shift = None, progress = false))]
    fn simulate(&self, py: Python<'_>, num_trials: usize, chunk_size: usize, seed: u64, shift: Option<&MeanShift>, progress: bool) -> PyResult<Simulation> {
        check_trials("num_trials", num_trials, chunk_size)?;
        let mut cfg = SimulationConfig::new(num_trials, chunk_size, seed);
        if let Some(MeanShift(shift)) = shift {
            check(shift.mu().len() == self.num_risk_factors(), || {
                format!("shift has {} values, the portfolio has {} risk factors", shift.mu().len(), self.num_risk_factors())
            })?;
            cfg = cfg.with_shift(shift.clone());
        }
        let result = py.detach(|| {
            let bar = ProgressBar::start("Simulation", num_trials as u64, progress);
            self.0.portfolio.run(&cfg.clone().with_progress(bar.progress()))
        });
        check(result.weights.iter().flatten().all(|w| w.is_finite()), || "shift is too large, the likelihood ratios overflow".into())?;
        Ok(Simulation { model: self.0.clone(), cfg, result, distribution: OnceLock::new() })
    }

    #[pyo3(signature = (level = 0.999, *, pilot_trials = 100_000, iterations = 4, rare_fraction = 0.05, defensive = 0.1, chunk_size = 10_000, seed = 0, progress = false))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate_shift(
        &self,
        py: Python<'_>,
        level: f64,
        pilot_trials: usize,
        iterations: usize,
        rare_fraction: f64,
        defensive: f64,
        chunk_size: usize,
        seed: u64,
        progress: bool,
    ) -> PyResult<MeanShift> {
        check_level("level", level)?;
        check_level("rare_fraction", rare_fraction)?;
        check_trials("pilot_trials", pilot_trials, chunk_size)?;
        check_defensive(defensive)?;
        Ok(MeanShift(py.detach(|| {
            let bar = ProgressBar::start("IS calibration", pilot_trials.saturating_mul(iterations) as u64, progress);
            let cal = CalibrationConfig {
                pilot_trials,
                level,
                iterations,
                rare_fraction,
                defensive,
                // Same pilot seed as the binary, different from the one of the simulation
                seed: seed ^ CalibrationConfig::default().seed,
                progress: Some(bar.progress()),
            };
            self.0.portfolio.calibrate_shift(&cal, chunk_size)
        })))
    }

    fn __repr__(&self) -> String {
        format!(
            "Portfolio(num_borrowers={}, num_risk_groups={}, num_risk_factors={})",
            self.num_borrowers(),
            self.num_risk_groups(),
            self.num_risk_factors()
        )
    }
}

#[pyclass(frozen, module = "credit_portfolio_model")]
struct Simulation {
    model: Arc<Model>,
    cfg: SimulationConfig,
    result: portfolio::Simulation,
    /// Sorted losses, built when the first risk measure is requested
    distribution: OnceLock<LossDistribution>,
}

impl Simulation {
    /// Evaluate `f` on the loss distribution without holding the GIL
    fn measure<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&LossDistribution) -> T + Send) -> T {
        py.detach(|| f(self.distribution.get_or_init(|| self.result.distribution())))
    }

    /// Configuration and range of a part of the trials, and the tail of all of them
    fn tail_part(&self, py: Python<'_>, level: f64, first_trial: usize, num_trials: Option<usize>) -> PyResult<(SimulationConfig, Range<usize>, TailSplit)> {
        check_level("level", level)?;
        let (total, chunk_size) = (self.cfg.num_trials, self.cfg.chunk_size);
        let end = num_trials.map_or(total, |n| first_trial.saturating_add(n));
        check(first_trial < end && end <= total, || format!("the trials {first_trial}..{end} are not a part of the {total} trials"))?;
        check(first_trial.is_multiple_of(chunk_size) && (end == total || end.is_multiple_of(chunk_size)), || {
            format!("the trials {first_trial}..{end} must be full chunks of {chunk_size} trials")
        })?;
        let tail = self.measure(py, |d| d.tail_split(level));
        let cfg = SimulationConfig { num_trials: end - first_trial, first_chunk: first_trial / chunk_size, ..self.cfg.clone() };
        Ok((cfg, first_trial..end, tail))
    }
}

#[pymethods]
impl Simulation {
    #[getter]
    fn losses<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf, &slf.get().result.losses)
    }

    #[getter]
    fn weights<'py>(slf: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<f64>>> {
        slf.get().result.weights.as_ref().map(|w| view(slf, w))
    }

    #[getter]
    fn borrower_expected_loss<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf, slf.get().result.expected_loss.as_slice().expect("Contiguous array"))
    }

    #[getter]
    fn borrower_ids(&self) -> Vec<String> {
        self.model.ids.clone()
    }

    #[getter]
    fn num_trials(&self) -> usize {
        self.cfg.num_trials
    }

    #[getter]
    fn chunk_size(&self) -> usize {
        self.cfg.chunk_size
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.cfg.seed
    }

    #[getter]
    fn mean(&self, py: Python<'_>) -> f64 {
        self.measure(py, |d| d.mean())
    }

    #[getter]
    fn std_dev(&self, py: Python<'_>) -> f64 {
        self.measure(py, |d| d.std_dev())
    }

    #[getter]
    fn total_weight(&self, py: Python<'_>) -> f64 {
        self.measure(py, |d| d.total_mass())
    }

    #[getter]
    fn effective_sample_size(&self, py: Python<'_>) -> f64 {
        self.measure(py, |d| d.effective_sample_size())
    }

    fn value_at_risk(&self, py: Python<'_>, level: f64) -> PyResult<f64> {
        check_level("level", level)?;
        Ok(self.measure(py, |d| d.value_at_risk(level)))
    }

    fn expected_shortfall(&self, py: Python<'_>, level: f64) -> PyResult<f64> {
        check_level("level", level)?;
        Ok(self.measure(py, |d| d.expected_shortfall(level)))
    }

    fn extend(&self, py: Python<'_>, num_trials: usize) -> PyResult<Self> {
        check(num_trials > 0, || "num_trials must be positive".into())?;
        let (n, chunk_size) = (self.cfg.num_trials, self.cfg.chunk_size);
        check(n.is_multiple_of(chunk_size), || {
            format!("only a simulation of full chunks can be extended, {n} trials are not a multiple of chunk_size = {chunk_size}")
        })?;
        let total = n.checked_add(num_trials).ok_or_else(|| PyValueError::new_err("num_trials is too large"))?;
        let cfg = SimulationConfig { num_trials, first_chunk: n / chunk_size, ..self.cfg.clone() };
        let result = py.detach(|| {
            let next = self.model.portfolio.run(&cfg);
            let mut result = portfolio::Simulation {
                losses: Vec::with_capacity(total),
                weights: self.result.weights.as_ref().map(|_| Vec::with_capacity(total)),
                expected_loss: self.result.expected_loss.clone(),
            };
            result.losses.extend_from_slice(&self.result.losses);
            if let (Some(w), Some(old)) = (&mut result.weights, &self.result.weights) {
                w.extend_from_slice(old);
            }
            result.append(next);
            result
        });
        check(result.weights.iter().flatten().all(|w| w.is_finite()), || "shift is too large, the likelihood ratios overflow".into())?;
        let cfg = SimulationConfig { num_trials: total, ..self.cfg.clone() };
        Ok(Self { model: self.model.clone(), cfg, result, distribution: OnceLock::new() })
    }

    #[pyo3(signature = (level, *, first_trial = 0, num_trials = None))]
    fn tail_losses<'py>(&self, py: Python<'py>, level: f64, first_trial: usize, num_trials: Option<usize>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (cfg, trials, tail) = self.tail_part(py, level, first_trial, num_trials)?;
        let sums = py.detach(|| self.model.portfolio.tail_losses(&cfg, &self.result.losses[trials], &tail));
        Ok(sums.to_vec().into_pyarray(py))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (level, *, first_trial = 0, num_trials = None))]
    fn tail_migrations<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        first_trial: usize,
        num_trials: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let (cfg, trials, tail) = self.tail_part(py, level, first_trial, num_trials)?;
        let (sums, migrations) = py.detach(|| self.model.portfolio.tail_migrations(&cfg, &self.result.losses[trials], &tail));
        let shape = migrations.dim();
        Ok((sums.to_vec().into_pyarray(py), migrations.into_raw_vec_and_offset().0.into_pyarray(py).reshape(shape)?))
    }

    fn tail_trials<'py>(&self, py: Python<'py>, level: f64) -> PyResult<Bound<'py, PyArray1<i64>>> {
        check_level("level", level)?;
        let tail = self.measure(py, |d| d.tail_split(level));
        let trials = py.detach(|| portfolio::Portfolio::tail_trials(&self.result.losses, &tail));
        Ok(PyArray1::from_iter(py, trials.into_iter().map(|t| t as i64)))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (level, part, *, first_trial = 0, num_trials = None))]
    fn tail_profile<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        part: PyArrayLike1<'_, u16, AllowTypeChange>,
        first_trial: usize,
        num_trials: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (cfg, trials, tail) = self.tail_part(py, level, first_trial, num_trials)?;
        let part = part.as_array();
        check(part.len() == self.cfg.num_trials, || format!("part has {} values, the simulation has {} trials", part.len(), self.cfg.num_trials))?;
        // The same number for every range of trials
        let parts = part.iter().max().map_or(0, |&i| usize::from(i) + 1);
        let part: Vec<u16> = part.iter().skip(trials.start).take(trials.len()).copied().collect();
        let (sums, migrations, profile, weights) = py.detach(|| self.model.portfolio.tail_profile(&cfg, &self.result.losses[trials], &tail, &part, parts));
        let (classes, shape) = (migrations.dim(), profile.dim());
        Ok((
            sums.to_vec().into_pyarray(py),
            migrations.into_raw_vec_and_offset().0.into_pyarray(py).reshape(classes)?,
            profile.into_raw_vec_and_offset().0.into_pyarray(py).reshape(shape)?,
            weights.to_vec().into_pyarray(py),
        ))
    }

    #[pyo3(signature = (level, *, progress = false))]
    fn es_contributions(&self, py: Python<'_>, level: f64, progress: bool) -> PyResult<Contributions> {
        check_level("level", level)?;
        let result = py.detach(|| {
            let bar = ProgressBar::start("Contributions", self.cfg.num_trials as u64, progress);
            let cfg = self.cfg.clone().with_progress(bar.progress());
            self.model.portfolio.es_contributions(&cfg, &self.result, level)
        });
        Ok(Contributions { model: self.model.clone(), result })
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (level, *, max_trials = 2_000))]
    fn factor_contributions<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        max_trials: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        check_level("level", level)?;
        check(max_trials > 0, || "max_trials must be positive".into())?;
        let result = py.detach(|| self.model.portfolio.factor_contributions(&self.cfg, &self.result, level, max_trials));
        let shape = result.borrower.dim();
        let borrower = result.borrower.into_raw_vec_and_offset().0.into_pyarray(py).reshape(shape)?;
        Ok((borrower, result.baseline.to_vec().into_pyarray(py), result.factor_mean.to_vec().into_pyarray(py)))
    }

    #[pyo3(signature = (level, *, max_trials = 2_000))]
    fn risk_group_contributions<'py>(&self, py: Python<'py>, level: f64, max_trials: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        check_level("level", level)?;
        check(max_trials > 0, || "max_trials must be positive".into())?;
        let result = py.detach(|| self.model.portfolio.risk_group_contributions(&self.cfg, &self.result, level, max_trials));
        Ok(result.to_vec().into_pyarray(py))
    }

    fn trial_losses<'py>(&self, py: Python<'py>, trials: PyArrayLike1<'_, i64, AllowTypeChange>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let total = self.cfg.num_trials;
        let index = |&t: &i64| usize::try_from(t).ok().filter(|t| *t < total).ok_or_else(|| PyValueError::new_err(format!("trial {t} is not one of the {total} trials")));
        let trials = trials.as_array().iter().map(index).collect::<PyResult<Vec<_>>>()?;
        let losses = py.detach(|| self.model.portfolio.trial_losses(&self.cfg, &trials));
        let shape = losses.dim();
        losses.into_raw_vec_and_offset().0.into_pyarray(py).reshape(shape)
    }

    #[pyo3(signature = (level, *, progress = false, callback = None))]
    fn incremental_value_at_risk<'py>(&self, py: Python<'py>, level: f64, progress: bool, callback: Option<Py<PyAny>>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.incremental_value_at_risk_with_error(py, level, progress, callback).map(|(values, _)| values)
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (level, *, progress = false, callback = None))]
    fn incremental_value_at_risk_with_error<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        progress: bool,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        check_level("level", level)?;
        let (values, errors) = py.detach(|| {
            let total = self.cfg.num_trials as u64;
            let bar = ProgressBar::start("Incremental VaR", total, progress);
            let counter = bar.progress();
            let cfg = self.cfg.clone().with_progress(counter.clone());
            let (send, receive) = channel();
            std::thread::scope(|s| {
                s.spawn(move || send.send(self.model.portfolio.incremental_var_with_error(&cfg, &self.result, level)));
                // This thread stays responsive to Ctrl-C and the callback
                loop {
                    match receive.recv_timeout(Duration::from_millis(50)) {
                        Ok(values) => return Ok(values),
                        Err(RecvTimeoutError::Disconnected) => return Err(PyRuntimeError::new_err("the computation failed")),
                        Err(RecvTimeoutError::Timeout) => {
                            let called = Python::attach(|py| {
                                py.check_signals()?;
                                // Several passes over the trials are possible
                                let done = (counter.get() as f64 / total as f64).min(1.0);
                                callback.as_ref().map_or(Ok(()), |f| f.call1(py, (done,)).map(|_| ()))
                            });
                            if let Err(e) = called {
                                counter.cancel();
                                return Err(e);
                            }
                        }
                    }
                }
            })
        })?;
        Ok((values.to_vec().into_pyarray(py), errors.to_vec().into_pyarray(py)))
    }

    fn __repr__(&self) -> String {
        let is = if self.cfg.shift.is_some() { ", importance sampling" } else { "" };
        format!("<Simulation of {} trials, seed {}{is}>", self.cfg.num_trials, self.cfg.seed)
    }
}

#[pyclass(frozen, module = "credit_portfolio_model")]
struct Contributions {
    model: Arc<Model>,
    result: portfolio::Contributions,
}

#[pymethods]
impl Contributions {
    #[getter]
    fn level(&self) -> f64 {
        self.result.tail.level
    }

    #[getter]
    fn value_at_risk(&self) -> f64 {
        self.result.tail.var
    }

    #[getter]
    fn expected_shortfall(&self) -> f64 {
        self.result.expected_shortfall
    }

    #[getter]
    fn borrower_ids(&self) -> Vec<String> {
        self.model.ids.clone()
    }

    #[getter]
    fn values<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf, slf.get().result.borrower.as_slice().expect("Contiguous array"))
    }

    fn __repr__(&self) -> String {
        format!("<Contributions to the expected shortfall {} at level {}>", self.result.expected_shortfall, self.result.tail.level)
    }
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Contributions, MeanShift, Portfolio, Simulation};
}
