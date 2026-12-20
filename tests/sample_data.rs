//! Regression tests on the sample input in `data/sample`.
//!
//! The pinned numbers were produced by this code with a fixed seed. If a change to the model or
//! the random number streams is intended, rerun with `PRINT_GOLDEN=1 cargo test --test sample_data
//! -- --nocapture` and update the constants below.

use std::path::{Path, PathBuf};
use std::process::Command;

use credit_portfolio_model::input;
use credit_portfolio_model::portfolio::Portfolio;
use statrs::statistics::{Data, Distribution, Max, Median, Min, OrderStatistics};

const NUM_TRIALS: usize = 20_000;
const CHUNK_SIZE: usize = 1_000;
const SEED: u64 = 42;

/// Analytical expected loss of the sample portfolio
const EXPECTED_LOSS: f64 = 221_430.0;

/// Pinned statistics of the loss distribution for `SEED`, `NUM_TRIALS` and `CHUNK_SIZE`.
///
/// Updated when the idiosyncratic and risk group variables moved to the vectorized normal
/// generator (`NormalRng`) and single borrower risk groups got one merged variable. The model is
/// unchanged: the previous values (mean 222,301, q99 1,679,663, q99.9 2,283,000) and these agree
/// within Monte Carlo error. With 8 million trials of both versions the tail probabilities
/// beyond 1,652,000 and 2,275,666 agree within one standard error (1.041% vs 1.047% and 0.1152%
/// vs 0.1164%, standard errors 0.0036% and 0.0012%).
const GOLDEN: Stats = Stats {
    mean: 224_316.049_999_999_06,
    std_dev: 412_557.980_248_536_3,
    min: -283_000.0,
    median: 4_000.0,
    q90: 812_000.0,
    q99: 1_666_000.0,
    q999: 2_267_665.333_333_323_2,
    max: 3_009_000.0,
};

#[derive(Debug, Clone, Copy)]
struct Stats {
    mean: f64,
    std_dev: f64,
    min: f64,
    median: f64,
    q90: f64,
    q99: f64,
    q999: f64,
    max: f64,
}

impl Stats {
    /// Same quantile definition as the binary (statrs)
    fn of(loss: &[f64]) -> Self {
        let mut d = Data::new(loss.to_vec());
        Self {
            mean: d.mean().unwrap(),
            std_dev: d.std_dev().unwrap(),
            min: d.min(),
            median: d.median(),
            q90: d.quantile(0.90),
            q99: d.quantile(0.99),
            q999: d.quantile(0.999),
            max: d.max(),
        }
    }

    fn fields(&self) -> [(&'static str, f64); 8] {
        [
            ("mean", self.mean),
            ("std_dev", self.std_dev),
            ("min", self.min),
            ("median", self.median),
            ("q90", self.q90),
            ("q99", self.q99),
            ("q999", self.q999),
            ("max", self.max),
        ]
    }
}

fn sample_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data").join("sample")
}

fn sample_portfolio() -> Portfolio {
    input::read_portfolio(&sample_dir()).expect("Sample data must be readable")
}

/// Relative comparison that tolerates rounding differences between CPUs (e.g. FMA in the GEMM)
fn assert_close(name: &str, actual: f64, expected: f64) {
    let tol = 1e-9 * expected.abs().max(1.0);
    assert!((actual - expected).abs() <= tol, "{name}: got {actual:.6}, expected {expected:.6}");
}

#[test]
fn sample_portfolio_is_read_completely() {
    let pf = sample_portfolio();
    assert_eq!(pf.num_borrower(), 12);
    assert_eq!(pf.iter_risk_group().count(), 7);
    assert_eq!(pf.lower().ncols(), 3);
    assert_close("expected loss", pf.expected_loss(), EXPECTED_LOSS);
}

#[test]
fn loss_distribution_matches_pinned_values() {
    let pf = sample_portfolio();
    let (loss, el) = pf.simulate(NUM_TRIALS, CHUNK_SIZE, SEED);
    assert_eq!(loss.len(), NUM_TRIALS);
    let stats = Stats::of(&loss);

    if std::env::var_os("PRINT_GOLDEN").is_some() {
        println!("{stats:#?}");
    }

    for ((name, actual), (_, expected)) in stats.fields().into_iter().zip(GOLDEN.fields()) {
        assert_close(name, actual, expected);
    }
    // Expected loss per borrower adds up to the mean of the loss distribution
    assert_close("sum of borrower expected loss", el.sum(), stats.mean);
}

#[test]
fn same_seed_gives_identical_losses() {
    let pf = sample_portfolio();
    let (a, el_a) = pf.simulate(5_000, 300, 7);
    let (b, el_b) = pf.simulate(5_000, 300, 7);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    for (x, y) in el_a.iter().zip(el_b.iter()) {
        assert_close("borrower expected loss", *x, *y);
    }

    // Reading the input again must not change the order of risk groups or borrowers
    let (c, _) = sample_portfolio().simulate(5_000, 300, 7);
    assert!(a.iter().zip(&c).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn different_seeds_give_different_losses() {
    let pf = sample_portfolio();
    let (a, _) = pf.simulate(2_000, 500, 1);
    let (b, _) = pf.simulate(2_000, 500, 2);
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert!(differ > 1_000, "only {differ} of 2000 trials differ");
}

#[test]
fn simulated_mean_converges_to_expected_loss() {
    // Independent of the pinned values: the mean must lie within 4 standard errors of the
    // analytical expected loss for several seeds
    let pf = sample_portfolio();
    for seed in [0, 1, 123, 9_999] {
        let (loss, _) = pf.simulate(NUM_TRIALS, CHUNK_SIZE, seed);
        let stats = Stats::of(&loss);
        let se = stats.std_dev / (NUM_TRIALS as f64).sqrt();
        assert!(
            (stats.mean - pf.expected_loss()).abs() < 4.0 * se,
            "seed {seed}: mean {} vs expected loss {} (se {se})",
            stats.mean,
            pf.expected_loss()
        );
    }
}

#[test]
fn binary_uses_seed_argument() {
    let out_dir = std::env::temp_dir().join(format!("cpm_sample_test_{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_credit_portfolio_model"))
        .arg("--input").arg(sample_dir())
        .arg("--output").arg(&out_dir)
        .args(["--num-trials", &NUM_TRIALS.to_string()])
        .args(["--chunk-size", &CHUNK_SIZE.to_string()])
        .args(["--seed", &SEED.to_string()])
        .output()
        .expect("Binary must run");
    assert!(status.status.success(), "{}", String::from_utf8_lossy(&status.stderr));

    let mut rdr = csv::Reader::from_path(out_dir.join("loss_distribution.csv")).unwrap();
    let mut cli: Vec<f64> = rdr.records().map(|r| r.unwrap()[0].parse().unwrap()).collect();
    std::fs::remove_dir_all(&out_dir).ok();

    // The binary writes the losses after computing quantiles, which reorders them
    let (mut lib, _) = sample_portfolio().simulate(NUM_TRIALS, CHUNK_SIZE, SEED);
    cli.sort_by(f64::total_cmp);
    lib.sort_by(f64::total_cmp);
    assert_eq!(cli, lib);
}

#[test]
fn binary_writes_risk_measures_and_contributions() {
    let out_dir = std::env::temp_dir().join(format!("cpm_sample_tail_{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_credit_portfolio_model"))
        .arg("--input").arg(sample_dir())
        .arg("--output").arg(&out_dir)
        .args(["--num-trials", "20000", "--chunk-size", "1000", "--seed", "3"])
        .args(["--importance-sampling", "--is-pilot-trials", "20000", "--contribution-level", "0.99"])
        .output()
        .expect("Binary must run");
    assert!(status.status.success(), "{}", String::from_utf8_lossy(&status.stderr));

    let mut rdr = csv::Reader::from_path(out_dir.join("risk_measures.csv")).unwrap();
    let rows: Vec<(String, String, f64)> = rdr.records().map(|r| {
        let r = r.unwrap();
        (r[0].to_string(), r[1].to_string(), r[2].parse().unwrap())
    }).collect();
    let es = rows.iter().find(|(m, l, _)| m == "expected_shortfall" && l == "0.99").unwrap().2;
    let var = rows.iter().find(|(m, l, _)| m == "value_at_risk" && l == "0.99").unwrap().2;
    assert!(es >= var && var > 0.0);

    let mut rdr = csv::Reader::from_path(out_dir.join("risk_contributions.csv")).unwrap();
    let ids: Vec<(String, f64)> = rdr.records().map(|r| {
        let r = r.unwrap();
        (r[0].to_string(), r[2].parse().unwrap())
    }).collect();
    assert_eq!(ids.len(), 12);
    assert_close("sum of ES contributions", ids.iter().map(|x| x.1).sum(), es);

    let mut rdr = csv::Reader::from_path(out_dir.join("loss_distribution.csv")).unwrap();
    assert_eq!(rdr.headers().unwrap().iter().collect::<Vec<_>>(), ["Loss", "Weight"]);
    std::fs::remove_dir_all(&out_dir).ok();
}
