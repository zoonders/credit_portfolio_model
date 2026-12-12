//! Writing a synthetic portfolio to csv and reading it back gives the same simulation results.

use credit_portfolio_model::input;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};

#[test]
fn csv_round_trip_gives_identical_losses() {
    let cfg = SyntheticConfig { num_risk_factors: 10, num_risk_groups: 60, num_borrowers: 150, ..Default::default() };
    let pf = synthetic::portfolio(&cfg);
    let dir = std::env::temp_dir().join(format!("cpm_synthetic_csv_{}", std::process::id()));
    let ids = input::write_portfolio(&pf, &dir).unwrap();
    let (back, read_ids) = input::read_portfolio_with_ids(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();

    assert_eq!(ids, read_ids);
    assert_eq!(back.num_borrower(), pf.num_borrower());
    assert_eq!(back.expected_loss(), pf.expected_loss());
    let (a, ba) = pf.simulate(5_000, 500, 7);
    let (b, bb) = back.simulate(5_000, 500, 7);
    assert_eq!(a, b);
    // The per-borrower means are summed over the chunks in the order the threads finish, so they
    // agree only up to rounding (this is the same for two runs on one portfolio)
    for (x, y) in ba.iter().zip(bb.iter()) {
        assert!((x - y).abs() <= 1e-9 * x.abs().max(1.0), "{x} vs {y}");
    }
}

#[test]
fn generator_is_deterministic() {
    let cfg = SyntheticConfig { num_risk_factors: 5, num_risk_groups: 10, num_borrowers: 30, ..Default::default() };
    let dirs: Vec<_> = (0..2).map(|i| std::env::temp_dir().join(format!("cpm_synthetic_det_{}_{i}", std::process::id()))).collect();
    for d in &dirs {
        input::write_portfolio(&synthetic::portfolio(&cfg), d).unwrap();
    }
    for f in [input::CORRELATION_FILE, input::BORROWER_FILE, input::RISK_FACTOR_FILE, input::TRANSITION_FILE, input::EXPOSURE_FILE, input::VALUATION_FILE] {
        assert_eq!(std::fs::read(dirs[0].join(f)).unwrap(), std::fs::read(dirs[1].join(f)).unwrap(), "{f}");
    }
    for d in &dirs {
        std::fs::remove_dir_all(d).ok();
    }
}

