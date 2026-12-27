//! Scenarios, losses in single trials and the error of the incremental value at risk

use credit_portfolio_model::borrower::Borrower;
use credit_portfolio_model::portfolio::{FactorContributions, MeanShift, Portfolio, SimulationConfig};
use credit_portfolio_model::scenario::Scenario;
use credit_portfolio_model::synthetic::{self, SyntheticConfig};

fn small() -> Portfolio {
    synthetic::portfolio(&SyntheticConfig { num_risk_factors: 6, num_risk_groups: 15, num_borrowers: 40, ..Default::default() })
}

fn borrowers(pf: &Portfolio) -> Vec<&Borrower> {
    pf.iter_risk_group().flat_map(|rg| rg.iter_borrower()).collect()
}

#[test]
fn empty_scenario_changes_nothing() {
    let pf = small();
    let cfg = SimulationConfig::new(3_000, 500, 1);
    assert_eq!(pf.run(&cfg).losses, pf.under(&Scenario::default()).run(&cfg).losses);
}

#[test]
fn resized_borrowers_keep_their_trials() {
    let pf = small();
    let cfg = SimulationConfig::new(2_300, 500, 1);
    let mut scale = vec![1.0; 40];
    (scale[3], scale[20]) = (0.0, 2.5);
    let sim = pf.run(&cfg);
    let changed = pf.under(&Scenario { scale, ..Default::default() }).run(&cfg);
    let trials: Vec<usize> = (0..2_300).collect();
    let single = pf.trial_losses(&cfg, &trials);
    for t in trials {
        let expected = sim.losses[t] - single[[t, 3]] + 1.5 * single[[t, 20]];
        assert!((changed.losses[t] - expected).abs() < 1e-6);
    }
}

#[test]
fn trial_losses_add_up() {
    let pf = small();
    // An incomplete last chunk, several trials of one batch, unsorted and repeated trials
    let trials = [2_299, 0, 1, 70, 499, 500, 1_234, 1, 2_250];
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        let mut cfg = SimulationConfig::new(2_300, 500, 7);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        let losses = pf.trial_losses(&cfg, &trials);
        assert_eq!(losses.dim(), (trials.len(), 40));
        for (row, &t) in losses.rows().into_iter().zip(&trials) {
            assert!((row.sum() - sim.losses[t]).abs() < 1e-6, "trial {t}");
        }
        for (row, b) in losses.columns().into_iter().zip(borrowers(&pf)) {
            assert!(row.iter().all(|l| b.losses().iter().any(|x| (x - l).abs() < 1e-6)));
        }
    }
    assert_eq!(pf.trial_losses(&SimulationConfig::new(10, 5, 0), &[]).dim(), (0, 40));
}

#[test]
fn factor_contributions_split_the_systematic_risk() {
    let pf = small();
    let cfg = SimulationConfig::new(200_000, 500, 1);
    let sim = pf.run(&cfg);
    // Nearly all trials: no moves of the factors, and the expected loss
    let all = pf.factor_contributions(&cfg, &sim, 1e-9, usize::MAX);
    assert!(all.factor_mean.iter().all(|f| f.abs() < 0.01), "{}", all.factor_mean);
    for (b, borrower) in borrowers(&pf).into_iter().enumerate() {
        let mean = all.baseline[b] + all.borrower.row(b).sum();
        assert!((mean - borrower.expected_loss()).abs() < 0.02 * borrower.losses()[7], "{mean} instead of {}", borrower.expected_loss());
        // Only factors of the borrower contribute
        assert!(all.borrower.row(b).iter().zip(borrower.risk_factor_weights()).all(|(x, w)| *w != 0.0 || *x == 0.0));
    }
    // Importance sampling gives the same as plain simulation, also from a part of the trials
    let tail = pf.factor_contributions(&cfg, &sim, 0.99, usize::MAX);
    let part = pf.factor_contributions(&cfg, &sim, 0.99, 500);
    let shifted = SimulationConfig::new(200_000, 500, 2).with_shift(pf.calibrate_shift(&Default::default(), 1_000));
    let weighted = pf.factor_contributions(&shifted, &pf.run(&shifted), 0.99, usize::MAX);
    let by_factor = |c: &FactorContributions| c.borrower.sum_axis(ndarray::Axis(0));
    let total = tail.borrower.sum();
    for (other, tolerance) in [(&weighted, 0.05), (&part, 0.1)] {
        assert!(tail.factor_mean.iter().zip(&other.factor_mean).all(|(a, b)| (a - b).abs() < 2.0 * tolerance), "{} {}", tail.factor_mean, other.factor_mean);
        assert!(by_factor(&tail).iter().zip(by_factor(other)).all(|(a, b)| (a - b).abs() < tolerance * total));
    }
    assert!(total > 0.0 && total + tail.baseline.sum() < pf.es_contributions(&cfg, &sim, 0.99).expected_shortfall);
}

#[test]
fn tail_profile_covers_all_trials_of_the_tail() {
    let pf = small();
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        let mut cfg = SimulationConfig::new(20_300, 500, 1);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        let split = sim.distribution().tail_split(0.99);
        let tail = Portfolio::tail_trials(&sim.losses, &split);
        assert!(tail.is_sorted_by(|&a, &b| sim.losses[a] >= sim.losses[b]));
        assert_eq!(tail.len(), sim.losses.iter().filter(|l| split.indicator(**l) > 1e-6).count());
        let mut part = vec![0; 20_300];
        tail.iter().enumerate().for_each(|(i, &t)| part[t] = (i * 7 / tail.len()) as u16);
        let (losses, migrations, profile, weights) = pf.tail_profile(&cfg, &sim.losses, &split, &part, 7);
        let (expected, expected_migrations) = pf.tail_migrations(&cfg, &sim.losses, &split);
        assert!(losses.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-9 * b.abs().max(1.0)));
        assert!(migrations.iter().zip(&expected_migrations).all(|(a, b)| (a - b).abs() < 1e-9 * b.abs().max(1.0)));
        // The same as from the losses in the single trials
        let single = pf.trial_losses(&cfg, &tail);
        let (mut sums, mut total) = (ndarray::Array2::<f64>::zeros((40, 7)), [0.0; 7]);
        for (row, &t) in single.rows().into_iter().zip(&tail) {
            let weight = split.indicator(sim.losses[t]) * sim.weights.as_ref().map_or(1.0, |w| w[t]);
            total[usize::from(part[t])] += weight;
            (0..40).for_each(|b| sums[[b, usize::from(part[t])]] += weight * row[b]);
        }
        assert!(weights.iter().zip(total).all(|(a, b)| (a - b).abs() < 1e-9 * b));
        assert!(profile.iter().zip(&sums).all(|(a, b)| (a - b).abs() < 1e-9 * b.abs().max(1.0)));
    }
}

#[test]
fn risk_group_contributions_split_the_specific_risk() {
    // Batches, a last chunk that is not full and importance sampling
    let pf = small();
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        let mut cfg = SimulationConfig::new(200_300, 2_500, 1);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        // No effect on average
        let all = pf.risk_group_contributions(&cfg, &sim, 1e-9, usize::MAX);
        assert!(all.iter().zip(borrowers(&pf)).all(|(x, b)| x.abs() < 0.01 * b.losses()[7]), "{all}");
        let tail = pf.risk_group_contributions(&cfg, &sim, 0.99, usize::MAX);
        let part = pf.risk_group_contributions(&cfg, &sim, 0.99, 500);
        let factors = pf.factor_contributions(&cfg, &sim, 0.99, usize::MAX);
        let specific = pf.es_contributions(&cfg, &sim, 0.99).expected_shortfall - factors.baseline.sum() - factors.borrower.sum();
        assert!(tail.sum() > 0.0 && tail.sum() < specific, "{} of {specific}", tail.sum());
        assert!((part.sum() - tail.sum()).abs() < 0.2 * specific, "{} instead of {}", part.sum(), tail.sum());
        let mut b = 0;
        for rg in pf.iter_risk_group() {
            assert!(rg.num_borrower() > 1 || tail[b] == 0.0);
            b += rg.num_borrower();
        }
    }
}

#[test]
fn risk_groups_explain_everything_without_own_risk() {
    use credit_portfolio_model::{exposure::Exposure, risk_group::RiskGroup};
    // With `eps = 1` the loss is known given the factors and the group variable
    let mut pf = Portfolio::new(ndarray::array![[1.0]]);
    for size in [2, 3, 1] {
        let mut rg = RiskGroup::new();
        for i in 0..size {
            let mut b = Borrower::new(vec![1.0], 0, 0.3, 1.0, vec![0.9, 0.1]);
            b.add_exposure(Exposure::new(vec![1.0 + i as f64, 0.0]));
            rg.add_borrower(b);
        }
        pf.add_risk_group(rg);
    }
    let cfg = SimulationConfig::new(20_300, 1_000, 1);
    let sim = pf.run(&cfg);
    let factors = pf.factor_contributions(&cfg, &sim, 0.95, usize::MAX);
    let groups = pf.risk_group_contributions(&cfg, &sim, 0.95, usize::MAX);
    let es = pf.es_contributions(&cfg, &sim, 0.95).borrower;
    for b in 0..5 {
        let explained = factors.baseline[b] + factors.borrower.row(b).sum() + groups[b];
        assert!((explained - es[b]).abs() < 1e-9, "borrower {b}: {explained} instead of {}", es[b]);
    }
    assert_eq!(groups[5], 0.0);
}

#[test]
fn tail_migrations_explain_the_tail_losses() {
    let pf = small();
    for shift in [None, Some(MeanShift::new(vec![0.4, -0.3, 0.2, 0.1, 0.5, -0.2]))] {
        let mut cfg = SimulationConfig::new(20_300, 500, 1);
        cfg.shift = shift;
        let sim = pf.run(&cfg);
        let tail = sim.distribution().tail_split(0.99);
        let (losses, migrations) = pf.tail_migrations(&cfg, &sim.losses, &tail);
        assert_eq!(migrations.dim(), (40, 8));
        for (b, borrower) in borrowers(&pf).into_iter().enumerate() {
            let row = migrations.row(b);
            assert!((row.sum() - 203.0).abs() < 1e-6, "{}", row.sum());
            assert!(row.iter().all(|x| *x > -1e-9));
            assert!((row.dot(borrower.losses()) - losses[b]).abs() < 1e-6 * losses[b].abs().max(1e6));
        }
        // Nearly all trials: the migration probabilities of the input
        let all = sim.distribution().tail_split(1e-9);
        let (_, migrations) = pf.tail_migrations(&cfg, &sim.losses, &all);
        for (b, borrower) in borrowers(&pf).into_iter().enumerate() {
            let row = migrations.row(b);
            assert!(row.iter().zip(borrower.migration_probabilities()).all(|(x, p)| (x / row.sum() - p).abs() < 0.03));
        }
    }
}

#[test]
fn asset_correlation_matches_simulated_ratings() {
    use credit_portfolio_model::{exposure::Exposure, risk_group::RiskGroup};
    // With the threshold at 0, both are below it with probability `1/4 + asin(r) / (2 pi)`
    let mut pf = Portfolio::new(ndarray::array![[1.0, 0.4], [0.4, 2.0]]);
    let data = [(0, vec![1.0, 0.0], 0.5, 0.6), (0, vec![0.3, 0.9], 0.3, 0.4), (1, vec![-0.5, 0.2], 0.7, 0.5), (1, vec![0.2, 1.0], 0.2, 0.9)];
    for group in 0..2 {
        let mut rg = RiskGroup::new();
        for (_, weights, rho, eps) in data.iter().filter(|d| d.0 == group) {
            let mut b = Borrower::new(weights.clone(), 0, *rho, *eps, vec![0.5, 0.5]);
            b.add_exposure(Exposure::new(vec![1.0, 0.0]));
            rg.add_borrower(b);
        }
        pf.add_risk_group(rg);
    }
    let n = 100_000;
    let losses = pf.trial_losses(&SimulationConfig::new(n, 1_000, 1), &(0..n).collect::<Vec<_>>());
    for a in 0..4 {
        let correlation = pf.asset_correlation(a);
        assert_eq!(correlation[a], 1.0);
        for b in (0..4).filter(|b| *b != a) {
            let both = losses.rows().into_iter().filter(|l| l[a] == 0.0 && l[b] == 0.0).count() as f64 / n as f64;
            let simulated = (2.0 * std::f64::consts::PI * (both - 0.25)).sin();
            assert!((simulated - correlation[b]).abs() < 0.02, "{a} {b}: {simulated} instead of {}", correlation[b]);
            assert!((pf.asset_correlation(b)[a] - correlation[b]).abs() < 1e-12);
        }
    }
}

#[test]
fn risk_group_correlation_combines_the_borrowers() {
    use credit_portfolio_model::{exposure::Exposure, risk_group::RiskGroup};
    let portfolio = |values: [f64; 5]| {
        let mut pf = Portfolio::new(ndarray::array![[1.0, 0.4], [0.4, 2.0]]);
        let data = [(0, [1.0, 0.0], 0.5, 0.6), (0, [0.3, 0.9], 0.3, 0.4), (0, [0.0, 1.0], 0.6, 0.0), (1, [-0.5, 0.2], 0.7, 0.5), (2, [0.2, 1.0], 0.2, 0.9)];
        for group in 0..3 {
            let mut rg = RiskGroup::new();
            for ((_, weights, rho, eps), value) in data.iter().zip(values).filter(|(d, _)| d.0 == group) {
                let mut b = Borrower::new(weights.to_vec(), 0, *rho, *eps, vec![0.5, 0.5]);
                b.add_exposure(Exposure::new(vec![value, 0.0]));
                rg.add_borrower(b);
            }
            pf.add_risk_group(rg);
        }
        pf
    };
    let group = [0, 0, 0, 1, 2];
    // The same weights without any value
    for (values, weights) in [([3.0, 1.0, 2.0, 5.0, 7.0], [3.0, 1.0, 2.0, 5.0, 7.0]), ([0.0; 5], [1.0; 5])] {
        let pf = portfolio(values);
        let correlation: Vec<_> = (0..5).map(|b| pf.asset_correlation(b)).collect();
        let covariance = |g: usize, h: usize| -> f64 {
            let pairs = (0..5).flat_map(|a| (0..5).map(move |b| (a, b))).filter(|&(a, b)| group[a] == g && group[b] == h);
            pairs.map(|(a, b)| weights[a] * weights[b] * correlation[a][b]).sum()
        };
        for g in 0..3 {
            let result = pf.risk_group_correlation(g);
            assert_eq!(result[g], 1.0);
            for h in 0..3 {
                let expected = covariance(g, h) / (covariance(g, g) * covariance(h, h)).sqrt();
                assert!((result[h] - expected).abs() < 1e-12, "{g} {h}: {} instead of {expected}", result[h]);
            }
        }
    }
}

#[test]
fn many_small_borrowers_have_systematic_risk_only() {
    use credit_portfolio_model::{exposure::Exposure, risk_group::RiskGroup};
    let mut pf = Portfolio::new(ndarray::array![[1.0]]);
    for _ in 0..2_000 {
        let mut b = Borrower::new(vec![1.0], 0, 0.3, 0.2, vec![0.95, 0.05]);
        b.add_exposure(Exposure::new(vec![1.0, 0.0]));
        let mut rg = RiskGroup::new();
        rg.add_borrower(b);
        pf.add_risk_group(rg);
    }
    let cfg = SimulationConfig::new(20_000, 1_000, 1);
    let sim = pf.run(&cfg);
    let split = pf.factor_contributions(&cfg, &sim, 0.99, usize::MAX);
    let systematic = split.baseline.sum() + split.borrower.sum();
    let es = sim.distribution().expected_shortfall(0.99);
    assert!((systematic / es - 1.0).abs() < 0.01, "{systematic} of {es}");
}

#[test]
fn factor_shift_equals_shifted_random_numbers() {
    // Pure importance sampling without its weights is a simulation with shifted normals `N + mu`,
    // which shifts the factors by `L mu`
    let pf = small();
    let mu = vec![0.8, -0.2, 0.0, 0.3, 0.0, 0.5];
    let factor_shift = pf.lower().dot(&ndarray::Array1::from(mu.clone())).to_vec();
    let cfg = SimulationConfig::new(5_000, 500, 3);
    let expected = pf.run(&cfg.clone().with_shift(MeanShift::with_defensive(mu, 0.0)));
    let losses = pf.under(&Scenario { factor_shift, ..Default::default() }).run(&cfg).losses;
    let differing = losses.iter().zip(&expected.losses).filter(|(a, b)| (*a - *b).abs() > 1e-6).count();
    assert_eq!(differing, 0);
}

#[test]
fn downgrade_uses_the_transitions_of_the_new_class() {
    let pf = small();
    let (before, find) = (borrowers(&pf), |pf: &Portfolio, r: usize| borrowers(pf).iter().position(|b| b.rating() == r));
    let down = pf.under(&Scenario { downgrade: 1, ..Default::default() });
    for (old, new) in before.iter().zip(borrowers(&down)) {
        // 8 classes, class 6 is the last one before default
        assert_eq!(old.rating(), new.rating());
        assert_eq!(old.losses(), new.losses());
        let source = if old.rating() == 6 { 6 } else { old.rating() + 1 };
        let expected = before[find(&pf, source).expect("All classes are used")].migration_probabilities();
        assert!(new.migration_probabilities().iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(new.expected_loss() >= old.expected_loss());
    }
    let most = pf.under(&Scenario { downgrade: usize::MAX, ..Default::default() });
    assert!(borrowers(&most).iter().all(|b| (b.migration_probabilities()[7] - before[find(&pf, 6).unwrap()].migration_probabilities()[7]).abs() < 1e-12));
}

#[test]
fn incremental_var_errors_match_the_spread_over_seeds() {
    let pf = synthetic::portfolio(&SyntheticConfig { num_risk_factors: 5, num_risk_groups: 50, num_borrowers: 100, ..Default::default() });
    let calibration = credit_portfolio_model::portfolio::CalibrationConfig { pilot_trials: 20_000, level: 0.99, ..Default::default() };
    for shift in [None, Some(pf.calibrate_shift(&calibration, 1_000))] {
        let runs: Vec<_> = (0..100)
            .map(|seed| {
                let mut cfg = SimulationConfig::new(20_000, 1_000, seed);
                cfg.shift = shift.clone();
                pf.incremental_var_with_error(&cfg, &pf.run(&cfg), 0.99)
            })
            .collect();
        let n = runs.len() as f64;
        let mut ratios: Vec<f64> = (0..100)
            .map(|b| {
                let mean = runs.iter().map(|r| r.0[b]).sum::<f64>() / n;
                let spread = (runs.iter().map(|r| (r.0[b] - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
                runs.iter().map(|r| r.1[b]).sum::<f64>() / n / spread
            })
            .collect();
        ratios.sort_by(f64::total_cmp);
        println!("error / spread: {:.2} {:.2} {:.2} {:.2} {:.2}", ratios[0], ratios[10], ratios[50], ratios[90], ratios[99]);
        assert!((0.85..1.15).contains(&ratios[50]), "median {}", ratios[50]);
        assert!(ratios[5] > 0.7 && ratios[95] < 1.4, "{} to {}", ratios[5], ratios[95]);
    }
    // Too few trials beyond the level
    let cfg = SimulationConfig::new(1_000, 1_000, 0);
    assert!(pf.incremental_var_with_error(&cfg, &pf.run(&cfg), 0.9999).1.iter().all(|e| e.is_nan()));
}
