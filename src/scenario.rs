//! Scenarios: a portfolio with resized borrowers or under stress.
//!
//! A scenario only changes the valuations and the transition probabilities of the borrowers. The
//! structure of the portfolio stays the same, so a simulation with the same configuration uses the
//! same random numbers for every borrower. The difference of the results is then the effect of the
//! scenario, with much less noise than between independent simulations.

use std::collections::BTreeMap;

use statrs::distribution::{ContinuousCDF, Normal};

use crate::borrower::Borrower;
use crate::exposure::Exposure;
use crate::portfolio::Portfolio;
use crate::risk_group::RiskGroup;

/// Changes of a portfolio, see [`Portfolio::under`]. The default changes nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scenario {
    /// Factor on all valuations of every borrower in portfolio order (empty: no changes). `0`
    /// removes the borrower
    pub scale: Vec<f64>,
    /// Shift of the mean of every risk factor (empty: no changes). High values of the systematic
    /// factor lead to the last rating classes, so with positive weights a positive shift is
    /// adverse
    pub factor_shift: Vec<f64>,
    /// Rating classes every borrower is downgraded by, at most to the last one before default
    /// (the last class).
    ///
    /// A downgraded borrower gets the average transition probabilities of the borrowers that
    /// are in its new class now. If there are none, the next worse class with borrowers is used,
    /// or else the next better one. Losses are still relative to the valuation in the
    /// current class, so they include the loss of value by the downgrade itself.
    pub downgrade: usize,
}

/// Average transition probabilities by number of classes and current class
struct Transitions(BTreeMap<(usize, usize), (f64, Vec<f64>)>);

impl Transitions {
    fn new(pf: &Portfolio) -> Self {
        let mut sums: BTreeMap<(usize, usize), (f64, Vec<f64>)> = BTreeMap::new();
        for b in pf.iter_risk_group().flat_map(|rg| rg.iter_borrower()) {
            let p = b.migration_probabilities();
            let (n, sum) = sums.entry((p.len(), b.rating())).or_insert_with(|| (0.0, vec![0.0; p.len()]));
            *n += 1.0;
            sum.iter_mut().zip(p).for_each(|(s, p)| *s += p);
        }
        Self(sums)
    }

    /// Probabilities after a downgrade from class `rating` by `notches`, `None` if there is no
    /// worse class before default
    fn downgraded(&self, classes: usize, rating: usize, notches: usize) -> Option<Vec<f64>> {
        let worst = classes.checked_sub(2)?;
        if notches == 0 || rating >= worst {
            return None;
        }
        let target = rating.saturating_add(notches).min(worst);
        let (n, sum) = (target..=worst).chain((rating + 1..target).rev()).find_map(|r| self.0.get(&(classes, r)))?;
        Some(sum.iter().map(|s| s / n).collect())
    }
}

/// Transition probabilities if the mean of the asset value moves by `shift`
fn shifted(b: Borrower, shift: f64) -> Vec<f64> {
    let normal = Normal::standard();
    let mut below = 0.0;
    let mut p: Vec<f64> = b
        .thresholds()
        .iter()
        .map(|c| {
            let cdf = normal.cdf(c - shift);
            let p = (cdf - below).max(0.0);
            below = cdf;
            p
        })
        .collect();
    p.push(1.0 - below);
    p
}

impl Portfolio {
    /// The portfolio in a scenario, with the same borrowers and risk groups in the same order
    pub fn under(&self, scenario: &Scenario) -> Portfolio {
        let Scenario { scale, factor_shift, downgrade } = scenario;
        assert!(scale.is_empty() || scale.len() == self.num_borrower(), "One scale per borrower needed");
        assert!(scale.iter().all(|s| s.is_finite() && *s >= 0.0), "Scales must be finite and not negative");
        assert!(factor_shift.is_empty() || factor_shift.len() == self.cov().ncols(), "One shift per risk factor needed");
        assert!(factor_shift.iter().all(|s| s.is_finite()), "Shifts must be finite");

        let transitions = Transitions::new(self);
        let mut scales = scale.iter();
        let mut out = Portfolio::new(self.cov().clone());
        for rg in self.iter_risk_group() {
            let mut group = RiskGroup::new();
            for b in rg.iter_borrower() {
                let weights = b.risk_factor_weights();
                let current = b.migration_probabilities();
                let mut p = transitions.downgraded(current.len(), b.rating(), *downgrade).unwrap_or_else(|| current.to_vec());
                let build = |p| Borrower::new(weights.to_vec(), b.rating(), b.rho(), b.eps(), p);
                // Mean of the asset value
                let shift = b.rho().sqrt() * factor_shift.iter().zip(weights).map(|(s, w)| s * w).sum::<f64>() / b.norm();
                if shift != 0.0 {
                    p = shifted(build(p), shift);
                }
                let mut changed = build(p);
                let scale = scales.next().copied().unwrap_or(1.0);
                for e in b.exposures() {
                    changed.add_exposure(Exposure::new(e.valuations().iter().map(|v| v * scale).collect()));
                }
                group.add_borrower(changed);
            }
            out.add_risk_group(group);
        }
        out
    }
}
