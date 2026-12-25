//! Risk measures of a (possibly weighted) simulated loss distribution.
//!
//! Every trial `i` has a loss `L_i` and a likelihood ratio `w_i` (`1` without importance
//! sampling). With `N` trials all estimators use the unbiased importance sampling form
//! `P(L > x) = 1/N \sum_i w_i 1{L_i > x}`:
//!
//! * `VaR_q = min{x : P(L > x) <= 1 - q}` (the lower `q`-quantile, a value of the sample)
//! * `ES_q = VaR_q + E[(L - VaR_q)^+] / (1 - q)` (Rockafellar-Uryasev / Acerbi-Tasche). This is
//!   the mean of the worst `1 - q` of the distribution. If the distribution has an atom at
//!   `VaR_q` (migration losses are discrete, so ties are common), the atom is included with the
//!   fraction [`TailSplit::atom_fraction`] that fills the tail up to a mass of exactly `1 - q`.
//!
//! Without weights and without ties, `ES_q` is the mean of the largest `N (1 - q)` losses.

use rayon::slice::ParallelSliceMut;

/// Tail of the distribution beyond a confidence level: trials with `L > var` count fully,
/// trials with `L == var` with the weight `atom_fraction`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TailSplit {
    /// Confidence level `q`
    pub level: f64,
    /// Value at risk `VaR_q`
    pub var: f64,
    /// Fraction in `[0, 1]` of the trials with loss `var` that belongs to the tail
    pub atom_fraction: f64,
}

impl TailSplit {
    /// Weight of a trial with loss `loss` in the tail (`0`, `atom_fraction` or `1`)
    #[inline]
    pub fn indicator(&self, loss: f64) -> f64 {
        if loss > self.var {
            1.0
        } else if loss == self.var {
            self.atom_fraction
        } else {
            0.0
        }
    }
}

/// Sorted, weighted loss distribution
pub struct LossDistribution {
    /// `(loss, weight)` sorted ascending by loss
    sorted: Vec<(f64, f64)>,
    /// Number of trials `N`
    n: f64,
}

impl LossDistribution {
    /// Build from the losses and optional likelihood ratios of all trials
    pub fn new(losses: &[f64], weights: Option<&[f64]>) -> Self {
        let mut sorted: Vec<(f64, f64)> = match weights {
            Some(w) => {
                assert_eq!(w.len(), losses.len(), "One weight per trial needed");
                losses.iter().copied().zip(w.iter().copied()).collect()
            }
            None => losses.iter().map(|&l| (l, 1.0)).collect(),
        };
        assert!(sorted.iter().all(|(l, w)| !l.is_nan() && w.is_finite()), "Losses and weights must not be NaN");
        sorted.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Self { sorted, n: losses.len() as f64 }
    }

    /// Number of trials
    pub fn num_trials(&self) -> usize {
        self.sorted.len()
    }

    /// Mean loss `1/N \sum w_i L_i`
    pub fn mean(&self) -> f64 {
        self.sorted.iter().map(|(l, w)| l * w).sum::<f64>() / self.n
    }

    /// Standard deviation of the loss (population form, `E[L^2] - E[L]^2`)
    pub fn std_dev(&self) -> f64 {
        let m = self.mean();
        let m2 = self.sorted.iter().map(|(l, w)| w * (l - m) * (l - m)).sum::<f64>() / self.n;
        m2.max(0.0).sqrt()
    }

    /// Estimated total probability `1/N \sum w_i`, `1` without importance sampling and close to
    /// `1` with a well calibrated one
    pub fn total_mass(&self) -> f64 {
        self.sorted.iter().map(|(_, w)| w).sum::<f64>() / self.n
    }

    /// Effective sample size `(\sum w)^2 / \sum w^2` (`N` without importance sampling)
    pub fn effective_sample_size(&self) -> f64 {
        let (s, s2) = self.sorted.iter().fold((0.0, 0.0), |(s, s2), (_, w)| (s + w, s2 + w * w));
        if s2 > 0.0 { s * s / s2 } else { 0.0 }
    }

    /// Smallest and largest simulated loss
    pub fn min_max(&self) -> (f64, f64) {
        (self.sorted.first().map_or(f64::NAN, |x| x.0), self.sorted.last().map_or(f64::NAN, |x| x.0))
    }

    /// Number of trials (not weighted) with a loss above `x`
    pub fn count_above(&self, x: f64) -> usize {
        self.sorted.len() - self.sorted.partition_point(|(l, _)| *l <= x)
    }

    /// Probability mass of `bins` equally wide bins on `[lo, hi)`, plus the mass below `lo` and
    /// at or above `hi`: `(bins, below, above)`. All masses are `1/N \sum w_i` over the trials
    /// in the bin, so with importance sampling they estimate the true probabilities.
    pub fn histogram(&self, lo: f64, hi: f64, bins: usize) -> (Vec<f64>, f64, f64) {
        assert!(bins > 0 && hi > lo, "Histogram needs bins and hi > lo");
        let width = (hi - lo) / bins as f64;
        let (mut mass, mut below, mut above) = (vec![0.0; bins], 0.0, 0.0);
        for &(l, w) in &self.sorted {
            if l < lo {
                below += w;
            } else if l >= hi {
                above += w;
            } else {
                mass[(((l - lo) / width) as usize).min(bins - 1)] += w;
            }
        }
        mass.iter_mut().for_each(|m| *m /= self.n);
        (mass, below / self.n, above / self.n)
    }

    /// Value at risk and the share of its atom that belongs to the tail at level `level`
    pub fn tail_split(&self, level: f64) -> TailSplit {
        assert!(level > 0.0 && level < 1.0, "Confidence level {level} must be in (0, 1)");
        assert!(!self.sorted.is_empty(), "Empty loss distribution");
        // Tail mass in units of trial weights, with a relative tolerance against rounding of the
        // summed weights (e.g. ten weights of `1` against `N (1 - 0.99)` for `N = 1000`)
        let alpha = (1.0 - level) * self.n;
        let limit = alpha * (1.0 + 1e-12);
        // Walk down from the largest loss, one group of equal losses at a time. `above` is the
        // summed weight of the losses strictly above the current group.
        let mut above = 0.0;
        let mut end = self.sorted.len();
        loop {
            let x = self.sorted[end - 1].0;
            let mut start = end - 1;
            let mut mass = self.sorted[start].1;
            while start > 0 && self.sorted[start - 1].0 == x {
                start -= 1;
                mass += self.sorted[start].1;
            }
            if above + mass > limit || start == 0 {
                let atom_fraction = if mass > 0.0 { ((alpha - above) / mass).clamp(0.0, 1.0) } else { 0.0 };
                return TailSplit { level, var: x, atom_fraction };
            }
            above += mass;
            end = start;
        }
    }

    /// Value at risk `VaR_q` (lower quantile)
    pub fn value_at_risk(&self, level: f64) -> f64 {
        self.tail_split(level).var
    }

    /// 95% confidence interval of the level that the value at risk at `level` really has, given the
    /// limited number of trials. The values at risk at both ends are a confidence interval of the
    /// value at risk. `None` if there are too few trials beyond `level` for it.
    pub fn level_interval(&self, level: f64) -> Option<(f64, f64)> {
        let var = self.value_at_risk(level);
        let (p, p2) = self.sorted.iter().rev().take_while(|(l, _)| *l >= var).fold((0.0, 0.0), |(p, p2), (_, w)| (p + w, p2 + w * w));
        let (p, p2) = (p / self.n, p2 / self.n);
        let shift = 1.96 * ((p2 - p * p).max(0.0) / self.n).sqrt();
        let (low, high) = (level - shift, level + shift);
        (shift > 0.0 && low > 0.0 && (1.0 - high) * self.n >= 1.0).then_some((low, high))
    }

    /// Expected shortfall `ES_q`
    pub fn expected_shortfall(&self, level: f64) -> f64 {
        let var = self.value_at_risk(level);
        let excess: f64 = self.sorted.iter().rev().take_while(|(l, _)| *l > var).map(|(l, w)| w * (l - var)).sum();
        var + excess / (self.n * (1.0 - level))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn unweighted_without_ties() {
        // 1..=1000: VaR_99 is the 990th value, ES_99 the mean of the 10 largest
        let losses: Vec<f64> = (1..=1000).rev().map(f64::from).collect();
        let d = LossDistribution::new(&losses, None);
        assert_eq!(d.value_at_risk(0.99), 990.0);
        assert!(close(d.expected_shortfall(0.99), (991..=1000).sum::<i32>() as f64 / 10.0));
        assert!(close(d.mean(), 500.5));
        assert_eq!(d.value_at_risk(0.5), 500.0);
    }

    #[test]
    fn atoms_are_split() {
        // 90 zeros, 10 times 100: VaR_95 = 100 with half of the atom in the tail
        let mut losses = vec![0.0; 90];
        losses.extend(vec![100.0; 10]);
        let d = LossDistribution::new(&losses, None);
        let t = d.tail_split(0.95);
        assert_eq!(t.var, 100.0);
        assert!(close(t.atom_fraction, 0.5));
        assert!(close(d.expected_shortfall(0.95), 100.0));
        // At 85% the tail holds all 10 losses of 100 and half of the 10% needed from the zeros
        let t = d.tail_split(0.85);
        assert_eq!(t.var, 0.0);
        assert!(close(t.atom_fraction, 0.05 / 0.9));
        assert!(close(d.expected_shortfall(0.85), 100.0 * 0.10 / 0.15));
    }

    #[test]
    fn weights_act_like_repeated_trials() {
        // Weight 2 on a trial is the same as the trial appearing twice (with 2N trials)
        let losses = [5.0, 1.0, 3.0, 9.0, 7.0];
        let weights = [2.0, 2.0, 2.0, 2.0, 2.0];
        let repeated: Vec<f64> = losses.iter().flat_map(|&l| [l, l]).collect();
        let a = LossDistribution::new(&losses, Some(&weights));
        // Scale by N: the weighted form divides by 5, the repeated one by 10
        let b = LossDistribution::new(&repeated, None);
        assert!(close(a.mean(), 2.0 * b.mean()));
        let w = [0.5, 1.5, 1.0, 0.25, 1.75];
        let d = LossDistribution::new(&losses, Some(&w));
        // P(L > 7) = 0.25 / 5 = 0.05, P(L >= 7) = 0.4: VaR_95 = 7 with nothing of its atom needed
        let t = d.tail_split(0.95);
        assert_eq!(t.var, 7.0);
        assert!(close(t.atom_fraction, 0.0));
        assert!(close(d.expected_shortfall(0.95), 7.0 + 0.25 * 2.0 / (5.0 * 0.05)));
        assert!(close(d.effective_sample_size(), 25.0 / (0.25 + 2.25 + 1.0 + 0.0625 + 3.0625)));
    }

    #[test]
    fn histogram_masses() {
        let losses: Vec<f64> = (0..100).map(f64::from).collect();
        let d = LossDistribution::new(&losses, None);
        let (bins, below, above) = d.histogram(10.0, 90.0, 4);
        assert_eq!(bins.len(), 4);
        assert!(bins.iter().all(|&m| close(m, 0.2)));
        assert!(close(below, 0.1) && close(above, 0.1));
        let w = vec![0.5; 100];
        let d = LossDistribution::new(&losses, Some(&w));
        let (bins, below, above) = d.histogram(0.0, 100.0, 2);
        assert!(close(bins[0] + bins[1] + below + above, 0.5));
    }

    #[test]
    fn indicator_matches_split() {
        let t = TailSplit { level: 0.9, var: 3.0, atom_fraction: 0.25 };
        assert_eq!(t.indicator(4.0), 1.0);
        assert_eq!(t.indicator(3.0), 0.25);
        assert_eq!(t.indicator(2.0), 0.0);
    }
}
