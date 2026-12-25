//! Incremental value at risk: the value at risk of the portfolio without one of its borrowers.
//!
//! Without borrower `b` the loss of a trial is `L - L_b`. Its quantile is needed for every
//! borrower, but storing `L_b` of all borrowers and trials takes far too much memory. With
//! `l_min <= L_b <= l_max`, the value at risk without `b` is between `VaR - l_max` and
//! `VaR - l_min`. So trials with `L > VaR + (l_max - l_min)` are above it and trials with
//! `L < VaR - (l_max - l_min)` are below it whatever `L_b` is. Only the trials in between, the
//! band of the borrower, have to be looked at. The [`Recorder`] keeps the rating class of the
//! borrower in these trials (2 bytes each) while the trials are simulated again.
//!
//! For the standard error the quantiles at two more levels close by are needed, which makes the
//! band a little wider.

use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicU16, Ordering};

use rayon::prelude::*;

/// Trials sorted by their loss, ascending
pub(crate) struct SortedTrials {
    /// Loss by rank
    losses: Vec<f64>,
    /// Weight by rank, and summed weight and squared weight of all trials from this rank on (only
    /// with weights)
    weights: Option<(Vec<f64>, Vec<[f64; 2]>)>,
    /// Rank of every trial
    rank: Vec<u32>,
}

impl SortedTrials {
    pub fn new(losses: &[f64], weights: Option<&[f64]>) -> Self {
        let n = u32::try_from(losses.len()).expect("Too many trials");
        let mut order: Vec<u32> = (0..n).collect();
        order.par_sort_unstable_by(|&a, &b| losses[a as usize].total_cmp(&losses[b as usize]).then(a.cmp(&b)));
        let mut rank = vec![0; losses.len()];
        for (r, &t) in order.iter().enumerate() {
            rank[t as usize] = r as u32;
        }
        let weights = weights.map(|w| {
            let w: Vec<f64> = order.iter().map(|&t| w[t as usize]).collect();
            let mut from = vec![[0.0; 2]; w.len() + 1];
            for r in (0..w.len()).rev() {
                from[r] = [from[r + 1][0] + w[r], from[r + 1][1] + w[r] * w[r]];
            }
            (w, from)
        });
        Self { losses: order.iter().map(|&t| losses[t as usize]).collect(), weights, rank }
    }

    /// Ranks of the trials that may decide a quantile without a borrower with the given losses per
    /// rating class. The quantiles of the portfolio at the same levels are in `var`.
    pub fn band(&self, var: RangeInclusive<f64>, borrower: &[f64]) -> Range<usize> {
        let (lo, hi) = borrower.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &l| (lo.min(l), hi.max(l)));
        let (low, high) = var.into_inner();
        // The margin covers the rounding of `L - L_b`
        let width = (hi - lo) + 1e-9 * (low.abs().max(high.abs()) + lo.abs().max(hi.abs()));
        self.losses.partition_point(|&l| l < low - width)..self.losses.partition_point(|&l| l <= high + width)
    }

    fn weight(&self, rank: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |(w, _)| w[rank])
    }

    /// Summed weight of the trials from `rank` on
    fn weight_from(&self, rank: usize) -> f64 {
        self.weights.as_ref().map_or((self.losses.len() - rank) as f64, |(_, from)| from[rank][0])
    }

    /// Summed squared weight of the trials from `rank` on
    fn squared_weight_from(&self, rank: usize) -> f64 {
        self.weights.as_ref().map_or((self.losses.len() - rank) as f64, |(_, from)| from[rank][1])
    }

    /// Values at risk without a borrower at some levels in descending order, defined like
    /// [`LossDistribution::value_at_risk`](crate::risk_measures::LossDistribution::value_at_risk).
    /// `class` holds the rating class of the borrower in the trials of its band, `borrower` its
    /// loss per rating class.
    pub fn value_at_risk_without<const N: usize>(&self, levels: [f64; N], band: Range<usize>, class: &[AtomicU16], borrower: &[f64]) -> [f64; N] {
        // Trials of the same rating class stay sorted, so the classes are merged from the top
        let next = |c: usize, end: usize| class[..end].iter().rposition(|x| x.load(Ordering::Relaxed) as usize == c);
        let mut heads: Vec<(usize, usize)> = (0..borrower.len()).filter_map(|c| next(c, class.len()).map(|i| (c, i))).collect();
        let mut mass = self.weight_from(band.end);
        let mut var = f64::NAN;
        levels.map(|level| {
            let limit = (1.0 - level) * self.losses.len() as f64 * (1.0 + 1e-12);
            while mass <= limit && !heads.is_empty() {
                let value = |&(c, i): &(usize, usize)| self.losses[band.start + i] - borrower[c];
                let k = (0..heads.len()).max_by(|&a, &b| value(&heads[a]).total_cmp(&value(&heads[b]))).expect("Not empty");
                var = value(&heads[k]);
                let (c, i) = heads[k];
                mass += self.weight(band.start + i);
                match next(c, i) {
                    Some(i) => heads[k].1 = i,
                    None => {
                        heads.swap_remove(k);
                    }
                }
            }
            var
        })
    }

    /// Standard error of `var - without`, the values at risk with and without a borrower, given
    /// the slopes of both quantile functions. The other arguments are those of
    /// [`SortedTrials::value_at_risk_without`].
    ///
    /// A simulated quantile is off by `(D - \alpha) s` with the share `D` of the trials beyond the
    /// true one and the slope `s` of the quantile function (Bahadur). So the error is the one of
    /// the mean of `w_t (s 1{L_t > VaR} - s_b 1{L_t - L_{b,t} > VaR_b})` over all trials.
    pub fn standard_error(&self, (var, without): (f64, f64), slopes: (f64, f64), band: Range<usize>, class: &[AtomicU16], borrower: &[f64]) -> f64 {
        let n = self.losses.len() as f64;
        // The trials above the band are beyond both values
        let both = slopes.0 - slopes.1;
        let mut sum = both * self.weight_from(band.end);
        let mut sum2 = both * both * self.squared_weight_from(band.end);
        for (rank, c) in band.zip(class) {
            let loss = self.losses[rank];
            let (mut x, w) = (0.0, self.weight(rank));
            if loss > var {
                x += w * slopes.0;
            }
            if loss - borrower[c.load(Ordering::Relaxed) as usize] > without {
                x -= w * slopes.1;
            }
            sum += x;
            sum2 += x * x;
        }
        ((sum2 / n - (sum / n).powi(2)).max(0.0) / n).sqrt()
    }
}

/// Rating classes of consecutive borrowers in the trials of their bands
pub(crate) struct Recorder<'a> {
    trials: &'a SortedTrials,
    /// Index of the first recorded borrower
    first: usize,
    /// First rank and number of trials of the band of every recorded borrower, and its position
    /// in `class`
    bands: Vec<(u32, u32, usize)>,
    /// Every element is written by one trial only, the atomics just allow this from all threads
    class: Vec<AtomicU16>,
}

impl<'a> Recorder<'a> {
    pub fn new(trials: &'a SortedTrials, first: usize, bands: &[Range<usize>]) -> Self {
        let mut size = 0;
        let bands = bands
            .iter()
            .map(|b| {
                let start = size;
                size += b.len();
                (b.start as u32, b.len() as u32, start)
            })
            .collect();
        Self { trials, first, bands, class: std::iter::repeat_with(|| AtomicU16::new(0)).take(size).collect() }
    }

    /// Ranks of the trials `trials`
    pub fn ranks(&self, trials: Range<usize>) -> &[u32] {
        &self.trials.rank[trials]
    }

    /// Recorded classes of borrower `b`
    pub fn class(&self, b: usize) -> &[AtomicU16] {
        let (_, len, start) = self.bands[b - self.first];
        &self.class[start..start + len as usize]
    }

    /// Record borrower `b` in trials with the given ranks and asset values `z`
    #[inline(always)]
    pub fn record(&self, b: usize, ranks: &[u32], z: &[f64], thresholds: &[f64]) {
        let Some(&(lo, len, start)) = b.checked_sub(self.first).and_then(|i| self.bands.get(i)) else { return };
        for (&rank, &z) in ranks.iter().zip(z) {
            let i = rank.wrapping_sub(lo);
            if i < len {
                let class: u16 = thresholds.iter().map(|&c| u16::from(c < z)).sum();
                self.class[start + i as usize].store(class, Ordering::Relaxed);
            }
        }
    }
}
