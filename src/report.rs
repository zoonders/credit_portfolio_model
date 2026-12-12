//! Result overview of a simulation run for the terminal: run statistics, moments, tail risk
//! measures per confidence level, a histogram of the loss distribution and the largest risk
//! contributors.

use crate::progress::{bar, format_duration, format_si, group_digits};
use crate::risk_measures::LossDistribution;
use std::fmt::Write;

/// Width of the report in characters
const WIDTH: usize = 78;
/// Number of histogram bins between the smallest loss and the upper end of the histogram
const BINS: usize = 20;
/// Width of the histogram bars
const HIST_BAR: usize = 34;

/// Facts about the run itself
#[derive(Clone, Debug, Default)]
pub struct RunInfo {
    pub num_borrowers: usize,
    pub num_trials: usize,
    pub chunk_size: usize,
    pub seed: u64,
    pub threads: usize,
    /// Wall-clock time of the main simulation in seconds
    pub simulation_secs: f64,
    /// Wall-clock time of the whole run (calibration, simulation, contributions) in seconds
    pub total_secs: f64,
    /// Confidence level the importance sampling was tuned for and the norm of its shift
    pub importance_sampling: Option<(f64, f64)>,
}

/// Risk contribution of one borrower
#[derive(Clone, Debug)]
pub struct Contributor {
    pub id: String,
    /// Simulated expected loss
    pub expected_loss: f64,
    /// Expected shortfall contribution
    pub es_contribution: f64,
}

/// Expected shortfall contributions of all borrowers at one level
#[derive(Clone, Debug)]
pub struct ContributionSummary {
    pub level: f64,
    pub expected_shortfall: f64,
    pub borrowers: Vec<Contributor>,
    /// Number of borrowers to list
    pub top: usize,
}

/// Everything the overview shows
pub struct Report<'a> {
    pub run: RunInfo,
    pub dist: &'a LossDistribution,
    /// Analytical expected loss of the portfolio
    pub expected_loss: f64,
    /// Confidence levels of VaR and ES
    pub levels: Vec<f64>,
    pub contributions: Option<ContributionSummary>,
}

/// `1234567.891` as `1,234,567.89`
pub fn format_amount(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    let s = format!("{:.2}", x.abs());
    let (int, frac) = s.split_once('.').unwrap();
    let int = group_digits(int.parse().unwrap_or(0));
    format!("{}{int}.{frac}", if x < 0.0 { "-" } else { "" })
}

/// Confidence level as `99.9%`, with more digits if needed (`99.97%`)
pub fn format_level(q: f64) -> String {
    let p = 100.0 * q;
    for d in 1..=4 {
        let s = format!("{p:.d$}%");
        if (s.trim_end_matches('%').parse::<f64>().unwrap() - p).abs() < 1e-9 {
            return s;
        }
    }
    format!("{p}%")
}

fn percent(x: f64) -> String {
    match x.abs() {
        a if a >= 0.1 => format!("{:.1}%", 100.0 * x),
        a if a >= 5e-5 || a == 0.0 => format!("{:.2}%", 100.0 * x),
        _ => "<0.01%".to_string(),
    }
}

/// Smallest of `1, 2, 2.5, 5 x 10^k` that is at least `x > 0`
fn nice_step(x: f64) -> f64 {
    let p = 10f64.powf(x.log10().floor());
    [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * p).find(|&s| s >= x * (1.0 - 1e-12)).unwrap_or(10.0 * p)
}

fn heading(out: &mut String, title: &str, c: char) {
    let rule = WIDTH.saturating_sub(title.chars().count() + 4);
    let _ = writeln!(out, "{c}{c} {title} {}", c.to_string().repeat(rule));
}

impl Report<'_> {
    /// Render the overview as text
    pub fn render(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out);
        heading(&mut out, "Credit portfolio loss distribution", '═');
        self.render_run(&mut out);
        let _ = writeln!(out);
        heading(&mut out, "Moments", '─');
        self.render_moments(&mut out);
        if !self.levels.is_empty() {
            let _ = writeln!(out);
            heading(&mut out, "Tail risk", '─');
            self.render_tail(&mut out);
        }
        if let Some(hist) = self.render_histogram() {
            let _ = writeln!(out);
            heading(&mut out, "Loss distribution", '─');
            out.push_str(&hist);
        }
        if let Some(c) = &self.contributions {
            let _ = writeln!(out);
            heading(&mut out, &format!("Top risk contributors (ES {})", format_level(c.level)), '─');
            render_contributions(&mut out, c);
        }
        let _ = writeln!(out, "{}", "═".repeat(WIDTH));
        out
    }

    fn render_run(&self, out: &mut String) {
        let r = &self.run;
        let throughput = if r.simulation_secs > 0.0 { format!("{} trials/s", format_si(r.num_trials as f64 / r.simulation_secs)) } else { "-".into() };
        let row = |out: &mut String, a: &str, av: String, b: &str, bv: String| {
            let _ = writeln!(out, "  {a:<18}{av:>18}    {b:<16}{bv:>18}");
        };
        row(out, "Borrowers", group_digits(r.num_borrowers as u64), "Trials", group_digits(r.num_trials as u64));
        row(out, "Seed", r.seed.to_string(), "Chunk size", group_digits(r.chunk_size as u64));
        row(out, "Threads", r.threads.to_string(), "Throughput", throughput);
        row(out, "Simulation time", format_duration(r.simulation_secs), "Total time", format_duration(r.total_secs));
        if let Some((level, norm)) = r.importance_sampling {
            let ess = self.dist.effective_sample_size();
            let _ = writeln!(
                out,
                "  Importance sampling: tuned for {}, |mu| = {norm:.3}, total weight {:.4},",
                format_level(level),
                self.dist.total_mass()
            );
            let _ = writeln!(
                out,
                "  effective sample size {} ({} of the trials)",
                group_digits(ess.round() as u64),
                percent(ess / r.num_trials.max(1) as f64)
            );
        }
    }

    fn render_moments(&self, out: &mut String) {
        let d = self.dist;
        let (mean, sd) = (d.mean(), d.std_dev());
        let (min, max) = d.min_max();
        // Standard error of the mean, with the effective sample size under importance sampling
        let se = sd / d.effective_sample_size().max(1.0).sqrt();
        let rel = |x: f64| if self.expected_loss != 0.0 { format!("{:+.2}% vs analytical", 100.0 * (x / self.expected_loss - 1.0)) } else { String::new() };
        let row = |out: &mut String, name: &str, v: f64, note: String| {
            let line = format!("  {name:<30}{:>20}   {note}", format_amount(v));
            let _ = writeln!(out, "{}", line.trim_end());
        };
        row(out, "Expected loss (analytical)", self.expected_loss, String::new());
        row(out, "Mean loss (simulated)", mean, format!("± {} s.e., {}", format_amount(se), rel(mean)));
        row(out, "Unexpected loss (std. dev.)", sd, if mean != 0.0 { format!("{:.2} x mean", sd / mean) } else { String::new() });
        row(out, "Median", d.value_at_risk(0.5), String::new());
        row(out, "Minimum", min, String::new());
        row(out, "Maximum", max, String::new());
    }

    fn render_tail(&self, out: &mut String) {
        let d = self.dist;
        let el = self.expected_loss;
        let _ = writeln!(out, "  {:<9}{:>17}{:>17}{:>17}{:>14}", "Level", "VaR", "ES", "VaR - EL", "Tail trials");
        for &q in &self.levels {
            let var = d.value_at_risk(q);
            let es = d.expected_shortfall(q);
            let _ = writeln!(
                out,
                "  {:<9}{:>17}{:>17}{:>17}{:>14}",
                format_level(q),
                format_amount(var),
                format_amount(es),
                format_amount(var - el),
                group_digits(d.count_above(var) as u64)
            );
        }
        let _ = writeln!(out, "  VaR - EL is the economic capital; tail trials have a loss above VaR.");
    }

    fn render_histogram(&self) -> Option<String> {
        let d = self.dist;
        let (min, max) = d.min_max();
        if max.partial_cmp(&min) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        // Up to the ES at the highest level (the body and the tail that matters), the rest of
        // the distribution goes to one overflow row
        let top = self.levels.iter().copied().fold(f64::NAN, f64::max);
        let hi = if top.is_nan() { max } else { d.expected_shortfall(top).min(max) };
        let hi = if hi > min { hi } else { max };
        // Round bin edges: a nice bin width and a lower edge that is a multiple of it
        let width = nice_step((hi - min) / BINS as f64);
        let lo = (min / width).floor() * width;
        let num_bins = (((hi - lo) / width).ceil() as usize).max(1);
        let hi = lo + num_bins as f64 * width;
        let (bins, below, above) = d.histogram(lo, hi, num_bins);
        // Mass at exactly `hi` (e.g. the maximum) belongs to the last bin when nothing is cut off
        let (bins, above) = if hi >= max {
            let mut b = bins;
            *b.last_mut().unwrap() += above;
            (b, 0.0)
        } else {
            (bins, above)
        };
        debug_assert!(below == 0.0);
        let peak = bins.iter().copied().fold(above, f64::max);
        let vars: Vec<(f64, f64)> = self.levels.iter().map(|&q| (q, d.value_at_risk(q))).collect();
        let marker = |a: f64, b: f64| -> String {
            let names: Vec<String> = vars.iter().filter(|(_, v)| *v >= a && *v < b).map(|(q, _)| format_level(*q)).collect();
            if names.is_empty() { String::new() } else { format!(" ◄ VaR {}", names.join(", ")) }
        };
        let mut out = String::new();
        let _ = writeln!(out, "  {:>16}  {:<w$}  {:>8}", "Loss from", "(bars relative to the largest bin)", "Prob.", w = HIST_BAR + 2);
        for (i, &m) in bins.iter().enumerate() {
            let a = lo + i as f64 * width;
            let b = if i + 1 == num_bins && above == 0.0 { f64::INFINITY } else { a + width };
            let line = format!("  {:>16}  {}  {:>8}{}", format_amount(a), bar(m / peak, HIST_BAR), percent(m), marker(a, b));
            let _ = writeln!(out, "{line}");
        }
        if above > 0.0 {
            let _ = writeln!(out, "  {:>16}  {}  {:>8}{}", format!(">={}", format_amount(hi)), bar(above / peak, HIST_BAR), percent(above), marker(hi, f64::INFINITY));
        }
        Some(out)
    }
}

fn render_contributions(out: &mut String, c: &ContributionSummary) {
    let mut order: Vec<&Contributor> = c.borrowers.iter().collect();
    order.sort_by(|a, b| b.es_contribution.total_cmp(&a.es_contribution));
    let shown = &order[..c.top.min(order.len())];
    let id_w = shown.iter().map(|b| b.id.chars().count()).max().unwrap_or(0).clamp(8, 20);
    let _ = writeln!(out, "  {:>3}  {:<id_w$}  {:>17}  {:>7}  {:>17}  {:>7}", "#", "Borrower", "ES contribution", "Share", "Expected loss", "ES/EL");
    for (i, b) in shown.iter().enumerate() {
        let id: String = if b.id.chars().count() > id_w { b.id.chars().take(id_w - 1).chain(['…']).collect() } else { b.id.clone() };
        let ratio = if b.expected_loss > 0.0 { format!("{:.1}", b.es_contribution / b.expected_loss) } else { "-".into() };
        let _ = writeln!(
            out,
            "  {:>3}  {id:<id_w$}  {:>17}  {:>7}  {:>17}  {ratio:>7}",
            i + 1,
            format_amount(b.es_contribution),
            percent(b.es_contribution / c.expected_shortfall),
            format_amount(b.expected_loss),
        );
    }
    let sum: f64 = shown.iter().map(|b| b.es_contribution).sum();
    let _ = writeln!(
        out,
        "  Top {} of {} borrowers: {} of ES {}",
        shown.len(),
        group_digits(c.borrowers.len() as u64),
        percent(sum / c.expected_shortfall),
        format_amount(c.expected_shortfall)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amounts_and_levels() {
        assert_eq!(format_amount(1234567.891), "1,234,567.89");
        assert_eq!(format_amount(-0.5), "-0.50");
        assert_eq!(format_amount(12.0), "12.00");
        assert_eq!(format_level(0.9), "90.0%");
        assert_eq!(format_level(0.999), "99.9%");
        assert_eq!(format_level(0.9997), "99.97%");
    }

    #[test]
    fn renders_all_sections() {
        let losses: Vec<f64> = (0..10_000).map(|i| (i as f64 / 100.0).powi(2)).collect();
        let dist = LossDistribution::new(&losses, None);
        let borrowers = (0..30).map(|i| Contributor { id: format!("B{i}"), expected_loss: 1.0 + i as f64, es_contribution: 2.0 * i as f64 }).collect();
        let report = Report {
            run: RunInfo { num_borrowers: 30, num_trials: losses.len(), chunk_size: 1000, seed: 1, threads: 4, simulation_secs: 1.5, total_secs: 2.0, importance_sampling: Some((0.999, 1.2)) },
            dist: &dist,
            expected_loss: 3300.0,
            levels: vec![0.9, 0.99, 0.999],
            contributions: Some(ContributionSummary { level: 0.999, expected_shortfall: 870.0, borrowers, top: 5 }),
        };
        let text = report.render();
        for needle in ["Moments", "Tail risk", "Loss distribution", "Top risk contributors (ES 99.9%)", "99.9%", "◄ VaR 99.0%", "effective sample size", "  1  B29"] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert!(text.lines().all(|l| l.chars().count() <= WIDTH + 20), "{text}");
        // About 20 bins plus the overflow row
        let rows = text.lines().filter(|l| l.contains('▕')).count();
        assert!((BINS / 2..=BINS * 3 / 2).contains(&rows), "{text}");
    }

    #[test]
    fn nice_steps() {
        assert_eq!(nice_step(140_000.0), 200_000.0);
        assert_eq!(nice_step(0.3), 0.5);
        assert_eq!(nice_step(2.2), 2.5);
        assert_eq!(nice_step(1000.0), 1000.0);
        assert_eq!(nice_step(6.0), 10.0);
    }

    #[test]
    fn degenerate_distribution_has_no_histogram() {
        let dist = LossDistribution::new(&[0.0; 10], None);
        let report = Report { run: RunInfo::default(), dist: &dist, expected_loss: 0.0, levels: vec![0.9], contributions: None };
        let text = report.render();
        assert!(!text.contains("Loss distribution"));
        assert!(text.contains("Tail risk"));
    }
}
