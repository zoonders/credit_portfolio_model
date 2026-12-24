//! Progress of a running simulation.
//!
//! [`Progress`] is a shared counter of finished trials. The simulation adds to it once per batch
//! of trials (a few dozen trials of the whole portfolio), so the cost is one relaxed atomic add
//! per batch and nothing measurable in the hot loop. [`ProgressBar`] renders the counter on a
//! terminal from a separate thread, so the rayon workers never wait for output.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Shared counter of finished trials, which can also cancel the run. Cloning gives another handle
/// to the same counter.
#[derive(Clone, Debug, Default)]
pub struct Progress(Arc<(AtomicU64, AtomicBool)>);

impl Progress {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count `n` more finished trials
    #[inline]
    pub fn add(&self, n: usize) {
        self.0.0.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// Trials finished so far
    pub fn get(&self) -> u64 {
        self.0.0.load(Ordering::Relaxed)
    }

    /// End the run early, within about one batch of trials. Its result is meaningless then.
    pub fn cancel(&self) {
        self.0.1.store(true, Ordering::Relaxed);
    }

    /// Whether the run was cancelled
    pub fn is_cancelled(&self) -> bool {
        self.0.1.load(Ordering::Relaxed)
    }
}

/// Terminal progress bar of one phase of the run (e.g. the simulation), drawn on stderr
pub struct ProgressBar {
    progress: Progress,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

/// Refresh interval of the bar
const TICK: Duration = Duration::from_millis(100);
/// Width of the bar in characters
const BAR_WIDTH: usize = 30;

impl ProgressBar {
    /// Start drawing the progress of `total` trials labelled `label`. With `visible == false`
    /// nothing is drawn and no thread is started, the counter still works.
    pub fn start(label: &str, total: u64, visible: bool) -> Self {
        let progress = Progress::new();
        let done = Arc::new(AtomicBool::new(false));
        let handle = visible.then(|| {
            let (progress, done, label) = (progress.clone(), done.clone(), label.to_string());
            std::thread::spawn(move || {
                let start = Instant::now();
                let mut rate = RateEstimate::default();
                let mut err = std::io::stderr();
                loop {
                    let finished = done.load(Ordering::Acquire);
                    let n = progress.get().min(total);
                    let elapsed = start.elapsed().as_secs_f64();
                    let per_sec = rate.update(elapsed, n);
                    let line = if finished {
                        render_final(&label, n, elapsed)
                    } else {
                        render_line(&label, n, total, elapsed, per_sec)
                    };
                    // \r returns to the start of the line, \x1b[K clears its rest
                    let _ = write!(err, "\r{line}\x1b[K{}", if finished { "\n" } else { "" });
                    let _ = err.flush();
                    if finished {
                        break;
                    }
                    std::thread::park_timeout(TICK);
                }
            })
        });
        Self { progress, done, handle }
    }

    /// Counter to hand to the simulation
    pub fn progress(&self) -> Progress {
        self.progress.clone()
    }

    /// Stop the bar and leave a final line with the total time
    pub fn finish(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

impl Drop for ProgressBar {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Exponentially smoothed throughput, so the ETA does not jump with every tick
#[derive(Default)]
struct RateEstimate {
    last: Option<(f64, u64)>,
    rate: Option<f64>,
}

impl RateEstimate {
    fn update(&mut self, t: f64, n: u64) -> Option<f64> {
        if let Some((t0, n0)) = self.last {
            let dt = t - t0;
            if dt > 0.0 {
                let r = (n - n0) as f64 / dt;
                // Average over roughly the last two seconds
                let a = (dt / 2.0).min(1.0);
                self.rate = Some(match self.rate {
                    Some(old) if n0 > 0 => old + a * (r - old),
                    _ if n > 0 => n as f64 / t,
                    _ => return None,
                });
            }
        }
        self.last = Some((t, n));
        self.rate
    }
}

fn render_line(label: &str, n: u64, total: u64, elapsed: f64, rate: Option<f64>) -> String {
    let frac = if total > 0 { n as f64 / total as f64 } else { 1.0 };
    let eta = match rate {
        Some(r) if r > 0.0 => format_duration((total - n) as f64 / r),
        _ => "--:--".to_string(),
    };
    let rate = rate.map_or("-".to_string(), format_si);
    format!(
        "{label:<14} {} {:>5.1}%  {}/{} trials  {rate} trials/s  elapsed {}  ETA {eta}",
        bar(frac, BAR_WIDTH),
        100.0 * frac,
        group_digits(n),
        group_digits(total),
        format_duration(elapsed)
    )
}

fn render_final(label: &str, n: u64, elapsed: f64) -> String {
    let rate = if elapsed > 0.0 { format_si(n as f64 / elapsed) } else { "-".to_string() };
    format!("{label:<14} {} 100.0%  {} trials in {}  ({rate} trials/s)", bar(1.0, BAR_WIDTH), group_digits(n), format_duration(elapsed))
}

/// Bar of `width` characters with eighth-block resolution
pub fn bar(frac: f64, width: usize) -> String {
    const PARTS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let eighths = (frac.clamp(0.0, 1.0) * (width * 8) as f64).round() as usize;
    let (full, rest) = (eighths / 8, eighths % 8);
    let mut s = String::with_capacity(width * 3 + 2);
    s.push('▕');
    s.extend(std::iter::repeat_n('█', full));
    if full < width {
        s.push(PARTS[rest]);
        s.extend(std::iter::repeat_n(' ', width - full - 1));
    }
    s.push('▏');
    s
}

/// `1234567` as `1,234,567`
pub fn group_digits(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `12345.6` as `12.3k`
pub fn format_si(x: f64) -> String {
    match x.abs() {
        a if a >= 1e9 => format!("{:.2}G", x / 1e9),
        a if a >= 1e6 => format!("{:.2}M", x / 1e6),
        a if a >= 1e4 => format!("{:.1}k", x / 1e3),
        _ => format!("{x:.0}"),
    }
}

/// Seconds as `m:ss`, `h:mm:ss` or `1.23s` below ten seconds
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() {
        return "--:--".to_string();
    }
    if secs < 10.0 {
        return format!("{secs:.2}s");
    }
    let s = secs.round() as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_is_shared() {
        let p = Progress::new();
        let q = p.clone();
        q.add(5);
        p.add(7);
        assert_eq!(p.get(), 12);
    }

    #[test]
    fn formatting() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(1000), "1,000");
        assert_eq!(group_digits(1234567), "1,234,567");
        assert_eq!(format_si(950.0), "950");
        assert_eq!(format_si(41234.0), "41.2k");
        assert_eq!(format_si(2_500_000.0), "2.50M");
        assert_eq!(format_duration(3.456), "3.46s");
        assert_eq!(format_duration(75.0), "1:15");
        assert_eq!(format_duration(3725.0), "1:02:05");
    }

    #[test]
    fn bar_has_fixed_width() {
        for f in [0.0, 0.01, 0.5, 0.999, 1.0] {
            assert_eq!(bar(f, 20).chars().count(), 22, "{f}");
        }
        assert_eq!(bar(1.0, 4), "▕████▏");
        assert_eq!(bar(0.5, 4), "▕██  ▏");
    }

    #[test]
    fn hidden_bar_counts() {
        let b = ProgressBar::start("x", 10, false);
        b.progress().add(3);
        assert_eq!(b.progress.get(), 3);
        b.finish();
    }
}
