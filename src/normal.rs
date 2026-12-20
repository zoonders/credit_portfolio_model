//! Random number generation of the simulation.
//!
//! [`SimRng`] is xoshiro256++ (Blackman & Vigna): it passes the usual statistical test batteries,
//! has a period of `2^256 - 1`, is about 40% faster than the 128 bit PCG used before and
//! supports jumps of `2^128` steps, which give non-overlapping streams for the parallel chunks.
//! Single normal random numbers are drawn with the ziggurat sampler of `rand_distr`.
//!
//! The idiosyncratic and risk group variables, by far the most random numbers of a simulation,
//! come from [`NormalRng`]: eight xoshiro256++ generators stepped side by side (which the
//! compiler turns into SIMD code) and a ziggurat sampler whose fast path is evaluated for a block
//! of 64 numbers at once. It is about twice as fast as drawing them one by one.

use rand::{RngCore, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use std::sync::LazyLock;


pub use rand_xoshiro::Xoshiro256PlusPlus as SimRng;

/// Generator seeded from a `u64` (the state is expanded with SplitMix64)
pub fn seeded(seed: u64) -> SimRng {
    SimRng::seed_from_u64(seed)
}

/// Draw a standard normal random number
#[inline(always)]
pub fn normal(rng: &mut SimRng) -> f64 {
    StandardNormal.sample(rng)
}

/// Number of xoshiro256++ generators stepped together
const LANES: usize = 8;
/// Random numbers generated per refill of the block
const BLOCK: usize = 8 * LANES;
/// Layers of the ziggurat
const LAYERS: usize = 256;
/// Start of the tail of the ziggurat (Marsaglia & Tsang 2000, 256 layers)
const ZIG_R: f64 = 3.654_152_885_361_009;
/// Area of each layer
const ZIG_V: f64 = 0.004_928_673_233_99;
/// `2^-52`
const TWO_M52: f64 = 1.0 / (1u64 << 52) as f64;
/// `2^-53`
const TWO_M53: f64 = 1.0 / (1u64 << 53) as f64;

/// Ziggurat tables: right edges `x` of the layers (`x[0] = V / f(R)` is the base strip, `x[1] = R`,
/// `x[256] = 0`) and the density `f(x) = exp(-x^2/2)` at them
struct Ziggurat {
    x: [f64; LAYERS + 1],
    f: [f64; LAYERS + 1],
}

static ZIGGURAT: LazyLock<Ziggurat> = LazyLock::new(|| {
    let pdf = |x: f64| (-0.5 * x * x).exp();
    let mut x = [0.0; LAYERS + 1];
    x[0] = ZIG_V / pdf(ZIG_R);
    x[1] = ZIG_R;
    for i in 2..LAYERS {
        x[i] = (-2.0 * (ZIG_V / x[i - 1] + pdf(x[i - 1])).ln()).sqrt();
    }
    x[LAYERS] = 0.0;
    let f = x.map(pdf);
    Ziggurat { x, f }
});

/// Step all lanes `BLOCK / LANES` times into `raw`, write the ziggurat fast path candidate of
/// every number to `cand` and return the mask of the rejected ones
#[inline]
fn refill(s: &mut [[u64; LANES]; 4], raw: &mut [u64; BLOCK], cand: &mut [f64; BLOCK]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::simd::SimdLevel;
        match crate::simd::level() {
            // SAFETY: the level is only chosen if the CPU supports its features
            SimdLevel::Avx512 => return unsafe { refill_avx512(s, raw, cand) },
            SimdLevel::Avx2 => {
                unsafe { xoshiro_avx2(s, raw) };
                return candidates(raw, cand);
            }
            SimdLevel::Base => {}
        }
    }
    xoshiro_lanes(s, raw);
    candidates(raw, cand)
}

/// With AVX-512 both parts vectorize well (the table lookups become gathers)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512dq")]
fn refill_avx512(s: &mut [[u64; LANES]; 4], raw: &mut [u64; BLOCK], cand: &mut [f64; BLOCK]) -> u64 {
    xoshiro_lanes(s, raw);
    candidates_body(raw, cand)
}

/// xoshiro256++ on all lanes, written lane by lane so that it is vectorized where the target
/// has 64 bit rotations (AVX-512)
#[inline(always)]
fn xoshiro_lanes(s: &mut [[u64; LANES]; 4], raw: &mut [u64; BLOCK]) {
    // Local copy of the state, so that it stays in registers
    let mut st = *s;
    for step in raw.chunks_exact_mut(LANES) {
        for l in 0..LANES {
            step[l] = st[0][l].wrapping_add(st[3][l]).rotate_left(23).wrapping_add(st[0][l]);
            let t = st[1][l] << 17;
            st[2][l] ^= st[0][l];
            st[3][l] ^= st[1][l];
            st[1][l] ^= st[2][l];
            st[0][l] ^= st[3][l];
            st[2][l] ^= t;
            st[3][l] = st[3][l].rotate_left(45);
        }
    }
    *s = st;
}

/// [`xoshiro_lanes`] with AVX2 intrinsics: the compiler does not vectorize the rotations there
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn xoshiro_avx2(st: &mut [[u64; LANES]; 4], raw: &mut [u64; BLOCK]) {
    use std::arch::x86_64::*;
    const H: usize = LANES / 4;
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rotl<const L: i32, const R: i32>(x: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi64::<L>(x), _mm256_srli_epi64::<R>(x))
    }
    // SAFETY: all loads and stores are unaligned and within the arrays
    unsafe {
        let mut s = [[_mm256_setzero_si256(); H]; 4];
        for w in 0..4 {
            for h in 0..H {
                s[w][h] = _mm256_loadu_si256(st[w].as_ptr().add(4 * h) as *const __m256i);
            }
        }
        for out in raw.chunks_exact_mut(LANES) {
            for h in 0..H {
                let [a, b, c, d] = [s[0][h], s[1][h], s[2][h], s[3][h]];
                let r = _mm256_add_epi64(rotl::<23, 41>(_mm256_add_epi64(a, d)), a);
                _mm256_storeu_si256(out.as_mut_ptr().add(4 * h) as *mut __m256i, r);
                let t = _mm256_slli_epi64::<17>(b);
                let c = _mm256_xor_si256(c, a);
                let d = _mm256_xor_si256(d, b);
                let b = _mm256_xor_si256(b, c);
                let a = _mm256_xor_si256(a, d);
                let c = _mm256_xor_si256(c, t);
                let d = rotl::<45, 19>(d);
                s[0][h] = a;
                s[1][h] = b;
                s[2][h] = c;
                s[3][h] = d;
            }
        }
        for w in 0..4 {
            for h in 0..H {
                _mm256_storeu_si256(st[w].as_mut_ptr().add(4 * h) as *mut __m256i, s[w][h]);
            }
        }
    }
}

/// Ziggurat fast path of a block, compiled for the baseline: without AVX-512 the table lookups
/// are faster as scalar loads than as AVX2 gathers
#[inline(never)]
fn candidates(raw: &[u64; BLOCK], cand: &mut [f64; BLOCK]) -> u64 {
    candidates_body(raw, cand)
}

#[inline(always)]
fn candidates_body(raw: &[u64; BLOCK], cand: &mut [f64; BLOCK]) -> u64 {
    let z = &*ZIGGURAT;
    let mut rejected = [0u8; BLOCK];
    for ((&bits, c), r) in raw.iter().zip(cand.iter_mut()).zip(rejected.iter_mut()) {
        let i = (bits & 0xff) as usize;
        // Uniform in [-1, 1) from the upper 53 bits, independent of the layer index
        let u = (bits >> 11) as f64 * TWO_M52 - 1.0;
        let x = u * z.x[i];
        *c = x;
        *r = (x.abs() >= z.x[i + 1]) as u8;
    }
    rejected.iter().enumerate().fold(0u64, |m, (j, &r)| m | (r as u64) << j)
}

#[inline(always)]
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Uniform in `(0, 1)`
#[inline(always)]
fn open01(rng: &mut SimRng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) * TWO_M53
}

/// Rejection part of the ziggurat for a raw number `bits` whose fast path candidate was
/// rejected. Further random numbers come from the scalar stream `side`.
#[cold]
#[inline(never)]
fn slow(side: &mut SimRng, mut bits: u64) -> f64 {
    let z = &*ZIGGURAT;
    loop {
        let i = (bits & 0xff) as usize;
        let u = (bits >> 11) as f64 * TWO_M52 - 1.0;
        let x = u * z.x[i];
        if x.abs() < z.x[i + 1] {
            return x;
        }
        if i == 0 {
            // Tail beyond R (Marsaglia 1964)
            loop {
                let a = open01(side).ln() / ZIG_R;
                let b = open01(side).ln();
                if -2.0 * b >= a * a {
                    return if u < 0.0 { a - ZIG_R } else { ZIG_R - a };
                }
            }
        }
        // Wedge between the layer and the density
        let v = (side.next_u64() >> 11) as f64 * TWO_M53;
        if z.f[i + 1] + (z.f[i] - z.f[i + 1]) * v < (-0.5 * x * x).exp() {
            return x;
        }
        bits = side.next_u64();
    }
}

/// Fast generator of standard normal random numbers, see the [module documentation](self).
///
/// Every number starts from one raw number of the eight vectorized xoshiro256++ lanes, which are
/// turned into normals 64 at a time by the fast path of the ziggurat. The rare rejected ones
/// (about 1.2%) are completed in order with further numbers of a scalar xoshiro256++ stream.
/// So the numbers form one fixed sequence that does not depend on how they are requested:
/// `fill` on a slice of length 100 gives the same numbers as 100 calls of `normal`.
#[derive(Clone)]
pub struct NormalRng {
    /// State of the lanes, structure of arrays: `s[word][lane]`
    s: [[u64; LANES]; 4],
    /// Stream of the rejection steps
    side: SimRng,
    /// Raw numbers of the current block
    raw: [u64; BLOCK],
    /// Candidates of the current block (if it was not written to the caller directly)
    cand: [f64; BLOCK],
    /// Rejected positions of the current block
    rejected: u64,
    /// Position of the next unused number of the current block
    pos: usize,
}

impl NormalRng {
    /// Generator seeded from `rng` (33 numbers of it: the lane states mixed by SplitMix64 and the
    /// seed of the scalar stream)
    pub fn from_rng(rng: &mut SimRng) -> Self {
        let mut s = [[0u64; LANES]; 4];
        for lane in 0..LANES {
            for word in s.iter_mut() {
                word[lane] = splitmix64(rng.next_u64());
            }
            assert!(s.iter().any(|w| w[lane] != 0), "xoshiro state must not be zero");
        }
        let side = SimRng::seed_from_u64(rng.next_u64());
        Self { s, side, raw: [0; BLOCK], cand: [0.0; BLOCK], rejected: 0, pos: BLOCK }
    }

    /// Next block, into `target`
    #[inline]
    fn refill_into(&mut self, target: &mut [f64; BLOCK]) {
        self.rejected = refill(&mut self.s, &mut self.raw, target);
    }

    /// Replace the rejected candidates `out[j]` of the current block at positions `start + j`
    #[inline]
    fn fix(&mut self, start: usize, out: &mut [f64]) {
        let window = if out.len() == BLOCK { u64::MAX } else { ((1u64 << out.len()) - 1) << start };
        let mut m = self.rejected & window;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            out[j - start] = slow(&mut self.side, self.raw[j]);
        }
    }

    /// Draw one standard normal random number
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let mut x = [0.0];
        self.fill(&mut x);
        x[0]
    }

    /// Fill `out` with standard normal random numbers
    #[inline]
    pub fn fill(&mut self, out: &mut [f64]) {
        let mut out = out;
        // Rest of the current block
        if self.pos < BLOCK {
            let n = out.len().min(BLOCK - self.pos);
            let (head, tail) = out.split_at_mut(n);
            head.copy_from_slice(&self.cand[self.pos..self.pos + n]);
            self.fix(self.pos, head);
            self.pos += n;
            out = tail;
        }
        // Whole blocks directly into `out`
        let mut blocks = out.chunks_exact_mut(BLOCK);
        for b in &mut blocks {
            let b: &mut [f64; BLOCK] = b.try_into().unwrap();
            self.refill_into(b);
            self.fix(0, b);
        }
        // Start of a new block
        let rest = blocks.into_remainder();
        if !rest.is_empty() {
            let mut cand = [0.0; BLOCK];
            self.refill_into(&mut cand);
            self.cand = cand;
            let n = rest.len();
            rest.copy_from_slice(&self.cand[..n]);
            self.fix(0, rest);
            self.pos = n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ziggurat_tables_match_reference() {
        // Values of the 256 layer tables of Marsaglia & Tsang (as in `rand_distr`)
        let z = &*ZIGGURAT;
        assert!((z.x[0] - 3.910_757_959_537_09).abs() < 1e-12);
        assert!((z.x[2] - 3.449_278_298_560_964).abs() < 1e-12);
        assert!((z.x[3] - 3.320_244_733_839_166).abs() < 1e-12);
        assert!(z.x[LAYERS - 1] > 0.0 && z.x[LAYERS - 1] < 0.3);
        assert!(z.x.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn simd_levels_give_the_same_numbers() {
        let mut raw = [[0u64; BLOCK]; 3];
        let mut cand = [[0.0; BLOCK]; 3];
        let mut mask = [0u64; 3];
        let start = NormalRng::from_rng(&mut seeded(9)).s;
        let mut st = [start; 3];
        for _ in 0..100 {
            xoshiro_lanes(&mut st[0], &mut raw[0]);
            mask[0] = candidates(&raw[0], &mut cand[0]);
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") {
                    unsafe { xoshiro_avx2(&mut st[1], &mut raw[1]) };
                    mask[1] = candidates(&raw[1], &mut cand[1]);
                    assert_eq!(raw[0], raw[1]);
                    assert_eq!(st[0], st[1]);
                }
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq") {
                    mask[2] = unsafe { refill_avx512(&mut st[2], &mut raw[2], &mut cand[2]) };
                    assert_eq!(raw[0], raw[2]);
                    assert_eq!(mask[0], mask[2]);
                    assert!(cand[0].iter().zip(&cand[2]).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn fill_and_single_draws_give_the_same_sequence() {
        let mut a = NormalRng::from_rng(&mut seeded(5));
        let mut b = a.clone();
        let mut x = vec![0.0; 10_000];
        // Uneven pieces that cross block boundaries
        let mut start = 0;
        for len in (1..).map(|i| i * 7 % 150) {
            let end = (start + len).min(x.len());
            a.fill(&mut x[start..end]);
            start = end;
            if start == x.len() {
                break;
            }
        }
        assert!(x.iter().all(|&v| v.to_bits() == b.normal().to_bits()));
    }

    #[test]
    fn moments_and_tails_are_standard_normal() {
        let mut g = NormalRng::from_rng(&mut seeded(11));
        let n = 4_000_000;
        let mut x = vec![0.0; n];
        g.fill(&mut x);
        let nf = n as f64;
        let mean = x.iter().sum::<f64>() / nf;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / nf;
        let skew = x.iter().map(|v| (v - mean).powi(3)).sum::<f64>() / nf;
        let kurt = x.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / nf;
        assert!(mean.abs() < 5.0 / nf.sqrt(), "mean {mean}");
        assert!((var - 1.0).abs() < 5.0 * (2.0 / nf).sqrt(), "variance {var}");
        assert!(skew.abs() < 5.0 * (15.0 / nf).sqrt(), "skewness {skew}");
        assert!((kurt - 3.0).abs() < 5.0 * (96.0 / nf).sqrt(), "kurtosis {kurt}");
        // Tail probabilities, including the ziggurat tail beyond R = 3.65
        for (c, p) in [(1.0, 0.158_655_253_931_457), (2.5, 0.006_209_665_325_776), (3.5, 2.326_290_790_355_25e-4), (4.0, 3.167_124_183_311_99e-5)] {
            for sign in [-1.0, 1.0] {
                let count = x.iter().filter(|&&v| sign * v > c).count() as f64;
                let z = (count - nf * p) / (nf * p * (1.0 - p)).sqrt();
                assert!(z.abs() < 5.0, "P(x {} {c}): {} vs {p}", if sign > 0.0 { ">" } else { "< -" }, count / nf);
            }
        }
    }

    #[test]
    fn distribution_passes_kolmogorov_smirnov() {
        use statrs::distribution::{ContinuousCDF, Normal};
        let mut g = NormalRng::from_rng(&mut seeded(12));
        let n = 1_000_000;
        let mut x = vec![0.0; n];
        g.fill(&mut x);
        x.sort_by(f64::total_cmp);
        let nd = Normal::new(0.0, 1.0).unwrap();
        let d = x.iter().enumerate().map(|(i, &v)| {
            let c = nd.cdf(v);
            (c - i as f64 / n as f64).abs().max(((i + 1) as f64 / n as f64 - c).abs())
        }).fold(0.0, f64::max);
        // Critical value at the 0.1% level
        assert!(d < 1.95 / (n as f64).sqrt(), "KS distance {d}");
    }

    #[test]
    fn lanes_are_not_correlated() {
        // Neighbouring numbers come from different lanes: their correlation must vanish
        let mut g = NormalRng::from_rng(&mut seeded(13));
        let n = 1_000_000;
        let mut x = vec![0.0; n];
        g.fill(&mut x);
        for lag in [1, 7, 8, 64] {
            let c = x.iter().zip(&x[lag..]).map(|(a, b)| a * b).sum::<f64>() / (n - lag) as f64;
            assert!(c.abs() < 5.0 / (n as f64).sqrt(), "lag {lag}: correlation {c}");
        }
    }
}
