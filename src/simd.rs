//! Runtime selection of the instruction set of the hot loops.
//!
//! A default build targets the x86-64 baseline (SSE2), on which the loops over the trials of a
//! batch vectorize poorly. The hot loops are therefore compiled a second and third time with
//! AVX2 and AVX-512 enabled, and the best version the CPU supports is chosen at run time. No
//! floating point operation is contracted or reordered by this, so every version gives bit for
//! bit the same result.

use std::sync::atomic::{AtomicU8, Ordering};

/// Instruction set of the hot loops
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    /// Baseline of the build target
    Base = 1,
    /// AVX2 (x86-64 only)
    Avx2 = 2,
    /// AVX-512 F/VL/DQ (x86-64 only)
    Avx512 = 3,
}

/// Chosen level, `0` until detected
static LEVEL: AtomicU8 = AtomicU8::new(0);

fn detect() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        let env = std::env::var("CPM_SIMD").unwrap_or_default();
        if env == "base" {
            return SimdLevel::Base;
        }
        if env != "avx2" && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq") {
            return SimdLevel::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return SimdLevel::Avx2;
        }
    }
    SimdLevel::Base
}

/// Level used by the hot loops: the best one the CPU supports, unless the environment variable
/// `CPM_SIMD` is set to `base` or `avx2` or [`force_level`] was called
#[inline]
pub fn level() -> SimdLevel {
    match LEVEL.load(Ordering::Relaxed) {
        1 => SimdLevel::Base,
        2 => SimdLevel::Avx2,
        3 => SimdLevel::Avx512,
        _ => {
            let l = detect();
            LEVEL.store(l as u8, Ordering::Relaxed);
            l
        }
    }
}

/// Use `level` from now on (for tests and benchmarks). Levels the CPU does not support fall back
/// to the best supported one below them.
pub fn force_level(level: SimdLevel) {
    let best = detect();
    let l = if (level as u8) > (best as u8) { best } else { level };
    LEVEL.store(l as u8, Ordering::Relaxed);
}

/// Defines `$name` that calls the `#[inline(always)]` function `$body` compiled for the level
/// returned by [`level`]
macro_rules! multiversion {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) => $body:path) => {
        $crate::simd::multiversion! { $(#[$m])* $vis fn $name($($arg: $ty),*) -> () => $body }
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty => $body:path) => {
        $(#[$m])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) -> $ret { $body($($arg),*) }
                #[target_feature(enable = "avx2,avx512f,avx512vl,avx512dq")]
                fn avx512($($arg: $ty),*) -> $ret { $body($($arg),*) }
                match $crate::simd::level() {
                    // SAFETY: the level is only chosen if the CPU supports its features
                    $crate::simd::SimdLevel::Avx512 => return unsafe { avx512($($arg),*) },
                    $crate::simd::SimdLevel::Avx2 => return unsafe { avx2($($arg),*) },
                    $crate::simd::SimdLevel::Base => {}
                }
            }
            $body($($arg),*)
        }
    };
}
pub(crate) use multiversion;
