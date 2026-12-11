//! Random number generation of the simulation.
//!
//! [`SimRng`] is xoshiro256++ (Blackman & Vigna): it passes the usual statistical test batteries,
//! has a period of `2^256 - 1`, is about 40% faster than the 128 bit PCG used before and
//! supports jumps of `2^128` steps, which give non-overlapping streams for the parallel chunks.
//! Normal random numbers are drawn with the ziggurat sampler of `rand_distr`.

use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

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
