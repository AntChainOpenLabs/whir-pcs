//! KoalaBear prime field (`p = 2^31 - 2^24 + 1`), its quintic trinomial extension
//! (`X^5 + X^2 - 1`), and architecture-specific SIMD packing backends.
//!
//! Adapted from Plonky3 (`p3-koala-bear` 0.8.0 / `dt-p3-koala-bear` 0.8.0),
//! Copyright (c) 2022–2024 The Plonky3 Authors, dual-licensed under
//! `MIT OR Apache-2.0`.
//!
//! zkDTVM patches retained here:
//! - Scalar short dot product (`N <= 5`) over the existing Montgomery representation.
//! - Overflow-free `mul_2exp_u64` across the full `u64` exponent range.

mod extension;
mod koala_bear;

pub use koala_bear::KoalaBear;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64_neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use aarch64_neon::PackedKoalaBearNeon;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod x86_64_avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use x86_64_avx2::PackedKoalaBearAVX2;

#[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "avx512f"))]
mod x86_64_avx512;
#[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "avx512f"))]
pub use x86_64_avx512::PackedKoalaBearAVX512;

#[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "avx512f"))]
const _: [(); 64] = [(); core::mem::size_of::<<KoalaBear as p3_field::Field>::Packing>()];
