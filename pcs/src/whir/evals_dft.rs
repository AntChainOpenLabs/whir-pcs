/* DFT (Discrete Fourier Transform) on "evaluations".

Often, the polynomial used in the PIOP is represented by its evaluations on the boolean hypercube.
It turns out we also need this representation in the Sumcheck of WHIR.

When the prover must "Reed Solomon" encode a multilinear polynomial `P(x_1, ..., x_n)`,
i.e compute `P(α, α², α⁴, ..., α^(2^(n-1)))` for every `α` such that `α^(2^(n + log_inv_rate)) = 1`,
the more straightforward approach is to convert the polynomial represented by its evals to
the coefficients representation (canonical basis), and then to apply a well known DFT algorithm.

However this approach is not the most efficient because the conversion evals -> coeffs is `n * log(n)`.

To avoid dealing with the coeffs, we can directly perform the DFT on the evals, using the fact that:
```text
    P(α, α², α⁴, ..., α^(2^(n-1))) = (1-α) * P(0, α², α⁴, ..., α^(2^(n-1))) + α * P(1, α², α⁴, ..., α^(2^(n-1)))
                = P(0, α², α⁴, ..., α^(2^(n-1))) + α * (P(1, α², α⁴, ..., α^(2^(n-1))) - P(0, α², α⁴, ..., α^(2^(n-1))))
```

As a result, the algorithm we use is not the standard one and the twiddles look quite different.

Credits: https://github.com/Plonky3/Plonky3 (radix_2_small_batch.rs)
(the main difference is in `TwiddleFreeButterfly` and `DitButterfly`)

This file is from https://github.com/tcoratger/whir-p3/tree/main/src/sumcheck
*/

// Adapted from dt-p3-dft 0.8.0 (MIT OR Apache-2.0). The transform network
// is unchanged; generation and read-only use of the tables are separate.
use core::ops::{Add, Mul, Sub};
use itertools::Itertools;
use p3_field::{Field, PackedValue, TwoAdicField};
use p3_matrix::dense::{RowMajorMatrix, RowMajorMatrixViewMut};
use p3_matrix::util::reverse_matrix_index_bits;
use p3_matrix::Matrix;
use p3_maybe_rayon::prelude::*;
use p3_util::{log2_strict_usize, reverse_slice_index_bits};
use std::sync::Arc;

const LAYERS_PER_GROUP: usize = 3;

pub struct EvalsTwiddles<F> {
    layers: Vec<Vec<F>>,
    _allocation: Option<Arc<dyn Send + Sync>>,
}
impl<F> core::fmt::Debug for EvalsTwiddles<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EvalsTwiddles").field("log_height", &self.layers.len()).finish()
    }
}
impl<F: TwoAdicField> EvalsTwiddles<F> {
    pub fn retained_bytes(log_height: usize) -> usize {
        ((1 << log_height) - 1) * size_of::<F>()
            + log_height * size_of::<Vec<F>>()
            + size_of::<Self>()
    }

    pub fn new(log_height: usize, allocation: Option<Arc<dyn Send + Sync>>) -> Self {
        let layers = (0..log_height)
            .into_par_iter()
            .rev()
            .map(|i| {
                let level = i + 1;
                let count = 1 << (level - 1);
                let mut roots = Vec::with_capacity(count);
                roots.extend(F::two_adic_generator(level).powers().take(count));
                reverse_slice_index_bits(&mut roots);
                roots
            })
            .collect();
        Self { layers, _allocation: allocation }
    }
}

#[derive(Debug)]
pub(crate) struct EvalsDft<F> {
    pub(crate) shared: Option<Arc<EvalsTwiddles<F>>>,
}
impl<F: TwoAdicField> EvalsDft<F> {
    pub(crate) fn dft_batch_by_evals_skip(
        &self,
        mut mat: RowMajorMatrix<F>,
        skip: usize,
    ) -> RowMajorMatrix<F> {
        let h = mat.height();
        let w = mat.width();
        let log_h = log2_strict_usize(h);
        assert!(skip <= log_h);
        let local;
        let bank = if let Some(shared) = &self.shared {
            shared.as_ref()
        } else {
            local = EvalsTwiddles::new(log_h, None);
            &local
        };
        let table = &bank.layers[bank.layers.len() - log_h..];
        let end = log_h - skip;
        let small = estimate_num_rows_in_l1::<F>(h, w).ilog2() as usize;
        if end > small {
            for (t0, t1, t2) in table[small..end].iter().rev().tuples() {
                dit_layer_par_triple(&mut mat.as_view_mut(), t0, t1, t2);
            }
            match (end - small) % LAYERS_PER_GROUP {
                1 => dit_layer_par(&mut mat.as_view_mut(), &table[small]),
                2 => dit_layer_par_double(&mut mat.as_view_mut(), &table[small + 1], &table[small]),
                _ => {}
            }
        }
        let small_end = small.min(end);
        if small_end != 0 {
            par_remaining_layers(&mut mat.values, (1 << small_end) * w, &table[..small_end]);
        }
        if skip == 0 {
            reverse_matrix_index_bits(&mut mat);
        }
        mat
    }
}

pub(crate) trait Butterfly<F: Field>: Send + Sync {
    fn apply<PF>(&self, x_1: &mut PF, x_2: &mut PF)
    where
        PF: Copy + Mul<F, Output = PF> + Add<PF, Output = PF> + Sub<PF, Output = PF>;

    #[inline]
    fn apply_to_rows(&self, row_1: &mut [F], row_2: &mut [F]) {
        let (shorts_1, suffix_1) = F::Packing::pack_slice_with_suffix_mut(row_1);
        let (shorts_2, suffix_2) = F::Packing::pack_slice_with_suffix_mut(row_2);
        for (x_1, x_2) in shorts_1.iter_mut().zip(shorts_2) {
            self.apply(x_1, x_2);
        }
        for (x_1, x_2) in suffix_1.iter_mut().zip(suffix_2) {
            self.apply(x_1, x_2);
        }
    }
}

/// Applies one layer of the Radix-2 DIT FFT butterfly network making use of parallelization.
///
/// Splits the matrix into blocks of rows and performs in-place butterfly operations
/// on each block. Uses a `TwiddleFreeButterfly` for the first pair and `DitButterfly`
/// with precomputed twiddles for the rest.
///
/// Each block is processed in parallel, if the blocks are large enough they themselves
/// are split into parallel sub-blocks.
///
/// # Arguments
/// - `mat`: Mutable matrix whose height is a power of two.
/// - `twiddles`: Precomputed twiddle factors for this layer.
#[inline]
pub(crate) fn dit_layer_par<F: Field>(mat: &mut RowMajorMatrixViewMut<'_, F>, twiddles: &[F]) {
    debug_assert!(
        mat.height() % twiddles.len() == 0,
        "Matrix height must be divisible by the number of twiddles"
    );
    let size = mat.values.len();
    let num_blocks = twiddles.len();

    let outer_block_size = size / num_blocks;
    let half_outer_block_size = outer_block_size / 2;

    mat.values.par_chunks_exact_mut(outer_block_size).enumerate().for_each(|(ind, block)| {
        // Split each block vertically into top (hi) and bottom (lo) halves
        let (hi_chunk, lo_chunk) = block.split_at_mut(half_outer_block_size);

        // If num_blocks is small, we probably are not using all available threads.
        let num_threads = current_num_threads();
        let inner_block_size = size / (2 * num_blocks).max(num_threads);

        hi_chunk
            .par_chunks_mut(inner_block_size)
            .zip(lo_chunk.par_chunks_mut(inner_block_size))
            .for_each(|(hi_chunk, lo_chunk)| {
                if ind == 0 {
                    // The first pair doesn't require a twiddle factor
                    TwiddleFreeEvalsButterfly.apply_to_rows(hi_chunk, lo_chunk);
                } else {
                    // Apply DIT butterfly using the twiddle factor at index `ind - 1`
                    DitEvalsButterfly(twiddles[ind]).apply_to_rows(hi_chunk, lo_chunk);
                }
            });
    });
}

/// Splits the matrix into chunks of size `chunk_size` and performs
/// the remaining layers of the FFT in parallel on each chunk.
///
/// This avoids passing data between threads, which can be expensive.
#[inline]
pub(crate) fn par_remaining_layers<F: Field>(
    mat: &mut [F],
    chunk_size: usize,
    root_table: &[Vec<F>],
) {
    mat.par_chunks_exact_mut(chunk_size).enumerate().for_each(|(index, chunk)| {
        for (layer, twiddles) in root_table.iter().rev().enumerate() {
            let num_twiddles_per_block = 1 << layer;
            let start = index * num_twiddles_per_block;
            let twiddle_range = start..(start + num_twiddles_per_block);
            dit_layer(chunk, &twiddles[twiddle_range]);
        }
    });
}

/// Applies one layer of the Radix-2 DIT FFT butterfly network on a single core.
///
/// Splits the matrix into blocks of rows and performs in-place butterfly operations
/// on each block.
///
/// # Arguments
/// - `vec`: Mutable vector whose height is a power of two.
/// - `twiddles`: Precomputed twiddle factors for this layer.
#[inline]
pub(crate) fn dit_layer<F: Field>(vec: &mut [F], twiddles: &[F]) {
    debug_assert_eq!(
        vec.len() % twiddles.len(),
        0,
        "Vector length must be divisible by the number of twiddles"
    );
    let size = vec.len();
    let num_blocks = twiddles.len();

    let block_size = size / num_blocks;
    let half_block_size = block_size / 2;

    vec.chunks_exact_mut(block_size).zip(twiddles).for_each(|(block, &twiddle)| {
        // Split each block vertically into top (hi) and bottom (lo) halves
        let (hi_chunk, lo_chunk) = block.split_at_mut(half_block_size);

        // Apply DIT butterfly
        DitEvalsButterfly(twiddle).apply_to_rows(hi_chunk, lo_chunk);
    });
}

/// Applies two layers of the Radix-2 DIT FFT butterfly network making use of parallelization.
///
/// Splits the matrix into blocks of rows and performs in-place butterfly operations
/// on each block. Advantage of doing two layers at once is it reduces the amount of
/// data transferred between threads.
///
/// # Arguments
/// - `mat`: Mutable matrix whose height is a power of two.
/// - `twiddles_0`: Precomputed twiddle factors for the first layer.
/// - `twiddles_1`: Precomputed twiddle factors for the second layer.
#[inline]
pub(crate) fn dit_layer_par_double<F: Field>(
    mat: &mut RowMajorMatrixViewMut<'_, F>,
    twiddles_0: &[F],
    twiddles_1: &[F],
) {
    debug_assert!(
        mat.height() % twiddles_0.len() == 0,
        "Matrix height must be divisible by the number of twiddles"
    );
    let size = mat.values.len();
    let num_blocks = twiddles_0.len();

    let outer_block_size = size / num_blocks;
    let quarter_outer_block_size = outer_block_size / 4;

    // Estimate the optimal size of the inner chunks so that all data fits in L1 cache.
    // Note that 4 inner chunks are processed in each parallel thread so we divide by 4.
    let inner_chunk_size =
        (workload_size::<F>().next_power_of_two() / 4).min(quarter_outer_block_size);

    mat.values.par_chunks_exact_mut(outer_block_size).enumerate().for_each(|(ind, block)| {
        // Split each block into four quarters. Each quarter will be further split into
        // sub-chunks processed in parallel.
        let chunk_par_iters_0 = block
            .chunks_exact_mut(quarter_outer_block_size)
            .map(|chunk| chunk.par_chunks_mut(inner_chunk_size))
            .collect::<Vec<_>>();
        let chunk_par_iters_1 = zip_par_iter_vec(chunk_par_iters_0);
        chunk_par_iters_1.into_iter().tuples().for_each(|(hi, lo)| {
            hi.zip(lo).for_each(|((hi_hi_chunk, hi_lo_chunk), (lo_hi_chunk, lo_lo_chunk))| {
                // Do 2 layers of the DIT FFT butterfly network at once.
                if ind == 0 {
                    // Layer 0:
                    TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_chunk, lo_hi_chunk);
                    TwiddleFreeEvalsButterfly.apply_to_rows(hi_lo_chunk, lo_lo_chunk);

                    // Layer 1:
                    TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_chunk, hi_lo_chunk);
                    DitEvalsButterfly(twiddles_1[1]).apply_to_rows(lo_hi_chunk, lo_lo_chunk);
                } else {
                    // Layer 0:
                    DitEvalsButterfly(twiddles_0[ind]).apply_to_rows(hi_hi_chunk, lo_hi_chunk);
                    DitEvalsButterfly(twiddles_0[ind]).apply_to_rows(hi_lo_chunk, lo_lo_chunk);

                    // Layer 1:
                    DitEvalsButterfly(twiddles_1[2 * ind]).apply_to_rows(hi_hi_chunk, hi_lo_chunk);
                    DitEvalsButterfly(twiddles_1[2 * ind + 1])
                        .apply_to_rows(lo_hi_chunk, lo_lo_chunk);
                }
            });
        });
    });
}

/// Applies three layers of the Radix-2 DIT FFT butterfly network making use of parallelization.
///
/// Splits the matrix into blocks of rows and performs in-place butterfly operations
/// on each block. Advantage of doing three layers at once is it reduces the amount of
/// data transferred between threads.
///
/// # Arguments
/// - `mat`: Mutable matrix whose height is a power of two.
/// - `twiddles_0`: Precomputed twiddle factors for the first layer.
/// - `twiddles_1`: Precomputed twiddle factors for the second layer.
/// - `twiddles_2`: Precomputed twiddle factors for the third layer.
#[inline]
pub(crate) fn dit_layer_par_triple<F: Field>(
    mat: &mut RowMajorMatrixViewMut<'_, F>,
    twiddles_0: &[F],
    twiddles_1: &[F],
    twiddles_2: &[F],
) {
    debug_assert!(
        mat.height() % twiddles_0.len() == 0,
        "Matrix height must be divisible by the number of twiddles"
    );
    let size = mat.values.len();
    let num_blocks = twiddles_0.len();

    let outer_block_size = size / num_blocks;
    let eighth_outer_block_size = outer_block_size / 8;

    // Estimate the optimal size of the inner chunks so that all data fits in L1 cache.
    // Note that 8 inner chunks are processed in each parallel thread so we divide by 8.
    let inner_chunk_size =
        (workload_size::<F>().next_power_of_two() / 8).min(eighth_outer_block_size);

    mat.values.par_chunks_exact_mut(outer_block_size).enumerate().for_each(|(ind, block)| {
        // Split each block into eight equal parts. Each part will be further split into
        // sub-chunks processed in parallel.
        let chunk_par_iters_0 = block
            .chunks_exact_mut(eighth_outer_block_size)
            .map(|chunk| chunk.par_chunks_mut(inner_chunk_size))
            .collect::<Vec<_>>();
        let chunk_par_iters_1 = zip_par_iter_vec(chunk_par_iters_0);
        let chunk_par_iters_2 = zip_par_iter_vec(chunk_par_iters_1);
        chunk_par_iters_2.into_iter().tuples().for_each(|(hi, lo)| {
            hi.zip(lo).for_each(
                |(
                    ((hi_hi_hi_chunk, hi_hi_lo_chunk), (hi_lo_hi_chunk, hi_lo_lo_chunk)),
                    ((lo_hi_hi_chunk, lo_hi_lo_chunk), (lo_lo_hi_chunk, lo_lo_lo_chunk)),
                )| {
                    // Do 3 layers of the DIT FFT butterfly network at once.
                    if ind == 0 {
                        // Layer 0:
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_hi_chunk, lo_hi_hi_chunk);
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_lo_chunk, lo_hi_lo_chunk);
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_lo_hi_chunk, lo_lo_hi_chunk);
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_lo_lo_chunk, lo_lo_lo_chunk);

                        // Layer 1:
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_hi_chunk, hi_lo_hi_chunk);
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_lo_chunk, hi_lo_lo_chunk);
                        DitEvalsButterfly(twiddles_1[1])
                            .apply_to_rows(lo_hi_hi_chunk, lo_lo_hi_chunk);
                        DitEvalsButterfly(twiddles_1[1])
                            .apply_to_rows(lo_hi_lo_chunk, lo_lo_lo_chunk);

                        // Layer 2:
                        TwiddleFreeEvalsButterfly.apply_to_rows(hi_hi_hi_chunk, hi_hi_lo_chunk);
                        DitEvalsButterfly(twiddles_2[1])
                            .apply_to_rows(hi_lo_hi_chunk, hi_lo_lo_chunk);
                        DitEvalsButterfly(twiddles_2[2])
                            .apply_to_rows(lo_hi_hi_chunk, lo_hi_lo_chunk);
                        DitEvalsButterfly(twiddles_2[3])
                            .apply_to_rows(lo_lo_hi_chunk, lo_lo_lo_chunk);
                    } else {
                        // Layer 0:
                        DitEvalsButterfly(twiddles_0[ind])
                            .apply_to_rows(hi_hi_hi_chunk, lo_hi_hi_chunk);
                        DitEvalsButterfly(twiddles_0[ind])
                            .apply_to_rows(hi_hi_lo_chunk, lo_hi_lo_chunk);
                        DitEvalsButterfly(twiddles_0[ind])
                            .apply_to_rows(hi_lo_hi_chunk, lo_lo_hi_chunk);
                        DitEvalsButterfly(twiddles_0[ind])
                            .apply_to_rows(hi_lo_lo_chunk, lo_lo_lo_chunk);

                        // Layer 1:
                        DitEvalsButterfly(twiddles_1[2 * ind])
                            .apply_to_rows(hi_hi_hi_chunk, hi_lo_hi_chunk);
                        DitEvalsButterfly(twiddles_1[2 * ind])
                            .apply_to_rows(hi_hi_lo_chunk, hi_lo_lo_chunk);
                        DitEvalsButterfly(twiddles_1[2 * ind + 1])
                            .apply_to_rows(lo_hi_hi_chunk, lo_lo_hi_chunk);
                        DitEvalsButterfly(twiddles_1[2 * ind + 1])
                            .apply_to_rows(lo_hi_lo_chunk, lo_lo_lo_chunk);

                        // Layer 2:
                        DitEvalsButterfly(twiddles_2[4 * ind])
                            .apply_to_rows(hi_hi_hi_chunk, hi_hi_lo_chunk);
                        DitEvalsButterfly(twiddles_2[4 * ind + 1])
                            .apply_to_rows(hi_lo_hi_chunk, hi_lo_lo_chunk);
                        DitEvalsButterfly(twiddles_2[4 * ind + 2])
                            .apply_to_rows(lo_hi_hi_chunk, lo_hi_lo_chunk);
                        DitEvalsButterfly(twiddles_2[4 * ind + 3])
                            .apply_to_rows(lo_lo_hi_chunk, lo_lo_lo_chunk);
                    }
                },
            );
        });
    });
}

/// Estimates the optimal workload size for `T` to fit in L1 cache.
///
/// Approximates the size of the L1 cache by 32 KB. Used to determine the number of
/// chunks to process in parallel.
#[must_use]
const fn workload_size<T: Sized>() -> usize {
    const L1_CACHE_SIZE: usize = 1 << 15; // 32 KB
    L1_CACHE_SIZE / size_of::<T>()
}

/// Estimates the optimal number of rows of a `RowMajorMatrix<T>` to take in each parallel chunk.
///
/// Designed to ensure that `<T> * estimate_num_rows_par() * width` is roughly the size of the L1 cache.
///
/// Assumes that height is a power of two and always outputs a power of two.
#[must_use]
pub(crate) fn estimate_num_rows_in_l1<T: Sized>(height: usize, width: usize) -> usize {
    (workload_size::<T>() / width).next_power_of_two().min(height) // Ensure we don't exceed the height of the matrix.
}

/// Given a vector of parallel iterators, zip all pairs together.
///
/// This lets us simulate the izip!() macro but for our possibly parallel iterators.
///
/// This function assumes that the input vector has an even number of elements. If
/// it is given an odd number of elements, the last element will be ignored.
#[inline]
fn zip_par_iter_vec<I: IndexedParallelIterator>(
    in_vec: Vec<I>,
) -> Vec<impl IndexedParallelIterator<Item = (I::Item, I::Item)>> {
    in_vec.into_iter().tuples().map(|(hi, lo)| hi.zip(lo)).collect::<Vec<_>>()
}

/// Butterfly with no twiddle factor (`twiddle = 1`).
///
/// This is used when no root-of-unity scaling is needed.
/// It works for either DIT or DIF, and is often used at
/// the final or base level of a transform tree.
///
/// This butterfly computes:
/// ```text
///   - output_1 = x2
///   - output_2 = 2.x1 - x2
/// ```
#[derive(Copy, Clone, Debug)]
pub struct TwiddleFreeEvalsButterfly;

impl<F: Field> Butterfly<F> for TwiddleFreeEvalsButterfly {
    #[inline]
    fn apply<PF>(&self, x_1: &mut PF, x_2: &mut PF)
    where
        PF: Copy + Mul<F, Output = PF> + Add<PF, Output = PF> + Sub<PF, Output = PF>,
    {
        let sum = *x_2;
        let diff = *x_1 + *x_1 - *x_2;
        *x_1 = sum;
        *x_2 = diff;
    }
}

/// DIT (Decimation-In-Time) butterfly operation.
///
/// Used in the *input-ordering* variant of NTT/FFT.
/// This butterfly computes:
/// ```text
///   output_1 = (1 - twiddle) * x1 + twiddle * x2 = x1 + twiddle * (x2 - x1)
///   output_2 = (1 + twiddle) * x1 - twiddle * x2 = x1 - twiddle * (x2 - x1)
/// ```
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct DitEvalsButterfly<F>(pub F);

impl<F: Field> Butterfly<F> for DitEvalsButterfly<F> {
    #[inline]
    fn apply<PF>(&self, x_1: &mut PF, x_2: &mut PF)
    where
        PF: Copy + Mul<F, Output = PF> + Add<PF, Output = PF> + Sub<PF, Output = PF>,
    {
        let x_2_twiddle = (*x_2 - *x_1) * self.0;
        let sum = *x_1 + x_2_twiddle;
        let diff = *x_1 - x_2_twiddle;
        *x_1 = sum;
        *x_2 = diff;
    }
}
