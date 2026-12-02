use crate::LayoutError;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    mem::{ManuallyDrop, MaybeUninit},
};

use super::evals_dft::EvalsDft;
use crate::{
    merkle::Mmcs,
    whir::transcript::{CanObserve, FieldChallenger, GrindingChallenger},
};
use num_traits::cast::ToPrimitive;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::{
    compressed::{padding_row_to_base_vec, CompressedMatrix},
    dense::RowMajorMatrix,
    Dimensions, Matrix,
};
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;
use serde::{Deserialize, Serialize};

use crate::{
    utils::{
        eqpoly::EqPolynomial,
        field_conversion::{flatten_to_base, reconstitute_from_base},
    },
    whir::whir_types::{WhirError, WhirPcs},
};

/// One source column placement in a stacked WHIR commitment.
///
/// This is public so a device backend can construct the exact same stacked
/// matrix without materializing it on the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackedSource {
    pub matrix_idx: usize,
    pub base_col: usize,
    pub stacked_col: usize,
    pub slot: usize,
    pub selector_bits: usize,
}

/// Canonical layout shared by host and device WHIR commitment backends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackedBatchLayout {
    pub log_height: usize,
    pub width: usize,
    pub sources: Vec<StackedSource>,
}

#[derive(Debug, Clone, Copy)]
struct StackedCopyGroup {
    matrix_idx: usize,
    base_col: usize,
    stacked_col: usize,
    width: usize,
}

impl StackedBatchLayout {
    pub fn max_log_height(dimensions: &[Dimensions]) -> Result<usize, LayoutError> {
        dimensions
            .iter()
            .filter(|dim| dim.width > 0)
            .map(|dim| {
                if dim.height == 0 || !dim.height.is_power_of_two() {
                    Err(LayoutError)
                } else {
                    Ok(log2_strict_usize(dim.height))
                }
            })
            .try_fold(None, |max_height, log_height| {
                let log_height = log_height?;
                Ok(Some(max_height.map_or(log_height, |max: usize| max.max(log_height))))
            })?
            .ok_or(LayoutError)
    }

    pub fn from_dimensions(
        dimensions: &[Dimensions],
        log_height: usize,
        column_alignment: usize,
    ) -> Result<Self, LayoutError> {
        let mut sources = Vec::new();
        let width = Self::place_dimensions(dimensions, log_height, column_alignment, |source| {
            sources.push(source);
        })?;
        Ok(Self { log_height, width, sources })
    }

    /// Use the canonical allocator without materializing column descriptors.
    pub fn physical_width(
        dimensions: &[Dimensions],
        log_height: usize,
        column_alignment: usize,
    ) -> Result<usize, LayoutError> {
        Self::place_dimensions(dimensions, log_height, column_alignment, |_| {})
    }

    fn place_dimensions(
        dimensions: &[Dimensions],
        log_height: usize,
        column_alignment: usize,
        mut place: impl FnMut(StackedSource),
    ) -> Result<usize, LayoutError> {
        whir_verify::place_columns(
            dimensions.iter().map(|d| (d.width, d.height)),
            log_height,
            column_alignment,
            |column| {
                place(StackedSource {
                    matrix_idx: column.matrix_idx,
                    base_col: column.base_col,
                    stacked_col: column.stacked_col,
                    slot: column.slot,
                    selector_bits: column.selector_bits,
                })
            },
        )
    }

    pub fn from_matrices<F: Field>(
        matrices: &[&CompressedMatrix<F>],
        log_height: usize,
        column_alignment: usize,
    ) -> Result<Self, LayoutError> {
        let dimensions = matrices
            .iter()
            .map(|matrix| Dimensions { width: matrix.width(), height: matrix.height() })
            .collect::<Vec<_>>();
        Self::from_dimensions(&dimensions, log_height, column_alignment)
    }

    pub fn max_log_height_from_matrices<F: Field>(
        matrices: &[&CompressedMatrix<F>],
    ) -> Result<usize, LayoutError> {
        let dimensions = matrices
            .iter()
            .map(|matrix| Dimensions { width: matrix.width(), height: matrix.height() })
            .collect::<Vec<_>>();
        Self::max_log_height(&dimensions)
    }

    pub fn stacked_dimensions(&self, log_blowup: usize) -> [Dimensions; 1] {
        [Dimensions { width: self.width, height: (1usize << self.log_height) << log_blowup }]
    }
}

fn stacked_copy_groups_by_selector(
    layout: &StackedBatchLayout,
) -> Vec<HashMap<usize, Vec<StackedCopyGroup>>> {
    let mut groups_by_selector: Vec<HashMap<usize, Vec<StackedCopyGroup>>> =
        (0..=layout.log_height).map(|_| HashMap::new()).collect();

    for source in &layout.sources {
        let slot_groups = groups_by_selector[source.selector_bits].entry(source.slot).or_default();
        if let Some(group) = slot_groups.last_mut() {
            if group.matrix_idx == source.matrix_idx
                && group.base_col + group.width == source.base_col
                && group.stacked_col + group.width == source.stacked_col
            {
                group.width += 1;
                continue;
            }
        }
        slot_groups.push(StackedCopyGroup {
            matrix_idx: source.matrix_idx,
            base_col: source.base_col,
            stacked_col: source.stacked_col,
            width: 1,
        });
    }

    groups_by_selector
}

pub fn build_stacked_evaluations<F: Field>(
    matrices: &[&CompressedMatrix<F>],
    layout: &StackedBatchLayout,
) -> RowMajorMatrix<F> {
    let stack_height = 1usize << layout.log_height;
    let mut stacked_values = vec![F::zero(); stack_height * layout.width];

    fill_stacked_evaluations(matrices, layout, &mut stacked_values);
    RowMajorMatrix::new(stacked_values, layout.width)
}

/// Allocate the final codeword input once. Only the first table needs zero
/// initialization; the remaining tables are initialized by parallel copies.
/// Rate repetition is whole-table order, unlike compact constant extension.
pub(crate) fn encoding_buffer<F: Field>(
    one_copy: usize,
    repeat: usize,
    fill: impl FnOnce(&mut [F]),
) -> (Vec<F>, u128) {
    assert!(repeat > 0);
    let len = one_copy.checked_mul(repeat).expect("encoding size overflow");
    let mut values = Vec::<MaybeUninit<F>>::with_capacity(len);
    // Every bit pattern is valid for MaybeUninit; no F is read before a write.
    unsafe { values.set_len(len) };
    let (first, rest) = values.split_at_mut(one_copy);
    first.par_iter_mut().for_each(|v| {
        v.write(F::zero());
    });
    // All first-copy elements have just been initialized, and the borrow ends
    // before any immutable copy reader is created.
    let initialized =
        unsafe { std::slice::from_raw_parts_mut(first.as_mut_ptr().cast::<F>(), one_copy) };
    fill(initialized);
    let copy_start = super::profile::Timer::start();
    if one_copy != 0 {
        rest.par_chunks_mut(16384).enumerate().for_each(|(block, dst)| {
            let mut source = block * 16384 % one_copy;
            let mut written = 0;
            while written < dst.len() {
                let count = (one_copy - source).min(dst.len() - written);
                dst[written..written + count].copy_from_slice(&first[source..source + count]);
                written += count;
                source = 0;
            }
        });
    }
    let repeat_ms = copy_start.elapsed().as_millis();
    // Both disjoint regions are fully initialized. MaybeUninit<F> has F's
    // layout, and ownership of this sole allocation moves to the returned Vec.
    let mut values = ManuallyDrop::new(values);
    (
        unsafe { Vec::from_raw_parts(values.as_mut_ptr().cast::<F>(), len, values.capacity()) },
        repeat_ms,
    )
}

pub(crate) fn fill_stacked_evaluations<F: Field>(
    matrices: &[&CompressedMatrix<F>],
    layout: &StackedBatchLayout,
    stacked_values: &mut [F],
) {
    debug_assert_eq!(stacked_values.len(), (1 << layout.log_height) * layout.width);
    let groups_by_selector = stacked_copy_groups_by_selector(layout);
    let padding =
        matrices.iter().map(|m| padding_row_to_base_vec(&m.padding_row)).collect::<Vec<_>>();

    stacked_values.par_chunks_mut(layout.width).enumerate().for_each(|(stacked_row, out_row)| {
        for (selector_bits, groups_by_slot) in groups_by_selector.iter().enumerate() {
            let slot =
                if selector_bits == 0 { 0 } else { stacked_row & ((1usize << selector_bits) - 1) };
            let Some(groups) = groups_by_slot.get(&slot) else {
                continue;
            };
            let source_row = stacked_row >> selector_bits;
            for group in groups {
                let matrix = matrices[group.matrix_idx];
                let src_row = if matrix.is_padding_row(source_row) {
                    &padding[group.matrix_idx][..]
                } else {
                    let start = matrix.to_main_index(source_row) * matrix.width();
                    &matrix.main.values[start..start + matrix.width()]
                };
                out_row[group.stacked_col..group.stacked_col + group.width]
                    .copy_from_slice(&src_row[group.base_col..group.base_col + group.width]);
            }
        }
    });
}

#[derive(Clone)]
pub(crate) struct StackedBatchCoefficients<EF> {
    pub(crate) column_coeffs: Vec<EF>,
}

/// Return sorted distinct indices and each original query's slot.
pub fn unique_query_slots(indices: &[usize]) -> (Vec<usize>, Vec<u32>) {
    let mut unique = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let slots = indices.iter().map(|index| unique.binary_search(index).unwrap() as u32).collect();
    (unique, slots)
}

impl<F, InputMmcs, FriMmcs, EF, Challenger> WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger>
where
    F: TwoAdicField,
    InputMmcs: Mmcs<F> + Send + Sync,
    InputMmcs::ProverData<RowMajorMatrix<F>>: Sync,
    FriMmcs: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    Challenger:
        FieldChallenger<F> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = F>,
{
    /// Encode a polynomial (given as evaluations over the hypercube) into a Reed-Solomon codeword.
    ///
    /// Repeat for the blowup, use `dft_batch_by_evals_skip`, then bit-reverse the output.
    /// No input bit-reverse: compatible with little-endian (even/odd) folding.
    pub(crate) fn encode_to_codeword(
        &self,
        evals: &[EF],
        log_blowup: usize,
        dft: &EvalsDft<F>,
    ) -> Vec<EF> {
        let repeat_times = 1 << log_blowup;
        let orig_len = evals.len();
        let mut coeffs = Vec::with_capacity(orig_len * repeat_times);
        coeffs.extend_from_slice(evals);
        for _ in 1..repeat_times {
            coeffs.extend_from_within(0..orig_len);
        }

        let base_values: Vec<F> = unsafe { flatten_to_base(coeffs) };
        let dft_output = dft
            .dft_batch_by_evals_skip(RowMajorMatrix::new(base_values, EF::D), log_blowup)
            .to_row_major_matrix();
        unsafe { reconstitute_from_base(dft_output.values) }
    }

    /// Find a proof-of-work witness by trial using the given number of grinding bits.
    pub(crate) fn find_pow_witness(
        &self,
        challenger: &mut Challenger,
        grinding_bits: usize,
    ) -> Result<Vec<F>, WhirError<FriMmcs::Error>> {
        let order = F::order().to_u64().expect("F::order() should fit in u64");

        for i in 0..order {
            let nonce = F::from_canonical_u64(i);
            let mut trial = challenger.clone();
            trial.observe(nonce);
            if let Some(witness) = trial.try_grind(grinding_bits) {
                challenger.observe(nonce);
                challenger.observe(witness);
                assert_eq!(challenger.sample_bits(grinding_bits), 0);
                return Ok(vec![nonce, witness]);
            }
        }
        Err(WhirError::CannotFindPowWitness)
    }
}

// ── Stacking reduction helpers ──────────────────────────────────────────────
//
// These implement the Q_j coefficient polynomial construction for the stacking
// reduction sumcheck: T = Σ_{x ∈ {0,1}^L} Σ_c F_c(x) · Q_c(x).
//
/// The unfurled left table is retained for the final WHIR scalar. Sumcheck
/// borrows it and folds separate working tables; wide F is no longer needed.
pub(crate) struct StackedReduction<EF: Field> {
    pub left: RowMajorMatrix<EF>,
    pub right: RowMajorMatrix<EF>,
}

struct ReductionFactor<EF> {
    selector_bits: usize,
    slot: usize,
    aggregate: Option<usize>,
    // Physical columns for G, or compact residual columns for Q.
    coefficients: Vec<(usize, EF)>,
}

pub(crate) fn prepare_stacked_reduction_with_coefficients<EF: ExtensionField<F>, F: Field>(
    matrix: &RowMajorMatrix<F>,
    layout: &StackedBatchLayout,
    full_opening_point: &[EF],
    source_coeffs: &[EF],
) -> StackedReduction<EF> {
    assert_eq!(source_coeffs.len(), layout.sources.len());
    let mut groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (i, source) in layout.sources.iter().enumerate() {
        groups.entry((source.selector_bits, source.slot)).or_default().push(i);
    }
    let mut ranked = groups.iter().map(|(&key, sources)| (key, sources.len())).collect::<Vec<_>>();
    ranked.sort_unstable_by(|(left_key, left_count), (right_key, right_count)| {
        right_count.cmp(left_count).then_with(|| left_key.cmp(right_key))
    });
    let mut selected = BTreeSet::new();
    let mut best_selected = BTreeSet::new();
    let mut best_width = layout.width;
    for (key, _) in ranked {
        selected.insert(key);
        let mut residual_used = vec![false; layout.width];
        for source in &layout.sources {
            if !selected.contains(&(source.selector_bits, source.slot)) {
                residual_used[source.stacked_col] = true;
            }
        }
        let width = selected.len() + residual_used.into_iter().filter(|used| *used).count();
        if width < best_width {
            best_width = width;
            best_selected.clone_from(&selected);
        }
    }
    let mut residual_used = vec![false; layout.width];
    for source in &layout.sources {
        if !best_selected.contains(&(source.selector_bits, source.slot)) {
            residual_used[source.stacked_col] = true;
        }
    }
    let residual_columns = residual_used
        .iter()
        .enumerate()
        .filter_map(|(col, used)| used.then_some(col))
        .collect::<Vec<_>>();
    let mut compact_columns = vec![usize::MAX; layout.width];
    for (i, &col) in residual_columns.iter().enumerate() {
        compact_columns[col] = best_selected.len() + i;
    }
    let width = best_selected.len() + residual_columns.len();
    let mut factors = Vec::with_capacity(groups.len());
    let mut aggregate = 0;
    let mut prefixes = BTreeMap::new();
    for ((selector_bits, slot), indices) in groups {
        let selected = best_selected.contains(&(selector_bits, slot));
        let column = selected.then_some(aggregate);
        aggregate += usize::from(selected);
        let mut coefficients = BTreeMap::new();
        for i in indices {
            let physical = layout.sources[i].stacked_col;
            let col = if selected { physical } else { compact_columns[physical] };
            *coefficients.entry(col).or_insert(EF::zero()) += source_coeffs[i];
        }
        prefixes.entry(selector_bits).or_insert_with(|| {
            EqPolynomial::new(full_opening_point[..layout.log_height - selector_bits].to_vec())
                .evals()
        });
        factors.push(ReductionFactor {
            selector_bits,
            slot,
            aggregate: column,
            coefficients: coefficients.into_iter().collect(),
        });
    }
    debug_assert_eq!(matrix.height(), 1 << layout.log_height);
    debug_assert_eq!(matrix.width(), layout.width);
    let mut left = vec![EF::zero(); matrix.height() * width];
    let mut right = vec![EF::zero(); left.len()];
    let rows_per_block = (16384 / width).max(1);
    left.par_chunks_mut(rows_per_block * width)
        .zip(right.par_chunks_mut(rows_per_block * width))
        .enumerate()
        .for_each(|(block, (left, right))| {
            for (offset, (g_row, q_row)) in
                left.chunks_exact_mut(width).zip(right.chunks_exact_mut(width)).enumerate()
            {
                let row = block * rows_per_block + offset;
                let f_row = matrix.row_slice(row);
                for (i, &physical) in residual_columns.iter().enumerate() {
                    g_row[best_selected.len() + i] = EF::from_base(f_row[physical]);
                }
                for factor in &factors {
                    // G always reads complete physical columns, including other
                    // source slots. Slot-restricted G loses off-Boolean terms.
                    if let Some(col) = factor.aggregate {
                        for &(physical, coeff) in &factor.coefficients {
                            g_row[col] += coeff * f_row[physical];
                        }
                    }
                    if row & ((1 << factor.selector_bits) - 1) == factor.slot {
                        let phi = prefixes[&factor.selector_bits][row >> factor.selector_bits];
                        if let Some(col) = factor.aggregate {
                            q_row[col] = phi;
                        } else {
                            for &(col, coeff) in &factor.coefficients {
                                q_row[col] += coeff * phi;
                            }
                        }
                    }
                }
            }
        });
    StackedReduction {
        left: RowMajorMatrix::new(left, width),
        right: RowMajorMatrix::new(right, width),
    }
}

pub fn compute_q_with_coefficients<EF: Field>(
    layout: &StackedBatchLayout,
    full_opening_point: &[EF],
    u: &[EF],
    src_coeffs: &[EF],
) -> Vec<EF> {
    let l = layout.log_height;
    assert_eq!(src_coeffs.len(), layout.sources.len());
    let mut q_values = vec![EF::zero(); layout.width];

    let mut selector_cache: HashMap<(usize, usize), EF> = HashMap::new();
    let mut eq_prefix_cache: HashMap<usize, EF> = HashMap::new();

    for (src_idx, source) in layout.sources.iter().enumerate() {
        let b = source.selector_bits;

        let selector_val = *selector_cache.entry((b, source.slot)).or_insert_with(|| {
            if b == 0 {
                EF::one()
            } else {
                let start = l - b;
                (0..b)
                    .map(|i| {
                        let bit = (source.slot >> (b - 1 - i)) & 1;
                        if bit == 0 {
                            EF::one() - u[start + i]
                        } else {
                            u[start + i]
                        }
                    })
                    .product()
            }
        });

        let eq_prefix_val = *eq_prefix_cache.entry(b).or_insert_with(|| {
            let prefix_len = l - b;
            if prefix_len == 0 {
                EF::one()
            } else {
                EqPolynomial::new(full_opening_point[0..prefix_len].to_vec())
                    .evaluate(&u[0..prefix_len])
            }
        });

        q_values[source.stacked_col] += src_coeffs[src_idx] * selector_val * eq_prefix_val;
    }

    q_values
}

#[cfg(test)]
mod slot_allocator_tests {
    use super::*;

    // ── Reference implementation: the original per-pattern scan allocator ──
    // Kept verbatim so the bitmap allocator can be checked for exact output
    // equality (the layout defines the committed stacking, so any placement
    // drift would change commitments and break every frozen vk).

    #[derive(Debug, Clone, Copy)]
    struct SlotPattern {
        depth: usize,
        slot: usize,
    }

    impl SlotPattern {
        fn overlaps(self, other: Self) -> bool {
            if self.depth <= other.depth {
                let mask = (1usize << self.depth) - 1;
                (other.slot & mask) == self.slot
            } else {
                let mask = (1usize << other.depth) - 1;
                (self.slot & mask) == other.slot
            }
        }
    }

    #[derive(Debug, Clone, Default)]
    struct RefAllocator {
        allocations: Vec<SlotPattern>,
    }

    fn can_place_pattern(allocators: &[RefAllocator], col: usize, pattern: SlotPattern) -> bool {
        allocators.get(col).is_none_or(|allocator| {
            allocator.allocations.iter().all(|&existing| !existing.overlaps(pattern))
        })
    }

    fn reserve_pattern(allocators: &mut Vec<RefAllocator>, col: usize, pattern: SlotPattern) {
        while allocators.len() <= col {
            allocators.push(RefAllocator::default());
        }
        allocators[col].allocations.push(pattern);
    }

    fn ref_place_column(
        allocators: &mut Vec<RefAllocator>,
        selector_bits: usize,
    ) -> Option<(usize, usize)> {
        let num_slots = 1usize.checked_shl(selector_bits as u32)?;
        let max_col = allocators.len();
        for col in 0..=max_col {
            for slot in 0..num_slots {
                let pattern = SlotPattern { depth: selector_bits, slot };
                if can_place_pattern(allocators, col, pattern) {
                    reserve_pattern(allocators, col, pattern);
                    return Some((col, slot));
                }
            }
        }
        None
    }

    fn ref_place_column_group(
        allocators: &mut Vec<RefAllocator>,
        width: usize,
        selector_bits: usize,
        column_alignment: usize,
    ) -> Option<(usize, usize)> {
        let num_slots = 1usize.checked_shl(selector_bits as u32)?;
        let max_start = allocators.len() + column_alignment.saturating_sub(1);
        for start_col in 0..=max_start {
            if start_col % column_alignment != 0 {
                continue;
            }
            for slot in 0..num_slots {
                let pattern = SlotPattern { depth: selector_bits, slot };
                if (0..width).all(|off| can_place_pattern(allocators, start_col + off, pattern)) {
                    for col in start_col..start_col + width {
                        reserve_pattern(allocators, col, pattern);
                    }
                    return Some((start_col, slot));
                }
            }
        }
        None
    }

    fn ref_from_dimensions(
        dimensions: &[Dimensions],
        log_height: usize,
        column_alignment: usize,
    ) -> Result<StackedBatchLayout, LayoutError> {
        let column_alignment = column_alignment.max(1);
        let mut items = Vec::new();
        for (matrix_idx, dim) in dimensions.iter().enumerate() {
            if dim.width == 0 {
                continue;
            }
            if dim.height == 0 || !dim.height.is_power_of_two() {
                return Err(LayoutError);
            }
            let log_matrix_height = log2_strict_usize(dim.height);
            if log_matrix_height > log_height {
                return Err(LayoutError);
            }
            let selector_bits = log_height - log_matrix_height;
            let mut base_col = 0;
            while base_col < dim.width {
                let remaining = dim.width - base_col;
                let group_width = if column_alignment > 1 && remaining >= column_alignment {
                    column_alignment
                } else {
                    1
                };
                items.push((selector_bits, matrix_idx, base_col, group_width));
                base_col += group_width;
            }
        }
        items.sort_by_key(|&(selector_bits, matrix_idx, base_col, _)| {
            (selector_bits, matrix_idx, base_col)
        });

        let mut allocators: Vec<RefAllocator> = Vec::new();
        let mut sources = Vec::new();
        for (selector_bits, matrix_idx, base_col, group_width) in items {
            if group_width == 1 {
                let (stacked_col, slot) =
                    ref_place_column(&mut allocators, selector_bits).ok_or(LayoutError)?;
                sources.push(StackedSource {
                    matrix_idx,
                    base_col,
                    stacked_col,
                    slot,
                    selector_bits,
                });
            } else {
                let (start_col, slot) = ref_place_column_group(
                    &mut allocators,
                    group_width,
                    selector_bits,
                    column_alignment,
                )
                .ok_or(LayoutError)?;
                for offset in 0..group_width {
                    sources.push(StackedSource {
                        matrix_idx,
                        base_col: base_col + offset,
                        stacked_col: start_col + offset,
                        slot,
                        selector_bits,
                    });
                }
            }
        }
        if sources.is_empty() {
            return Err(LayoutError);
        }
        Ok(StackedBatchLayout { log_height, width: allocators.len(), sources })
    }

    // Simple deterministic LCG so the sweep is reproducible without a rand dep.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    #[test]
    fn bitmap_allocator_matches_reference() {
        let mut rng = Lcg(0x5eed_1234_5678_9abc);
        for case in 0..200 {
            let log_height = 1 + (rng.below(10) as usize); // 1..=10
            let num_matrices = 1 + rng.below(12) as usize;
            let dims: Vec<Dimensions> = (0..num_matrices)
                .map(|_| {
                    let h_log = rng.below(log_height as u64 + 1) as usize;
                    Dimensions {
                        width: rng.below(40) as usize, // width 0 allowed: skipped path
                        height: 1usize << h_log,
                    }
                })
                .collect();
            for alignment in [1usize, 2, 5] {
                let fast = StackedBatchLayout::from_dimensions(&dims, log_height, alignment);
                let reference = ref_from_dimensions(&dims, log_height, alignment);
                match (&fast, &reference) {
                    (Ok(a), Ok(b)) => assert_eq!(
                        a, b,
                        "layout mismatch: case={case} alignment={alignment} \
                         log_height={log_height} dims={dims:?}"
                    ),
                    (Err(LayoutError), Err(LayoutError)) => {}
                    _ => panic!(
                        "ok/err mismatch: case={case} alignment={alignment} \
                         log_height={log_height} dims={dims:?} fast_ok={} ref_ok={}",
                        fast.is_ok(),
                        reference.is_ok()
                    ),
                }
            }
        }
    }

    #[test]
    fn bitmap_allocator_matches_reference_deep_selectors() {
        // Deep selector regime: tiny matrices stacked very high (the root
        // case that made the O(cols·slots·allocs) reference explode).
        let dims = [
            Dimensions { width: 7, height: 1 << 12 },
            Dimensions { width: 23, height: 1 << 8 },
            Dimensions { width: 3, height: 1 << 2 },
            Dimensions { width: 11, height: 1 },
            Dimensions { width: 5, height: 1 << 5 },
            Dimensions { width: 40, height: 1 << 12 },
        ];
        for alignment in [1usize, 5] {
            let fast = StackedBatchLayout::from_dimensions(&dims, 12, alignment).unwrap();
            let reference = ref_from_dimensions(&dims, 12, alignment).unwrap();
            assert_eq!(fast, reference, "alignment={alignment}");
        }
    }
}

// Check that dt-p3-matrix padding-preserving flattening matches decompression
// followed by flattening, as required by WHIR trace commitments.
#[cfg(test)]
mod compressed_flatten_tests {
    use crate::koalabear::KoalaBear;
    use p3_field::{
        extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField,
    };
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::RowMajorMatrix,
        Matrix,
    };

    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;

    fn ef(i: u32) -> EF {
        EF::from_base_slice(&[
            F::from_canonical_u32(i),
            F::from_canonical_u32(i.wrapping_mul(7).wrapping_add(3)),
            F::from_canonical_u32(i.wrapping_mul(13).wrapping_add(11)),
            F::from_canonical_u32(i.wrapping_mul(31).wrapping_add(1)),
            F::from_canonical_u32(i.wrapping_mul(43).wrapping_add(5)),
        ])
    }

    #[test]
    fn compressed_flatten_to_base_matches_decompress_detour() {
        let width = 3;
        for (stored_rows, total_height, padding_row) in [
            (5usize, 8usize, PaddingRow::General(vec![ef(100), ef(200), ef(300)])),
            (3, 8, PaddingRow::Zero { width: 3 }),
            (6, 16, PaddingRow::Constant { value: ef(42), width: 3 }),
            (4, 4, PaddingRow::None),
        ] {
            let main_values: Vec<EF> = (0..stored_rows * width).map(|i| ef(i as u32 + 1)).collect();
            let main = RowMajorMatrix::new(main_values, width);
            let compressed: CompressedMatrix<EF, EF> =
                CompressedMatrix::new(main, padding_row.clone(), total_height);

            let fast: CompressedMatrix<F, F> = compressed.flatten_to_base::<F>();
            let detour: CompressedMatrix<F, F> = CompressedMatrix::from_full_matrix_no_padding(
                compressed.decompress().flatten_to_base(),
            );

            assert_eq!(fast.width(), detour.width(), "width: {padding_row:?}");
            assert_eq!(fast.total_height, detour.total_height, "height: {padding_row:?}");
            assert_eq!(
                fast.decompress().values,
                detour.decompress().values,
                "decompressed content: {padding_row:?}"
            );
            // The fast path must actually keep the padding compressed.
            assert_eq!(fast.main.height(), stored_rows.min(total_height));
        }
    }
}
