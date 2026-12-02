//! Compact Core prefix layout, claim reduction, constant lift and homogeneous opening.
use crate::LayoutError;

use std::collections::BTreeMap;

use crate::whir::transcript::FieldChallenger;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::compressed::{padding_row_to_base_vec, CompressedMatrix};
#[cfg(test)]
use p3_matrix::Matrix;
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Physical mixed-tree layout, shared by the exact reader and cost model.
pub struct MixedTree {
    pub depth: usize,
    widths: BTreeMap<usize, usize>,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct MerkleWork {
    pub leaf_blocks: usize,
    pub leaf_units: usize,
    pub nodes: usize,
    pub fields: usize,
}
impl MixedTree {
    pub fn new(dims: &[p3_matrix::Dimensions]) -> Result<Self, &'static str> {
        let mut widths = BTreeMap::<usize, usize>::new();
        for d in dims {
            if !d.height.is_power_of_two() || d.width == 0 {
                return Err("mixed Merkle dimensions");
            }
            let width = widths.entry(d.height.ilog2() as usize).or_default();
            *width = width.checked_add(d.width).ok_or("mixed Merkle width")?;
        }
        let depth = *widths.last_key_value().ok_or("empty mixed Merkle layout")?.0;
        Ok(Self { depth, widths })
    }
    pub fn work(&self, rows: impl Fn(usize) -> usize) -> Result<MerkleWork, &'static str> {
        let mut work = MerkleWork::default();
        let add = |total: &mut usize, rows: usize, width: usize| {
            *total = rows
                .checked_mul(width)
                .and_then(|n| total.checked_add(n))
                .ok_or("mixed Merkle extent")?;
            Ok::<(), &'static str>(())
        };
        for (&h, &width) in &self.widths {
            let n = rows(h);
            add(&mut work.leaf_units, n, 1)?;
            add(&mut work.leaf_blocks, n, width.div_ceil(16))?;
            add(&mut work.fields, n, width)?;
        }
        for h in 0..self.depth {
            add(&mut work.nodes, rows(h), 1 + usize::from(self.widths.contains_key(&h)))?;
        }
        Ok(work)
    }
    pub fn forecast(&self, queries: usize) -> Result<MerkleWork, &'static str> {
        self.work(|h| Self::forecast_rows(h, queries))
    }
    pub fn forecast_rows(height: usize, queries: usize) -> usize {
        let n = (1usize << height) as f64;
        (n * (1.0 - (1.0 - 1.0 / n).powi(queries as i32))).ceil() as usize
    }
    /// Canonical LE32 byte width and multiplicity, independent of hash choice.
    pub fn leaf_geometry<'a>(
        &'a self,
        rows: impl Fn(usize) -> usize + 'a,
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        self.widths.iter().map(move |(&height, &width)| (4 * width, rows(height)))
    }
}

pub const CORE_PREFIX_BITS: usize = 3;
pub const CORE_LANES: usize = 1 << CORE_PREFIX_BITS;
pub const CORE_PHYSICAL_LOG_HEIGHT: usize = 22;
pub const CORE_SOURCE_LOG_HEIGHT: usize = 23;
pub const CORE_MAX_FOLD_BITS: usize = 3;
pub const CORE_TERMINAL_BITS: usize = 6;
pub const COMPACT_BATCH_EQ_HALF_BITS: usize = 8;
pub const COMPACT_BATCH_EQ_BITS: usize = 2 * COMPACT_BATCH_EQ_HALF_BITS;
pub const COMPACT_BATCH_EQ_HALF_SIZE: usize = 1 << COMPACT_BATCH_EQ_HALF_BITS;
pub const COMPACT_BATCH_BLOCKS: usize = 1 << COMPACT_BATCH_EQ_BITS;
pub const MAX_TAIL_BITS: usize = 5;

/// Compact charges the largest folding search at the maximum committed height.
/// The Johnson term shrinks at shorter lengths, which can use less grinding.
pub fn compact_folding_pow_bits(max_bits: usize, remaining: usize) -> usize {
    if max_bits == 0 {
        return 0;
    }
    max_bits.saturating_sub(CORE_PHYSICAL_LOG_HEIGHT.saturating_sub(remaining) / 2).max(1)
}

/// Immutable compact mapping selected by the trusted protocol class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactGeometry {
    prefix_bits: usize,
    source_log_height: usize,
}
impl CompactGeometry {
    pub const CORE: Self = Self { prefix_bits: 3, source_log_height: 23 };
    pub const RECURSIVE: Self = Self { prefix_bits: 5, source_log_height: 22 };
    pub const APEX: Self = Self::RECURSIVE;
    pub const BUNDLE: Self = Self { prefix_bits: 5, source_log_height: 18 };
    pub const fn prefix_bits(self) -> usize {
        self.prefix_bits
    }
    pub const fn lanes(self) -> usize {
        1 << self.prefix_bits
    }
    pub const fn source_log_height(self) -> usize {
        self.source_log_height
    }
    pub const fn physical_log_height(self) -> usize {
        CORE_PHYSICAL_LOG_HEIGHT
    }
    pub const fn row_bits(self) -> usize {
        self.physical_log_height() - self.prefix_bits
    }
}
impl Default for CompactGeometry {
    fn default() -> Self {
        Self::CORE
    }
}

use super::{
    mlpcs::{ColumnEncoding, MlOpeningContext},
    whir_types::{CoefficientsByHeight, WhirPairedPreparation, WhirVerifiedBlock},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PairedBatchKind {
    Preprocessed,
    Main,
    P,
}

// Up to 31 member readers, one join and one common deterministic Prep root.
pub const MAX_COMPACT_PREP_ROOTS: usize = 48;
pub const MAX_COMPACT_MAIN_ROOTS: usize = 8;

impl PairedBatchKind {
    pub const fn encoding(self) -> ColumnEncoding {
        match self {
            Self::P => ColumnEncoding::ExtensionCoefficients,
            _ => ColumnEncoding::Base,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedSourceSpan {
    pub source: usize,
    pub start: usize,
    pub width: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedPool {
    pub original_log_height: usize,
    pub prefix_log_height: usize,
    pub tail_log_height: usize,
    pub physical_log_height: usize,
    pub identity: usize,
    pub logical_width: usize,
    pub blocks: usize,
    pub spans: Vec<PairedSourceSpan>,
}

/// No activity or challenge belongs in the committed layout. Private fields
/// prevent callers from changing the mapping after validation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedBatchLayout {
    kind: PairedBatchKind,
    geometry: CompactGeometry,
    sources: Vec<(usize, usize)>, // stored width, padded height in original order
    pools: Vec<PairedPool>,
}

impl PairedBatchLayout {
    pub fn owned_bytes(&self) -> usize {
        self.sources.capacity() * std::mem::size_of::<(usize, usize)>()
            + self.pools.capacity() * std::mem::size_of::<PairedPool>()
            + self
                .pools
                .iter()
                .map(|pool| pool.spans.capacity() * std::mem::size_of::<PairedSourceSpan>())
                .sum::<usize>()
    }

    pub fn preparation_rows(&self) -> usize {
        let phases = if self.geometry.prefix_bits() == 5 { 5 } else { 1 };
        phases * self.pools.iter().map(|pool| pool.blocks).sum::<usize>()
    }

    pub fn new(
        kind: PairedBatchKind,
        dimensions: &[p3_matrix::Dimensions],
    ) -> Result<Self, LayoutError> {
        Self::with_cap(kind, dimensions, CORE_PHYSICAL_LOG_HEIGHT)
    }

    pub fn with_geometry(
        kind: PairedBatchKind,
        dimensions: &[p3_matrix::Dimensions],
        geometry: CompactGeometry,
    ) -> Result<Self, LayoutError> {
        Self::with_geometry_and_cap(kind, dimensions, geometry, geometry.physical_log_height())
    }

    // A small cap lets independent tests exercise row-tail normalization.
    pub(crate) fn with_cap(
        kind: PairedBatchKind,
        dimensions: &[p3_matrix::Dimensions],
        cap: usize,
    ) -> Result<Self, LayoutError> {
        Self::with_geometry_and_cap(kind, dimensions, CompactGeometry::CORE, cap)
    }

    fn with_geometry_and_cap(
        kind: PairedBatchKind,
        dimensions: &[p3_matrix::Dimensions],
        geometry: CompactGeometry,
        cap: usize,
    ) -> Result<Self, LayoutError> {
        if !matches!(
            geometry,
            CompactGeometry::CORE | CompactGeometry::RECURSIVE | CompactGeometry::BUNDLE
        ) || cap < geometry.prefix_bits()
            || cap > geometry.physical_log_height()
        {
            return Err(LayoutError);
        }
        let e = if kind == PairedBatchKind::P { 5 } else { 1 };
        let mut pools: Vec<PairedPool> = Vec::new();
        for (source, dim) in dimensions.iter().enumerate() {
            if dim.width % e != 0
                || !dim.height.is_power_of_two()
                || dim.height.ilog2() as usize > geometry.source_log_height()
            {
                return Err(LayoutError);
            }
            let width = dim.width / e;
            if width == 0 {
                continue;
            }
            let h = dim.height.ilog2() as usize;
            let pool_idx = if kind == PairedBatchKind::Preprocessed {
                None
            } else {
                pools.iter().position(|pool| pool.original_log_height == h)
            };
            let pool_idx = pool_idx.unwrap_or_else(|| {
                let d = h.min(cap - geometry.prefix_bits());
                pools.push(PairedPool {
                    original_log_height: h,
                    prefix_log_height: d,
                    tail_log_height: h - d,
                    physical_log_height: d + geometry.prefix_bits(),
                    identity: if kind == PairedBatchKind::Preprocessed { source } else { h },
                    logical_width: 0,
                    blocks: 0,
                    spans: Vec::new(),
                });
                pools.len() - 1
            });
            let pool = &mut pools[pool_idx];
            pool.spans.push(PairedSourceSpan { source, start: pool.logical_width, width });
            pool.logical_width = pool.logical_width.checked_add(width).ok_or(LayoutError)?;
            pool.blocks =
                pool.logical_width.checked_add(geometry.lanes() - 1).ok_or(LayoutError)?
                    / geometry.lanes();
            pool.blocks
                .checked_mul(1 << pool.tail_log_height)
                .and_then(|v| v.checked_mul(e))
                .and_then(|v| v.checked_mul(1 << pool.physical_log_height))
                .and_then(|v| v.checked_mul(4))
                .ok_or(LayoutError)?;
        }
        pools.sort_by_key(|pool| {
            (
                std::cmp::Reverse(pool.physical_log_height),
                std::cmp::Reverse(pool.original_log_height),
                pool.identity,
            )
        });
        Ok(Self {
            kind,
            geometry,
            sources: dimensions.iter().map(|dim| (dim.width, dim.height)).collect(),
            pools,
        })
    }
    pub const fn kind(&self) -> PairedBatchKind {
        self.kind
    }
    pub const fn geometry(&self) -> CompactGeometry {
        self.geometry
    }
    pub fn pools(&self) -> &[PairedPool] {
        &self.pools
    }
    pub fn source_dimensions(&self) -> Vec<p3_matrix::Dimensions> {
        self.sources
            .iter()
            .map(|&(width, height)| p3_matrix::Dimensions { width, height })
            .collect()
    }
    pub fn physical_dimensions(&self) -> Vec<p3_matrix::Dimensions> {
        let e = if self.kind == PairedBatchKind::P { 5 } else { 1 };
        self.pools
            .iter()
            .map(|pool| p3_matrix::Dimensions {
                width: pool.blocks * (1 << pool.tail_log_height) * e,
                height: 1 << pool.physical_log_height,
            })
            .collect()
    }
    pub(crate) fn source_column(&self, pool: &PairedPool, column: usize) -> Option<(usize, usize)> {
        pool.spans
            .iter()
            .find(|span| column >= span.start && column - span.start < span.width)
            .map(|span| (span.source, column - span.start))
    }
    pub(crate) fn validate_sources<F: TwoAdicField>(
        &self,
        matrices: &[std::sync::Arc<CompressedMatrix<F>>],
    ) -> bool {
        matrices.len() == self.sources.len()
            && matrices.iter().zip(&self.sources).all(|(matrix, &(width, height))| {
                matrix.width() == width && matrix.height() == height
            })
    }
    /// Fill the encoder-owned buffer directly, preserving compressed padding.
    pub(crate) fn encoder_buffer<F: TwoAdicField>(
        &self,
        pool_idx: usize,
        matrices: &[&CompressedMatrix<F>],
        repeat: usize,
    ) -> (p3_matrix::dense::RowMajorMatrix<F>, u128) {
        let pool = &self.pools[pool_idx];
        let e = if self.kind == PairedBatchKind::P { 5 } else { 1 };
        let lanes = 1 << pool.tail_log_height;
        let prefix_lanes = self.geometry.lanes();
        let width = pool.blocks * lanes * e;
        let one_copy = (1 << pool.physical_log_height) * width;
        // Padding descriptors survive key serialization; the dependency's row
        // cache does not. Only materialize one row, never a full source matrix.
        let sources = pool
            .spans
            .iter()
            .map(|span| {
                let source = matrices[span.source];
                (span, source, padding_row_to_base_vec(&source.padding_row))
            })
            .collect::<Vec<_>>();
        // A single wide pool must expose parallel work too. Each task owns
        // complete output rows, targeting 64 KiB blocks without splitting P lanes.
        let rows_per_block = (16384 / width).max(1);
        let (values, repeat_ms) = super::whir_helpers::encoding_buffer(one_copy, repeat, |first| {
            first.par_chunks_mut(rows_per_block * width).enumerate().for_each(|(block, output)| {
                for (offset, dst) in output.chunks_exact_mut(width).enumerate() {
                    let row_index = block * rows_per_block + offset;
                    let b = row_index >> pool.prefix_log_height;
                    let x = row_index & ((1 << pool.prefix_log_height) - 1);
                    for u in 0..lanes {
                        let r = (x << pool.tail_log_height) | u;
                        for (span, source, padding) in &sources {
                            let row = if source.is_padding_row(r) {
                                &padding[..]
                            } else {
                                let start = source.to_main_index(r) * source.width();
                                &source.main.values[start..start + source.width()]
                            };
                            // Global lane identity preserves blocks across source boundaries.
                            let first =
                                (b + prefix_lanes - span.start % prefix_lanes) % prefix_lanes;
                            for column in (first..span.width).step_by(prefix_lanes) {
                                let start = ((span.start + column) / prefix_lanes * lanes + u) * e;
                                dst[start..start + e]
                                    .copy_from_slice(&row[column * e..(column + 1) * e]);
                            }
                        }
                    }
                }
            });
        });
        (p3_matrix::dense::RowMajorMatrix::new(values, width), repeat_ms)
    }
}

/// Offsets in base-field transcript events, relative to the end of AIR events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedTranscriptLayout {
    pub claim_count: usize,
    pub rho_offset: usize,
    pub batch_offset: usize,
    pub pow_offset: usize,
    pub end_offset: usize,
}
impl PairedTranscriptLayout {
    pub fn new(claim_count: usize) -> Result<Self, LayoutError> {
        Self::with_geometry(claim_count, CompactGeometry::CORE)
    }
    pub fn with_geometry(
        claim_count: usize,
        geometry: CompactGeometry,
    ) -> Result<Self, LayoutError> {
        let pow_offset = claim_count.checked_mul(5).ok_or(LayoutError)?;
        let rho_offset = pow_offset.checked_add(3).ok_or(LayoutError)?;
        let batch_offset = rho_offset.checked_add(5 * geometry.prefix_bits()).ok_or(LayoutError)?;
        let end_offset = batch_offset.checked_add(5 * COMPACT_BATCH_EQ_BITS).ok_or(LayoutError)?;
        Ok(Self { claim_count, rho_offset, batch_offset, pow_offset, end_offset })
    }
}

/// Base-field event positions for the compact Core PCS segment. Original AIR
/// events are outside this segment. Commitments use the existing 19-field
/// framing; every quadratic round observes three Ext5 coefficients and samples
/// one Ext5 challenge. Both terminal consumers address `terminal_offset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactTranscriptLayout {
    pub preparation: PairedTranscriptLayout,
    pub roots: Vec<CompactRootEvent>,
    pub rounds: Vec<CompactRoundEvent>,
    pub terminal_offset: usize,
    pub terminal_len: usize,
    pub query_pow_offset: usize,
    pub queries_offset: usize,
    pub end_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactRootEvent {
    pub offset: usize,
    pub first_round: usize,
    pub folding_bits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactRoundEvent {
    pub coefficients_offset: usize,
    pub challenge_offset: usize,
    pub pow_offset: Option<usize>,
}

impl CompactTranscriptLayout {
    pub fn with_geometry(
        claim_count: usize,
        physical_height: usize,
        queries: usize,
        geometry: CompactGeometry,
        folding_pow: bool,
    ) -> Result<Self, LayoutError> {
        if !(geometry.prefix_bits()..=geometry.physical_log_height()).contains(&physical_height) {
            return Err(LayoutError);
        }
        let preparation = PairedTranscriptLayout::with_geometry(claim_count, geometry)?;
        let mut cursor = preparation.end_offset;
        let mut roots = Vec::new();
        let mut rounds = Vec::with_capacity(physical_height);
        for group in compact_commit_schedule(physical_height) {
            roots.push(CompactRootEvent {
                offset: cursor,
                first_round: physical_height - group.start_round,
                folding_bits: group.log_folding,
            });
            cursor = cursor.checked_add(19).ok_or(LayoutError)?;
            for _ in 0..group.log_folding {
                let after_coefficients = cursor.checked_add(15).ok_or(LayoutError)?;
                rounds.push(CompactRoundEvent {
                    coefficients_offset: cursor,
                    challenge_offset: after_coefficients
                        .checked_add(3 * usize::from(folding_pow))
                        .ok_or(LayoutError)?,
                    pow_offset: folding_pow.then_some(after_coefficients),
                });
                cursor =
                    cursor.checked_add(20 + 3 * usize::from(folding_pow)).ok_or(LayoutError)?;
            }
        }
        let terminal_offset = cursor;
        let terminal_bits = physical_height.min(CORE_TERMINAL_BITS);
        let terminal_len = 1 << terminal_bits;
        cursor = cursor.checked_add(terminal_len * 5).ok_or(LayoutError)?;
        for _ in 0..terminal_bits {
            rounds.push(CompactRoundEvent {
                coefficients_offset: cursor,
                challenge_offset: cursor.checked_add(15).ok_or(LayoutError)?,
                pow_offset: None,
            });
            cursor = cursor.checked_add(20).ok_or(LayoutError)?;
        }
        let query_pow_offset = cursor;
        let queries_offset = cursor.checked_add(3).ok_or(LayoutError)?;
        let end_offset = queries_offset.checked_add(queries).ok_or(LayoutError)?;
        Ok(Self {
            preparation,
            roots,
            rounds,
            terminal_offset,
            terminal_len,
            query_pow_offset,
            queries_offset,
            end_offset,
        })
    }
}

/// Internal output: arbitrary externally supplied weights never enter verification.
pub(crate) struct WeightedStatement<EF> {
    pub point: Vec<EF>,
    pub claims: BTreeMap<usize, EF>,
    pub coefficients: CoefficientsByHeight<EF>,
    pub encodings: Vec<ColumnEncoding>,
    pub preparation: Option<WhirPairedPreparation<EF>>,
}

/// Immutable arithmetic needed by a device Compact opening. Challenges belong
/// to its protocol driver; native and recording preparation share the same
/// reduction below. No recording witness or challenger is retained here.
pub struct PairedWeights<EF> {
    pub point: Vec<EF>,
    pub claims: BTreeMap<usize, EF>,
    pub coefficients: CoefficientsByHeight<EF>,
    pub encodings: Vec<ColumnEncoding>,
}

/// First sample is the high bit of the global block ordinal.
pub fn compact_batch_eq_halves<F: Field>(point: &[F]) -> [Vec<F>; 2] {
    assert_eq!(point.len(), COMPACT_BATCH_EQ_BITS);
    let (hi, lo) = point.split_at(COMPACT_BATCH_EQ_HALF_BITS);
    [EqPolynomial::new(hi.to_vec()).evals(), EqPolynomial::new(lo.to_vec()).evals()]
}

pub fn paired_weights<F, EF>(
    context: &MlOpeningContext,
    dimensions: &[Vec<p3_matrix::Dimensions>],
    point: &[EF],
    values: &[Vec<Vec<EF>>],
    rho: &[EF],
    batch_point: &[EF],
) -> Result<PairedWeights<EF>, LayoutError>
where
    F: TwoAdicField,
    EF: TwoAdicField + ExtensionField<F>,
{
    let statement = prepare_paired_with::<F, EF>(
        context,
        dimensions,
        point,
        values,
        |_| Ok((rho.to_vec(), batch_point.to_vec())),
        false,
    )?;
    Ok(PairedWeights {
        point: statement.point,
        claims: statement.claims,
        coefficients: statement.coefficients,
        encodings: statement.encodings,
    })
}

/// Recording changes only the returned arithmetic facts, never the challenger.
/// The prover skips them; verification retains them and moves q into its trace.
pub(crate) fn prepare_paired<F, EF, C>(
    context: &MlOpeningContext,
    dimensions: &[Vec<p3_matrix::Dimensions>],
    point: &[EF],
    values: &[Vec<Vec<EF>>],
    challenger: &mut C,
    before_sampling: impl FnOnce(&mut C) -> Result<(), LayoutError>,
    record_details: bool,
) -> Result<WeightedStatement<EF>, LayoutError>
where
    F: TwoAdicField,
    EF: TwoAdicField + ExtensionField<F>,
    C: FieldChallenger<F>,
{
    prepare_paired_with::<F, EF>(
        context,
        dimensions,
        point,
        values,
        |claims| {
            for batch in claims {
                for source in batch {
                    for &value in source {
                        challenger.observe_ext_element(value);
                    }
                }
            }
            let layouts = &context.layouts;
            before_sampling(challenger)?;
            let rho = (0..layouts[0].geometry.prefix_bits())
                .map(|_| challenger.sample_ext_element::<EF>())
                .collect();
            let batch_point =
                (0..COMPACT_BATCH_EQ_BITS).map(|_| challenger.sample_ext_element::<EF>()).collect();
            Ok((rho, batch_point))
        },
        record_details,
    )
}

/// Production recursion witness construction shares the native preparation
/// owner. Challenges are read from captured events; the Bridge still constrains
/// every resulting claim, coefficient, address and point.
pub fn paired_preparation_witness<F, EF>(
    context: &MlOpeningContext,
    dimensions: &[Vec<p3_matrix::Dimensions>],
    point: &[EF],
    values: &[Vec<Vec<EF>>],
    rho: impl AsRef<[EF]>,
    batch_point: impl AsRef<[EF]>,
) -> Result<WhirPairedPreparation<EF>, LayoutError>
where
    F: TwoAdicField,
    EF: TwoAdicField + ExtensionField<F>,
{
    let mut statement = prepare_paired_with::<F, EF>(
        context,
        dimensions,
        point,
        values,
        |_| Ok((rho.as_ref().to_vec(), batch_point.as_ref().to_vec())),
        true,
    )?;
    let mut preparation = statement.preparation.take().ok_or(LayoutError)?;
    preparation.coefficients = statement.coefficients;
    Ok(preparation)
}

fn prepare_paired_with<F, EF>(
    context: &MlOpeningContext,
    dimensions: &[Vec<p3_matrix::Dimensions>],
    point: &[EF],
    values: &[Vec<Vec<EF>>],
    sample: impl FnOnce(&[Vec<Vec<EF>>]) -> Result<(Vec<EF>, Vec<EF>), LayoutError>,
    record_details: bool,
) -> Result<WeightedStatement<EF>, LayoutError>
where
    F: TwoAdicField,
    EF: TwoAdicField + ExtensionField<F>,
{
    let MlOpeningContext { layouts, active_sources } = context;
    if EF::D != 5
        || layouts.len() != dimensions.len()
        || layouts.len() != values.len()
        || layouts.len() != active_sources.len()
        || layouts.is_empty()
        || point.len() > layouts.first().map(|l| l.geometry.source_log_height()).unwrap_or(0)
    {
        return Err(LayoutError);
    }
    let geometry = layouts[0].geometry;
    let mut maps = Vec::new();
    let mut max_d = None;
    let mut previous_kind = None;
    let mut prep_roots = 0;
    let mut main_roots = 0;
    for (batch, layout) in layouts.iter().enumerate() {
        let kind = layout.kind;
        if kind == PairedBatchKind::Preprocessed {
            prep_roots += 1;
        }
        if kind == PairedBatchKind::Main {
            main_roots += 1;
        }
        // Slots are the caller's authenticated root directory. Kind only
        // orders the encodings; repeated Prep slots keep separate matrices,
        // active claims and original query authentication.
        if prep_roots > MAX_COMPACT_PREP_ROOTS
            || main_roots > MAX_COMPACT_MAIN_ROOTS
            || previous_kind.is_some_and(|previous: PairedBatchKind| {
                previous as usize > kind as usize
                    || previous == kind
                        && !matches!(kind, PairedBatchKind::Preprocessed | PairedBatchKind::Main)
            })
            || layout.source_dimensions() != dimensions[batch]
            || layout.pools.is_empty()
        {
            return Err(LayoutError);
        }
        previous_kind = Some(kind);
        // Reconstruct to reject noncanonical deserialized layouts at admission.
        if layout.geometry != geometry
            || PairedBatchLayout::with_geometry(layout.kind, &dimensions[batch], geometry)?
                != *layout
        {
            return Err(LayoutError);
        }
        let active = &active_sources[batch];
        if active.len() != values[batch].len() || active.windows(2).any(|w| w[0] >= w[1]) {
            return Err(LayoutError);
        }
        if layout.kind != PairedBatchKind::Preprocessed
            && *active
                != (0..layout.sources.len())
                    .filter(|&source| layout.sources[source].0 != 0)
                    .collect::<Vec<_>>()
        {
            return Err(LayoutError);
        }
        let mut map = vec![None; layout.sources.len()];
        let e = if layout.kind == PairedBatchKind::P { 5 } else { 1 };
        for (&source, claims) in active.iter().zip(&values[batch]) {
            let &(width, height) = layout.sources.get(source).ok_or(LayoutError)?;
            if width == 0 || claims.len() != width / e || height.ilog2() as usize > point.len() {
                return Err(LayoutError);
            }
            map[source] = Some(claims);
        }
        for pool in &layout.pools {
            max_d = Some(max_d.unwrap_or(0).max(pool.prefix_log_height));
        }
        maps.push(map);
    }
    let mut observations = Vec::new();
    let mut claim_count = 0usize;
    for (batch, claims) in values.iter().enumerate() {
        for (&source, matrix) in active_sources[batch].iter().zip(claims) {
            for (column, &value) in matrix.iter().enumerate() {
                if record_details {
                    observations.push(super::whir_types::WhirObservedClaim {
                        batch_idx: batch,
                        source_idx: source,
                        column_idx: column,
                        value,
                    });
                }
                claim_count = claim_count.checked_add(1).ok_or(LayoutError)?;
            }
        }
    }
    let events = PairedTranscriptLayout::with_geometry(claim_count, geometry)?;
    let (rho, batch_point) = sample(values)?;
    if rho.len() != geometry.prefix_bits() || batch_point.len() != COMPACT_BATCH_EQ_BITS {
        return Err(LayoutError);
    }
    let d = max_d.ok_or(LayoutError)?;
    let mut pcs_point = Vec::with_capacity(d + geometry.prefix_bits());
    pcs_point.extend_from_slice(&rho);
    pcs_point.extend((0..d).map(|i| point.get(i).copied().unwrap_or(EF::zero())));
    let mut claims = BTreeMap::new();
    let mut coefficients = BTreeMap::new();
    let mut blocks = Vec::new();
    let selector_weights = crate::utils::eqpoly::EqPolynomial::new(rho.to_vec()).evals();
    let [batch_hi, batch_lo] = compact_batch_eq_halves(&batch_point);
    let mut block_index = 0;
    for n in (geometry.prefix_bits()..=d + geometry.prefix_bits()).rev() {
        for (batch, layout) in layouts.iter().enumerate() {
            for (matrix, pool) in
                layout.pools.iter().enumerate().filter(|(_, pool)| pool.physical_log_height == n)
            {
                let group = claims.entry(n).or_insert(EF::zero());
                let eta = if maps[batch][pool.spans[0].source].is_some() {
                    EqPolynomial::new(
                        point[pool.prefix_log_height..pool.original_log_height].to_vec(),
                    )
                    .evals()
                } else {
                    vec![EF::zero(); 1 << pool.tail_log_height]
                };
                let mut q = Vec::with_capacity(pool.blocks * eta.len());
                for g in 0..pool.blocks {
                    let high = *batch_hi
                        .get(block_index / COMPACT_BATCH_EQ_HALF_SIZE)
                        .ok_or(LayoutError)?;
                    let gamma = high * batch_lo[block_index % COMPACT_BATCH_EQ_HALF_SIZE];
                    let sources = (0..geometry.lanes())
                        .map(|b| layout.source_column(pool, geometry.lanes() * g + b))
                        .collect::<Vec<_>>();
                    let mut active = None;
                    let mut block_values = vec![EF::zero(); geometry.lanes()];
                    for (b, source) in sources.iter().enumerate() {
                        if let Some((source, column)) = *source {
                            let value = maps[batch][source].map(|v| v[column]);
                            if active.is_some_and(|a| a != value.is_some()) {
                                return Err(LayoutError);
                            }
                            active = Some(value.is_some());
                            block_values[b] = value.unwrap_or(EF::zero());
                        }
                    }
                    let active = active.ok_or(LayoutError)?;
                    let c = block_values
                        .iter()
                        .zip(&selector_weights)
                        .map(|(&v, &w)| v * w)
                        .sum::<EF>();
                    *group += gamma * c;
                    q.extend(eta.iter().map(|&weight| gamma * weight));
                    if record_details {
                        blocks.push(WhirVerifiedBlock {
                            batch_idx: batch,
                            matrix_idx: matrix,
                            block_idx: g,
                            global_block_idx: block_index,
                            active,
                            sources,
                            values: block_values,
                            gamma,
                            claim: c,
                        });
                    }
                    block_index += 1;
                }
                coefficients.entry(n).or_insert_with(Vec::new).push(((batch, matrix), q));
            }
        }
    }
    let preparation = record_details.then(|| WhirPairedPreparation {
        rho,
        batch_point,
        point: pcs_point.clone(),
        blocks,
        observations,
        events,
        coefficients: BTreeMap::new(),
    });
    Ok(WeightedStatement {
        point: pcs_point,
        claims,
        coefficients,
        encodings: layouts.iter().map(|layout| layout.kind.encoding()).collect(),
        preparation,
    })
}

/// Add a physical height group into the scalar accumulator. P is decoded in registers;
/// the source matrices remain the only plaintext owners.
pub(crate) fn add_paired_group<F, EF>(
    layouts: &[PairedBatchLayout],
    matrices: &mut [Vec<Option<std::sync::Arc<CompressedMatrix<F>>>>],
    entries: &[((usize, usize), Vec<EF>)],
    result: &mut [EF],
) where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    for ((batch, matrix), q) in entries {
        let layout = &layouts[*batch];
        let pool = &layout.pools[*matrix];
        let e = if layout.kind == PairedBatchKind::P { 5 } else { 1 };
        let lanes = 1 << pool.tail_log_height;
        if q.iter().all(|&weight| weight == EF::zero()) {
            for span in &pool.spans {
                matrices[*batch][span.source].take();
            }
            continue;
        }
        let prefix_lanes = layout.geometry.lanes();
        let padding = pool
            .spans
            .iter()
            .map(|span| {
                padding_row_to_base_vec(
                    &matrices[*batch][span.source].as_ref().unwrap().padding_row,
                )
            })
            .collect::<Vec<_>>();
        result.par_iter_mut().enumerate().for_each(|(row_index, result)| {
            let b = row_index >> pool.prefix_log_height;
            let x = row_index & ((1 << pool.prefix_log_height) - 1);
            let mut sum = EF::zero();
            for u in 0..lanes {
                for (span, padding) in pool.spans.iter().zip(&padding) {
                    let source = matrices[*batch][span.source]
                        .as_ref()
                        .expect("source consumed once at its physical height");
                    let r = (x << pool.tail_log_height) | u;
                    let row = if source.is_padding_row(r) {
                        &padding[..]
                    } else {
                        let start = source.to_main_index(r) * source.width();
                        &source.main.values[start..start + source.width()]
                    };
                    let first = (b + prefix_lanes - span.start % prefix_lanes) % prefix_lanes;
                    for column in (first..span.width).step_by(prefix_lanes) {
                        let weight = q[((span.start + column) / prefix_lanes) * lanes + u];
                        if weight == EF::zero() {
                            continue;
                        }
                        if e == 1 {
                            sum += weight * row[column];
                        } else {
                            sum += weight * EF::from_base_slice(&row[column * e..(column + 1) * e]);
                        }
                    }
                }
            }
            *result += sum;
        });
        for span in &pool.spans {
            matrices[*batch][span.source].take();
        }
    }
}

/// The trusted Core schedule is independent of Seal's group-count parameter.
pub fn compact_commit_schedule(height: usize) -> Vec<super::whir_types::CommitGroup> {
    let terminal = height.min(CORE_TERMINAL_BITS);
    let active = height - terminal;
    let folds = (0..active.div_ceil(CORE_MAX_FOLD_BITS))
        .map(|i| (active - i * CORE_MAX_FOLD_BITS).min(CORE_MAX_FOLD_BITS))
        .collect::<Vec<_>>();
    super::whir_types::compute_commit_schedule_with_log_foldings(height, terminal, &folds)
}

/// Extend in trailing variables, not by repeating whole tables as the encoder does.
fn constant_lift<EF: p3_field::Field>(table: &mut Vec<EF>, height: usize) {
    let old = table.len();
    let len = 1 << height;
    if old == 0 {
        table.resize(len, EF::zero());
        return;
    }
    let factor = len / old;
    table.resize(len, EF::zero());
    if factor > 1 {
        for i in (0..len).rev() {
            table[i] = table[i / factor];
        }
    }
}

use super::{
    profile,
    sumcheck::SumcheckInstanceProof,
    whir_types::{
        PrunedQueryOpenings, SharedMmcsProverData, WhirError, WhirInputProof, WhirPcs, WhirProof,
        WhirVerificationTrace,
    },
};
use crate::{
    merkle::Mmcs,
    utils::{eqpoly::EqPolynomial, math::compute_dotproduct, mlpoly::MultilinearPolynomial},
    whir::transcript::{CanObserve, GrindingChallenger},
};
use p3_matrix::{dense::RowMajorMatrix, Dimensions};

type CoreProof<F, I, M, EF> = WhirProof<EF, M, F, WhirInputProof<F, I>>;
type CoreResult<M, EF, T> = Result<T, WhirError<<M as Mmcs<EF>>::Error>>;

impl<F, I, M, EF, C> WhirPcs<F, I, M, EF, C>
where
    F: TwoAdicField + 'static,
    I: Mmcs<F> + Send + Sync,
    I::ProverData<RowMajorMatrix<F>>: Send + Sync,
    M: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    C: FieldChallenger<F> + CanObserve<M::Commitment> + GrindingChallenger<Witness = F>,
{
    pub(crate) fn open_compact_core(
        &self,
        data: Vec<SharedMmcsProverData<F, I>>,
        layouts: &[PairedBatchLayout],
        mut sources: Vec<Vec<Option<std::sync::Arc<CompressedMatrix<F>>>>>,
        statement: WeightedStatement<EF>,
        grinding_batching_witness: Vec<F>,
        storage: super::mlpcs::OpeningStorage,
        challenger: &mut C,
    ) -> CoreResult<M, EF, CoreProof<F, I, M, EF>> {
        let height = statement.point.len();
        let terminal = height.min(CORE_TERMINAL_BITS);
        let schedule = compact_commit_schedule(height);
        let mut aggregate = Vec::new();
        profile::time("open.core_constant_lift_ms", || {
            for (&n, entries) in &statement.coefficients {
                constant_lift(&mut aggregate, n);
                add_paired_group(layouts, &mut sources, entries, &mut aggregate);
            }
        });
        drop(sources);
        drop(storage.raw);
        let mut claim = statement.claims.values().copied().sum::<EF>();
        let eq = EqPolynomial::new(statement.point).to_ml();
        debug_assert_eq!(claim, compute_dotproduct(&aggregate, &eq.evals));
        let mut polynomials = vec![MultilinearPolynomial::new(aggregate), eq];
        let mut oracles = Vec::with_capacity(schedule.len());
        let mut trees = Vec::with_capacity(schedule.len());
        let mut polys = Vec::with_capacity(height);
        let mut compact_folding_witnesses = Vec::with_capacity(2 * (height - terminal));
        for group in &schedule {
            let (root, tree) = self.with_evals_dft(|dft| {
                self.commit_iopp_codeword(
                    &polynomials[0].evals,
                    group.log_folding,
                    self.config.fri.log_blowup,
                    dft,
                    challenger,
                )
            });
            oracles.push(root);
            trees.push(tree);
            let ((rounds, _), work) = self.prove_sumcheck_rounds_with_folding_pow(
                &mut claim,
                group.log_folding,
                &mut polynomials,
                challenger,
                |offset| {
                    compact_folding_pow_bits(
                        self.config.fri.grinding_bits_folding,
                        group.start_round - offset,
                    )
                },
            )?;
            polys.extend(rounds);
            compact_folding_witnesses.extend(work);
        }
        let final_poly = polynomials[0].evals.clone();
        for &value in &final_poly {
            challenger.observe_ext_element(value);
        }
        let (rounds, _) =
            Self::prove_sumcheck_rounds(&mut claim, terminal, &mut polynomials, challenger)?;
        polys.extend(rounds);
        let grinding_query_witness =
            self.find_pow_witness(challenger, self.config.fri.grinding_bits_query)?;
        let queries = (0..self.config.fri.num_queries)
            .map(|_| challenger.sample_bits(height + self.config.fri.log_blowup))
            .collect::<Vec<_>>();
        let input = profile::time("open.whir_input_mmcs_open_ms", || {
            let batches = data
                .into_par_iter()
                .zip(layouts)
                .map(|(data, layout)| {
                    let batch_height = layout.pools()[0].physical_log_height;
                    let indices =
                        queries.iter().map(|&q| q >> (height - batch_height)).collect::<Vec<_>>();
                    let (rows, proof) = self.mmcs.open_batch_pruned(&indices, data.as_ref());
                    let (unique, slots) = super::whir_helpers::unique_query_slots(&indices);
                    debug_assert_eq!(rows.len(), unique.len());
                    (proof, rows, slots)
                })
                .collect::<Vec<_>>();
            let mut input = PrunedQueryOpenings {
                round_pruned: Vec::new(),
                round_opened_values: Vec::new(),
                query_to_unique_slot: Vec::new(),
            };
            for (proof, rows, slots) in batches {
                input.round_pruned.push(proof);
                input.round_opened_values.push(rows);
                input.query_to_unique_slot.push(slots);
            }
            input
        });
        drop(storage.query);
        let iopp = profile::time("open.whir_iopp_mmcs_open_ms", || {
            let mut iopp = crate::whir::whir_types::PrunedIoppOpenings {
                round_pruned_proofs: Vec::new(),
                round_opened_values: Vec::new(),
                query_to_unique_slot: Vec::new(),
            };
            let mut consumed = 0;
            for (tree, group) in trees.into_iter().zip(&schedule) {
                consumed += group.log_folding;
                let indices = queries.iter().map(|&q| q >> consumed).collect::<Vec<_>>();
                let (rows, proof) = self.config.fri.mmcs.open_batch_pruned(&indices, &tree);
                let (_, slots) = super::whir_helpers::unique_query_slots(&indices);
                iopp.round_pruned_proofs.push(proof);
                iopp.round_opened_values.push(rows);
                iopp.query_to_unique_slot.push(slots);
            }
            iopp
        });
        Ok(WhirProof {
            stack_log_height: None,
            stacking_reduction: None,
            sumcheck_transcript: SumcheckInstanceProof { uni_polys: polys },
            iopp_oracles: oracles,
            ood_values: Vec::new(),
            round_iopp: None,
            query_openings: WhirInputProof { pruned: Some(input) },
            grinding_batching_witness,
            compact_folding_witnesses,
            grinding_query_witness,
            final_poly,
            iopp_pruned: Some(iopp),
        })
    }

    pub(crate) fn verify_compact_core(
        &self,
        commitments: &[I::Commitment],
        physical: &[Vec<Dimensions>],
        mut statement: WeightedStatement<EF>,
        proof: &CoreProof<F, I, M, EF>,
        challenger: &mut C,
    ) -> CoreResult<M, EF, WhirVerificationTrace<EF>> {
        let height = statement.point.len();
        let terminal = height.min(CORE_TERMINAL_BITS);
        let schedule = compact_commit_schedule(height);
        let folding_pow = self.config.fri.grinding_bits_folding;
        let input = proof.query_openings.pruned.as_ref().ok_or(WhirError::InvalidInputError)?;
        let iopp = proof.iopp_pruned.as_ref().ok_or(WhirError::InvalidInputError)?;
        if proof.stack_log_height.is_some()
            || proof.stacking_reduction.is_some()
            || !proof.ood_values.is_empty()
            || proof.round_iopp.is_some()
            || proof.iopp_oracles.len() != schedule.len()
            || proof.final_poly.len() != 1 << terminal
            || proof.sumcheck_transcript.uni_polys.len() != height
            || proof.sumcheck_transcript.uni_polys.iter().any(|p| p.coeffs.len() != 3)
            || proof.grinding_batching_witness.len() != 2
            || proof.compact_folding_witnesses.len()
                != 2 * (height - terminal) * usize::from(folding_pow != 0)
            || proof.grinding_query_witness.len() != 2
            || iopp.round_pruned_proofs.len() != schedule.len()
            || iopp.round_opened_values.len() != schedule.len()
            || iopp.query_to_unique_slot.len() != schedule.len()
            || input.round_pruned.len() != commitments.len()
            || input.round_opened_values.len() != commitments.len()
            || input.query_to_unique_slot.len() != commitments.len()
            || physical.len() != commitments.len()
        {
            return Err(WhirError::InvalidInputError);
        }
        let mut claim = statement.claims.values().copied().sum::<EF>();
        let mut challenges = Vec::with_capacity(height);
        let mut eq = EF::one();
        let mut group_idx = 0;
        for remaining in (0..=height).rev() {
            if group_idx < schedule.len() && schedule[group_idx].start_round == remaining {
                challenger.observe(proof.iopp_oracles[group_idx].clone());
                group_idx += 1;
            } else if remaining == terminal {
                for &value in &proof.final_poly {
                    challenger.observe_ext_element(value);
                }
            }
            if remaining == 0 {
                break;
            }
            let round = height - remaining;
            let poly = &proof.sumcheck_transcript.uni_polys[round];
            if poly.eval_at_zero() + poly.eval_at_one() != claim {
                return Err(WhirError::SumcheckPhaseError);
            }
            for &c in &poly.coeffs {
                challenger.observe_ext_element(c);
            }
            if folding_pow != 0 && remaining > terminal {
                challenger.observe(proof.compact_folding_witnesses[2 * round]);
                let bits = compact_folding_pow_bits(folding_pow, remaining);
                if !challenger.check_witness(bits, proof.compact_folding_witnesses[2 * round + 1]) {
                    return Err(WhirError::InvalidPowWitness);
                }
            }
            let r = challenger.sample_ext_element::<EF>();
            let next = poly.evaluate(&r);
            let y = statement.point[remaining - 1];
            let factor = y * r + (EF::one() - y) * (EF::one() - r);
            eq *= factor;
            claim = next;
            challenges.push(r);
        }
        // Bind the absorbed terminal table to the final sumcheck, even if a
        // query never selects a given terminal coordinate. Preserve nonzero EQ.
        let inverse = eq.try_inverse().ok_or(WhirError::SumcheckPhaseError)?;
        let mut final_evals = proof.final_poly.clone();
        for &r in &challenges[height - terminal..] {
            let half = final_evals.len() / 2;
            for i in 0..half {
                final_evals[i] =
                    final_evals[2 * i] + r * (final_evals[2 * i + 1] - final_evals[2 * i]);
            }
            final_evals.truncate(half);
        }
        if final_evals[0] != claim * inverse {
            return Err(WhirError::FinalPolyMismatch);
        }
        let terminal_codeword = self.with_evals_dft(|dft| {
            self.encode_to_codeword(&proof.final_poly, self.config.fri.log_blowup, dft)
        });
        challenger.observe(proof.grinding_query_witness[0]);
        if !challenger
            .check_witness(self.config.fri.grinding_bits_query, proof.grinding_query_witness[1])
        {
            return Err(WhirError::InvalidPowWitness);
        }
        let queries = (0..self.config.fri.num_queries)
            .map(|_| challenger.sample_bits(height + self.config.fri.log_blowup))
            .collect::<Vec<_>>();
        let mut query_sums = vec![EF::zero(); queries.len()];
        for (batch, dims) in physical.iter().enumerate() {
            let batch_height = dims
                .iter()
                .map(|d| d.height.ilog2() as usize)
                .max()
                .ok_or(WhirError::InvalidInputError)?;
            let indices = queries.iter().map(|&q| q >> (height - batch_height)).collect::<Vec<_>>();
            let (unique, slots) = super::whir_helpers::unique_query_slots(&indices);
            let rows = &input.round_opened_values[batch];
            if input.query_to_unique_slot[batch] != slots
                || rows.len() != unique.len()
                || rows.iter().any(|r| {
                    r.len() != dims.len() || r.iter().zip(dims).any(|(r, d)| r.len() != d.width)
                })
            {
                return Err(WhirError::InvalidInputError);
            }
            let recovered = self
                .mmcs
                .recover_pruned_indices(&input.round_pruned[batch])
                .ok_or(WhirError::InvalidInputError)?;
            if recovered.iter().map(|&i| i as usize).ne(unique.iter().copied()) {
                return Err(WhirError::InvalidInputError);
            }
            let encoded_dims = dims
                .iter()
                .map(|d| Dimensions {
                    width: d.width,
                    height: d.height << self.config.fri.log_blowup,
                })
                .collect::<Vec<_>>();
            self.mmcs
                .verify_batch_pruned(
                    &commitments[batch],
                    &encoded_dims,
                    rows,
                    &input.round_pruned[batch],
                )
                .map_err(|_| WhirError::InvalidInputError)?;
            for entries in statement.coefficients.values() {
                for ((_, matrix), weights) in entries.iter().filter(|((b, _), _)| *b == batch) {
                    let e = statement.encodings[batch].width(EF::D);
                    for (sum, &slot) in query_sums.iter_mut().zip(&slots) {
                        let row = &rows[slot as usize][*matrix];
                        *sum += weights
                            .iter()
                            .enumerate()
                            .map(|(column, &w)| {
                                w * if e == 1 {
                                    EF::from_base(row[column])
                                } else {
                                    EF::from_base_slice(&row[column * e..(column + 1) * e])
                                }
                            })
                            .sum::<EF>();
                    }
                }
            }
        }
        let mut indices = queries;
        let mut consumed = 0;
        for (round, group) in schedule.iter().enumerate() {
            let row_height = height + self.config.fri.log_blowup - consumed - group.log_folding;
            let row_indices = indices.iter().map(|&i| i >> group.log_folding).collect::<Vec<_>>();
            let (unique, slots) = super::whir_helpers::unique_query_slots(&row_indices);
            let rows = &iopp.round_opened_values[round];
            if iopp.query_to_unique_slot[round] != slots
                || rows.len() != unique.len()
                || rows.iter().any(|r| r.len() != 1 || r[0].len() != 1 << group.log_folding)
            {
                return Err(WhirError::InvalidInputError);
            }
            let recovered = self
                .config
                .fri
                .mmcs
                .recover_pruned_indices(&iopp.round_pruned_proofs[round])
                .ok_or(WhirError::InvalidInputError)?;
            if recovered.iter().map(|&i| i as usize).ne(unique.iter().copied()) {
                return Err(WhirError::InvalidInputError);
            }
            self.config
                .fri
                .mmcs
                .verify_batch_pruned(
                    &proof.iopp_oracles[round],
                    &[Dimensions { width: 1 << group.log_folding, height: 1 << row_height }],
                    rows,
                    &iopp.round_pruned_proofs[round],
                )
                .map_err(WhirError::CommitPhaseMmcsError)?;
            // One whole-row fold per distinct row, including off-query branches.
            let folded = rows
                .iter()
                .zip(&unique)
                .map(|(r, &index)| {
                    self.fold_opened_iopp_row(
                        &r[0],
                        index,
                        group.log_folding,
                        row_height,
                        &challenges[consumed..consumed + group.log_folding],
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            for q in 0..indices.len() {
                let slot = slots[q] as usize;
                if rows[slot][0][indices[q] & ((1 << group.log_folding) - 1)] != query_sums[q] {
                    return Err(WhirError::FriFinalStepMisMatch);
                }
                query_sums[q] = folded[slot];
                indices[q] >>= group.log_folding;
            }
            consumed += group.log_folding;
        }
        for (&index, &sum) in indices.iter().zip(&query_sums) {
            if terminal_codeword[index] != sum {
                return Err(WhirError::FriFinalStepMisMatch);
            }
        }
        if let Some(preparation) = &mut statement.preparation {
            preparation.coefficients = statement.coefficients;
        }
        Ok(WhirVerificationTrace { paired: statement.preparation })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::koalabear::KoalaBear;
    use p3_field::{
        extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField,
    };
    use p3_matrix::{compressed::PaddingRow, dense::RowMajorMatrix, Dimensions};
    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;
    fn ext(seed: usize) -> EF {
        EF::from_base_slice(
            &(0..5).map(|i| F::from_canonical_usize(seed + i * 3)).collect::<Vec<_>>(),
        )
    }
    // Independent MSB interpolation; neither EQ nor the PCS aggregate builder
    // is used to calculate the expected original or packed evaluations.
    fn eval(mut table: Vec<EF>, point: &[EF]) -> EF {
        for &r in point {
            let half = table.len() / 2;
            for i in 0..half {
                table[i] = (EF::one() - r) * table[i] + r * table[i + half];
            }
            table.truncate(half);
        }
        assert_eq!(table.len(), 1);
        table[0]
    }
    fn build_group(
        layouts: &[PairedBatchLayout],
        matrices: &mut [Vec<Option<std::sync::Arc<CompressedMatrix<F>>>>],
        entries: &[((usize, usize), Vec<EF>)],
        height: usize,
    ) -> Vec<EF> {
        let mut result = vec![EF::zero(); 1 << height];
        add_paired_group(layouts, matrices, entries, &mut result);
        result
    }
    #[test]
    fn independent_eight_lane_tail_and_padding_oracle() {
        for kind in [PairedBatchKind::Main, PairedBatchKind::P] {
            let e = if kind == PairedBatchKind::P { 5 } else { 1 };
            for h in [2, 4, 5, 6] {
                let width0 = 9 * e;
                let mut matrices = vec![
                    CompressedMatrix::new(
                        RowMajorMatrix::new(
                            (0..3 * width0).map(|i| F::from_canonical_usize(i + 11)).collect(),
                            width0,
                        ),
                        PaddingRow::General(
                            (0..width0).map(|i| F::from_canonical_usize(300 + i)).collect(),
                        ),
                        1 << h,
                    ),
                    CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
                        (0..(1 << h) * 2 * e).map(|i| F::from_canonical_usize(i + 601)).collect(),
                        2 * e,
                    )),
                ];
                let dimensions = matrices.iter().map(|m| m.dimensions()).collect::<Vec<_>>();
                let layout = PairedBatchLayout::with_cap(kind, &dimensions, 5).unwrap();
                let point = (0..h).map(|i| ext(i + 21)).collect::<Vec<_>>();
                let rho = [ext(72), ext(82), ext(92)];
                let beta = ext(92);
                let original = matrices
                    .iter()
                    .flat_map(|m| {
                        (0..m.width() / e).map(|column| {
                            eval(
                                (0..m.height())
                                    .map(|row| {
                                        let values = m.row_slice(row);
                                        if e == 1 {
                                            EF::from_base(values[column])
                                        } else {
                                            EF::from_base_slice(
                                                &values[column * e..(column + 1) * e],
                                            )
                                        }
                                    })
                                    .collect(),
                                &point,
                            )
                        })
                    })
                    .collect::<Vec<_>>();
                // Model the dependency's skipped cache after key deserialization.
                for matrix in &mut matrices {
                    matrix.cached_padding_row.clear();
                }
                let pool = layout.pools[0].clone();
                let lanes = 1 << pool.tail_log_height;
                let eta = (0..lanes)
                    .map(|u| {
                        point[pool.prefix_log_height..h]
                            .iter()
                            .enumerate()
                            .map(|(i, &r)| {
                                if (u >> (pool.tail_log_height - i - 1)) & 1 == 0 {
                                    EF::one() - r
                                } else {
                                    r
                                }
                            })
                            .product::<EF>()
                    })
                    .collect::<Vec<_>>();
                let mut q = Vec::new();
                let mut expected = EF::zero();
                let mut gamma = EF::one();
                for g in 0..pool.blocks {
                    for b in 0..CORE_LANES {
                        let weight = rho
                            .iter()
                            .enumerate()
                            .map(|(i, &r)| {
                                if (b >> (CORE_PREFIX_BITS - i - 1)) & 1 == 0 {
                                    EF::one() - r
                                } else {
                                    r
                                }
                            })
                            .product::<EF>();
                        expected += gamma
                            * weight
                            * original.get(CORE_LANES * g + b).copied().unwrap_or(EF::zero());
                    }
                    q.extend(eta.iter().map(|&weight| gamma * weight));
                    gamma *= beta;
                }
                let mut y = rho.to_vec();
                y.extend_from_slice(&point[..pool.prefix_log_height]);
                let aggregate = build_group(
                    std::slice::from_ref(&layout),
                    &mut [matrices.iter().cloned().map(std::sync::Arc::new).map(Some).collect()],
                    &[((0, 0), q.clone())],
                    pool.physical_log_height,
                );
                assert_eq!(eval(aggregate, &y), expected);
                let encoded = layout.encoder_buffer(0, &matrices.iter().collect::<Vec<_>>(), 1).0;
                let repeated = layout.encoder_buffer(0, &matrices.iter().collect::<Vec<_>>(), 4).0;
                for copy in repeated.values.chunks_exact(encoded.values.len()) {
                    assert_eq!(copy, &encoded.values);
                }
                let direct: EF = (0..q.len())
                    .map(|column| {
                        let table = (0..encoded.height())
                            .map(|row| {
                                let values = encoded.row_slice(row);
                                if e == 1 {
                                    EF::from_base(values[column])
                                } else {
                                    EF::from_base_slice(&values[column * e..(column + 1) * e])
                                }
                            })
                            .collect();
                        q[column] * eval(table, &y)
                    })
                    .sum();
                assert_eq!(direct, expected);
                let mut wrong_y = y.clone();
                wrong_y.swap(0, 1);
                assert_ne!(
                    eval(
                        build_group(
                            std::slice::from_ref(&layout),
                            &mut [matrices
                                .iter()
                                .cloned()
                                .map(std::sync::Arc::new)
                                .map(Some)
                                .collect()],
                            &[((0, 0), q.clone())],
                            pool.physical_log_height
                        ),
                        &wrong_y
                    ),
                    expected
                );
                if lanes > 1 {
                    for block in q.chunks_mut(lanes) {
                        block.swap(0, 1);
                    }
                    assert_ne!(
                        eval(
                            build_group(
                                &[layout],
                                &mut [matrices
                                    .into_iter()
                                    .map(std::sync::Arc::new)
                                    .map(Some)
                                    .collect()],
                                &[((0, 0), q)],
                                pool.physical_log_height
                            ),
                            &y
                        ),
                        expected
                    );
                }
            }
        }
    }
    #[test]
    fn independent_thirty_two_lane_mapping_and_claims() {
        let geometry = CompactGeometry::APEX;
        for kind in [PairedBatchKind::Main, PairedBatchKind::P] {
            let e = kind.encoding().width(5);
            for (case, width) in [1usize, 7, 8, 9, 31, 32, 33].into_iter().enumerate() {
                let h = [3, 4, 7][case % 3];
                let source = CompressedMatrix::new(
                    RowMajorMatrix::new(
                        (0..2 * width * e).map(|i| F::from_canonical_usize(i + 11)).collect(),
                        width * e,
                    ),
                    PaddingRow::General(
                        (0..width * e).map(|i| F::from_canonical_usize(401 + i)).collect(),
                    ),
                    1 << h,
                );
                // The small physical cap exercises the production tail cases
                // without allocating height22 test codewords.
                let layout = PairedBatchLayout::with_geometry_and_cap(
                    kind,
                    &[source.dimensions()],
                    geometry,
                    8,
                )
                .unwrap();
                let pool = &layout.pools[0];
                let point = (0..h).map(|i| ext(29 + i * 7)).collect::<Vec<_>>();
                let rho = (0..5).map(|i| ext(73 + i * 11)).collect::<Vec<_>>();
                let beta = ext(151);
                let originals = (0..width)
                    .map(|c| {
                        eval(
                            (0..1 << h)
                                .map(|r| {
                                    let row = source.row_slice(r);
                                    if e == 1 {
                                        EF::from_base(row[c])
                                    } else {
                                        EF::from_base_slice(&row[c * e..(c + 1) * e])
                                    }
                                })
                                .collect(),
                            &point,
                        )
                    })
                    .collect::<Vec<_>>();
                let mut expected = EF::zero();
                let mut q = Vec::new();
                for g in 0..pool.blocks {
                    let gamma = beta.exp_u64(g as u64);
                    for lane in 0..32 {
                        let weight = rho
                            .iter()
                            .enumerate()
                            .map(|(i, &z)| if lane >> (4 - i) & 1 == 0 { EF::one() - z } else { z })
                            .product::<EF>();
                        expected += gamma
                            * weight
                            * originals.get(32 * g + lane).copied().unwrap_or(EF::zero());
                    }
                    for u in 0..1 << pool.tail_log_height {
                        let eta = point[pool.prefix_log_height..]
                            .iter()
                            .enumerate()
                            .map(|(i, &z)| {
                                if u >> (pool.tail_log_height - i - 1) & 1 == 0 {
                                    EF::one() - z
                                } else {
                                    z
                                }
                            })
                            .product::<EF>();
                        q.push(gamma * eta);
                    }
                }
                let encoded = layout.encoder_buffer(0, &[&source], 1).0;
                for lane in 0..32 {
                    for x in 0..1 << pool.prefix_log_height {
                        for g in 0..pool.blocks {
                            for u in 0..1 << pool.tail_log_height {
                                let column = 32 * g + lane;
                                for limb in 0..e {
                                    let expected = if column < width {
                                        source.row_slice((x << pool.tail_log_height) | u)
                                            [column * e + limb]
                                    } else {
                                        F::zero()
                                    };
                                    assert_eq!(
                                        encoded.row_slice((lane << pool.prefix_log_height) | x)
                                            [(g * (1 << pool.tail_log_height) + u) * e + limb],
                                        expected
                                    );
                                }
                            }
                        }
                    }
                }
                let mut y = rho;
                y.extend_from_slice(&point[..pool.prefix_log_height]);
                let data = build_group(
                    std::slice::from_ref(&layout),
                    &mut [vec![Some(std::sync::Arc::new(source))]],
                    &[((0, 0), q)],
                    pool.physical_log_height,
                );
                assert_eq!(eval(data, &y), expected);

                let actual_h = [17usize, 18, 22][case % 3];
                let dimensions = vec![
                    vec![Dimensions { width: 7, height: 1 }, Dimensions { width: 9, height: 2 }],
                    vec![Dimensions { width, height: 1 << actual_h }],
                    vec![Dimensions { width: width * 5, height: 1 << actual_h }],
                ];
                let layouts =
                    [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P]
                        .into_iter()
                        .zip(&dimensions)
                        .map(|(k, d)| PairedBatchLayout::with_geometry(k, d, geometry).unwrap())
                        .collect::<Vec<_>>();
                assert_eq!(layouts[1].pools()[0].prefix_log_height, 17);
                assert_eq!(layouts[1].pools()[0].tail_log_height, actual_h - 17);
                assert_eq!(layouts[1].pools()[0].physical_log_height, 22);
                let context =
                    MlOpeningContext { layouts, active_sources: vec![vec![1], vec![0], vec![0]] };
                let point = (0..actual_h).map(|i| ext(193 + i)).collect::<Vec<_>>();
                let values = vec![
                    vec![vec![ext(211); 9]],
                    vec![(0..width).map(|i| ext(227 + i)).collect()],
                    vec![(0..width).map(|i| ext(271 + i)).collect()],
                ];
                let rho = [ext(31), ext(43), ext(59), ext(67), ext(79)];
                let batch_point = [beta; COMPACT_BATCH_EQ_BITS];
                let weights = EqPolynomial::new(batch_point.to_vec()).evals();
                let prep = paired_preparation_witness::<F, EF>(
                    &context,
                    &dimensions,
                    &point,
                    &values,
                    rho,
                    batch_point,
                )
                .unwrap();
                assert_eq!(prep.rho, rho.to_vec());
                assert_eq!(prep.blocks.len(), 2 + 2 * width.div_ceil(32));
                for (i, b) in prep.blocks.iter().enumerate() {
                    assert_eq!(b.global_block_idx, i);
                    assert_eq!(b.gamma, weights[i]);
                }
                assert_eq!(prep.events.batch_offset, prep.events.rho_offset + 25);
                assert!(prep
                    .blocks
                    .iter()
                    .any(|b| !b.active && b.values.iter().all(|v| *v == EF::zero())));
            }
        }
        assert!(PairedBatchLayout::with_geometry(
            PairedBatchKind::Main,
            &[Dimensions { width: 1, height: 1 << 23 }],
            geometry
        )
        .is_err());
    }

    #[test]
    fn independent_constant_lift_and_actual_dft_projection() {
        use p3_field::TwoAdicField;
        use p3_util::reverse_bits_len;
        let encode = |table: &[EF]| {
            let mut base: Vec<F> = Vec::new();
            for _ in 0..4 {
                for v in table {
                    base.extend_from_slice(v.as_base_slice());
                }
            }
            let coded = {
                let dft = super::super::evals_dft::EvalsDft::<F> { shared: None };
                dft.dft_batch_by_evals_skip(RowMajorMatrix::new(base, 5), 2).to_row_major_matrix()
            };
            coded.values.chunks_exact(5).map(EF::from_base_slice).collect::<Vec<_>>()
        };
        let height = 7;
        let tables =
            [3, 5, 7].map(|n| (n, (0..1 << n).map(|i| ext(30 + n + 7 * i)).collect::<Vec<_>>()));
        let mut aggregate = Vec::new();
        for (n, table) in &tables {
            constant_lift(&mut aggregate, *n);
            for (a, &v) in aggregate.iter_mut().zip(table) {
                *a += v;
            }
        }
        let expected = (0..1 << height)
            .map(|i| tables.iter().map(|(n, t)| t[i >> (height - n)]).sum::<EF>())
            .collect::<Vec<_>>();
        assert_eq!(aggregate, expected);
        let y = (0..height).map(|i| ext(91 + i)).collect::<Vec<_>>();
        assert_eq!(
            eval(aggregate.clone(), &y),
            tables.iter().map(|(n, t)| eval(t.clone(), &y[..*n])).sum::<EF>()
        );
        let coded = encode(&aggregate);
        let small = tables.iter().map(|(n, t)| (*n, encode(t))).collect::<Vec<_>>();
        for (j, &v) in coded.iter().enumerate() {
            let z =
                F::two_adic_generator(height + 2).exp_u64(reverse_bits_len(j, height + 2) as u64);
            let point = (0..height)
                .rev()
                .map(|bit| EF::from_base(z.exp_power_of_2(bit)))
                .collect::<Vec<_>>();
            assert_eq!(v, eval(aggregate.clone(), &point));
            assert_eq!(v, small.iter().map(|(n, t)| t[j >> (height - n)]).sum::<EF>());
        }
        assert_eq!(
            compact_commit_schedule(22).iter().map(|g| g.log_folding).collect::<Vec<_>>(),
            [3, 3, 3, 3, 3, 1]
        );
        assert!(compact_commit_schedule(6).is_empty());
    }
    #[test]
    fn domain_cap_and_pool_geometry() {
        for kind in [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P] {
            let e = if kind == PairedBatchKind::P { 5 } else { 1 };
            let dimensions = [
                Dimensions { width: 3 * e, height: 1 << 22 },
                Dimensions { width: 2 * e, height: 1 << 23 },
                Dimensions { width: e, height: 1 << 22 },
            ];
            let layout = PairedBatchLayout::new(kind, &dimensions).unwrap();
            assert_eq!(layout.pools[0].original_log_height, 23);
            assert!(layout.physical_dimensions().iter().all(|d| d.height == 1 << 22));
            assert_eq!(layout.physical_dimensions()[0].width, 16 * e);
            assert_eq!(
                layout.pools.len(),
                if kind == PairedBatchKind::Preprocessed { 3 } else { 2 }
            );
            assert!(
                PairedBatchLayout::new(kind, &[Dimensions { width: e, height: 1 << 24 }]).is_err()
            );
        }
        assert!(PairedBatchLayout::new(PairedBatchKind::P, &[Dimensions { width: 6, height: 4 }])
            .is_err());
        assert!(PairedBatchLayout::new(
            PairedBatchKind::Main,
            &[Dimensions { width: 1, height: 3 }]
        )
        .is_err());
        assert!(PairedBatchLayout::new(PairedBatchKind::P, &[Dimensions { width: 0, height: 4 }])
            .unwrap()
            .pools
            .is_empty());
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::koalabear::KoalaBear;
    use crate::whir::transcript::{Blake3FieldChallenger, CanSample};
    use p3_field::{
        extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField,
    };
    use p3_matrix::Dimensions;
    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;
    #[test]
    fn actual_domain_cap_preparation_and_transcript_order() {
        let mut challenger = Blake3FieldChallenger::<F>::new();
        let ext = |v| EF::from_base_fn(|i| F::from_canonical_usize(v + 3 * i));
        let dims = vec![
            vec![Dimensions { width: 3, height: 1 << 23 }, Dimensions { width: 1, height: 4 }],
            vec![
                Dimensions { width: 3, height: 1 << 23 },
                Dimensions { width: 2, height: 1 << 22 },
            ],
            vec![
                Dimensions { width: 15, height: 1 << 23 },
                Dimensions { width: 10, height: 1 << 22 },
            ],
        ];
        let layouts = [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P]
            .iter()
            .zip(&dims)
            .map(|(&kind, dims)| PairedBatchLayout::new(kind, dims).unwrap())
            .collect::<Vec<_>>();
        let context = MlOpeningContext {
            layouts: layouts.clone(),
            active_sources: vec![vec![1], vec![0, 1], vec![0, 1]],
        };
        let values = vec![
            vec![vec![ext(1)]],
            vec![vec![ext(2), ext(3), ext(4)], vec![ext(5), ext(6)]],
            vec![vec![ext(7), ext(8), ext(9)], vec![ext(10), ext(11)]],
        ];
        let point = (0..23).map(|i| ext(20 + i)).collect::<Vec<_>>();
        let mut unrecorded = challenger.clone();
        let mut oracle = challenger.clone();
        for &value in values.iter().flatten().flatten() {
            oracle.observe_ext_element(value);
        }
        let rho =
            core::array::from_fn::<_, CORE_PREFIX_BITS, _>(|_| oracle.sample_ext_element::<EF>());
        let batch_point = std::array::from_fn::<_, COMPACT_BATCH_EQ_BITS, _>(|_| {
            oracle.sample_ext_element::<EF>()
        });
        let statement = prepare_paired::<F, EF, _>(
            &context,
            &dims,
            &point,
            &values,
            &mut challenger,
            |_| Ok(()),
            true,
        )
        .unwrap();
        let plain = prepare_paired::<F, EF, _>(
            &context,
            &dims,
            &point,
            &values,
            &mut unrecorded,
            |_| Ok(()),
            false,
        )
        .unwrap();
        assert!(plain.preparation.is_none());
        assert_eq!(plain.point, statement.point);
        assert_eq!(plain.claims, statement.claims);
        assert_eq!(plain.coefficients, statement.coefficients);
        assert_eq!(plain.encodings, statement.encodings);
        assert_eq!(
            CanSample::<F>::sample(&mut unrecorded),
            CanSample::<F>::sample(&mut challenger.clone())
        );
        let prep = statement.preparation.as_ref().unwrap();
        let witness =
            paired_preparation_witness::<F, EF>(&context, &dims, &point, &values, rho, batch_point)
                .unwrap();
        let mut recorded = prep.clone();
        recorded.coefficients = statement.coefficients.clone();
        assert_eq!(witness, recorded);
        assert_eq!(prep.rho.as_slice(), rho.as_slice());
        assert_eq!(prep.batch_point, batch_point);
        assert_eq!(CanSample::<F>::sample(&mut oracle), CanSample::<F>::sample(&mut challenger));
        assert_eq!(prep.events.pow_offset, 55);
        assert_eq!(prep.events.rho_offset, 58);
        assert_eq!(prep.events.batch_offset, 73);
        assert_eq!(prep.observations[0].source_idx, 1);
        assert_eq!(&prep.point[..3], &rho);
        assert_eq!(&prep.point[3..], &point[..19]);
        let weights = EqPolynomial::new(batch_point.to_vec()).evals();
        for pair in &prep.blocks {
            let gamma = weights[pair.global_block_idx];
            assert_eq!(pair.gamma, gamma);
            let pool = &layouts[pair.batch_idx].pools[pair.matrix_idx];
            let q = &statement.coefficients[&pool.physical_log_height]
                .iter()
                .find(|(index, _)| *index == (pair.batch_idx, pair.matrix_idx))
                .unwrap()
                .1;
            let lanes = 1 << pool.tail_log_height;
            let weights = &q[pair.block_idx * lanes..(pair.block_idx + 1) * lanes];
            if !pair.active {
                assert!(weights.iter().all(|&q| q == EF::zero()));
            } else {
                for (u, &weight) in weights.iter().enumerate() {
                    let eta = point[pool.prefix_log_height..pool.original_log_height]
                        .iter()
                        .enumerate()
                        .map(|(i, &r)| {
                            if (u >> (pool.tail_log_height - i - 1)) & 1 == 0 {
                                EF::one() - r
                            } else {
                                r
                            }
                        })
                        .product::<EF>();
                    assert_eq!(weight, gamma * eta);
                }
            }
        }
        assert_eq!(prep.blocks[0].batch_idx, 0);
        assert!(!prep.blocks[0].active);
        assert_eq!(statement.claims.len(), 2); // complete physical heights 22 and 5
                                               // No tail coordinate exists for an inactive tall setup pool.
        let context =
            MlOpeningContext { layouts: vec![layouts[0].clone()], active_sources: vec![vec![1]] };
        let statement = prepare_paired::<F, EF, _>(
            &context,
            &dims[..1],
            &point[..2],
            &values[..1],
            &mut challenger,
            |_| Ok(()),
            true,
        )
        .unwrap();
        assert_eq!(statement.point.len(), 22);
        assert!(statement.point[5..].iter().all(|&v| v == EF::zero()));
    }
}
