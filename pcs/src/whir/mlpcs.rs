use core::fmt::Debug;
use p3_field::{ExtensionField, TwoAdicField};
use p3_matrix::{compressed::CompressedMatrix, Dimensions};
use serde::{de::DeserializeOwned, Serialize};

use super::paired::{CompactGeometry, PairedBatchKind, PairedBatchLayout};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ColumnEncoding {
    Base,
    ExtensionCoefficients,
}

impl ColumnEncoding {
    pub const fn width(self, degree: usize) -> usize {
        match self {
            Self::Base => 1,
            Self::ExtensionCoefficients => degree,
        }
    }
}

/// Trusted policy plus the exact admitted source-to-claim correspondence.
#[derive(Debug, Clone)]
pub struct MlOpeningContext {
    pub layouts: Vec<PairedBatchLayout>,
    pub active_sources: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlCommitOptions {
    pub stacking: Option<StackingConfig>,
    pub paired: Option<(PairedBatchKind, CompactGeometry)>,
}

impl MlCommitOptions {
    pub const fn paired(kind: PairedBatchKind) -> Self {
        Self::paired_with_geometry(kind, CompactGeometry::CORE)
    }
    pub const fn paired_with_geometry(kind: PairedBatchKind, geometry: CompactGeometry) -> Self {
        Self { stacking: None, paired: Some((kind, geometry)) }
    }

    pub const fn no_stacking() -> Self {
        Self { stacking: None, paired: None }
    }

    pub const fn auto_stacking() -> Self {
        Self {
            paired: None,
            stacking: Some(StackingConfig { log_height: None, cache_stacked_matrix: true }),
        }
    }

    pub const fn stacking_log_height(log_height: usize) -> Self {
        Self {
            paired: None,
            stacking: Some(StackingConfig {
                log_height: Some(log_height),
                cache_stacked_matrix: true,
            }),
        }
    }
}

/// Optional commit-local stacking configuration.
///
/// `None` means stack to the tallest matrix in the commit batch.
/// `Some(log_height)` means stack to exactly that height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackingConfig {
    pub log_height: Option<usize>,
    pub cache_stacked_matrix: bool,
}

#[derive(Clone, Debug, Default)]
pub struct CpuPcsWork {
    pub encoded_fields: usize,
    pub writer_nodes: usize,
    pub writer_leaves: Vec<(usize, usize)>,
    pub reader_leaves: Vec<(usize, usize)>,
    pub leaf: usize,
    pub nodes: usize,
    pub opened: usize,
    pub leaf_units: usize,
    pub preparation_rows: usize,
    pub grouped_rows: usize,
    pub height: usize,
}
impl CpuPcsWork {
    pub fn add(&mut self, rhs: &Self) {
        self.encoded_fields += rhs.encoded_fields;
        self.writer_nodes += rhs.writer_nodes;
        self.writer_leaves.extend(rhs.writer_leaves.iter().copied());
        self.reader_leaves.extend(rhs.reader_leaves.iter().copied());
        self.leaf += rhs.leaf;
        self.nodes += rhs.nodes;
        self.opened += rhs.opened;
        self.leaf_units += rhs.leaf_units;
        self.preparation_rows += rhs.preparation_rows;
        self.grouped_rows += rhs.grouped_rows;
        self.height = self.height.max(rhs.height);
    }
}

#[derive(Default)]
pub struct OpeningStorage {
    pub raw: Vec<std::sync::Arc<dyn Send + Sync>>,
    pub query: Vec<std::sync::Arc<dyn Send + Sync>>,
}

/// Provides `commit`, `open`, and `verify` for batches of multilinear polynomials
/// represented as compressed matrices (one column per polynomial).
/// `CompressedMatrix` stores only non-padding rows, with padding rows efficiently
/// represented by a `PaddingRow` descriptor.
pub trait MlPCS {
    type Field: TwoAdicField;
    type ExtensionField: TwoAdicField + ExtensionField<Self::Field>;
    type ProverData;
    type Commitment: Clone + Serialize + DeserializeOwned + Send + Sync;
    type Challenger;
    type BatchProof: Clone + Serialize + DeserializeOwned;
    type VerificationTrace;

    type Error: Debug;

    /// Commit to a batch of matrices. Each column of each matrix is treated as a
    /// multilinear polynomial over the hypercube.
    #[allow(clippy::type_complexity)]
    fn commit(
        &self,
        evaluations: Vec<&CompressedMatrix<Self::Field>>,
    ) -> (Self::Commitment, Self::ProverData);

    /// CPU encoder/DFT/MMCS peak and retained original commitment storage.
    fn cpu_commit_memory_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str>;
    /// Scratch beyond retained commitments for one batched CPU opening.
    fn cpu_open_memory_need(
        &self,
        batches: &[(&[Dimensions], MlCommitOptions)],
    ) -> Result<usize, &'static str>;
    /// Structural CPU encoder work and forecast for a future mixed-tree read.
    fn cpu_batch_work(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<CpuPcsWork, &'static str>;
    /// The actual suite schedule, including the distinct stacked Seal path.
    fn cpu_iopp_work(&self, height: usize, compact: bool) -> Result<CpuPcsWork, &'static str>;
    /// Capacity bound for the materialized Compact opening, not its writer scratch.
    fn compact_output_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str>;
    fn compact_group_output_need(
        &self,
        batches: &[(&[Dimensions], MlCommitOptions)],
    ) -> Result<usize, &'static str>;
    /// Retained codewords, MMCS tree and an enabled stacked evaluation cache.
    /// Original source matrices remain the caller's separately charged owner.
    fn retained_memory_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str>;

    fn commit_with_options(
        &self,
        evaluations: Vec<&CompressedMatrix<Self::Field>>,
        options: MlCommitOptions,
    ) -> (Self::Commitment, Self::ProverData) {
        assert!(
            options.stacking.is_none() && options.paired.is_none(),
            "this PCS implementation does not support commit-time stacking options"
        );
        self.commit(evaluations)
    }

    /// Open multiple batches of polynomials at a single opening point, without rotation support.
    fn open(
        &self,
        polynomials_batch: Vec<Vec<std::sync::Arc<CompressedMatrix<Self::Field>>>>,
        prover_data: Vec<Self::ProverData>,
        opening_point: &[Self::ExtensionField],
        opened_values: &[Vec<Vec<Self::ExtensionField>>],
        context: &MlOpeningContext,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::BatchProof, Self::Error> {
        self.open_tracked(
            polynomials_batch,
            prover_data,
            opening_point,
            opened_values,
            context,
            OpeningStorage::default(),
            challenger,
        )
    }

    fn open_tracked(
        &self,
        polynomials_batch: Vec<Vec<std::sync::Arc<CompressedMatrix<Self::Field>>>>,
        prover_data: Vec<Self::ProverData>,
        opening_point: &[Self::ExtensionField],
        opened_values: &[Vec<Vec<Self::ExtensionField>>],
        context: &MlOpeningContext,
        storage: OpeningStorage,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::BatchProof, Self::Error>;

    /// Verify multiple batches of polynomial openings at a single opening point, without rotation
    /// support.
    fn verify(
        &self,
        commitments: Vec<Self::Commitment>,
        matrices_size: &[Vec<Dimensions>],
        opening_point: &[Self::ExtensionField],
        opened_values: &[Vec<Vec<Self::ExtensionField>>],
        proof: &Self::BatchProof,
        context: &MlOpeningContext,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::VerificationTrace, Self::Error>;

    /// One authenticated linear functional of base-field source columns.
    /// Coefficients follow trusted batch/matrix/column order, never wire lengths.
    fn open_functional(
        &self,
        polynomials: Vec<Vec<std::sync::Arc<CompressedMatrix<Self::Field>>>>,
        data: Vec<Self::ProverData>,
        point: &[Self::ExtensionField],
        coefficients: &[Vec<Vec<Self::ExtensionField>>],
        target: Self::ExtensionField,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::BatchProof, Self::Error> {
        self.open_functional_tracked(
            polynomials,
            data,
            point,
            coefficients,
            target,
            OpeningStorage::default(),
            challenger,
        )
    }

    fn open_functional_tracked(
        &self,
        polynomials: Vec<Vec<std::sync::Arc<CompressedMatrix<Self::Field>>>>,
        data: Vec<Self::ProverData>,
        point: &[Self::ExtensionField],
        coefficients: &[Vec<Vec<Self::ExtensionField>>],
        target: Self::ExtensionField,
        storage: OpeningStorage,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::BatchProof, Self::Error>;

    fn verify_functional(
        &self,
        commitments: Vec<Self::Commitment>,
        dimensions: &[Vec<Dimensions>],
        point: &[Self::ExtensionField],
        coefficients: &[Vec<Vec<Self::ExtensionField>>],
        target: Self::ExtensionField,
        proof: &Self::BatchProof,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::VerificationTrace, Self::Error>;
}
