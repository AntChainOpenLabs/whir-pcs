use core::fmt::Debug;
use std::{collections::BTreeMap, marker::PhantomData, sync::Arc};

use crate::merkle::Mmcs;
use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;
use serde::{Deserialize, Serialize};

use super::paired::PairedBatchLayout;
use crate::whir::{sumcheck::SumcheckInstanceProof, whir_helpers::StackedBatchLayout};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirPairedPreparation<EF> {
    pub rho: Vec<EF>,
    pub batch_point: Vec<EF>,
    pub point: Vec<EF>,
    pub blocks: Vec<WhirVerifiedBlock<EF>>,
    pub observations: Vec<WhirObservedClaim<EF>>,
    pub events: super::paired::PairedTranscriptLayout,
    /// The driver's q vectors, moved here after successful verification.
    /// Block weights occupy consecutive tail lanes in their pool's vector.
    pub coefficients: CoefficientsByHeight<EF>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirObservedClaim<EF> {
    pub batch_idx: usize,
    pub source_idx: usize,
    pub column_idx: usize,
    pub value: EF,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirVerifiedBlock<EF> {
    pub batch_idx: usize,
    pub matrix_idx: usize,
    pub block_idx: usize,
    pub global_block_idx: usize,
    pub active: bool,
    pub sources: Vec<Option<(usize, usize)>>,
    pub values: Vec<EF>,
    pub gamma: EF,
    pub claim: EF,
}

pub type CoefficientsByHeight<EF> = BTreeMap<usize, Vec<((usize, usize), Vec<EF>)>>;
pub(crate) type SharedMmcsProverData<F, InputMmcs> =
    Arc<<InputMmcs as Mmcs<F>>::ProverData<RowMajorMatrix<F>>>;
pub(crate) type StackedProverDataParts<F, InputMmcs> =
    (SharedMmcsProverData<F, InputMmcs>, StackedCommitmentData<F>);

/// Compact arithmetic facts emitted by the successful WHIR verifier pass.
/// These values are semantic sources, not AIR rows or padded matrices.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirVerificationTrace<EF> {
    pub paired: Option<WhirPairedPreparation<EF>>,
}

mod option_arc_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Serialize};

    pub(crate) fn serialize<T, S>(value: &Option<Arc<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Serialize,
        S: serde::Serializer,
    {
        value.as_deref().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, T, D>(deserializer: D) -> Result<Option<Arc<T>>, D::Error>
    where
        T: Deserialize<'de>,
        D: serde::Deserializer<'de>,
    {
        Option::<T>::deserialize(deserializer).map(|value| value.map(Arc::new))
    }
}

#[derive(Debug)]
pub enum WhirError<CommitMmcsErr> {
    CommitPhaseMmcsError(CommitMmcsErr),
    CommitmentCheckFailed,
    SumcheckPhaseError,
    FinalPolyMismatch,
    CannotFindPowWitness,
    InvalidPowWitness,
    InvalidInputError,
    FriFinalStepMisMatch,
}

/// Batch opening proof for the WHIR PCS.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "Witness: Serialize, InputProof: Serialize",
    deserialize = "Witness: Deserialize<'de>, InputProof: Deserialize<'de>"
))]
pub struct WhirProof<F: Field, M: Mmcs<F>, Witness, InputProof> {
    /// `Some(log_height)` when the proof opens commit-local stacked batches.
    /// `None` uses the paired/non-stacked opening path.
    #[serde(default)]
    pub stack_log_height: Option<usize>,
    pub sumcheck_transcript: SumcheckInstanceProof<F>,
    pub iopp_oracles: Vec<M::Commitment>,
    /// Out-of-domain evaluations sampled after each non-final WHIR round.
    /// Empty when OOD sampling is absent on the single-query path.
    #[serde(default)]
    pub ood_values: Vec<F>,
    /// Optional per-round IOPP query payload.
    ///
    /// When `Some`, each committed IOPP group has its own query phase and
    /// query count. This is the first WHIR-style structural step: query
    /// payloads are grouped by committed round instead of by one global FRI
    /// path. In the stacked path this also enables OOD sampling and gamma
    /// accumulation between WHIR rounds.
    #[serde(default)]
    pub round_iopp: Option<WhirRoundQueryProof<F, M, Witness>>,
    /// Input PCS batch openings. Type-erased: callers fix this via the
    /// `InputProof` type parameter (typically [`WhirInputProof`]).
    pub query_openings: InputProof,
    /// Proof-of-work witness for the batching phase `[nonce, witness]`.
    pub grinding_batching_witness: Vec<Witness>,
    /// Compact preterminal folding work, flattened as [nonce, witness] pairs.
    pub compact_folding_witnesses: Vec<Witness>,
    /// Proof-of-work witness for the query phase `[nonce, witness]`.
    pub grinding_query_witness: Vec<Witness>,
    /// Final polynomial evaluations, with length `1 << final_log_height`.
    pub final_poly: Vec<F>,
    /// Shared authentication paths for Compact scalar IOPP groups.
    pub iopp_pruned: Option<PrunedIoppOpenings<F, M>>,
    /// Stacking reduction proof. Present when the stacked path uses the
    /// fresh-y eval-unification sumcheck (soundness fix: avoids reusing
    /// sumcheck random challenges z as selector coefficients).
    ///
    /// Contains the batched eval-unification sumcheck transcript and the
    /// per-stacked-column evaluations F_c(u) at the unified random point u
    /// produced by that sumcheck.
    #[serde(default)]
    pub stacking_reduction: Option<StackingReductionProof<F>>,
}

/// Per-round IOPP query proof for WHIR-style openings.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "Witness: Serialize", deserialize = "Witness: Deserialize<'de>"))]
pub struct WhirRoundQueryProof<F: Field, M: Mmcs<F>, Witness> {
    /// Path-pruned per-round IOPP openings. Each committed group keeps its
    /// own query set, unique opened rows, and merged Merkle proof.
    pub pruned: Option<WhirRoundPrunedQueryProof<F, M>>,
    /// One query-phase proof-of-work witness per committed IOPP group.
    /// Each entry has shape `[nonce, witness]`.
    pub query_witnesses: Vec<Vec<Witness>>,
    /// Per-round folding proof-of-work witnesses. `folding_witnesses[r]` is a
    /// flattened list `[nonce_0, witness_0, nonce_1, witness_1, ...]` with one
    /// `[nonce, witness]` pair after each fold inside committed IOPP group `r`.
    /// Empty (len 0) when `grinding_bits_folding == 0`.
    #[serde(default)]
    pub folding_witnesses: Vec<Vec<Witness>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct WhirRoundPrunedQueryProof<F: Field, M: Mmcs<F>> {
    /// `rounds[r]` authenticates the unique opened rows for committed IOPP
    /// group `r`.
    pub rounds: Vec<WhirPrunedIoppRound<F, M>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct WhirPrunedIoppRound<F: Field, M: Mmcs<F>> {
    /// One merged Merkle proof for the sorted+deduped row indices of this
    /// committed group.
    pub pruned_proof: M::PrunedProof,
    /// Unique opened rows in the same sorted+deduped order as
    /// `pruned_proof`. Shape: `[unique_slot][matrix_idx=0][row_values]`.
    pub opened_rows: Vec<Vec<Vec<F>>>,
    /// Query index -> unique row slot in `opened_rows`.
    pub query_to_unique_slot: Vec<u32>,
}

/// Functional stacking reduction binding original opening claims to physical columns.
/// A degree-two sumcheck reduces the weighted claims to one endpoint, where the
/// verifier reconstructs the coefficients of the physical column evaluations.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct StackingReductionProof<F: Field> {
    /// Stacking reduction sumcheck transcript (L rounds, degree 2).
    pub sumcheck: SumcheckInstanceProof<F>,
    /// Physical column evaluations at the functional stacking endpoint.
    pub physical_evaluations: Vec<F>,
}

/// Input-opening payload for [`WhirProof`].
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct WhirInputProof<F: Field, InputMmcs: Mmcs<F>> {
    pub pruned: Option<PrunedQueryOpenings<F, InputMmcs>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct PrunedIoppOpenings<F: Field, M: Mmcs<F>> {
    pub round_pruned_proofs: Vec<M::PrunedProof>,
    pub round_opened_values: Vec<Vec<Vec<Vec<F>>>>,
    pub query_to_unique_slot: Vec<Vec<u32>>,
}

/// Path-pruned PCS openings with one merged Merkle proof per committed input batch.
///
/// Note: `M` is the **input** MMCS (`InputMmcs`) and `F` is the **base**
/// field (input/leaf field), not the extension field. Each round still has
/// the same `Q` queries but a different `max_log_height` (per-batch).
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct PrunedQueryOpenings<F: Field, M: Mmcs<F>> {
    /// Per-round pruned proof. `round_pruned[r]` carries Q query paths merged
    /// by BFS schedule for round r's input MMCS. Length = num_rounds.
    pub round_pruned: Vec<<M as Mmcs<F>>::PrunedProof>,
    /// Opened values by `[batch][unique_slot][matrix][col]`.
    pub round_opened_values: Vec<Vec<Vec<Vec<F>>>>,
    /// Per-round query->unique-slot hint. `query_to_unique_slot[r][q]` is the
    /// slot index in the BFS-merged unique-leaves array that query q falls
    /// into for round r. Used by the circuit-side BFS layer-walk gadget.
    pub query_to_unique_slot: Vec<Vec<u32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhirRoundQueryConfig {
    pub num_queries: usize,
    pub grinding_bits_query: usize,
    pub grinding_bits_folding: usize,
}

impl WhirRoundQueryConfig {
    pub const fn with_folding_pow(
        num_queries: usize,
        grinding_bits_query: usize,
        grinding_bits_folding: usize,
    ) -> Self {
        Self { num_queries, grinding_bits_query, grinding_bits_folding }
    }
}

/// A single committed IOPP round, counted down from `num_vars`.
#[derive(Debug, Clone, Copy)]
pub struct CommitGroup {
    pub start_round: usize,
    pub log_folding: usize,
}

/// A committed WHIR round with its Reed-Solomon domain parameters.
///
/// `start_round`/`log_folding` describe how many multilinear variables are
/// folded by sumcheck. `codeword_log` describes the committed RS domain for
/// this round. In reduced-rate WHIR the polynomial loses `log_folding`
/// variables, while the RS domain only loses one bit per committed round.
#[derive(Debug, Clone, Copy)]
pub struct WhirRoundSchedule {
    pub start_round: usize,
    pub log_folding: usize,
    pub codeword_log: usize,
    pub log_blowup: usize,
}

impl WhirRoundSchedule {
    pub const fn poly_log_after(self) -> usize {
        self.start_round - self.log_folding
    }

    pub const fn row_log_height(self) -> usize {
        self.codeword_log - self.log_folding
    }
}

/// Generates a uniform cross-round folding schedule for `num_groups` committed
/// IOPP groups that together cover `active_rounds` sumcheck variables.
///
/// Each group gets `active_rounds / num_groups` rounds, with the first
/// `active_rounds % num_groups` groups receiving one extra round.
///
/// # Examples
///
/// ```text
/// compute_uniform_log_foldings(14, 4) => [4, 4, 3, 3]   // 14 = 4+4+3+3
/// compute_uniform_log_foldings(16, 3) => [6, 5, 5]       // 16 = 6+5+5
/// compute_uniform_log_foldings(12, 3) => [4, 4, 4]       // 12 = 4+4+4
/// ```
pub fn compute_uniform_log_foldings(active_rounds: usize, num_groups: usize) -> Vec<usize> {
    if num_groups == 0 || active_rounds == 0 {
        return Vec::new();
    }
    let base = active_rounds / num_groups;
    let remainder = active_rounds % num_groups;
    (0..num_groups).map(|i| if i < remainder { base + 1 } else { base }).collect()
}

pub fn compute_commit_schedule_with_log_foldings(
    num_vars: usize,
    k: usize,
    log_foldings: &[usize],
) -> Vec<CommitGroup> {
    let active_rounds = num_vars.saturating_sub(k);
    let mut remaining = active_rounds;
    let mut start_round = num_vars;
    let mut groups = Vec::new();

    for &requested in log_foldings {
        if remaining == 0 {
            break;
        }
        if requested == 0 {
            continue;
        }
        let log_folding = requested.min(remaining);
        groups.push(CommitGroup { start_round, log_folding });
        start_round -= log_folding;
        remaining -= log_folding;
    }

    while remaining > 0 {
        groups.push(CommitGroup { start_round, log_folding: 1 });
        start_round -= 1;
        remaining -= 1;
    }
    groups
}

pub fn compute_reduced_rate_commit_schedule(
    num_vars: usize,
    k: usize,
    initial_log_blowup: usize,
    log_foldings: &[usize],
) -> Option<Vec<WhirRoundSchedule>> {
    let initial_codeword_log = num_vars.checked_add(initial_log_blowup)?;
    compute_commit_schedule_with_log_foldings(num_vars, k, log_foldings)
        .into_iter()
        .enumerate()
        .map(|(round_idx, group)| {
            let codeword_log = initial_codeword_log.checked_sub(round_idx)?;
            if group.start_round > codeword_log
                || group.log_folding == 0
                || group.log_folding > codeword_log
            {
                return None;
            }
            Some(WhirRoundSchedule {
                start_round: group.start_round,
                log_folding: group.log_folding,
                codeword_log,
                log_blowup: codeword_log - group.start_round,
            })
        })
        .collect()
}

#[derive(Debug)]
pub struct WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger> {
    pub(crate) mmcs: InputMmcs,
    pub config: WhirConfig<FriMmcs>,
    pub(crate) dft: super::evals_dft::EvalsDft<F>,
    _phantom: PhantomData<(F, EF, Challenger)>,
}

/// WHIR codeword rate, fold schedule, query count and proof-of-work parameters.
#[derive(Debug)]
pub struct WhirIoppConfig<M> {
    pub log_blowup: usize,
    pub num_queries: usize,
    pub grinding_bits_query: usize,
    pub grinding_bits_batching: usize,
    pub grinding_bits_folding: usize,
    pub log_final_poly_len: usize,
    pub cross_round_log_foldings: Vec<usize>,
    pub num_committed_groups: Option<usize>,
    pub mmcs: M,
}

/// Complete parameter set for the WHIR multilinear PCS.
///
/// `fri.log_final_poly_len` is the early-stop parameter: the IOPP stops once
/// the current polynomial has `2^log_final_poly_len` evaluations, while
/// sumcheck continues to bind the remaining variables.
///
/// `fri.cross_round_log_foldings` is the sparse IOPP commit schedule in the
/// stacked WHIR path.
#[derive(Debug)]
pub struct WhirConfig<FriMmcs> {
    pub fri: WhirIoppConfig<FriMmcs>,
    /// Optional WHIR per-round query schedule.
    ///
    /// When absent, WHIR uses the single global query phase controlled by
    /// `fri.num_queries` and `fri.grinding_bits_query`. When present, each
    /// committed IOPP group gets an independent query phase. If the vector is
    /// shorter than the number of committed groups, the remaining groups fall
    /// back to the global query parameters; extra entries are ignored.
    pub round_queries: Option<Vec<WhirRoundQueryConfig>>,
    pub round_ood_samples: usize,
    pub stacked_column_alignment: Option<usize>,
}

impl<FriMmcs> WhirConfig<FriMmcs> {
    pub const fn new(fri: WhirIoppConfig<FriMmcs>) -> Self {
        Self { fri, round_queries: None, round_ood_samples: 1, stacked_column_alignment: None }
    }

    pub fn with_stacked_column_alignment(mut self, alignment: usize) -> Self {
        assert!(alignment > 0, "stacked column alignment must be positive");
        self.stacked_column_alignment = Some(alignment);
        self
    }

    pub fn with_cross_round_log_foldings(mut self, log_foldings: Vec<usize>) -> Self {
        assert!(
            log_foldings.iter().all(|&log_folding| log_folding > 0),
            "cross-round log foldings must be positive"
        );
        self.fri.cross_round_log_foldings = log_foldings;
        self
    }

    pub fn with_round_query_counts(mut self, num_queries: Vec<usize>) -> Self {
        assert!(
            num_queries.iter().all(|&num_queries| num_queries > 0),
            "per-round query counts must be positive"
        );
        let folding_bits = self.fri.grinding_bits_folding;
        self.round_queries = Some(
            num_queries
                .into_iter()
                .map(|num_queries| {
                    WhirRoundQueryConfig::with_folding_pow(
                        num_queries,
                        self.fri.grinding_bits_query,
                        folding_bits,
                    )
                })
                .collect(),
        );
        self
    }

    pub fn with_round_ood_samples(mut self, count: usize) -> Self {
        assert!(count != 0, "at least one out-of-domain sample is required");
        self.round_ood_samples = count;
        self
    }

    pub fn round_query_configs(&self, num_rounds: usize) -> Option<Vec<WhirRoundQueryConfig>> {
        let configured = self.round_queries.as_ref()?;
        Some(
            (0..num_rounds)
                .map(|idx| {
                    configured.get(idx).copied().unwrap_or_else(|| {
                        WhirRoundQueryConfig::with_folding_pow(
                            self.fri.num_queries,
                            self.fri.grinding_bits_query,
                            self.fri.grinding_bits_folding,
                        )
                    })
                })
                .collect(),
        )
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "InputMmcs::ProverData<RowMajorMatrix<F>>: Serialize",
    deserialize = "InputMmcs::ProverData<RowMajorMatrix<F>>: serde::de::DeserializeOwned"
))]
pub struct WhirPcsProverData<F: Field, InputMmcs: Mmcs<F>> {
    #[serde(with = "option_arc_serde")]
    pub(crate) mmcs_prover_data: Option<SharedMmcsProverData<F, InputMmcs>>,
    pub(crate) stacked: Option<StackedCommitmentData<F>>,
    pub(crate) paired: Option<PairedBatchLayout>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub(crate) struct StackedCommitmentData<F: Field> {
    pub(crate) layout: StackedBatchLayout,
    #[serde(default, with = "option_arc_serde")]
    pub(crate) cached_evaluations: Option<Arc<RowMajorMatrix<F>>>,
}

impl<F: Field, InputMmcs: Mmcs<F>> WhirPcsProverData<F, InputMmcs> {
    pub(crate) fn unstacked(mmcs_prover_data: InputMmcs::ProverData<RowMajorMatrix<F>>) -> Self {
        Self { mmcs_prover_data: Some(Arc::new(mmcs_prover_data)), stacked: None, paired: None }
    }

    pub(crate) fn stacked(
        mmcs_prover_data: InputMmcs::ProverData<RowMajorMatrix<F>>,
        layout: StackedBatchLayout,
        cached_evaluations: Option<RowMajorMatrix<F>>,
    ) -> Self {
        Self {
            mmcs_prover_data: Some(Arc::new(mmcs_prover_data)),
            paired: None,
            stacked: Some(StackedCommitmentData {
                layout,
                cached_evaluations: cached_evaluations.map(Arc::new),
            }),
        }
    }

    pub(crate) fn into_stacked(self) -> Result<StackedProverDataParts<F, InputMmcs>, ()> {
        let Self { mmcs_prover_data, stacked, paired: _ } = self;
        Ok((mmcs_prover_data.ok_or(())?, stacked.ok_or(())?))
    }

    pub fn resident_data(&self) -> Option<&InputMmcs::ProverData<RowMajorMatrix<F>>> {
        self.mmcs_prover_data.as_deref()
    }

    pub(crate) fn into_resident(self) -> Result<SharedMmcsProverData<F, InputMmcs>, ()> {
        self.mmcs_prover_data.ok_or(())
    }

    pub fn stacked_layout(&self) -> Option<&StackedBatchLayout> {
        self.stacked.as_ref().map(|stacked| &stacked.layout)
    }

    pub(crate) fn stacked_log_height(&self) -> Option<usize> {
        self.stacked_layout().map(|layout| layout.log_height)
    }
}

impl<Val, InputMmcs, FriMmcs, EF, Challenger> WhirPcs<Val, InputMmcs, FriMmcs, EF, Challenger> {
    pub fn input_mmcs(&self) -> &InputMmcs {
        &self.mmcs
    }

    pub const fn from_config(mmcs: InputMmcs, config: WhirConfig<FriMmcs>) -> Self {
        Self {
            mmcs,
            config,
            dft: super::evals_dft::EvalsDft { shared: None },
            _phantom: PhantomData,
        }
    }
    pub fn set_cpu_twiddles(&mut self, bank: Arc<super::EvalsTwiddles<Val>>) {
        self.dft.shared = Some(bank);
    }
    pub fn cpu_twiddles(&self) -> Option<Arc<super::EvalsTwiddles<Val>>> {
        self.dft.shared.clone()
    }
    pub(crate) fn with_evals_dft<R>(
        &self,
        f: impl FnOnce(&super::evals_dft::EvalsDft<Val>) -> R,
    ) -> R {
        f(&self.dft)
    }

    /// Blowup used by both host and device main-commit backends.
    pub const fn device_commit_log_blowup(&self) -> usize {
        self.config.fri.log_blowup
    }

    fn effective_log_foldings(&self, num_vars: usize, k: usize) -> Vec<usize> {
        if let Some(n) = self.config.fri.num_committed_groups {
            let active = num_vars.saturating_sub(k);
            compute_uniform_log_foldings(active, n)
        } else {
            self.config.fri.cross_round_log_foldings.clone()
        }
    }

    pub(crate) fn commit_schedule(&self, num_vars: usize, k: usize) -> Vec<CommitGroup> {
        let log_foldings = self.effective_log_foldings(num_vars, k);
        compute_commit_schedule_with_log_foldings(num_vars, k, &log_foldings)
    }

    pub fn whir_round_schedule(&self, num_vars: usize, k: usize) -> Option<Vec<WhirRoundSchedule>> {
        let log_foldings = self.effective_log_foldings(num_vars, k);
        compute_reduced_rate_commit_schedule(num_vars, k, self.config.fri.log_blowup, &log_foldings)
    }
}

/// Vector allocation bytes plus nested owned allocations. Inline headers belong
/// to the enclosing owner; lengths are never substituted for capacities.
pub fn vector_owned_bytes<T>(values: &Vec<T>, nested: impl Fn(&T) -> usize) -> usize {
    values.capacity() * std::mem::size_of::<T>() + values.iter().map(nested).sum::<usize>()
}

impl<F: Field, M: Mmcs<F>> WhirInputProof<F, M> {
    pub fn owned_bytes(&self, pruned: impl Fn(&M::PrunedProof) -> usize) -> usize {
        self.pruned.as_ref().map_or(0, |p| {
            vector_owned_bytes(&p.round_pruned, &pruned)
                + vector_owned_bytes(&p.round_opened_values, |round| {
                    vector_owned_bytes(round, |slot| {
                        vector_owned_bytes(slot, |row| vector_owned_bytes(row, |_| 0))
                    })
                })
                + vector_owned_bytes(&p.query_to_unique_slot, |round| {
                    vector_owned_bytes(round, |_| 0)
                })
        })
    }
}

impl<F: Field, M: Mmcs<F>, W, I> WhirProof<F, M, W, I> {
    /// Digest payload ownership is supplied by the concrete PCS binding.
    pub fn owned_bytes(
        &self,
        input: impl Fn(&I) -> usize,
        pruned: impl Fn(&M::PrunedProof) -> usize,
        commitment: impl Fn(&M::Commitment) -> usize,
    ) -> usize {
        let sumcheck = |proof: &SumcheckInstanceProof<F>| {
            vector_owned_bytes(&proof.uni_polys, |poly| vector_owned_bytes(&poly.coeffs, |_| 0))
        };
        let mut bytes = sumcheck(&self.sumcheck_transcript)
            + vector_owned_bytes(&self.iopp_oracles, commitment)
            + vector_owned_bytes(&self.ood_values, |_| 0)
            + vector_owned_bytes(&self.grinding_batching_witness, |_| 0)
            + vector_owned_bytes(&self.compact_folding_witnesses, |_| 0)
            + vector_owned_bytes(&self.grinding_query_witness, |_| 0)
            + vector_owned_bytes(&self.final_poly, |_| 0)
            + input(&self.query_openings);
        if let Some(p) = &self.iopp_pruned {
            bytes += vector_owned_bytes(&p.round_pruned_proofs, &pruned)
                + vector_owned_bytes(&p.round_opened_values, |round| {
                    vector_owned_bytes(round, |slot| {
                        vector_owned_bytes(slot, |row| vector_owned_bytes(row, |_| 0))
                    })
                })
                + vector_owned_bytes(&p.query_to_unique_slot, |round| {
                    vector_owned_bytes(round, |_| 0)
                });
        }
        if let Some(p) = &self.round_iopp {
            bytes +=
                vector_owned_bytes(&p.query_witnesses, |round| vector_owned_bytes(round, |_| 0))
                    + vector_owned_bytes(&p.folding_witnesses, |round| {
                        vector_owned_bytes(round, |_| 0)
                    });
            if let Some(p) = &p.pruned {
                bytes += vector_owned_bytes(&p.rounds, |round| {
                    pruned(&round.pruned_proof)
                        + vector_owned_bytes(&round.opened_rows, |slot| {
                            vector_owned_bytes(slot, |row| vector_owned_bytes(row, |_| 0))
                        })
                        + vector_owned_bytes(&round.query_to_unique_slot, |_| 0)
                });
            }
        }
        if let Some(p) = &self.stacking_reduction {
            bytes += sumcheck(&p.sumcheck) + vector_owned_bytes(&p.physical_evaluations, |_| 0);
        }
        bytes
    }
}
