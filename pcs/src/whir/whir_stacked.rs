use super::evals_dft::EvalsDft;
use crate::{
    merkle::Mmcs,
    whir::transcript::{CanObserve, FieldChallenger, GrindingChallenger},
};
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Dimensions, Matrix};
use p3_maybe_rayon::prelude::*;
use p3_util::reverse_bits_len;

use crate::{
    utils::{
        eqpoly::EqPolynomial, math::compute_dotproduct_mix, mlpoly::MultilinearPolynomial,
        unipoly::UniPoly,
    },
    whir::{
        mlpcs::OpeningStorage,
        profile,
        sumcheck::SumcheckInstanceProof,
        whir_helpers::{unique_query_slots, StackedBatchCoefficients, StackedBatchLayout},
        whir_types::{
            PrunedQueryOpenings, SharedMmcsProverData, StackingReductionProof, WhirError,
            WhirInputProof, WhirPcs, WhirPcsProverData, WhirProof, WhirPrunedIoppRound,
            WhirRoundPrunedQueryProof, WhirRoundQueryConfig, WhirRoundQueryProof,
            WhirRoundSchedule,
        },
    },
};

type WhirStackedResult<FriMmcs, EF, T> = Result<T, WhirError<<FriMmcs as Mmcs<EF>>::Error>>;
type SumcheckRounds<EF> = (Vec<UniPoly<EF>>, Vec<EF>);
type StackedWhirProof<F, InputMmcs, FriMmcs, EF> =
    WhirProof<EF, FriMmcs, F, WhirInputProof<F, InputMmcs>>;
type StackedProofResult<F, InputMmcs, FriMmcs, EF> =
    WhirStackedResult<FriMmcs, EF, StackedWhirProof<F, InputMmcs, FriMmcs, EF>>;
type PrunedIoppRowsResult<FriMmcs, EF> =
    WhirStackedResult<FriMmcs, EF, (Vec<usize>, WhirPrunedIoppRound<EF, FriMmcs>)>;

struct StackedWhirRoundOutput<F: Field, InputMmcs: Mmcs<F>, EF: Field, FriMmcs: Mmcs<EF>> {
    pruned_iopp_round: WhirPrunedIoppRound<EF, FriMmcs>,
    query_witness: Vec<F>,
    folding_witness: Vec<F>,
    first_round_input_openings: Option<WhirInputProof<F, InputMmcs>>,
    sumcheck_polys: Vec<UniPoly<EF>>,
}

struct StackedOpeningPreparation<F: Field, InputMmcs: Mmcs<F>, EF: Field> {
    combined_evals: Vec<EF>,
    running_claim: EF,
    opening_point: Vec<EF>,
    stacked_data: Vec<SharedMmcsProverData<F, InputMmcs>>,
    reduction_proof: Option<StackingReductionProof<EF>>,
}

struct StackedWhirProverState<'a, F: Field, InputMmcs: Mmcs<F>, EF: Field, FriMmcs: Mmcs<EF>> {
    stack_log_height: usize,
    stacked_data: &'a mut Vec<SharedMmcsProverData<F, InputMmcs>>,
    query_storage: &'a mut Vec<std::sync::Arc<dyn Send + Sync>>,
    dft: &'a EvalsDft<F>,
    current_polys: &'a mut Vec<MultilinearPolynomial<EF>>,
    running_claim: &'a mut EF,
    iopp_commitments: &'a mut Vec<FriMmcs::Commitment>,
    iopp_prover_data: &'a mut Option<FriMmcs::ProverData<RowMajorMatrix<EF>>>,
    ood_values: &'a mut Vec<EF>,
    final_poly_evals: &'a mut Vec<EF>,
    consumed_rounds: &'a mut usize,
}

struct SymbolicWeightTerm<EF> {
    coeff: EF,
    point: Vec<EF>,
}

impl<F, InputMmcs, FriMmcs, EF, Challenger> WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger>
where
    F: TwoAdicField + 'static,
    InputMmcs: Mmcs<F> + Send + Sync,
    InputMmcs::ProverData<RowMajorMatrix<F>>: Send + Sync,
    FriMmcs: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    Challenger:
        FieldChallenger<F> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = F>,
{
    fn pow2_ext_point(z: EF, len: usize) -> Vec<EF> {
        let mut powers = Vec::with_capacity(len);
        let mut cur = z;
        for _ in 0..len {
            powers.push(cur);
            cur *= cur;
        }
        powers
    }

    fn accumulate_eq_evals(target: &mut [EF], point: &[EF], scale: EF) {
        let eq_evals = EqPolynomial::new(point.to_vec()).evals();
        debug_assert_eq!(target.len(), eq_evals.len());
        target.par_iter_mut().zip(eq_evals.par_iter()).for_each(|(acc, eq)| *acc += scale * *eq);
    }

    fn eq_eval(left: EF, right: EF) -> EF {
        left * right + (EF::one() - left) * (EF::one() - right)
    }

    fn fold_symbolic_weight_terms(
        terms: &mut [SymbolicWeightTerm<EF>],
        alpha: EF,
    ) -> WhirStackedResult<FriMmcs, EF, ()> {
        for term in terms {
            let point = term.point.pop().ok_or(WhirError::InvalidInputError)?;
            term.coeff *= Self::eq_eval(point, alpha);
        }
        Ok(())
    }

    fn evaluate_mle_evals_at_point(
        evals: &[EF],
        point: &[EF],
    ) -> WhirStackedResult<FriMmcs, EF, EF> {
        if evals.len() != (1usize << point.len()) {
            return Err(WhirError::InvalidInputError);
        }
        if evals.is_empty() {
            return Err(WhirError::InvalidInputError);
        }

        let mut folded = evals.to_vec();
        for &alpha in point.iter().rev() {
            let half = folded.len() / 2;
            for idx in 0..half {
                let even = folded[2 * idx];
                let odd = folded[2 * idx + 1];
                folded[idx] = even + alpha * (odd - even);
            }
            folded.truncate(half);
        }
        folded.first().copied().ok_or(WhirError::InvalidInputError)
    }

    fn symbolic_final_accumulator(
        final_poly: &[EF],
        terms: &[SymbolicWeightTerm<EF>],
    ) -> WhirStackedResult<FriMmcs, EF, EF> {
        let mut acc = EF::zero();
        for term in terms {
            acc += term.coeff * Self::evaluate_mle_evals_at_point(final_poly, &term.point)?;
        }
        Ok(acc)
    }

    fn codeword_query_point(
        row_index: usize,
        codeword_log_height: usize,
        mle_vars: usize,
        log_blowup: usize,
    ) -> Vec<EF> {
        if mle_vars == 0 {
            return Vec::new();
        }
        // Match `encode_to_codeword`: skipped DFT keeps bit-reversed output
        // for nonzero blowup, and the MLE table folds bottom variables first.
        let exponent = if log_blowup == 0 {
            row_index
        } else {
            reverse_bits_len(row_index, codeword_log_height)
        };
        let z = EF::two_adic_generator(codeword_log_height).exp_u64(exponent as u64);
        let mut point = Self::pow2_ext_point(z, mle_vars);
        point.reverse();
        point
    }

    pub(crate) fn commit_iopp_codeword(
        &self,
        evals: &[EF],
        log_folding: usize,
        log_blowup: usize,
        dft: &EvalsDft<F>,
        challenger: &mut Challenger,
    ) -> (FriMmcs::Commitment, FriMmcs::ProverData<RowMajorMatrix<EF>>) {
        let codeword = profile::time("open.whir_iopp_encode_dft_ms", || {
            self.encode_to_codeword(evals, log_blowup, dft)
        });
        let (root, tree) = profile::time("open.whir_iopp_leaf_hash_and_tree_ms", || {
            self.config.fri.mmcs.commit_matrix(RowMajorMatrix::new(codeword, 1usize << log_folding))
        });
        challenger.observe(root.clone());
        (root, tree)
    }

    pub(crate) fn prove_sumcheck_rounds(
        running_claim: &mut EF,
        num_rounds: usize,
        current_polys: &mut Vec<MultilinearPolynomial<EF>>,
        challenger: &mut Challenger,
    ) -> WhirStackedResult<FriMmcs, EF, SumcheckRounds<EF>> {
        let (sc_proof, challenges, _) = profile::time("open.whir_sumcheck_rounds_ms", || {
            SumcheckInstanceProof::sumcheck_prove_interleaved_pair_products(
                running_claim,
                num_rounds,
                current_polys,
                challenger,
            )
        })
        .map_err(|_| WhirError::SumcheckPhaseError)?;
        let final_challenge = challenges.last().ok_or(WhirError::InvalidInputError)?;
        let final_poly = sc_proof.uni_polys.last().ok_or(WhirError::InvalidInputError)?;
        *running_claim = final_poly.evaluate(final_challenge);
        Ok((sc_proof.uni_polys, challenges))
    }

    pub(crate) fn prove_sumcheck_rounds_with_folding_pow(
        &self,
        running_claim: &mut EF,
        num_rounds: usize,
        current_polys: &mut Vec<MultilinearPolynomial<EF>>,
        challenger: &mut Challenger,
        folding_bits: impl Fn(usize) -> usize,
    ) -> WhirStackedResult<FriMmcs, EF, (SumcheckRounds<EF>, Vec<F>)> {
        let mut uni_polys = Vec::with_capacity(num_rounds);
        let mut challenges = Vec::with_capacity(num_rounds);
        let mut folding_witness = Vec::with_capacity(2 * num_rounds);

        for round in 0..num_rounds {
            let uni_poly = SumcheckInstanceProof::<F>::interleaved_pair_product_round(
                *running_claim,
                current_polys,
            );
            for &coefficient in &uni_poly.coeffs {
                challenger.observe_ext_element(coefficient);
            }
            let bits = folding_bits(round);
            if bits > 0 {
                folding_witness.extend(self.find_pow_witness(challenger, bits)?);
            }
            let challenge = challenger.sample_ext_element();
            *running_claim = uni_poly.evaluate(&challenge);
            current_polys.par_iter_mut().for_each(|poly| {
                poly.bound_poly_var_bottom(&challenge);
            });
            uni_polys.push(uni_poly);
            challenges.push(challenge);
        }

        Ok(((uni_polys, challenges), folding_witness))
    }

    fn open_stacked_input_batches_pruned(
        &self,
        query_points: &[usize],
        stacked_data: &[SharedMmcsProverData<F, InputMmcs>],
    ) -> WhirInputProof<F, InputMmcs> {
        let (_, query_to_unique_slot) = unique_query_slots(query_points);
        let round_results = profile::time("open.whir_input_mmcs_open_ms", || {
            stacked_data
                .par_iter()
                .map(|mmcs_prover_data| {
                    let (opened_values, pruned_proof) =
                        self.mmcs.open_batch_pruned(query_points, mmcs_prover_data.as_ref());
                    (pruned_proof, opened_values)
                })
                .collect::<Vec<_>>()
        });

        let mut round_pruned = Vec::with_capacity(round_results.len());
        let mut round_opened_values = Vec::with_capacity(round_results.len());
        for (pruned_proof, opened_values) in round_results {
            round_pruned.push(pruned_proof);
            round_opened_values.push(opened_values);
        }

        WhirInputProof {
            pruned: Some(PrunedQueryOpenings {
                round_pruned,
                round_opened_values,
                query_to_unique_slot: vec![query_to_unique_slot; stacked_data.len()],
            }),
        }
    }

    fn open_iopp_rows_pruned(
        &self,
        query_points: &[usize],
        commit: &FriMmcs::ProverData<RowMajorMatrix<EF>>,
        log_folding: usize,
    ) -> PrunedIoppRowsResult<FriMmcs, EF> {
        let row_width = 1usize << log_folding;
        let row_indices = query_points.iter().map(|point| point >> log_folding).collect::<Vec<_>>();
        let (unique_indices, query_to_unique_slot) = unique_query_slots(&row_indices);
        let (opened_rows, pruned_proof) = profile::time("open.whir_iopp_mmcs_open_ms", || {
            self.config.fri.mmcs.open_batch_pruned(&row_indices, commit)
        });

        if opened_rows.len() != unique_indices.len()
            || opened_rows.iter().any(|row| row.len() != 1 || row[0].len() != row_width)
        {
            return Err(WhirError::InvalidInputError);
        }
        Ok((
            unique_indices,
            WhirPrunedIoppRound { pruned_proof, opened_rows, query_to_unique_slot },
        ))
    }

    fn verify_stacked_input_pruned(
        &self,
        commitment_batch: &[InputMmcs::Commitment],
        stacked_dims_by_batch: &[Vec<Dimensions>],
        coeffs_by_batch: &[StackedBatchCoefficients<EF>],
        query_points: &[usize],
        pruned: &PrunedQueryOpenings<F, InputMmcs>,
    ) -> WhirStackedResult<FriMmcs, EF, Vec<EF>> {
        let num_batches = coeffs_by_batch.len();
        if pruned.round_pruned.len() != num_batches
            || pruned.round_opened_values.len() != num_batches
            || pruned.query_to_unique_slot.len() != num_batches
            || commitment_batch.len() != num_batches
            || stacked_dims_by_batch.len() != num_batches
        {
            return Err(WhirError::InvalidInputError);
        }

        let (sorted_unique, expected_q2u) = unique_query_slots(query_points);
        for batch_idx in 0..num_batches {
            let opened_values = &pruned.round_opened_values[batch_idx];
            let q2u = &pruned.query_to_unique_slot[batch_idx];
            if q2u != &expected_q2u
                || opened_values.len() != sorted_unique.len()
                || stacked_dims_by_batch[batch_idx].len() != 1
                || opened_values.iter().any(|row| {
                    row.len() != 1 || row[0].len() != stacked_dims_by_batch[batch_idx][0].width
                })
            {
                return Err(WhirError::InvalidInputError);
            }
            let recovered = self
                .mmcs
                .recover_pruned_indices(&pruned.round_pruned[batch_idx])
                .ok_or(WhirError::InvalidInputError)?;
            if recovered.iter().map(|&index| index as usize).ne(sorted_unique.iter().copied()) {
                return Err(WhirError::InvalidInputError);
            }
            self.mmcs
                .verify_batch_pruned(
                    &commitment_batch[batch_idx],
                    &stacked_dims_by_batch[batch_idx],
                    opened_values,
                    &pruned.round_pruned[batch_idx],
                )
                .map_err(|_| WhirError::CommitmentCheckFailed)?;
        }

        let mut leaf_sums = Vec::with_capacity(query_points.len());
        for query_idx in 0..query_points.len() {
            let mut leaf_sum = EF::zero();
            for (batch_idx, coeffs) in coeffs_by_batch.iter().enumerate() {
                let slot = pruned.query_to_unique_slot[batch_idx][query_idx] as usize;
                let opened_values = &pruned.round_opened_values[batch_idx][slot];
                if opened_values.len() != 1 {
                    return Err(WhirError::InvalidInputError);
                }
                leaf_sum += compute_dotproduct_mix(&coeffs.column_coeffs, &opened_values[0]);
            }
            leaf_sums.push(leaf_sum);
        }
        Ok(leaf_sums)
    }

    fn verify_iopp_rows_pruned(
        &self,
        commitment: &FriMmcs::Commitment,
        query_points: &[usize],
        current_codeword_log: usize,
        log_folding: usize,
        pruned_round: &WhirPrunedIoppRound<EF, FriMmcs>,
    ) -> WhirStackedResult<FriMmcs, EF, Vec<usize>> {
        if log_folding == 0 || current_codeword_log < log_folding {
            return Err(WhirError::InvalidInputError);
        }
        let row_width = 1usize << log_folding;
        let log_row_height = current_codeword_log - log_folding;
        let row_indices = query_points.iter().map(|point| point >> log_folding).collect::<Vec<_>>();
        let (sorted_unique, expected_q2u) = unique_query_slots(&row_indices);
        if pruned_round.opened_rows.len() != sorted_unique.len()
            || pruned_round.query_to_unique_slot != expected_q2u
        {
            return Err(WhirError::InvalidInputError);
        }
        let recovered = self
            .config
            .fri
            .mmcs
            .recover_pruned_indices(&pruned_round.pruned_proof)
            .ok_or(WhirError::InvalidInputError)?;
        if recovered.iter().map(|&index| index as usize).ne(sorted_unique.iter().copied()) {
            return Err(WhirError::InvalidInputError);
        }
        for opened_row in &pruned_round.opened_rows {
            if opened_row.len() != 1 || opened_row[0].len() != row_width {
                return Err(WhirError::InvalidInputError);
            }
        }

        self.config
            .fri
            .mmcs
            .verify_batch_pruned(
                commitment,
                &[Dimensions { width: row_width, height: 1 << log_row_height }],
                &pruned_round.opened_rows,
                &pruned_round.pruned_proof,
            )
            .map_err(WhirError::CommitPhaseMmcsError)?;

        Ok(sorted_unique)
    }

    fn fold_unique_iopp_rows(
        &self,
        indices: &[usize],
        pruned_round: &WhirPrunedIoppRound<EF, FriMmcs>,
        log_folding: usize,
        log_row_height: usize,
        challenges: &[EF],
    ) -> WhirStackedResult<FriMmcs, EF, Vec<EF>> {
        indices
            .iter()
            .zip(&pruned_round.opened_rows)
            .map(|(&row_index, row)| {
                self.fold_opened_iopp_row(
                    &row[0],
                    row_index,
                    log_folding,
                    log_row_height,
                    challenges,
                )
            })
            .collect()
    }

    fn prove_stacked_whir_query_round(
        &self,
        round_idx: usize,
        round: &WhirRoundSchedule,
        round_schedule: &[WhirRoundSchedule],
        round_config: WhirRoundQueryConfig,
        state: &mut StackedWhirProverState<'_, F, InputMmcs, EF, FriMmcs>,
        challenger: &mut Challenger,
    ) -> WhirStackedResult<FriMmcs, EF, StackedWhirRoundOutput<F, InputMmcs, EF, FriMmcs>> {
        if round.start_round != state.stack_log_height - *state.consumed_rounds {
            return Err(WhirError::InvalidInputError);
        }
        let current_codeword_log = round.codeword_log;
        let log_row_height = round.row_log_height();
        let remaining_dim = round.poly_log_after();
        let ((sumcheck_polys, group_challenges), folding_witness) = self
            .prove_sumcheck_rounds_with_folding_pow(
                state.running_claim,
                round.log_folding,
                state.current_polys,
                challenger,
                |_| round_config.grinding_bits_folding,
            )?;

        let current_tree = state.iopp_prover_data.take().expect("current IOPP tree");
        let is_last_round = round_idx + 1 == round_schedule.len();
        let mut ood = Vec::new();
        if is_last_round {
            *state.final_poly_evals = state.current_polys[0].evals.clone();
            for coeff in state.final_poly_evals.iter() {
                challenger.observe_ext_element(*coeff);
            }
        } else {
            let next_round = round_schedule[round_idx + 1];
            let (root, tree) = self.commit_iopp_codeword(
                &state.current_polys[0].evals,
                next_round.log_folding,
                next_round.log_blowup,
                state.dft,
                challenger,
            );
            state.iopp_commitments.push(root);
            *state.iopp_prover_data = Some(tree);

            // Sample the whole batch from the commitment before observing answers.
            let points = (0..self.config.round_ood_samples)
                .map(|_| Self::pow2_ext_point(challenger.sample_ext_element(), remaining_dim))
                .collect::<Vec<_>>();
            for point in points {
                let value = state.current_polys[0].evaluate_mix(&point);
                challenger.observe_ext_element(value);
                state.ood_values.push(value);
                ood.push((point, value));
            }
        }

        let query_witness = self.find_pow_witness(challenger, round_config.grinding_bits_query)?;
        let query_points = (0..round_config.num_queries)
            .map(|_| challenger.sample_bits(current_codeword_log))
            .collect::<Vec<_>>();

        let first_round_input_openings = if round_idx == 0 {
            let openings =
                self.open_stacked_input_batches_pruned(&query_points, state.stacked_data);
            state.stacked_data.clear();
            state.query_storage.clear();
            Some(openings)
        } else {
            None
        };

        let (unique_indices, pruned_iopp_round) =
            self.open_iopp_rows_pruned(&query_points, &current_tree, round.log_folding)?;
        let gamma = challenger.sample_ext_element();
        let mut gamma_power = gamma;
        for (point, value) in &ood {
            *state.running_claim += gamma_power * *value;
            Self::accumulate_eq_evals(&mut state.current_polys[1].evals, point, gamma_power);
            gamma_power *= gamma;
        }
        for _ in ood.len()..self.config.round_ood_samples {
            gamma_power *= gamma;
        }

        let folded_unique = self.fold_unique_iopp_rows(
            &unique_indices,
            &pruned_iopp_round,
            round.log_folding,
            log_row_height,
            &group_challenges,
        )?;
        for (&query_point, &slot) in
            query_points.iter().zip(&pruned_iopp_round.query_to_unique_slot)
        {
            let row_index = query_point >> round.log_folding;
            *state.running_claim += gamma_power * folded_unique[slot as usize];

            let query_point = Self::codeword_query_point(
                row_index,
                log_row_height,
                remaining_dim,
                round.log_blowup,
            );
            Self::accumulate_eq_evals(&mut state.current_polys[1].evals, &query_point, gamma_power);
            gamma_power *= gamma;
        }

        *state.consumed_rounds += round.log_folding;

        Ok(StackedWhirRoundOutput {
            pruned_iopp_round,
            query_witness,
            folding_witness,
            first_round_input_openings,
            sumcheck_polys,
        })
    }

    fn functional_layouts(
        &self,
        dimensions: &[Vec<Dimensions>],
        coefficients: &[Vec<Vec<EF>>],
        point: &[EF],
        height: usize,
    ) -> WhirStackedResult<FriMmcs, EF, Vec<StackedBatchLayout>> {
        if dimensions.len() != 2
            || coefficients.len() != 2
            || point.len() > height
            || height.checked_add(self.config.fri.log_blowup).is_none_or(|h| h > F::TWO_ADICITY)
        {
            return Err(WhirError::InvalidInputError);
        }
        for (dims, coefficients) in dimensions.iter().zip(coefficients) {
            if dims.len() != coefficients.len() {
                return Err(WhirError::InvalidInputError);
            }
            for (d, a) in dims.iter().zip(coefficients) {
                if d.width != a.len()
                    || d.height == 0
                    || !d.height.is_power_of_two()
                    || (d.height.ilog2() as usize > point.len() && a.iter().any(|c| !c.is_zero()))
                {
                    return Err(WhirError::InvalidInputError);
                }
            }
        }
        dimensions
            .iter()
            .map(|d| {
                StackedBatchLayout::from_dimensions(
                    d,
                    height,
                    self.config.stacked_column_alignment.unwrap_or(EF::D),
                )
                .map_err(|_| WhirError::InvalidInputError)
            })
            .collect()
    }

    pub(crate) fn open_stacked_functional(
        &self,
        polynomials: Vec<Vec<std::sync::Arc<CompressedMatrix<F>>>>,
        data: Vec<WhirPcsProverData<F, InputMmcs>>,
        point: &[EF],
        coefficients: &[Vec<Vec<EF>>],
        target: EF,
        storage: OpeningStorage,
        challenger: &mut Challenger,
    ) -> StackedProofResult<F, InputMmcs, FriMmcs, EF> {
        use crate::whir::whir_helpers::{
            build_stacked_evaluations, prepare_stacked_reduction_with_coefficients,
        };
        if polynomials.len() != 2 || data.len() != 2 {
            return Err(WhirError::InvalidInputError);
        }
        let height = data[0].stacked_log_height().ok_or(WhirError::InvalidInputError)?;
        if data.iter().any(|d| d.paired.is_some() || d.stacked_log_height() != Some(height)) {
            return Err(WhirError::InvalidInputError);
        }
        let dims = polynomials
            .iter()
            .map(|b| {
                b.iter().map(|m| Dimensions { width: m.width(), height: m.height() }).collect()
            })
            .collect::<Vec<_>>();
        let layouts = self.functional_layouts(&dims, coefficients, point, height)?;
        if self
            .config
            .round_query_configs(
                self.commit_schedule(height, self.config.fri.log_final_poly_len.min(height)).len(),
            )
            .is_none()
        {
            return Err(WhirError::InvalidInputError);
        }
        // Real domain separation for the explicit base-column functional mode.
        challenger.observe(F::from_canonical_u32(whir_verify::STACKED_DOMAIN_TAG));
        let mut full_point = point.to_vec();
        full_point.resize(height, EF::zero());
        let mut matrices = Vec::new();
        let mut mmcs = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (((batch, data), layout), coeffs) in
            polynomials.into_iter().zip(data).zip(&layouts).zip(coefficients)
        {
            let (tree, mut stacked) =
                data.into_stacked().map_err(|_| WhirError::InvalidInputError)?;
            if stacked.layout != *layout {
                return Err(WhirError::InvalidInputError);
            }
            let matrix = stacked.cached_evaluations.take().unwrap_or_else(|| {
                std::sync::Arc::new(build_stacked_evaluations(
                    &batch.iter().map(std::sync::Arc::as_ref).collect::<Vec<_>>(),
                    layout,
                ))
            });
            let coeffs =
                layout.sources.iter().map(|s| coeffs[s.matrix_idx][s.base_col]).collect::<Vec<_>>();
            let factors = profile::time("open.functional_factor_ms", || {
                prepare_stacked_reduction_with_coefficients(&matrix, layout, &full_point, &coeffs)
            });
            left.push(factors.left);
            right.push(factors.right);
            matrices.push(matrix);
            mmcs.push(tree);
        }
        drop(storage.raw);
        let (sumcheck, challenges, _) = profile::time("open.functional_stacking_ms", || {
            SumcheckInstanceProof::sumcheck_prove_pair_products(
                &target, height, &left, &mut right, challenger,
            )
        })
        .map_err(|_| WhirError::SumcheckPhaseError)?;
        let v = challenges.into_iter().rev().collect::<Vec<_>>();
        drop(left);
        drop(right);
        let eq = EqPolynomial::new(v.clone()).evals();
        let y = profile::time("open.functional_physical_y_ms", || {
            matrices
                .iter()
                .flat_map(|m| {
                    m.values
                        .par_chunks_exact(m.width())
                        .enumerate()
                        .fold(
                            || vec![EF::zero(); m.width()],
                            |mut out, (row, values)| {
                                for (sum, &value) in out.iter_mut().zip(values) {
                                    *sum += eq[row] * value;
                                }
                                out
                            },
                        )
                        .reduce(
                            || vec![EF::zero(); m.width()],
                            |mut a, b| {
                                for (a, b) in a.iter_mut().zip(b) {
                                    *a += b;
                                }
                                a
                            },
                        )
                })
                .collect::<Vec<_>>()
        });
        for &value in &y {
            challenger.observe_ext_element(value);
        }
        let grinding = self.find_pow_witness(challenger, self.config.fri.grinding_bits_batching)?;
        let mu = std::iter::once(EF::one())
            .chain((1..y.len()).map(|_| challenger.sample_ext_element()))
            .collect::<Vec<_>>();
        let claim = mu.iter().zip(&y).map(|(&a, &b)| a * b).sum();
        let combined = profile::time("open.functional_late_K_ms", || {
            let mut out = vec![EF::zero(); 1usize << height];
            let mut offset = 0;
            for matrix in &matrices {
                let a = &mu[offset..offset + matrix.width()];
                out.par_iter_mut().zip(matrix.values.par_chunks_exact(matrix.width())).for_each(
                    |(out, row)| {
                        for (&a, &x) in a.iter().zip(row) {
                            *out += a * x;
                        }
                    },
                );
                offset += matrix.width();
            }
            out
        });
        drop(matrices);
        self.open_stacked_prepared(
            StackedOpeningPreparation {
                combined_evals: combined,
                running_claim: claim,
                opening_point: v,
                stacked_data: mmcs,
                reduction_proof: Some(StackingReductionProof { sumcheck, physical_evaluations: y }),
            },
            grinding,
            storage.query,
            challenger,
            height,
        )
    }

    pub(crate) fn verify_stacked_functional(
        &self,
        commitments: Vec<InputMmcs::Commitment>,
        dimensions: &[Vec<Dimensions>],
        point: &[EF],
        coefficients: &[Vec<Vec<EF>>],
        target: EF,
        proof: &StackedWhirProof<F, InputMmcs, FriMmcs, EF>,
        challenger: &mut Challenger,
    ) -> WhirStackedResult<FriMmcs, EF, ()> {
        use crate::whir::whir_helpers::compute_q_with_coefficients;
        let height = proof.stack_log_height.ok_or(WhirError::InvalidInputError)?;
        let layouts = self.functional_layouts(dimensions, coefficients, point, height)?;
        let reduction = proof.stacking_reduction.as_ref().ok_or(WhirError::InvalidInputError)?;
        let width: usize = layouts.iter().map(|l| l.width).sum();
        let y = &reduction.physical_evaluations;
        if commitments.len() != 2
            || y.len() != width
            || reduction.sumcheck.uni_polys.len() != height
            || proof.grinding_batching_witness.len() != 2
            || proof.iopp_pruned.is_some()
            || !proof.grinding_query_witness.is_empty()
            || !proof.compact_folding_witnesses.is_empty()
        {
            return Err(WhirError::InvalidInputError);
        }
        challenger.observe(F::from_canonical_u32(whir_verify::STACKED_DOMAIN_TAG));
        let mut full_point = point.to_vec();
        full_point.resize(height, EF::zero());
        let mut claim = target;
        let mut v = Vec::with_capacity(height);
        for poly in &reduction.sumcheck.uni_polys {
            if poly.coeffs.len() != 3 || poly.eval_at_zero() + poly.eval_at_one() != claim {
                return Err(WhirError::SumcheckPhaseError);
            }
            for &c in &poly.coeffs {
                challenger.observe_ext_element(c);
            }
            let r = challenger.sample_ext_element();
            claim = poly.evaluate(&r);
            v.push(r);
        }
        v.reverse();
        let q = layouts
            .iter()
            .zip(coefficients)
            .flat_map(|(layout, a)| {
                let a =
                    layout.sources.iter().map(|s| a[s.matrix_idx][s.base_col]).collect::<Vec<_>>();
                compute_q_with_coefficients(layout, &full_point, &v, &a)
            })
            .collect::<Vec<_>>();
        if claim != q.iter().zip(y).map(|(&q, &y)| q * y).sum::<EF>() {
            return Err(WhirError::SumcheckPhaseError);
        }
        for &value in y {
            challenger.observe_ext_element(value);
        }
        challenger.observe(proof.grinding_batching_witness[0]);
        if !challenger.check_witness(
            self.config.fri.grinding_bits_batching,
            proof.grinding_batching_witness[1],
        ) {
            return Err(WhirError::InvalidPowWitness);
        }
        let mu = std::iter::once(EF::one())
            .chain((1..width).map(|_| challenger.sample_ext_element()))
            .collect::<Vec<_>>();
        let target = mu.iter().zip(y).map(|(&m, &y)| m * y).sum();
        let mut offset = 0;
        let coeffs = layouts
            .iter()
            .map(|l| {
                let a = mu[offset..offset + l.width].to_vec();
                offset += l.width;
                StackedBatchCoefficients { column_coeffs: a }
            })
            .collect::<Vec<_>>();
        let dims = layouts
            .iter()
            .map(|l| l.stacked_dimensions(self.config.fri.log_blowup).to_vec())
            .collect::<Vec<_>>();
        let schedule = self
            .whir_round_schedule(height, self.config.fri.log_final_poly_len.min(height))
            .ok_or(WhirError::InvalidInputError)?;
        let rounds = proof.round_iopp.as_ref().ok_or(WhirError::InvalidInputError)?;
        self.verify_stacked_whir_round_iopp(
            &commitments,
            &dims,
            &coeffs,
            &proof.query_openings,
            &proof.iopp_oracles,
            &proof.ood_values,
            rounds,
            &proof.final_poly,
            &proof.sumcheck_transcript,
            &schedule,
            height,
            target,
            &v,
            challenger,
        )
    }

    fn open_stacked_prepared(
        &self,
        prepared: StackedOpeningPreparation<F, InputMmcs, EF>,
        grinding_batching_data: Vec<F>,
        mut query_storage: Vec<std::sync::Arc<dyn Send + Sync>>,
        challenger: &mut Challenger,
        stack_log_height: usize,
    ) -> StackedProofResult<F, InputMmcs, FriMmcs, EF> {
        let StackedOpeningPreparation {
            combined_evals,
            mut running_claim,
            opening_point: whir_opening_point,
            mut stacked_data,
            reduction_proof,
        } = prepared;

        let k = self.config.fri.log_final_poly_len.min(stack_log_height);
        let commit_schedule = self.commit_schedule(stack_log_height, k);
        let committed_groups = commit_schedule.len();

        let round_query_configs = self
            .config
            .round_query_configs(committed_groups)
            .ok_or(WhirError::InvalidInputError)?;
        let round_schedule =
            self.whir_round_schedule(stack_log_height, k).ok_or(WhirError::InvalidInputError)?;
        if committed_groups == 0 {
            return Err(WhirError::InvalidInputError);
        }

        self.with_evals_dft(|dft| {
            let eq_polynomial = EqPolynomial::new(whir_opening_point.clone()).to_ml();
            let mut current_polys = vec![MultilinearPolynomial::new(combined_evals), eq_polynomial];

            let mut sumcheck_polys = Vec::new();
            let mut iopp_commitments = Vec::with_capacity(committed_groups);
            let mut ood_values =
                Vec::with_capacity((committed_groups - 1) * self.config.round_ood_samples);
            let mut final_poly_evals = Vec::new();

            let (first_root, first_tree) = self.commit_iopp_codeword(
                &current_polys[0].evals,
                round_schedule[0].log_folding,
                round_schedule[0].log_blowup,
                dft,
                challenger,
            );
            iopp_commitments.push(first_root);
            let mut iopp_prover_data = Some(first_tree);

            let mut pruned_iopp =
                WhirRoundPrunedQueryProof { rounds: Vec::with_capacity(committed_groups) };
            let mut round_iopp = WhirRoundQueryProof {
                pruned: None,
                query_witnesses: Vec::with_capacity(committed_groups),
                folding_witnesses: Vec::with_capacity(committed_groups),
            };
            let mut first_round_input_openings: Option<WhirInputProof<F, InputMmcs>> = None;
            let mut consumed_rounds = 0usize;

            {
                let mut whir_state = StackedWhirProverState {
                    stack_log_height,
                    stacked_data: &mut stacked_data,
                    query_storage: &mut query_storage,
                    dft,
                    current_polys: &mut current_polys,
                    running_claim: &mut running_claim,
                    iopp_commitments: &mut iopp_commitments,
                    iopp_prover_data: &mut iopp_prover_data,
                    ood_values: &mut ood_values,
                    final_poly_evals: &mut final_poly_evals,
                    consumed_rounds: &mut consumed_rounds,
                };

                for (round_idx, round) in round_schedule.iter().enumerate() {
                    let output = self.prove_stacked_whir_query_round(
                        round_idx,
                        round,
                        &round_schedule,
                        round_query_configs[round_idx],
                        &mut whir_state,
                        challenger,
                    )?;
                    if let Some(input_openings) = output.first_round_input_openings {
                        first_round_input_openings = Some(input_openings);
                    }
                    sumcheck_polys.extend(output.sumcheck_polys);
                    pruned_iopp.rounds.push(output.pruned_iopp_round);
                    round_iopp.query_witnesses.push(output.query_witness);
                    round_iopp.folding_witnesses.push(output.folding_witness);
                }
            }
            round_iopp.pruned = Some(pruned_iopp);

            Ok(WhirProof {
                stack_log_height: Some(stack_log_height),
                sumcheck_transcript: SumcheckInstanceProof { uni_polys: sumcheck_polys },
                iopp_oracles: iopp_commitments,
                ood_values,
                round_iopp: Some(round_iopp),
                query_openings: first_round_input_openings.ok_or(WhirError::InvalidInputError)?,
                grinding_batching_witness: grinding_batching_data,
                compact_folding_witnesses: Vec::new(),
                grinding_query_witness: Vec::new(),
                final_poly: final_poly_evals,
                iopp_pruned: None,
                stacking_reduction: reduction_proof,
            })
        })
    }

    fn verify_stacked_whir_round_iopp(
        &self,
        commitment_batch: &[InputMmcs::Commitment],
        stacked_dims_by_batch: &[Vec<Dimensions>],
        coeffs_by_batch: &[StackedBatchCoefficients<EF>],
        input_openings: &WhirInputProof<F, InputMmcs>,
        iopp_oracles: &[FriMmcs::Commitment],
        ood_values: &[EF],
        round_iopp: &WhirRoundQueryProof<EF, FriMmcs, F>,
        final_poly: &[EF],
        sumcheck_transcript: &SumcheckInstanceProof<EF>,
        round_schedule: &[WhirRoundSchedule],
        stack_log_height: usize,
        mut current_claim: EF,
        full_opening_point: &[EF],
        challenger: &mut Challenger,
    ) -> Result<(), WhirError<FriMmcs::Error>> {
        let committed_groups = round_schedule.len();
        let pruned_iopp = round_iopp.pruned.as_ref().ok_or(WhirError::InvalidInputError)?;
        let pruned_inputs = input_openings.pruned.as_ref().ok_or(WhirError::InvalidInputError)?;
        if committed_groups == 0
            || iopp_oracles.len() != committed_groups
            || ood_values.len() != (committed_groups - 1) * self.config.round_ood_samples
            || pruned_iopp.rounds.len() != committed_groups
        {
            return Err(WhirError::InvalidInputError);
        }

        let consumed_sumcheck_rounds =
            round_schedule.iter().map(|round| round.log_folding).sum::<usize>();
        if consumed_sumcheck_rounds > stack_log_height
            || sumcheck_transcript.uni_polys.len() != consumed_sumcheck_rounds
        {
            return Err(WhirError::InvalidInputError);
        }
        let final_log_height = stack_log_height - consumed_sumcheck_rounds;
        if final_poly.len() != (1usize << final_log_height) {
            return Err(WhirError::InvalidInputError);
        }

        let round_query_configs = self
            .config
            .round_query_configs(committed_groups)
            .ok_or(WhirError::InvalidInputError)?;
        if round_iopp.query_witnesses.len() != committed_groups
            || round_iopp.folding_witnesses.len() != committed_groups
        {
            return Err(WhirError::InvalidInputError);
        }

        challenger.observe(iopp_oracles[0].clone());

        let mut weight_terms =
            vec![SymbolicWeightTerm { coeff: EF::one(), point: full_opening_point.to_vec() }];
        let mut poly_iter = sumcheck_transcript.uni_polys.iter();
        let mut consumed_rounds = 0usize;

        let phase_rounds = profile::Timer::start();
        for (round_idx, round) in round_schedule.iter().enumerate() {
            if round.start_round != stack_log_height - consumed_rounds {
                return Err(WhirError::InvalidInputError);
            }
            let current_codeword_log = round.codeword_log;
            let log_row_height = round.row_log_height();
            let remaining_dim = round.poly_log_after();
            let mut group_challenges = Vec::with_capacity(round.log_folding);
            let round_config = round_query_configs[round_idx];
            let folding_witness = &round_iopp.folding_witnesses[round_idx];
            if round_config.grinding_bits_folding == 0 && !folding_witness.is_empty() {
                return Err(WhirError::InvalidInputError);
            }

            for _ in 0..round.log_folding {
                let uni_poly = poly_iter.next().ok_or(WhirError::SumcheckPhaseError)?;
                if uni_poly.coeffs.len() != 3
                    || uni_poly.eval_at_zero() + uni_poly.eval_at_one() != current_claim
                {
                    return Err(WhirError::SumcheckPhaseError);
                }
                uni_poly.coeffs.iter().for_each(|c| challenger.observe_ext_element(*c));
                if round_config.grinding_bits_folding > 0 {
                    let witness_offset = 2 * group_challenges.len();
                    if folding_witness.len() != 2 * round.log_folding
                        || witness_offset + 1 >= folding_witness.len()
                    {
                        return Err(WhirError::InvalidInputError);
                    }
                    challenger.observe(folding_witness[witness_offset]);
                    if !challenger.check_witness(
                        round_config.grinding_bits_folding,
                        folding_witness[witness_offset + 1],
                    ) {
                        return Err(WhirError::InvalidPowWitness);
                    }
                }
                let r_fold = challenger.sample_ext_element();
                current_claim = uni_poly.evaluate(&r_fold);
                group_challenges.push(r_fold);
                Self::fold_symbolic_weight_terms(&mut weight_terms, r_fold)?;
            }

            let is_last_round = round_idx + 1 == committed_groups;
            let ood = if is_last_round {
                for coeff in final_poly {
                    challenger.observe_ext_element(*coeff);
                }
                Vec::new()
            } else {
                challenger.observe(iopp_oracles[round_idx + 1].clone());
                let count = self.config.round_ood_samples;
                let values = &ood_values[round_idx * count..(round_idx + 1) * count];
                let points = (0..count)
                    .map(|_| Self::pow2_ext_point(challenger.sample_ext_element(), remaining_dim))
                    .collect::<Vec<_>>();
                for &value in values {
                    challenger.observe_ext_element(value);
                }
                points.into_iter().zip(values.iter().copied()).collect::<Vec<_>>()
            };

            let witness = &round_iopp.query_witnesses[round_idx];
            if witness.len() != 2 {
                return Err(WhirError::InvalidInputError);
            }
            challenger.observe(witness[0]);
            if !challenger.check_witness(round_config.grinding_bits_query, witness[1]) {
                return Err(WhirError::InvalidPowWitness);
            }
            let query_points = (0..round_config.num_queries)
                .map(|_| challenger.sample_bits(current_codeword_log))
                .collect::<Vec<_>>();
            let phase = profile::Timer::start();
            let pruned_round = &pruned_iopp.rounds[round_idx];
            let unique_indices = self.verify_iopp_rows_pruned(
                &iopp_oracles[round_idx],
                &query_points,
                current_codeword_log,
                round.log_folding,
                pruned_round,
            )?;
            profile::add_ms("verify.whir_iopp_rows_ms", phase.elapsed().as_millis());

            let phase = profile::Timer::start();
            let input_leaf_sums = if round_idx == 0 {
                self.verify_stacked_input_pruned(
                    commitment_batch,
                    stacked_dims_by_batch,
                    coeffs_by_batch,
                    &query_points,
                    pruned_inputs,
                )?
            } else {
                Vec::new()
            };
            profile::add_ms("verify.whir_input_batch_ms", phase.elapsed().as_millis());

            let gamma = challenger.sample_ext_element();
            let mut gamma_power = gamma;
            let count = ood.len();
            for (point, value) in ood {
                current_claim += gamma_power * value;
                weight_terms.push(SymbolicWeightTerm { coeff: gamma_power, point });
                gamma_power *= gamma;
            }
            for _ in count..self.config.round_ood_samples {
                gamma_power *= gamma;
            }

            let phase = profile::Timer::start();
            let folded_unique = self.fold_unique_iopp_rows(
                &unique_indices,
                pruned_round,
                round.log_folding,
                log_row_height,
                &group_challenges,
            )?;
            for (query_idx, (&query_point, &slot)) in
                query_points.iter().zip(&pruned_round.query_to_unique_slot).enumerate()
            {
                let slot = slot as usize;
                let local_index = query_point & ((1usize << round.log_folding) - 1);
                if round_idx == 0
                    && pruned_round.opened_rows[slot][0][local_index] != input_leaf_sums[query_idx]
                {
                    return Err(WhirError::FriFinalStepMisMatch);
                }
                let row_index = query_point >> round.log_folding;
                current_claim += gamma_power * folded_unique[slot];

                let query_point = Self::codeword_query_point(
                    row_index,
                    log_row_height,
                    remaining_dim,
                    round.log_blowup,
                );
                weight_terms.push(SymbolicWeightTerm { coeff: gamma_power, point: query_point });
                gamma_power *= gamma;
            }
            profile::add_ms("verify.whir_fold_rows_ms", phase.elapsed().as_millis());

            consumed_rounds += round.log_folding;
        }
        profile::add_ms("verify.whir_rounds_total_ms", phase_rounds.elapsed().as_millis());

        let phase = profile::Timer::start();
        let final_acc = Self::symbolic_final_accumulator(final_poly, &weight_terms)?;
        profile::add_ms("verify.whir_final_acc_ms", phase.elapsed().as_millis());
        if final_acc != current_claim {
            return Err(WhirError::FinalPolyMismatch);
        }

        Ok(())
    }
}
