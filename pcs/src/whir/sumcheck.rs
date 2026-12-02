use crate::{
    utils::{mlpoly::MultilinearPolynomial, unipoly::UniPoly},
    whir::transcript::FieldChallenger,
};
use p3_field::{ExtensionField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Eq, PartialEq, Error)]
pub enum SumcheckError {
    #[error("invalid proof input")]
    InvalidProofInput,
}

/// Univariate polynomials generated in sumcheck protocol
#[derive(Default, Debug, Clone, Serialize, Deserialize)]
pub struct SumcheckInstanceProof<F> {
    pub uni_polys: Vec<UniPoly<F>>,
}

impl<F: Field> SumcheckInstanceProof<F> {
    pub fn new(uni_polys: Vec<UniPoly<F>>) -> Self {
        Self { uni_polys }
    }

    fn validate_prover_inputs<ExtF: Field>(
        num_rounds: usize,
        polys: &[MultilinearPolynomial<ExtF>],
    ) -> Result<usize, SumcheckError> {
        if polys.is_empty() {
            return Err(SumcheckError::InvalidProofInput);
        }

        let num_vars = polys[0].num_vars();
        if num_rounds > num_vars || polys.iter().any(|poly| poly.num_vars() != num_vars) {
            return Err(SumcheckError::InvalidProofInput);
        }

        Ok(polys.len())
    }

    /// Specialized degree-2 sumcheck for `Σ_j polys[2j] * polys[2j + 1]`.
    ///
    /// This is the hot path for stacked opening reduction and avoids building a
    /// temporary parameter vector for every hypercube pair.
    #[allow(clippy::type_complexity)]
    #[tracing::instrument(
        skip_all,
        level = "debug",
        name = "Sumcheck interleaved pair-products prove"
    )]
    pub fn sumcheck_prove_interleaved_pair_products<
        ExtF: ExtensionField<F>,
        Challenger: FieldChallenger<F>,
    >(
        claim: &ExtF,
        num_rounds: usize,
        polys: &mut Vec<MultilinearPolynomial<ExtF>>,
        transcript: &mut Challenger,
    ) -> Result<(SumcheckInstanceProof<ExtF>, Vec<ExtF>, Vec<ExtF>), SumcheckError> {
        let polys_len = Self::validate_prover_inputs(num_rounds, polys)?;
        if polys_len % 2 != 0 {
            return Err(SumcheckError::InvalidProofInput);
        }

        let mut r = Vec::with_capacity(num_rounds);
        let mut uni_polys = Vec::with_capacity(num_rounds);
        let mut running_claim = *claim;

        for _round in 0..num_rounds {
            let round_uni_poly = Self::interleaved_pair_product_round(running_claim, polys);

            round_uni_poly.coeffs.iter().for_each(|coeff| {
                transcript.observe_ext_element(*coeff);
            });

            let r_j = transcript.sample_ext_element();
            r.push(r_j);

            running_claim = round_uni_poly.evaluate(&r_j);

            polys.par_iter_mut().for_each(|poly| {
                poly.bound_poly_var_bottom(&r_j);
            });
            uni_polys.push(round_uni_poly);
        }

        let final_evals = polys.iter().map(|poly| poly[0]).collect();

        Ok((SumcheckInstanceProof::<ExtF>::new(uni_polys), r, final_evals))
    }

    pub(crate) fn interleaved_pair_product_round<ExtF: Field>(
        claim: ExtF,
        polys: &[MultilinearPolynomial<ExtF>],
    ) -> UniPoly<ExtF> {
        let half = polys[0].len() / 2;
        let (at_zero, at_two) = (0..half)
            .into_par_iter()
            .map(|row| {
                let mut at_zero = ExtF::zero();
                let mut at_two = ExtF::zero();
                for pair in polys.chunks_exact(2) {
                    let left = &pair[0];
                    let right = &pair[1];
                    let left_even = left[2 * row];
                    let right_even = right[2 * row];
                    at_zero += left_even * right_even;
                    let left_odd = left[2 * row + 1];
                    let right_odd = right[2 * row + 1];
                    at_two +=
                        (left_odd + left_odd - left_even) * (right_odd + right_odd - right_even);
                }
                (at_zero, at_two)
            })
            .reduce(|| (ExtF::zero(), ExtF::zero()), |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2));
        UniPoly::from_evals_quadratic_012(at_zero, claim - at_zero, at_two)
    }

    /// Degree-two reduction of narrow G/phi and residual F/Q pairs. The
    /// unfolded left tables are borrowed for the endpoint scalar, while every
    /// working fold owns a smaller allocation and releases its predecessor.
    #[allow(clippy::type_complexity)]
    pub(crate) fn sumcheck_prove_pair_products<
        ExtF: ExtensionField<F>,
        Challenger: FieldChallenger<F>,
    >(
        claim: &ExtF,
        num_rounds: usize,
        left_inputs: &[RowMajorMatrix<ExtF>],
        q_matrices: &mut [RowMajorMatrix<ExtF>],
        transcript: &mut Challenger,
    ) -> Result<(SumcheckInstanceProof<ExtF>, Vec<ExtF>, Vec<ExtF>), SumcheckError> {
        if left_inputs.is_empty() || left_inputs.len() != q_matrices.len() {
            return Err(SumcheckError::InvalidProofInput);
        }
        let height = left_inputs[0].height();
        if height == 0
            || !height.is_power_of_two()
            || num_rounds > height.ilog2() as usize
            || left_inputs.iter().zip(q_matrices.iter()).any(|(left, q)| {
                left.width() == 0
                    || left.height() != height
                    || q.height() != height
                    || left.width() != q.width()
            })
        {
            return Err(SumcheckError::InvalidProofInput);
        }
        let mut challenges = Vec::with_capacity(num_rounds);
        let mut uni_polys = Vec::with_capacity(num_rounds);
        let mut running_claim = *claim;
        let mut folded_lefts: Option<Vec<RowMajorMatrix<ExtF>>> = None;
        for _ in 0..num_rounds {
            let lefts = folded_lefts.as_deref().unwrap_or(left_inputs);
            let half = q_matrices[0].height() / 2;
            let (eval_0, eval_2) = (0..half)
                .into_par_iter()
                .map(|row| {
                    let mut e0 = ExtF::zero();
                    let mut e2 = ExtF::zero();
                    for (left, q) in lefts.iter().zip(q_matrices.iter()) {
                        let f0 = left.row_slice(2 * row);
                        let f1 = left.row_slice(2 * row + 1);
                        let q0 = q.row_slice(2 * row);
                        let q1 = q.row_slice(2 * row + 1);
                        for col in 0..q.width() {
                            e0 += f0[col] * q0[col];
                            e2 += (f1[col] + f1[col] - f0[col]) * (q1[col] + q1[col] - q0[col]);
                        }
                    }
                    (e0, e2)
                })
                .reduce(|| (ExtF::zero(), ExtF::zero()), |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2));
            let poly = UniPoly::from_evals_quadratic_012(eval_0, running_claim - eval_0, eval_2);
            for coeff in &poly.coeffs {
                transcript.observe_ext_element(*coeff);
            }
            let challenge = transcript.sample_ext_element();
            challenges.push(challenge);
            running_claim = poly.evaluate(&challenge);
            // Allocation separates immutable input reads from disjoint parallel
            // output writes. In-place global compaction would race other rows.
            if let Some(folded) = folded_lefts.as_mut() {
                for matrix in folded {
                    *matrix = Self::fold_ext_matrix_to_ext(matrix, &challenge);
                }
            } else {
                folded_lefts = Some(
                    left_inputs
                        .iter()
                        .map(|matrix| Self::fold_ext_matrix_to_ext(matrix, &challenge))
                        .collect(),
                );
            }
            for matrix in q_matrices.iter_mut() {
                *matrix = Self::fold_ext_matrix_to_ext(matrix, &challenge);
            }
            uni_polys.push(poly);
        }
        let mut final_evals = Vec::new();
        for (left, right) in
            folded_lefts.as_deref().unwrap_or(left_inputs).iter().zip(q_matrices.iter())
        {
            for (&f, &q) in left.row_slice(0).iter().zip(right.row_slice(0).iter()) {
                final_evals.push(f);
                final_evals.push(q);
            }
        }
        Ok((SumcheckInstanceProof::<ExtF>::new(uni_polys), challenges, final_evals))
    }

    fn fold_ext_matrix_to_ext<ExtF: ExtensionField<F>>(
        matrix: &RowMajorMatrix<ExtF>,
        r: &ExtF,
    ) -> RowMajorMatrix<ExtF> {
        let width = matrix.width();
        let mut values = vec![ExtF::zero(); matrix.values.len() / 2];
        values.par_chunks_mut(width).enumerate().for_each(|(row, out)| {
            let even = matrix.row_slice(2 * row);
            let odd = matrix.row_slice(2 * row + 1);
            for col in 0..width {
                out[col] = even[col] + *r * (odd[col] - even[col]);
            }
        });
        RowMajorMatrix::new(values, width)
    }
}
