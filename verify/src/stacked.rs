use alloc::{vec, vec::Vec};

use crate::{
    decode::{decode_opening, pruned},
    place_columns, Challenger, Digest, Ext5, KoalaBear, OpeningGeometry, Reader,
};

pub const STACK_LOG_HEIGHT: usize = 20;
pub const COLUMN_ALIGNMENT: usize = 1;
pub const MAX_ORIGINAL_LOG_HEIGHT: u8 = 19;
pub const MAX_PHYSICAL_WIDTH: usize = 1200;
pub const FOLDING: usize = 4;
pub const FINAL_POLY_LOG_HEIGHT: usize = 8;
pub const NUM_ROUNDS: usize = 3;
pub const QUERY_COUNTS: [usize; NUM_ROUNDS] = [63, 35, 24];
pub const BATCH_WORK: u8 = 25;
pub const FOLD_WORK: u8 = 22;
pub const QUERY_WORK: u8 = 20;
pub const OOD_SAMPLES: usize = 2;
pub const CODEWORD_LOG_HEIGHT: u8 = 24;
pub const STACKED_DOMAIN_TAG: u32 = 0x465354;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifyError {
    Encoding,
    Shape,
    Sumcheck,
    ProofOfWork,
    Authentication,
    InputReduction,
    FinalEvaluation,
}

impl core::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Encoding => "invalid proof encoding",
            Self::Shape => "unsupported proof shape",
            Self::Sumcheck => "sumcheck claim does not match",
            Self::ProofOfWork => "invalid proof of work",
            Self::Authentication => "authentication failed",
            Self::InputReduction => "input reduction does not match",
            Self::FinalEvaluation => "final evaluation does not match",
        })
    }
}

impl core::error::Error for VerifyError {}

/// The field values in the Seal's pruned opening.
pub(crate) struct StackedOpening {
    pub physical_evaluations: Vec<Ext5>,
    pub reduction: Vec<[Ext5; 2]>,
    pub batching_work: [KoalaBear; 2],
    pub iopp_roots: [Digest; NUM_ROUNDS],
    pub iopp_sumcheck: Vec<[Ext5; 2]>,
    pub ood_values: [[Ext5; OOD_SAMPLES]; NUM_ROUNDS - 1],
    pub query_work: [[KoalaBear; 2]; NUM_ROUNDS],
    pub folding_work: [[[KoalaBear; 2]; FOLDING]; NUM_ROUNDS],
    pub final_poly: Vec<Ext5>,
}

pub struct FunctionalClaims<'a> {
    pub commitments: [Digest; 2],
    /// Original matrices in commitment order. Each matrix supplies its log height and columns.
    pub batches: [&'a [(u8, Vec<Ext5>)]; 2],
    pub point: &'a [Ext5],
    pub target: Ext5,
}

fn eq(left: Ext5, right: Ext5) -> Ext5 {
    (Ext5::ONE - left) * (Ext5::ONE - right) + left * right
}

fn sumcheck(
    poly: &[Ext5; 2],
    claim: &mut Ext5,
    work: Option<[KoalaBear; 2]>,
    tape: &mut Challenger,
) -> Result<Ext5, VerifyError> {
    let [constant, quadratic] = *poly;
    let linear = *claim - constant - constant - quadratic;
    for coefficient in [constant, linear, quadratic] {
        tape.observe(coefficient);
    }
    if let Some(work) = work {
        check_work(tape, FOLD_WORK, work)?;
    }
    let point = tape.sample();
    *claim = (quadratic * point + linear) * point + constant;
    Ok(point)
}

fn check_work(
    tape: &mut Challenger,
    bits: u8,
    witnesses: [KoalaBear; 2],
) -> Result<(), VerifyError> {
    tape.observe_base(witnesses[0]);
    tape.check_work(bits, witnesses[1]).then_some(()).ok_or(VerifyError::ProofOfWork)
}

fn stacking_claim(
    claims: &FunctionalClaims<'_>,
    proof: &StackedOpening,
    tape: &mut Challenger,
) -> Result<([usize; 2], Vec<Ext5>), VerifyError> {
    if claims.point.len() > usize::from(MAX_ORIGINAL_LOG_HEIGHT)
        || proof.reduction.len() != STACK_LOG_HEIGHT
        || proof.physical_evaluations.len() > MAX_PHYSICAL_WIDTH
    {
        return Err(VerifyError::Shape);
    }
    let mut point = claims.point.to_vec();
    point.resize(STACK_LOG_HEIGHT, Ext5::ZERO);
    let mut target = claims.target;
    tape.observe_base(KoalaBear::from_canonical(STACKED_DOMAIN_TAG).unwrap());
    let mut reduction_point = proof
        .reduction
        .iter()
        .map(|poly| sumcheck(poly, &mut target, None, tape))
        .collect::<Result<Vec<_>, _>>()?;
    reduction_point.reverse();
    let prefix_eq: [_; STACK_LOG_HEIGHT + 1] = {
        let mut values = [Ext5::ONE; STACK_LOG_HEIGHT + 1];
        for i in 0..STACK_LOG_HEIGHT {
            values[i + 1] = values[i] * eq(point[i], reduction_point[i]);
        }
        values
    };
    let mut expected = Ext5::ZERO;
    let mut widths = [0; 2];
    for (i, matrices) in claims.batches.into_iter().enumerate() {
        if matrices.iter().any(|(log, coefficients)| {
            *log > MAX_ORIGINAL_LOG_HEIGHT
                || (usize::from(*log) > claims.point.len()
                    && coefficients.iter().any(|&coefficient| coefficient != Ext5::ZERO))
        }) {
            return Err(VerifyError::Shape);
        }
        let mut q_values = vec![Ext5::ZERO; proof.physical_evaluations.len()];
        let mut fits = true;
        let width = place_columns(
            matrices.iter().map(|(log, coefficients)| (coefficients.len(), 1 << log)),
            STACK_LOG_HEIGHT,
            COLUMN_ALIGNMENT,
            |placement| {
                let first_selector = STACK_LOG_HEIGHT - placement.selector_bits;
                let selector: Ext5 = reduction_point[first_selector..]
                    .iter()
                    .enumerate()
                    .map(|(j, &r)| {
                        let bit = placement.selector_bits - 1 - j;
                        if placement.slot >> bit & 1 == 0 {
                            Ext5::ONE - r
                        } else {
                            r
                        }
                    })
                    .product();
                let coefficient = matrices[placement.matrix_idx].1[placement.base_col];
                if let Some(value) = q_values.get_mut(placement.stacked_col) {
                    *value += prefix_eq[first_selector] * selector * coefficient;
                } else {
                    fits = false;
                }
            },
        )
        .map_err(|_| VerifyError::Shape)?;
        let start = if i == 0 { 0 } else { widths[0] };
        let physical =
            proof.physical_evaluations.get(start..start + width).ok_or(VerifyError::Shape)?;
        if !fits {
            return Err(VerifyError::Shape);
        }
        widths[i] = width;
        expected += q_values.into_iter().zip(physical).map(|(q, &y)| q * y).sum::<Ext5>();
    }
    if widths.iter().sum::<usize>() != proof.physical_evaluations.len() || target != expected {
        return Err(VerifyError::Sumcheck);
    }
    for &value in &proof.physical_evaluations {
        tape.observe(value);
    }
    check_work(tape, BATCH_WORK, proof.batching_work)?;
    Ok((widths, reduction_point))
}

struct Weight {
    coefficient: Ext5,
    point: Vec<Ext5>,
}

fn powers(mut value: Ext5, count: usize) -> Vec<Ext5> {
    core::iter::repeat_with(|| {
        let next = value;
        value *= value;
        next
    })
    .take(count)
    .collect()
}

fn reverse_bits(index: u32, log: u8) -> u32 {
    if log == 0 {
        0
    } else {
        index.reverse_bits() >> (32 - log)
    }
}

fn fold_row(row: &[Ext5], index: u32, depth: u8, weights: &[Ext5]) -> Ext5 {
    let mut folded: [Ext5; 1 << FOLDING] = row.try_into().unwrap();
    let row_exponent = reverse_bits(index, depth);
    for (j, &weight) in weights.iter().enumerate() {
        let folding = (FOLDING - j) as u8;
        let generator = KoalaBear::two_adic_generator(depth + folding).unwrap();
        let half = 1usize << (folding - 1);
        for lane in 0..half {
            let local = reverse_bits(lane as u32, folding - 1) << depth;
            let x = generator.pow(row_exponent + local);
            let slope =
                (folded[2 * lane + 1] - folded[2 * lane]).scale((-x - x).inverse().unwrap());
            folded[lane] = folded[2 * lane] + slope * (weight - Ext5::from_base(x));
        }
    }
    folded[0]
}

fn evaluate_mle(values: &[Ext5], point: &[Ext5], scratch: &mut [Ext5]) -> Ext5 {
    scratch.copy_from_slice(values);
    let mut half = scratch.len();
    for &coordinate in point.iter().rev() {
        half /= 2;
        for index in 0..half {
            let left = scratch[2 * index];
            let right = scratch[2 * index + 1];
            scratch[index] = left + coordinate * (right - left);
        }
    }
    scratch[0]
}

/// Verify the fixed three-round functional opening after the terminal algebra.
pub fn verify_stacked_functional(
    claims: &FunctionalClaims<'_>,
    geometry: OpeningGeometry,
    reader: &mut Reader<'_>,
    tape: &mut Challenger,
) -> Result<(), VerifyError> {
    let proof = decode_opening(reader, geometry)?;
    let (widths, v) = stacking_claim(claims, &proof, tape)?;
    if widths != geometry.inputs.map(|group| group.width) {
        return Err(VerifyError::Shape);
    }
    let mix: Vec<_> = core::iter::once(Ext5::ONE)
        .chain((1..proof.physical_evaluations.len()).map(|_| tape.sample()))
        .collect();
    let mut claim: Ext5 = mix.iter().zip(&proof.physical_evaluations).map(|(&m, &y)| m * y).sum();
    tape.observe_bytes(&proof.iopp_roots[0]);
    let mut terms = vec![Weight { coefficient: Ext5::ONE, point: v }];

    for (round, &num_queries) in QUERY_COUNTS.iter().enumerate() {
        let codeword_log = CODEWORD_LOG_HEIGHT - round as u8;
        let depth = codeword_log - FOLDING as u8;
        let remaining = STACK_LOG_HEIGHT - (round + 1) * FOLDING;
        let sumchecks = &proof.iopp_sumcheck[round * FOLDING..(round + 1) * FOLDING];
        let mut fold_weights = [Ext5::ZERO; FOLDING];
        for (j, poly) in sumchecks.iter().enumerate() {
            let challenge = sumcheck(poly, &mut claim, Some(proof.folding_work[round][j]), tape)?;
            fold_weights[j] = challenge;
            for term in &mut terms {
                term.coefficient *= eq(term.point.pop().ok_or(VerifyError::Shape)?, challenge);
            }
        }
        let mut ood = Vec::new();
        if round + 1 == NUM_ROUNDS {
            for &value in &proof.final_poly {
                tape.observe(value);
            }
        } else {
            tape.observe_bytes(&proof.iopp_roots[round + 1]);
            for &value in &proof.ood_values[round] {
                ood.push((powers(tape.sample(), remaining), value));
            }
            for &value in &proof.ood_values[round] {
                tape.observe(value);
            }
        }
        check_work(tape, QUERY_WORK, proof.query_work[round])?;
        let queries: Vec<_> = (0..num_queries).map(|_| tape.sample_bits(codeword_log)).collect();
        let row_indices: Vec<_> = queries.iter().map(|&query| query >> FOLDING).collect();
        let group = geometry.iopp[round];
        let (indices, slots) = group.rows(&row_indices)?;
        let mut lanes = vec![0u16; indices.len()];
        let mut recovered = vec![[Ext5::ZERO; 1 << FOLDING]; indices.len()];
        if round == 0 {
            let mut input_sums = vec![Ext5::ZERO; num_queries];
            let mut offset = 0;
            for (i, width) in widths.into_iter().enumerate() {
                let group = geometry.inputs[i];
                let (indices, slots) = group.rows(&queries)?;
                let input = pruned(reader, group, &indices, Reader::base, |_, _| None)?;
                input
                    .authenticate(&claims.commitments[i], &indices, width, codeword_log)
                    .ok_or(VerifyError::Authentication)?;
                for (sum, slot) in input_sums.iter_mut().zip(slots) {
                    *sum += input.rows[slot * width..(slot + 1) * width]
                        .iter()
                        .zip(&mix[offset..offset + width])
                        .map(|(&value, &m)| m.scale(value))
                        .sum::<Ext5>();
                }
                offset += width;
            }
            for ((&query, &slot), value) in queries.iter().zip(&slots).zip(input_sums) {
                let lane = query as usize & ((1 << FOLDING) - 1);
                let bit = 1u16 << lane;
                if lanes[slot] & bit != 0 && recovered[slot][lane] != value {
                    return Err(VerifyError::InputReduction);
                }
                lanes[slot] |= bit;
                recovered[slot][lane] = value;
            }
        }
        let opening = pruned(reader, group, &indices, Reader::extension, |row, lane| {
            (lanes[row] & (1u16 << lane) != 0).then(|| recovered[row][lane])
        })?;
        opening
            .authenticate(&proof.iopp_roots[round], &indices, group.width, depth)
            .ok_or(VerifyError::Authentication)?;
        let gamma = tape.sample();
        let mut gamma_power = gamma;
        let ood_count = ood.len();
        for (point, value) in ood {
            claim += gamma_power * value;
            terms.push(Weight { coefficient: gamma_power, point });
            gamma_power *= gamma;
        }
        for _ in ood_count..OOD_SAMPLES {
            gamma_power *= gamma;
        }

        let generator = KoalaBear::two_adic_generator(depth).ok_or(VerifyError::Shape)?;
        for (index, slot) in row_indices.into_iter().zip(slots) {
            let width = group.width;
            let row = &opening.rows[slot * width..(slot + 1) * width];
            claim += gamma_power * fold_row(row, index, depth, &fold_weights);
            let mut point =
                powers(Ext5::from_base(generator.pow(reverse_bits(index, depth))), remaining);
            point.reverse();
            terms.push(Weight { coefficient: gamma_power, point });
            gamma_power *= gamma;
        }
    }

    let mut scratch = vec![Ext5::ZERO; proof.final_poly.len()];
    let mut total = Ext5::ZERO;
    for term in terms {
        if term.point.len() != FINAL_POLY_LOG_HEIGHT {
            return Err(VerifyError::Shape);
        }
        total += term.coefficient * evaluate_mle(&proof.final_poly, &term.point, &mut scratch);
    }
    (total == claim).then_some(()).ok_or(VerifyError::FinalEvaluation)
}
