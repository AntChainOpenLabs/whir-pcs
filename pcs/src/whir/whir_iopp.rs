use crate::{
    merkle::Mmcs,
    whir::transcript::{CanObserve, FieldChallenger, GrindingChallenger},
};
use p3_field::{ExtensionField, TwoAdicField};
use p3_util::reverse_bits_len;

use crate::whir::whir_types::{WhirError, WhirPcs};

fn fold_codeword_block<EF: TwoAdicField>(
    block: &[EF],
    block_index: usize,
    remaining_log_folding: usize,
    log_row_height: usize,
    beta: EF,
) -> Vec<EF> {
    debug_assert!(remaining_log_folding > 0);
    debug_assert_eq!(block.len(), 1usize << remaining_log_folding);
    let half = block.len() / 2;
    let log_current = log_row_height + remaining_log_folding;
    let log_folded_height = log_current - 1;
    let generator = EF::two_adic_generator(log_current);
    let row_factor = if log_row_height == 0 {
        EF::one()
    } else {
        generator.exp_u64(reverse_bits_len(block_index, log_row_height) as u64)
    };

    (0..half)
        .map(|i| {
            let local_exp = reverse_bits_len(i, remaining_log_folding - 1) << log_row_height;
            let g = row_factor * generator.exp_u64(local_exp as u64);
            debug_assert_eq!(
                g,
                generator.exp_u64(reverse_bits_len(
                    (block_index << (remaining_log_folding - 1)) | i,
                    log_folded_height
                ) as u64)
            );
            let slope = (block[2 * i + 1] - block[2 * i]) / (-g - g);
            let intercept = block[2 * i] - slope * g;
            intercept + slope * beta
        })
        .collect()
}

impl<F, InputMmcs, FriMmcs, EF, Challenger> WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger>
where
    F: TwoAdicField,
    InputMmcs: Mmcs<F> + Send + Sync,
    FriMmcs: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    Challenger:
        FieldChallenger<F> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = F>,
{
    pub(crate) fn fold_opened_iopp_row(
        &self,
        opened_row: &[EF],
        row_index: usize,
        log_folding: usize,
        log_row_height: usize,
        folding_challenges: &[EF],
    ) -> Result<EF, WhirError<FriMmcs::Error>> {
        if log_folding == 0 || folding_challenges.len() != log_folding {
            return Err(WhirError::InvalidInputError);
        }
        if opened_row.len() != (1usize << log_folding) {
            return Err(WhirError::InvalidInputError);
        }
        let mut folded = fold_codeword_block(
            opened_row,
            row_index,
            log_folding,
            log_row_height,
            folding_challenges[0],
        );
        for (local_round, &challenge) in folding_challenges[1..].iter().enumerate() {
            folded = fold_codeword_block(
                &folded,
                row_index,
                log_folding - local_round - 1,
                log_row_height,
                challenge,
            );
        }
        folded.first().copied().ok_or(WhirError::InvalidInputError)
    }
}
