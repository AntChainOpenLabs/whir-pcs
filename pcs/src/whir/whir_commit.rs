use crate::{
    merkle::Mmcs,
    whir::transcript::{CanObserve, FieldChallenger, GrindingChallenger},
};
use p3_field::{ExtensionField, TwoAdicField};
use p3_matrix::{
    compressed::{padding_row_to_base_vec, CompressedMatrix},
    dense::RowMajorMatrix,
    Dimensions, Matrix,
};
use p3_maybe_rayon::prelude::*;

use crate::whir::{
    profile,
    whir_helpers::{
        build_stacked_evaluations, encoding_buffer, fill_stacked_evaluations, StackedBatchLayout,
    },
    whir_types::{WhirPcs, WhirPcsProverData},
};

impl<F, InputMmcs, FriMmcs, EF, Challenger> WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger>
where
    F: TwoAdicField + 'static,
    InputMmcs: Mmcs<F> + Send + Sync,
    InputMmcs::ProverData<RowMajorMatrix<F>>: Sync,
    FriMmcs: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    Challenger:
        FieldChallenger<F> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = F>,
{
    /// Commit multiple compressed matrices with different dimensions.
    ///
    /// Each CompressedMatrix stores only non-padding rows; padding rows are
    /// decompressed before DFT encoding.
    ///
    /// Returns: (merkle_root, merkle_tree)
    #[tracing::instrument(skip_all, level = "debug", name = "WHIR::commit")]
    pub fn commit_impl(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
    ) -> (InputMmcs::Commitment, InputMmcs::ProverData<RowMajorMatrix<F>>) {
        assert!(self.config.fri.log_blowup > 0, "log_blowup must be greater than 0");

        let repeat_times = 1 << self.config.fri.log_blowup;
        let encoded = profile::time("commit.dft_ms", || {
            let _span = tracing::debug_span!("decompress_and_dft").entered();
            evaluations
                .into_par_iter()
                .map(|compressed| {
                    let width = compressed.width();
                    let rows_per_block = (16384 / width).max(1);
                    let (values, repeat_ms) = encoding_buffer(
                        compressed.height().checked_mul(width).expect("encoding size overflow"),
                        repeat_times,
                        |first| {
                            let padding = padding_row_to_base_vec(&compressed.padding_row);
                            first.par_chunks_mut(rows_per_block * width).enumerate().for_each(
                                |(block, output)| {
                                    for (offset, row) in output.chunks_exact_mut(width).enumerate()
                                    {
                                        let r = block * rows_per_block + offset;
                                        if compressed.is_padding_row(r) {
                                            row.copy_from_slice(&padding);
                                        } else {
                                            let start = compressed.to_main_index(r) * width;
                                            row.copy_from_slice(
                                                &compressed.main.values[start..start + width],
                                            );
                                        }
                                    }
                                },
                            );
                        },
                    );
                    let codeword = self.with_evals_dft(|dft| {
                        dft.dft_batch_by_evals_skip(
                            RowMajorMatrix::new(values, width),
                            self.config.fri.log_blowup,
                        )
                        .to_row_major_matrix()
                    });
                    (codeword, repeat_ms)
                })
                .collect::<Vec<_>>()
        });
        profile::add_ms("commit.repeat_ms", encoded.iter().map(|(_, ms)| *ms).sum());
        let codewords = encoded.into_iter().map(|(codeword, _)| codeword).collect();

        let commitment = profile::time("commit.leaf_hash_and_tree_ms", || {
            let _span = tracing::debug_span!("merkle_tree_commit").entered();
            let mut profiler = profile::MmcsCommitProfiler::new();
            self.mmcs.commit_with_observer(codewords, &mut profiler)
        });

        commitment
    }
    pub(crate) fn commit_paired_impl(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
        kind: super::paired::PairedBatchKind,
        geometry: super::paired::CompactGeometry,
    ) -> (InputMmcs::Commitment, WhirPcsProverData<F, InputMmcs>) {
        assert_eq!(self.config.fri.log_blowup, 2, "compact Core requires blowup four");
        assert_eq!(EF::D, 5, "paired Core requires Ext5");
        let dimensions = evaluations
            .iter()
            .map(|m| Dimensions { width: m.width(), height: m.height() })
            .collect::<Vec<_>>();
        let layout = super::paired::PairedBatchLayout::with_geometry(kind, &dimensions, geometry)
            .expect("invalid paired source geometry");
        assert!(!layout.pools().is_empty(), "empty paired batch has no commitment");
        let encoded = (0..layout.pools().len())
            .into_par_iter()
            .map(|pool| self.encode_paired_pool(&layout, pool, &evaluations))
            .collect::<Vec<_>>();
        // Worker-local counters cannot be read by the caller's ledger. Return
        // these few timings alongside each pool and accumulate at that owner.
        profile::add_ms("commit.paired_encoding_ms", encoded.iter().map(|(_, ms, _, _)| *ms).sum());
        profile::add_ms("commit.repeat_ms", encoded.iter().map(|(_, _, ms, _)| *ms).sum());
        profile::add_ms("commit.paired_dft_ms", encoded.iter().map(|(_, _, _, ms)| *ms).sum());
        let codewords = encoded.into_iter().map(|(codeword, _, _, _)| codeword).collect();
        let (root, data) = self.mmcs.commit(codewords);
        let mut data = WhirPcsProverData::unstacked(data);
        data.paired = Some(layout);
        (root, data)
    }
    pub fn commit_stacked_impl(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
        stack_log_height: usize,
        cache_stacked_matrix: bool,
    ) -> (InputMmcs::Commitment, WhirPcsProverData<F, InputMmcs>) {
        assert!(self.config.fri.log_blowup > 0, "log_blowup must be greater than 0");

        let (codeword, layout, cached_evaluations) =
            self.encode_stacked(&evaluations, stack_log_height, cache_stacked_matrix);
        let (commitment, mmcs_prover_data) = profile::time("commit.leaf_hash_and_tree_ms", || {
            let mut profiler = profile::MmcsCommitProfiler::new();
            self.mmcs.commit_with_observer(vec![codeword], &mut profiler)
        });
        (commitment, WhirPcsProverData::stacked(mmcs_prover_data, layout, cached_evaluations))
    }

    fn encode_paired_pool(
        &self,
        layout: &super::paired::PairedBatchLayout,
        pool: usize,
        evaluations: &[&CompressedMatrix<F>],
    ) -> (RowMajorMatrix<F>, u128, u128, u128) {
        let start = profile::Timer::start();
        let (buffer, repeat_ms) = layout.encoder_buffer(pool, evaluations, 4);
        let encoding_ms = start.elapsed().as_millis();
        let start = profile::Timer::start();
        let codeword =
            self.with_evals_dft(|dft| dft.dft_batch_by_evals_skip(buffer, 2).to_row_major_matrix());
        (codeword, encoding_ms, repeat_ms, start.elapsed().as_millis())
    }

    fn encode_stacked(
        &self,
        evaluations: &[&CompressedMatrix<F>],
        stack_log_height: usize,
        cache_stacked_matrix: bool,
    ) -> (RowMajorMatrix<F>, StackedBatchLayout, Option<RowMajorMatrix<F>>) {
        let layout = profile::time("commit.stacked_layout_ms", || {
            StackedBatchLayout::from_matrices(
                evaluations,
                stack_log_height,
                self.config.stacked_column_alignment.unwrap_or(EF::D),
            )
            .unwrap_or_else(|_| {
                let dimensions = evaluations
                    .iter()
                    .map(|matrix| Dimensions { width: matrix.width(), height: matrix.height() })
                    .collect::<Vec<_>>();
                panic!(
                    "invalid stacking layout: stack_log_height={}, dimensions={:?}",
                    stack_log_height, dimensions
                );
            })
        });
        let repeat_times = 1 << self.config.fri.log_blowup;
        let cached_evaluations = if cache_stacked_matrix {
            Some(profile::time("commit.stacked_build_ms", || {
                build_stacked_evaluations(evaluations, &layout)
            }))
        } else {
            None
        };
        let (repeated_values, repeat_ms) = profile::time("commit.encoding_ms", || {
            encoding_buffer((1 << layout.log_height) * layout.width, repeat_times, |first| {
                if let Some(stacked) = &cached_evaluations {
                    first
                        .par_chunks_mut(16384)
                        .zip(stacked.values.par_chunks(16384))
                        .for_each(|(dst, src)| dst.copy_from_slice(src));
                } else {
                    fill_stacked_evaluations(evaluations, &layout, first);
                }
            })
        });

        profile::add_ms("commit.repeat_ms", repeat_ms);
        let codeword = profile::time("commit.dft_ms", || {
            self.with_evals_dft(|dft| {
                dft.dft_batch_by_evals_skip(
                    RowMajorMatrix::new(repeated_values, layout.width),
                    self.config.fri.log_blowup,
                )
                .to_row_major_matrix()
            })
        });
        (codeword, layout, cached_evaluations)
    }

    /// Retain only the current Merkle digest layer and the codewords at its
    /// injection height. The encoder is shared with the opening-data route.
    pub fn commit_root<P, PW, H, C>(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
        options: super::mlpcs::MlCommitOptions,
        hash: &H,
        compress: &C,
    ) -> InputMmcs::Commitment
    where
        P: p3_field::PackedField<Scalar = F>,
        PW: p3_field::PackedValue<Value = u8>,
        H: crate::merkle::CryptographicHasher<F, [u8; 32]>
            + crate::merkle::CryptographicHasher<P, [PW; 32]>
            + Sync,
        C: crate::merkle::PseudoCompressionFunction<[u8; 32], 2>
            + crate::merkle::PseudoCompressionFunction<[PW; 32], 2>
            + Sync,
        InputMmcs::Commitment: From<[u8; 32]>,
    {
        use crate::merkle::{compress_and_inject, first_digest_layer};
        let mut layer = if let Some((kind, geometry)) = options.paired {
            let dimensions = evaluations.iter().map(|m| m.dimensions()).collect::<Vec<_>>();
            let layout =
                super::paired::PairedBatchLayout::with_geometry(kind, &dimensions, geometry)
                    .expect("invalid paired source geometry");
            let mut by_height = std::collections::BTreeMap::<_, Vec<_>>::new();
            for (index, dimension) in layout.physical_dimensions().into_iter().enumerate() {
                by_height.entry(dimension.height).or_default().push(index);
            }
            let mut levels = by_height.into_iter().rev();
            let (_, highest) = levels.next().expect("root requires a nonempty batch");
            let encode = |indices: Vec<usize>| {
                indices
                    .into_par_iter()
                    .map(|pool| self.encode_paired_pool(&layout, pool, &evaluations).0)
                    .collect::<Vec<_>>()
            };
            let mut layer = {
                let codewords = encode(highest);
                first_digest_layer::<P, PW, H, _, 32>(hash, codewords.iter().collect())
            };
            for (height, indices) in levels {
                let target_rows = height << self.config.fri.log_blowup;
                while layer.len() > 2 * target_rows {
                    layer = compress_and_inject::<P, PW, H, C, RowMajorMatrix<F>, 32>(
                        &layer,
                        Vec::new(),
                        hash,
                        compress,
                    );
                }
                let codewords = encode(indices);
                layer = compress_and_inject::<P, PW, H, C, _, 32>(
                    &layer,
                    codewords.iter().collect(),
                    hash,
                    compress,
                );
            }
            layer
        } else if let Some(stacking) = options.stacking {
            let height = stacking.log_height.unwrap_or_else(|| {
                StackedBatchLayout::max_log_height_from_matrices(&evaluations)
                    .expect("invalid stacking input dimensions")
            });
            let (codeword, _, _) = self.encode_stacked(&evaluations, height, false);
            first_digest_layer::<P, PW, H, _, 32>(hash, vec![&codeword])
        } else {
            return self.commit_impl(evaluations).0;
        };
        while layer.len() > 1 {
            layer = compress_and_inject::<P, PW, H, C, RowMajorMatrix<F>, 32>(
                &layer,
                Vec::new(),
                hash,
                compress,
            );
        }
        layer[0].into()
    }
}
