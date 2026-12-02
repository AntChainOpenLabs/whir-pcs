use crate::{
    merkle::Mmcs,
    whir::transcript::{CanObserve, FieldChallenger, GrindingChallenger},
};
use p3_field::{ExtensionField, TwoAdicField};
use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Dimensions};

use super::paired::prepare_paired;
use crate::whir::whir_types::{
    WhirError, WhirInputProof, WhirPcs, WhirPcsProverData, WhirProof, WhirVerificationTrace,
};
use crate::whir::{
    mlpcs::{CpuPcsWork, MlCommitOptions, MlOpeningContext, MlPCS, OpeningStorage},
    whir_helpers::StackedBatchLayout,
};

// WHIR algorithm
impl<F, InputMmcs, FriMmcs, EF, Challenger> MlPCS for WhirPcs<F, InputMmcs, FriMmcs, EF, Challenger>
where
    F: TwoAdicField + 'static,
    InputMmcs: Mmcs<F> + Send + Sync,
    InputMmcs::ProverData<RowMajorMatrix<F>>: Send + Sync,
    FriMmcs: Mmcs<EF> + Send + Sync,
    EF: TwoAdicField + ExtensionField<F>,
    Challenger:
        FieldChallenger<F> + CanObserve<FriMmcs::Commitment> + GrindingChallenger<Witness = F>,
{
    type Field = F;
    type ExtensionField = EF;
    type ProverData = WhirPcsProverData<F, InputMmcs>;
    type Commitment = InputMmcs::Commitment;
    type BatchProof = WhirProof<EF, FriMmcs, F, WhirInputProof<F, InputMmcs>>;
    type Challenger = Challenger;
    type Error = WhirError<FriMmcs::Error>;

    type VerificationTrace = WhirVerificationTrace<EF>;

    fn open_functional_tracked(
        &self,
        polynomials: Vec<Vec<std::sync::Arc<CompressedMatrix<F>>>>,
        data: Vec<Self::ProverData>,
        point: &[EF],
        coefficients: &[Vec<Vec<EF>>],
        target: EF,
        storage: OpeningStorage,
        challenger: &mut Challenger,
    ) -> Result<Self::BatchProof, Self::Error> {
        self.open_stacked_functional(
            polynomials,
            data,
            point,
            coefficients,
            target,
            storage,
            challenger,
        )
    }

    fn verify_functional(
        &self,
        commitments: Vec<Self::Commitment>,
        dimensions: &[Vec<Dimensions>],
        point: &[EF],
        coefficients: &[Vec<Vec<EF>>],
        target: EF,
        proof: &Self::BatchProof,
        challenger: &mut Challenger,
    ) -> Result<Self::VerificationTrace, Self::Error> {
        self.verify_stacked_functional(
            commitments,
            dimensions,
            point,
            coefficients,
            target,
            proof,
            challenger,
        )?;
        Ok(WhirVerificationTrace::default())
    }

    #[tracing::instrument(skip_all, level = "debug", name = "WHIR::commit")]
    fn commit(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
    ) -> (Self::Commitment, Self::ProverData) {
        self.commit_with_options(evaluations, MlCommitOptions::default())
    }

    fn cpu_commit_memory_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str> {
        let physical = commit_physical_dimensions(
            dimensions,
            options,
            self.config.stacked_column_alignment.unwrap_or(EF::D),
        )?;
        let scalar = std::mem::size_of::<F>() as u128;
        let mut bytes = dimensions
            .iter()
            .map(|d| d.height as u128 * d.width as u128 * scalar * 2)
            .sum::<u128>()
            + (64 << 10);
        if options.stacking.is_some_and(|s| s.cache_stacked_matrix) {
            bytes +=
                physical.iter().map(|d| d.height as u128 * d.width as u128 * scalar).sum::<u128>();
        }
        // Each pool transfers one owned buffer through the in-place DFT into
        // MMCS. All pools share one mixed digest pyramid, not one per pool.
        let max_rows = physical.iter().map(|d| d.height as u128).max().unwrap_or(0)
            << self.config.fri.log_blowup;
        for d in &physical {
            let rows = (d.height as u128) << self.config.fri.log_blowup;
            bytes = bytes
                .checked_add(rows * d.width as u128 * scalar)
                .ok_or("CPU commitment memory size")?;
        }
        if self.dft.shared.is_none() {
            // Unprepared PCS users use only per-transform local tables.
            bytes += physical
                .iter()
                .map(|d| (((d.height as u128) << self.config.fri.log_blowup) - 1) * scalar)
                .sum::<u128>();
        }
        if options.paired.is_some() {
            // One binary pyramid occupies <2N digests. Four covers its live
            // construction/scratch as well; bounded hash/layout work is separate.
            bytes +=
                max_rows * std::mem::size_of::<InputMmcs::Commitment>() as u128 * 4 + (64 << 20);
        } else {
            bytes += physical
                .iter()
                .map(|d| ((d.height as u128) << self.config.fri.log_blowup) * 256)
                .sum::<u128>();
        }
        usize::try_from(bytes).map_err(|_| "CPU commitment memory size")
    }
    fn cpu_open_memory_need(
        &self,
        batches: &[(&[Dimensions], MlCommitOptions)],
    ) -> Result<usize, &'static str> {
        let mut rows = 0u128;
        let mut reduction = 0u128;
        for &(dimensions, options) in batches {
            if dimensions.is_empty() {
                continue;
            }
            let physical = commit_physical_dimensions(
                dimensions,
                options,
                self.config.stacked_column_alignment.unwrap_or(EF::D),
            )?;
            rows = rows.max(physical.iter().map(|d| d.height as u128).max().unwrap_or(0));
            if options.stacking.is_some() {
                // Stacked reduction retains its extension factors while their
                // first half-sized folds are materialized. Compact aggregates
                // columns directly and has no such full-width factor plane.
                reduction +=
                    physical.iter().map(|d| d.height as u128 * d.width as u128).sum::<u128>()
                        * std::mem::size_of::<EF>() as u128
                        * 3;
            }
        }
        // A single weighted polynomial and EQ table, their folds, CPU DFT
        // overlap, and the geometrically shrinking IOPP codewords/digest trees.
        // The opening's polynomial width is one, independent of input width.
        let scalar = std::mem::size_of::<EF>() as u128;
        let bytes = reduction
            + rows * (scalar * 6 + (1u128 << self.config.fri.log_blowup) * (scalar * 4 + 256));
        usize::try_from(bytes).map_err(|_| "CPU opening memory size")
    }

    fn cpu_batch_work(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<CpuPcsWork, &'static str> {
        if dimensions.is_empty() {
            return Ok(CpuPcsWork::default());
        }
        let (mut physical, preparation_rows) = if let Some((kind, geometry)) = options.paired {
            let layout =
                super::paired::PairedBatchLayout::with_geometry(kind, dimensions, geometry)
                    .map_err(|_| "setup compact geometry")?;
            (layout.physical_dimensions(), layout.preparation_rows())
        } else {
            (
                commit_physical_dimensions(
                    dimensions,
                    options,
                    self.config.stacked_column_alignment.unwrap_or(EF::D),
                )?,
                0,
            )
        };
        let rate = self.config.fri.log_blowup;
        for d in &mut physical {
            d.height <<= rate;
        }
        let mut work = cpu_mixed_work(&physical, self.config.fri.num_queries, rate)?;
        work.preparation_rows = preparation_rows;
        Ok(work)
    }

    fn cpu_iopp_work(&self, height: usize, compact: bool) -> Result<CpuPcsWork, &'static str> {
        let rate = self.config.fri.log_blowup;
        let mut work = CpuPcsWork::default();
        if compact {
            for g in super::paired::compact_commit_schedule(height) {
                let dims = Dimensions {
                    height: 1 << (g.start_round + rate - g.log_folding),
                    width: EF::D << g.log_folding,
                };
                work.add(&cpu_mixed_work(&[dims], self.config.fri.num_queries, rate)?);
                work.grouped_rows += super::paired::MixedTree::forecast_rows(
                    dims.height.ilog2() as usize,
                    self.config.fri.num_queries,
                );
            }
        } else {
            let schedule = self
                .whir_round_schedule(height, self.config.fri.log_final_poly_len.min(height))
                .ok_or("stacked IOPP work schedule")?;
            let query = self.config.round_query_configs(schedule.len());
            for (i, g) in schedule.into_iter().enumerate() {
                let dims =
                    Dimensions { height: 1 << g.row_log_height(), width: EF::D << g.log_folding };
                let q = query.as_ref().map_or(self.config.fri.num_queries, |q| q[i].num_queries);
                work.add(&cpu_mixed_work(&[dims], q, g.log_blowup)?);
            }
        }
        Ok(work)
    }

    fn compact_output_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str> {
        self.compact_group_output_need(&[(dimensions, options)])
    }

    fn compact_group_output_need(
        &self,
        batches: &[(&[Dimensions], MlCommitOptions)],
    ) -> Result<usize, &'static str> {
        let dims = batches
            .iter()
            .map(|(dimensions, options)| {
                commit_physical_dimensions(
                    dimensions,
                    *options,
                    self.config.stacked_column_alignment.unwrap_or(EF::D),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let depth = dims.iter().flatten().map(|d| d.height.ilog2() as usize).max().unwrap_or(0);
        let queries = self.config.fri.num_queries;
        let rate = self.config.fri.log_blowup;
        let row =
            dims.iter().flatten().map(|d| d.width * std::mem::size_of::<F>() + 64).sum::<usize>();
        let path = (depth + rate + 1) * 48;
        let iopp = super::paired::compact_commit_schedule(depth)
            .iter()
            .map(|g| (std::mem::size_of::<EF>() << g.log_folding) + path + 128)
            .sum::<usize>();
        Ok(2 * queries * (row + path * batches.len() + iopp + 128) + (64 << 10))
    }

    fn retained_memory_need(
        &self,
        dimensions: &[Dimensions],
        options: MlCommitOptions,
    ) -> Result<usize, &'static str> {
        let physical = commit_physical_dimensions(
            dimensions,
            options,
            self.config.stacked_column_alignment.unwrap_or(EF::D),
        )?;
        let scalar = std::mem::size_of::<F>() as u128;
        let codewords = physical
            .iter()
            .map(|d| ((d.height as u128) << self.config.fri.log_blowup) * d.width as u128 * scalar)
            .sum::<u128>();
        let height = physical.iter().map(|d| d.height as u128).max().unwrap_or(0)
            << self.config.fri.log_blowup;
        // The MMCS retains its codewords and one mixed binary digest pyramid,
        // including pools injected at lower levels. Source/conversion buffers
        // belong to their caller, not to this retained commitment.
        let tree = height.saturating_mul(2).saturating_sub(1)
            * std::mem::size_of::<InputMmcs::Commitment>() as u128;
        let mut bytes = codewords + tree + (64 << 10);
        if let Some((kind, geometry)) = options.paired {
            bytes += super::paired::PairedBatchLayout::with_geometry(kind, dimensions, geometry)
                .map_err(|_| "retained compact geometry")?
                .owned_bytes() as u128;
        } else if let Some(stacking) = options.stacking {
            let log_height = stacking.log_height.unwrap_or_else(|| {
                dimensions.iter().map(|d| d.height.ilog2() as usize).max().unwrap_or(0)
            });
            let layout = StackedBatchLayout::from_dimensions(
                dimensions,
                log_height,
                self.config.stacked_column_alignment.unwrap_or(EF::D),
            )
            .map_err(|_| "retained stacked geometry")?;
            bytes += layout.sources.capacity() as u128
                * std::mem::size_of::<super::whir_helpers::StackedSource>() as u128;
            if stacking.cache_stacked_matrix {
                bytes += (1u128 << log_height) * layout.width as u128 * scalar;
            }
        }
        usize::try_from(bytes).map_err(|_| "retained commitment memory size")
    }

    fn commit_with_options(
        &self,
        evaluations: Vec<&CompressedMatrix<F>>,
        options: MlCommitOptions,
    ) -> (Self::Commitment, Self::ProverData) {
        assert!(
            options.stacking.is_none() || options.paired.is_none(),
            "conflicting PCS layout policies"
        );
        if let Some((kind, geometry)) = options.paired {
            self.commit_paired_impl(evaluations, kind, geometry)
        } else if let Some(stacking) = options.stacking {
            let stack_log_height = stacking.log_height.unwrap_or_else(|| {
                StackedBatchLayout::max_log_height_from_matrices(&evaluations)
                    .expect("invalid stacking input dimensions")
            });
            self.commit_stacked_impl(evaluations, stack_log_height, stacking.cache_stacked_matrix)
        } else {
            let (commitment, prover_data) = self.commit_impl(evaluations);
            (commitment, WhirPcsProverData::unstacked(prover_data))
        }
    }

    /// Open the Compact Core batch using little-endian folding.
    #[tracing::instrument(skip_all, level = "debug", name = "WHIR::open")]
    fn open_tracked(
        &self,
        polynomials_batch: Vec<Vec<std::sync::Arc<CompressedMatrix<F>>>>,
        prover_data_batch: Vec<Self::ProverData>,
        opening_point: &[EF],
        opened_values: &[Vec<Vec<EF>>],
        context: &MlOpeningContext,
        storage: OpeningStorage,
        challenger: &mut Challenger,
    ) -> Result<Self::BatchProof, Self::Error> {
        let dimensions = polynomials_batch
            .iter()
            .map(|batch| {
                batch.iter().map(|m| Dimensions { width: m.width(), height: m.height() }).collect()
            })
            .collect::<Vec<Vec<_>>>();
        let layouts = &context.layouts;
        self.validate_paired_mode()?;
        if prover_data_batch.len() != layouts.len()
            || polynomials_batch.len() != layouts.len()
            || prover_data_batch.iter().zip(layouts).any(|(data, layout)| {
                data.stacked.is_some() || data.paired.as_ref() != Some(layout)
            })
            || layouts
                .iter()
                .zip(&polynomials_batch)
                .any(|(layout, matrices)| !layout.validate_sources(matrices))
        {
            return Err(WhirError::InvalidInputError);
        }
        let mut grinding_batching_witness = Vec::new();
        let statement = prepare_paired::<F, EF, Challenger>(
            context,
            &dimensions,
            opening_point,
            opened_values,
            challenger,
            |challenger| {
                grinding_batching_witness = self
                    .find_pow_witness(challenger, self.config.fri.grinding_bits_batching)
                    .map_err(|_| crate::LayoutError)?;
                Ok(())
            },
            false,
        )
        .map_err(|_| WhirError::InvalidInputError)?;
        let data = prover_data_batch
            .into_iter()
            .map(|data| data.into_resident().map_err(|_| WhirError::InvalidInputError))
            .collect::<Result<Vec<_>, _>>()?;
        let sources = polynomials_batch
            .into_iter()
            .map(|batch| batch.into_iter().map(Some).collect())
            .collect();
        self.open_compact_core(
            data,
            layouts,
            sources,
            statement,
            grinding_batching_witness,
            storage,
            challenger,
        )
    }

    /// Verify the Compact Core batch opening and its sampled query reductions.
    #[tracing::instrument(skip_all, level = "debug", name = "WHIR::verify")]
    fn verify(
        &self,
        commitment_batch: Vec<Self::Commitment>,
        matrices_size_batch: &[Vec<Dimensions>],
        opening_point: &[Self::ExtensionField],
        opened_values_batch: &[Vec<Vec<Self::ExtensionField>>],
        proof: &Self::BatchProof,
        context: &MlOpeningContext,
        challenger: &mut Self::Challenger,
    ) -> Result<Self::VerificationTrace, Self::Error> {
        let layouts = &context.layouts;
        self.validate_paired_mode()?;
        if commitment_batch.len() != layouts.len() {
            return Err(WhirError::InvalidInputError);
        }
        let [salt, witness] = proof.grinding_batching_witness.as_slice() else {
            return Err(WhirError::InvalidInputError);
        };
        let mut valid_pow = None;
        let statement = prepare_paired::<F, EF, Challenger>(
            context,
            matrices_size_batch,
            opening_point,
            opened_values_batch,
            challenger,
            |challenger| {
                challenger.observe(*salt);
                let valid =
                    challenger.check_witness(self.config.fri.grinding_bits_batching, *witness);
                valid_pow = Some(valid);
                valid.then_some(()).ok_or(crate::LayoutError)
            },
            true,
        );
        let statement = match statement {
            Ok(statement) => statement,
            Err(_) if valid_pow == Some(false) => return Err(WhirError::InvalidPowWitness),
            Err(_) => return Err(WhirError::InvalidInputError),
        };
        let physical =
            layouts.iter().map(|layout| layout.physical_dimensions()).collect::<Vec<_>>();
        self.verify_compact_core(&commitment_batch, &physical, statement, proof, challenger)
    }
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
    fn validate_paired_mode(&self) -> Result<(), WhirError<FriMmcs::Error>> {
        if F::TWO_ADICITY < 24
            || EF::D != 5
            || self.config.fri.log_blowup != 2
            || self.config.fri.log_final_poly_len != 6
            || self.config.round_queries.is_some()
        {
            return Err(WhirError::InvalidInputError);
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "whir_pcs_tests.rs"]
mod tests;

fn cpu_mixed_work(
    dims: &[Dimensions],
    queries: usize,
    rate: usize,
) -> Result<CpuPcsWork, &'static str> {
    let tree = super::paired::MixedTree::new(dims)?;
    let writer = tree.work(|h| 1 << h)?;
    let reader = tree.forecast(queries)?;
    Ok(CpuPcsWork {
        encoded_fields: writer.fields,
        writer_nodes: writer.nodes,
        writer_leaves: tree.leaf_geometry(|h| 1 << h).collect(),
        reader_leaves: tree
            .leaf_geometry(|h| super::paired::MixedTree::forecast_rows(h, queries))
            .collect(),
        leaf: reader.leaf_blocks,
        nodes: reader.nodes,
        opened: reader.fields,
        leaf_units: reader.leaf_units,
        height: tree.depth - rate,
        ..Default::default()
    })
}

fn commit_physical_dimensions(
    dimensions: &[Dimensions],
    options: MlCommitOptions,
    extension_degree: usize,
) -> Result<Vec<Dimensions>, &'static str> {
    let physical = if let Some((kind, geometry)) = options.paired {
        super::paired::PairedBatchLayout::with_geometry(kind, dimensions, geometry)
            .map_err(|_| "setup compact geometry")?
            .physical_dimensions()
            .to_vec()
    } else if let Some(stacking) = options.stacking {
        let height = stacking.log_height.unwrap_or_else(|| {
            dimensions.iter().map(|d| d.height.ilog2() as usize).max().unwrap_or(0)
        });
        let width = StackedBatchLayout::physical_width(dimensions, height, extension_degree)
            .map_err(|_| "setup stacked geometry")?;
        vec![Dimensions { width, height: 1usize << height }]
    } else {
        dimensions.to_vec()
    };
    Ok(physical)
}
