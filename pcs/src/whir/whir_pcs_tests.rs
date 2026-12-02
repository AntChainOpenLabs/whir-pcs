use crate::{
    merkle::{ExtensionMmcs, Mmcs},
    whir::{
        mlpcs::{MlCommitOptions, MlOpeningContext, MlPCS},
        paired::{PairedBatchKind, PairedBatchLayout},
        transcript::{Blake3FieldChallenger, CanObserve, FieldChallenger, GrindingChallenger},
        whir_types::{WhirConfig, WhirPcs},
    },
};
use p3_field::{
    extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField, Field,
};

use crate::koalabear::KoalaBear;
use crate::{
    merkle::{
        CryptographicHasher, FieldMerkleTreeMmcs, PseudoCompressionFunction, SerializingHasher32,
    },
    whir::whir_types::WhirIoppConfig,
};
use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Dimensions, Matrix};

#[derive(Clone, Copy, Default)]
struct Blake3;

impl CryptographicHasher<u8, [u8; 32]> for Blake3 {
    fn hash_iter<I: IntoIterator<Item = u8>>(&self, input: I) -> [u8; 32] {
        let bytes = input.into_iter().collect::<Vec<_>>();
        *blake3::hash(&bytes).as_bytes()
    }
}

impl PseudoCompressionFunction<[u8; 32], 2> for Blake3 {
    fn compress(&self, [left, right]: [[u8; 32]; 2]) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        hash.update(&left);
        hash.update(&right);
        *hash.finalize().as_bytes()
    }
}

type F = KoalaBear;
type EF = QuinticTrinomialExtensionField<F>;
type ValMmcs = FieldMerkleTreeMmcs<F, u8, SerializingHasher32<Blake3>, Blake3, 32>;
type ChallengeMmcs = ExtensionMmcs<F, EF, ValMmcs>;
type Challenger = Blake3FieldChallenger<F>;

#[test]
fn functional_koalabear_physical_evaluations_and_late_batch() {
    use crate::whir::whir_helpers::StackedBatchLayout;
    type E = EF;
    let mmcs = ValMmcs::new(SerializingHasher32::new(Blake3), Blake3);
    let config = WhirConfig::new(WhirIoppConfig {
        log_blowup: 2,
        num_queries: 7,
        grinding_bits_query: 0,
        grinding_bits_batching: 0,
        grinding_bits_folding: 0,
        log_final_poly_len: 2,
        cross_round_log_foldings: Vec::new(),
        num_committed_groups: None,
        mmcs: ChallengeMmcs::new(mmcs),
    })
    .with_cross_round_log_foldings(vec![2, 2])
    .with_round_query_counts(vec![7, 5]);
    let pcs = WhirPcs::<F, ValMmcs, ChallengeMmcs, E, Challenger>::from_config(mmcs, config);
    let ext = |s: usize| E::from_base_fn(|i| F::from_canonical_usize(s + 11 * i));
    let point = (0..6).map(|i| ext(17 + 9 * i)).collect::<Vec<_>>();
    let dimensions = vec![
        vec![Dimensions { height: 16, width: 6 }],
        vec![Dimensions { height: 64, width: 7 }, Dimensions { height: 8, width: 6 }],
    ];
    let matrices = dimensions
        .iter()
        .enumerate()
        .map(|(b, dims)| {
            dims.iter()
                .enumerate()
                .map(|(m, d)| {
                    std::sync::Arc::new(CompressedMatrix::from_full_matrix_no_padding(
                        RowMajorMatrix::new(
                            (0..d.width * d.height)
                                .map(|i| F::from_canonical_usize(23 + b * 101 + m * 31 + i * 7))
                                .collect(),
                            d.width,
                        ),
                    ))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // The complete prep input has zero endpoint coefficients and still must bind.
    let coefficients = vec![
        vec![vec![E::zero(); 6]],
        vec![(0..7).map(|i| ext(i + 1)).collect(), (0..6).map(|i| ext(i + 71)).collect()],
    ];
    let equality = |p: &[E], row: usize| {
        let depth = p.len();
        p.iter()
            .enumerate()
            .map(|(i, &p)| if row >> (depth - 1 - i) & 1 == 1 { p } else { E::one() - p })
            .product::<E>()
    };
    let mut target = E::zero();
    for ((batch, dims), a) in matrices.iter().zip(&dimensions).zip(&coefficients) {
        for ((m, d), a) in batch.iter().zip(dims).zip(a) {
            for (c, &coefficient) in a.iter().enumerate() {
                target += coefficient
                    * (0..d.height)
                        .map(|r| equality(&point[..d.height.ilog2() as usize], r) * m.get(r, c))
                        .sum::<E>();
            }
        }
    }
    let mut commitments = Vec::new();
    let mut data = Vec::new();
    for batch in &matrices {
        let (root, stored) = pcs.commit_with_options(
            batch.iter().map(std::sync::Arc::as_ref).collect(),
            MlCommitOptions::stacking_log_height(6),
        );
        commitments.push(root);
        data.push(stored);
    }
    let mut seed = Challenger::new();
    for c in &commitments {
        seed.observe(*c);
    }
    let mut prover = seed.clone();
    let proof = pcs
        .open_functional(matrices.clone(), data, &point, &coefficients, target, &mut prover)
        .unwrap();
    let mut verifier = seed.clone();
    pcs.verify_functional(
        commitments.clone(),
        &dimensions,
        &point,
        &coefficients,
        target,
        &proof,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(prover.sample_ext_element::<E>(), verifier.sample_ext_element::<E>());
    let reduction = proof.stacking_reduction.as_ref().unwrap();
    let mut replay = seed.clone();
    replay.observe(F::from_canonical_u32(whir_verify::STACKED_DOMAIN_TAG));
    let mut v = Vec::new();
    for poly in &reduction.sumcheck.uni_polys {
        for &c in &poly.coeffs {
            replay.observe_ext_element(c);
        }
        v.push(replay.sample_ext_element::<E>());
    }
    v.reverse();
    let mut expected_y = Vec::new();
    let mut all_physical = Vec::new();
    for (batch, dims) in matrices.iter().zip(&dimensions) {
        let layout = StackedBatchLayout::from_dimensions(dims, 6, 5).unwrap();
        let mut physical = vec![vec![F::zero(); 64]; layout.width];
        for source in &layout.sources {
            for row in 0..dims[source.matrix_idx].height {
                physical[source.stacked_col][(row << source.selector_bits) | source.slot] =
                    batch[source.matrix_idx].get(row, source.base_col);
            }
        }
        for column in &physical {
            expected_y
                .push(column.iter().enumerate().map(|(r, &x)| equality(&v, r) * x).sum::<E>());
        }
        all_physical.extend(physical);
    }
    assert_eq!(expected_y, reduction.physical_evaluations);
    for &y in &expected_y {
        replay.observe_ext_element(y);
    }
    replay.observe(proof.grinding_batching_witness[0]);
    assert!(replay.check_witness(0, proof.grinding_batching_witness[1]));
    let mu = std::iter::once(E::one())
        .chain((1..expected_y.len()).map(|_| replay.sample_ext_element::<E>()))
        .collect::<Vec<_>>();
    assert!(mu[1..].iter().any(|x| !x.is_zero()));
    // Rebuild the independent late batch and its first scalar-WHIR fold from
    // the original physical columns, without the prover's stacking helpers.
    let k = (0..64)
        .map(|r| mu.iter().zip(&all_physical).map(|(&a, c)| a * c[r]).sum::<E>())
        .collect::<Vec<_>>();
    let first = &proof.sumcheck_transcript.uni_polys[0];
    for t in 0..3 {
        let t = E::from_canonical_usize(t);
        let sum = (0..32)
            .map(|i| {
                let left = k[2 * i] + t * (k[2 * i + 1] - k[2 * i]);
                let e0 = equality(&v, 2 * i);
                let e1 = equality(&v, 2 * i + 1);
                left * (e0 + t * (e1 - e0))
            })
            .sum::<E>();
        assert_eq!(first.evaluate(&t), sum);
    }
}

#[test]
fn pruned_rows_agree_at_every_mixed_height_projection() {
    let mmcs = ValMmcs::new(SerializingHasher32::new(Blake3), Blake3);
    fn check<T: Field>(mmcs: impl Mmcs<T>) {
        let matrices = vec![
            RowMajorMatrix::new(vec![T::zero(); 4], 1),
            RowMajorMatrix::new(vec![T::one(); 2], 1),
        ];
        let dims = matrices.iter().map(Matrix::dimensions).collect::<Vec<_>>();
        let (root, data) = mmcs.commit(matrices);
        let (mut rows, proof) = mmcs.open_batch_pruned(&[3, 1, 2, 0, 2], &data);
        assert_eq!(mmcs.recover_pruned_indices(&proof).as_deref(), Some([0, 1, 2, 3].as_slice()));
        assert!(mmcs.verify_batch_pruned(&root, &dims, &rows, &proof).is_ok());
        rows[3][1][0] = T::zero();
        assert!(mmcs.verify_batch_pruned(&root, &dims, &rows, &proof).is_err());
    }
    check(mmcs);
    check(ChallengeMmcs::new(mmcs));
}

#[test]
fn compact_paired_authenticates_mixed_height_claims() {
    let mmcs = ValMmcs::new(SerializingHasher32::new(Blake3), Blake3);
    let config = WhirConfig::new(WhirIoppConfig {
        log_blowup: 2,
        num_queries: 7,
        grinding_bits_query: 0,
        grinding_bits_batching: 0,
        grinding_bits_folding: 0,
        log_final_poly_len: 6,
        cross_round_log_foldings: Vec::new(),
        num_committed_groups: None,
        mmcs: ChallengeMmcs::new(mmcs),
    });
    let pcs = WhirPcs::<F, ValMmcs, ChallengeMmcs, EF, Challenger>::from_config(mmcs, config);
    let matrix = |height: usize, width: usize, seed: usize| {
        std::sync::Arc::new(CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
            (0..height * width).map(|i| F::from_canonical_usize(seed + i)).collect(),
            width,
        )))
    };
    let kinds = [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P];
    let batches = vec![
        vec![matrix(16, 3, 10), matrix(4, 2, 20)],
        vec![matrix(8, 3, 30), matrix(4, 2, 40)],
        vec![matrix(8, 10, 50)],
    ];
    let dimensions: Vec<Vec<_>> =
        batches.iter().map(|batch| batch.iter().map(|m| m.dimensions()).collect()).collect();
    let active_sources = vec![vec![1], vec![0, 1], vec![0]];
    let context = MlOpeningContext {
        layouts: kinds
            .into_iter()
            .zip(&dimensions)
            .map(|(kind, dims)| PairedBatchLayout::new(kind, dims).unwrap())
            .collect(),
        active_sources: active_sources.clone(),
    };
    let point: Vec<_> =
        (0..3).map(|j| EF::from_base_fn(|i| F::from_canonical_usize(17 + j + 3 * i))).collect();
    let values: Vec<Vec<Vec<EF>>> = kinds
        .into_iter()
        .zip(&batches)
        .zip(&active_sources)
        .map(|((kind, batch), active)| {
            let limbs = if kind == PairedBatchKind::P { 5 } else { 1 };
            active
                .iter()
                .map(|&source| {
                    let m = &batch[source];
                    let prefix = &point[..m.height().ilog2() as usize];
                    (0..m.width() / limbs)
                        .map(|column| {
                            (0..m.height())
                                .map(|row| {
                                    let weight = prefix
                                        .iter()
                                        .enumerate()
                                        .map(|(i, &x)| {
                                            if row >> (prefix.len() - 1 - i) & 1 == 1 {
                                                x
                                            } else {
                                                EF::one() - x
                                            }
                                        })
                                        .product::<EF>();
                                    let value = EF::from_base_fn(|limb| {
                                        if limb < limbs {
                                            m.get(row, column * limbs + limb)
                                        } else {
                                            F::zero()
                                        }
                                    });
                                    weight * value
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let (roots, data): (Vec<_>, Vec<_>) = kinds
        .into_iter()
        .zip(&batches)
        .map(|(kind, batch)| {
            pcs.commit_with_options(
                batch.iter().map(std::sync::Arc::as_ref).collect(),
                MlCommitOptions::paired(kind),
            )
        })
        .unzip();
    let mut prover = Challenger::new();
    let proof = pcs.open(batches, data, &point, &values, &context, &mut prover).unwrap();
    let mut verifier = Challenger::new();
    let trace =
        pcs.verify(roots, &dimensions, &point, &values, &proof, &context, &mut verifier).unwrap();
    assert!(trace.paired.unwrap().blocks.iter().any(|block| !block.active));
    assert_eq!(prover.sample_ext_element::<EF>(), verifier.sample_ext_element::<EF>());
}
