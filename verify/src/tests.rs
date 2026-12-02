use alloc::{vec, vec::Vec};

use crate::{
    merkle::PrunedRows, place_columns, verify_stacked_functional, Challenger, Digest, Ext5,
    FunctionalClaims, KoalaBear, OpeningGeometry, PrunedGeometry, Reader, VerifyError, BATCH_WORK,
    FINAL_POLY_LOG_HEIGHT, FOLDING, FOLD_WORK, NUM_ROUNDS, OOD_SAMPLES, QUERY_WORK,
    STACKED_DOMAIN_TAG, STACK_LOG_HEIGHT,
};

#[test]
fn field_arithmetic_and_inverses() {
    let three = KoalaBear::from_canonical(3).unwrap();
    let minus_one = KoalaBear::from_canonical(KoalaBear::ORDER - 1).unwrap();
    assert_eq!(minus_one + KoalaBear::ONE, KoalaBear::ZERO);
    assert_eq!(three * three.inverse().unwrap(), KoalaBear::ONE);
    assert_eq!(KoalaBear::ZERO.inverse(), None);

    let x =
        Ext5([KoalaBear::ZERO, KoalaBear::ONE, KoalaBear::ZERO, KoalaBear::ZERO, KoalaBear::ZERO]);
    let x2 = x * x;
    let inverse = x2 * x2 + x;
    assert_eq!(x * inverse, Ext5::ONE);
    assert_eq!((x + Ext5::ONE) * x2, x2 * x + x2);
}

#[test]
fn decodes_canonical_words_and_rejects_out_of_range_values() {
    let bytes = [1u32.to_le_bytes(), KoalaBear::ORDER.to_le_bytes()].concat();
    let mut reader = Reader::new(&bytes);
    assert_eq!(reader.base(), Ok(KoalaBear::ONE));
    assert_eq!(reader.base(), Err(VerifyError::Encoding));
    assert_eq!(reader.remaining(), 0);
    assert_eq!(reader.finish(), Ok(()));
    assert_eq!(Reader::new(&bytes[..3]).base(), Err(VerifyError::Encoding));
}

#[test]
fn stacks_two_half_height_columns_in_distinct_slots() {
    let mut placements = vec![];
    assert_eq!(
        place_columns([(1, 4), (1, 4)], 3, 1, |column| {
            placements.push((column.stacked_col, column.slot, column.selector_bits))
        }),
        Ok(1)
    );
    assert_eq!(placements, [(0, 0, 1), (0, 1, 1)]);
}

#[test]
fn transcript_replays_observations_and_samples() {
    let mut writer = Challenger::default();
    let mut reader = Challenger::default();
    writer.observe_bytes(&[1, 2, 3, 4]);
    reader.observe_bytes(&[1, 2, 3, 4]);
    assert_eq!(writer.sample(), reader.sample());
    writer.observe(Ext5::ONE);
    reader.observe(Ext5::ONE);
    assert_eq!(writer.sample_bits(20), reader.sample_bits(20));
}

#[test]
fn pruned_opening_round_trip() {
    let leaf = |value: u32| {
        *blake3::Hasher::new_derive_key(crate::LEAF_CONTEXT)
            .update(&value.to_le_bytes())
            .finalize()
            .as_bytes()
    };
    let root = *blake3::Hasher::new_derive_key(crate::NODE_CONTEXT)
        .update(&leaf(1))
        .update(&leaf(2))
        .finalize()
        .as_bytes();
    let value = 1u32.to_le_bytes();
    let opening =
        PrunedRows { rows: vec![Reader::new(&value).base().unwrap()], siblings: vec![leaf(2)] };
    assert_eq!(opening.authenticate(&root, &[0], 1, 1), Some(()));
    assert_eq!(opening.authenticate(&root, &[1], 1, 1), None);
}

// A zero codeword has the same digest at every node of a given height. Build
// the pruned opening without materializing the full production-sized tree.
fn zero_tree(row_bytes: usize, depth: u8) -> Vec<Digest> {
    let mut layer = blake3::derive_key(crate::LEAF_CONTEXT, &vec![0; row_bytes]);
    let mut layers = vec![layer];
    for _ in 0..depth {
        let mut children = [0; 64];
        children[..32].copy_from_slice(&layer);
        children[32..].copy_from_slice(&layer);
        layer = blake3::derive_key(crate::NODE_CONTEXT, &children);
        layers.push(layer);
    }
    layers
}

fn append_zero_rows(
    bytes: &mut Vec<u8>,
    group: PrunedGeometry,
    queries: &[u32],
    layers: &[Digest],
    element_bytes: usize,
    restored: usize,
) {
    let (indices, _) = group.rows(queries).unwrap();
    for (&digest, count) in layers.iter().zip(group.layer_widths(&indices).unwrap()) {
        for _ in 0..count {
            bytes.extend_from_slice(&digest);
        }
    }
    bytes.resize(bytes.len() + (indices.len() * group.width - restored) * element_bytes, 0);
}

fn observe_zeros(tape: &mut Challenger, count: usize) {
    for _ in 0..count {
        tape.observe(Ext5::ZERO);
    }
}

fn apply_work(tape: &mut Challenger, bits: u8, nonce: u32) -> [u8; 8] {
    tape.observe_base(KoalaBear::ZERO);
    assert!(tape.check_work(bits, KoalaBear::from_canonical(nonce).unwrap()));
    (u64::from(nonce) << 32).to_le_bytes()
}

#[test]
fn stacked_functional_opening_round_trip() {
    // Deterministic work witnesses for the zero codewords below. The test
    // verifies production work factors without mining at test time.
    let mut nonces = [
        46_240_726, 4_273_332, 2_593_622, 109_982, 867_879, 1_792_744, 297_532, 5_847_461,
        6_348_637, 7_252_270, 246_293, 6_691_902, 97_652, 964_643, 1_599_211, 274_991,
    ]
    .into_iter();
    let geometry = OpeningGeometry::new([1, 2]).unwrap();
    let inputs = geometry.inputs.map(|group| zero_tree(group.width * 4, group.depth));
    let iopp = geometry.iopp.map(|group| zero_tree(group.width * 20, group.depth));
    let commitments = inputs.each_ref().map(|layers| *layers.last().unwrap());
    let roots = iopp.each_ref().map(|layers| *layers.last().unwrap());
    let claims = FunctionalClaims {
        commitments,
        batches: [&[(1, vec![Ext5::ONE])], &[(19, vec![Ext5::ONE; 3])]],
        point: &[Ext5::ZERO; 19],
        target: Ext5::ZERO,
    };
    let start = || {
        let mut tape = Challenger::default();
        for root in &commitments {
            tape.observe_bytes(root);
        }
        tape
    };

    let mut tape = start();
    tape.observe_base(KoalaBear::from_canonical(STACKED_DOMAIN_TAG).unwrap());
    for _ in 0..STACK_LOG_HEIGHT {
        observe_zeros(&mut tape, 3);
        tape.sample();
    }
    observe_zeros(&mut tape, geometry.physical_width());
    let batch_work = apply_work(&mut tape, BATCH_WORK, nonces.next().unwrap());
    for _ in 1..geometry.physical_width() {
        tape.sample();
    }
    tape.observe_bytes(&roots[0]);

    let mut query_work = Vec::new();
    let mut fold_work = Vec::new();
    let mut queries_bytes = Vec::new();
    for (round, group) in geometry.iopp.into_iter().enumerate() {
        for _ in 0..FOLDING {
            observe_zeros(&mut tape, 3);
            fold_work.extend(apply_work(&mut tape, FOLD_WORK, nonces.next().unwrap()));
            tape.sample();
        }
        if round + 1 == NUM_ROUNDS {
            observe_zeros(&mut tape, 1 << FINAL_POLY_LOG_HEIGHT);
        } else {
            tape.observe_bytes(&roots[round + 1]);
            for _ in 0..OOD_SAMPLES {
                tape.sample();
            }
            observe_zeros(&mut tape, OOD_SAMPLES);
        }
        query_work.extend(apply_work(&mut tape, QUERY_WORK, nonces.next().unwrap()));
        let queries: Vec<_> =
            (0..group.queries).map(|_| tape.sample_bits(group.depth + FOLDING as u8)).collect();
        let mut restored = 0;
        if round == 0 {
            for (input, tree) in geometry.inputs.into_iter().zip(&inputs) {
                append_zero_rows(&mut queries_bytes, input, &queries, tree, 4, 0);
            }
            restored = geometry.inputs[0].rows(&queries).unwrap().0.len();
        }
        let row_queries: Vec<_> = queries.into_iter().map(|query| query >> FOLDING).collect();
        append_zero_rows(&mut queries_bytes, group, &row_queries, &iopp[round], 20, restored);
        tape.sample();
    }

    let mut bytes = vec![0; 40 * STACK_LOG_HEIGHT + 20 * geometry.physical_width()];
    bytes.extend(batch_work);
    bytes.resize(bytes.len() + 40 * NUM_ROUNDS * FOLDING, 0);
    bytes.extend(roots.into_iter().flatten());
    bytes.resize(bytes.len() + 20 * (NUM_ROUNDS - 1) * OOD_SAMPLES, 0);
    bytes.extend(query_work);
    bytes.extend(fold_work);
    bytes.resize(bytes.len() + 20 * (1 << FINAL_POLY_LOG_HEIGHT), 0);
    bytes.extend(queries_bytes);
    let mut reader = Reader::new(&bytes);
    assert_eq!(verify_stacked_functional(&claims, geometry, &mut reader, &mut start()), Ok(()));
    assert_eq!(reader.finish(), Ok(()));
}
