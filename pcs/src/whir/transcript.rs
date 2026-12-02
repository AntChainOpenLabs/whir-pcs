//! Field-facing operations over the shared BLAKE3 transcript state.

use crate::merkle::Hash;
use core::marker::PhantomData;
use p3_field::{AbstractExtensionField, Field, PrimeField32};
use rayon::prelude::*;
use whir_verify::{Blake3Transcript, BufferedInput, TranscriptSink};

pub trait CanObserve<T> {
    fn observe(&mut self, value: T);

    fn observe_slice(&mut self, values: &[T])
    where
        T: Clone,
    {
        values.iter().cloned().for_each(|value| self.observe(value));
    }
}

pub trait CanSample<T> {
    fn sample(&mut self) -> T;
}

pub trait CanSampleBits<T> {
    fn sample_bits(&mut self, bits: usize) -> T;
}

pub trait FieldChallenger<F: Field>:
    CanObserve<F> + CanSample<F> + CanSampleBits<usize> + Sync
{
    fn observe_ext_element<E: AbstractExtensionField<F>>(&mut self, value: E) {
        self.observe_slice(value.as_base_slice());
    }

    fn sample_ext_element<E: AbstractExtensionField<F>>(&mut self) -> E {
        E::from_base_fn(|_| CanSample::<F>::sample(self))
    }
}

pub trait GrindingChallenger:
    CanObserve<Self::Witness> + CanSampleBits<usize> + Sync + Clone
{
    type Witness: Field;

    fn try_grind(&mut self, bits: usize) -> Option<Self::Witness>;

    fn grind(&mut self, bits: usize) -> Self::Witness {
        self.try_grind(bits).expect("failed to find grinding witness")
    }

    fn check_witness(&mut self, bits: usize, witness: Self::Witness) -> bool {
        self.observe(witness);
        self.sample_bits(bits) == 0
    }
}

#[derive(Clone, Debug)]
struct BufferedSink;

impl TranscriptSink for BufferedSink {
    type Input = BufferedInput;
}

/// Empty initial state, raw commitment bytes and little-endian field observations.
#[derive(Clone, Debug)]
pub struct Blake3FieldChallenger<F>(Blake3Transcript<BufferedSink>, PhantomData<F>);

impl<F: PrimeField32> Default for Blake3FieldChallenger<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField32> Blake3FieldChallenger<F> {
    pub fn new() -> Self {
        assert_eq!(F::ORDER_U32, whir_verify::KoalaBear::ORDER);
        Self(Blake3Transcript::new(BufferedSink), PhantomData)
    }

    pub fn forward_input(&self) -> &[u8] {
        self.0.input().bytes()
    }
}

impl<F: PrimeField32> CanObserve<F> for Blake3FieldChallenger<F> {
    fn observe(&mut self, value: F) {
        self.0.observe_word(value.as_canonical_u32());
    }
}

impl<F: PrimeField32> CanObserve<Hash<F, u8, 32>> for Blake3FieldChallenger<F> {
    fn observe(&mut self, commitment: Hash<F, u8, 32>) {
        self.0.observe_bytes(commitment.as_ref());
    }
}

impl<F: PrimeField32, E: p3_field::ExtensionField<F>> CanSample<E> for Blake3FieldChallenger<F> {
    fn sample(&mut self) -> E {
        E::from_base_fn(|_| F::from_canonical_u32(self.0.sample_field()))
    }
}

impl<F: PrimeField32> CanSampleBits<usize> for Blake3FieldChallenger<F> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits <= 30, "BLAKE transcript supports at most 30 sampled bits");
        self.0.sample_bits(bits as u8) as usize
    }
}

impl<F: PrimeField32> FieldChallenger<F> for Blake3FieldChallenger<F> {}

impl<F: PrimeField32> GrindingChallenger for Blake3FieldChallenger<F> {
    type Witness = F;

    fn try_grind(&mut self, bits: usize) -> Option<F> {
        let started = super::profile::Timer::start();
        let mut prefix = blake3::Hasher::new_derive_key(whir_verify::TRANSCRIPT_CONTEXT);
        prefix.update(self.forward_input());
        let nonce = try_minimum_witness(bits, F::ORDER_U32, |nonce| {
            let mut state = prefix.clone();
            state.update(&nonce.to_le_bytes());
            *state.finalize().as_bytes()
        })?;
        let witness = F::from_canonical_u32(nonce);
        let valid = self.check_witness(bits, witness);
        debug_assert!(valid);
        super::profile::add_ms("open.grind_blake3_ms", started.elapsed().as_millis());
        Some(witness)
    }
}

/// Find the first canonical nonce accepted by the next LIFO sampling word, if one exists.
pub fn try_minimum_witness(
    bits: usize,
    order: u32,
    digest: impl Fn(u32) -> [u8; 32] + Sync,
) -> Option<u32> {
    assert!(bits <= 30);
    let mask = (1u32 << bits) - 1;
    let accepted = |nonce| {
        let hash = digest(nonce);
        u32::from_be_bytes(hash[28..].try_into().unwrap()) & mask == 0
    };
    let search = |start, end| (start..end).find(|&nonce| accepted(nonce));
    if bits == 0 {
        return (order > 0).then_some(0);
    }
    if bits <= 12 {
        search(0, order)
    } else {
        const CHUNK: u32 = 256;
        (0..order.div_ceil(CHUNK))
            .into_par_iter()
            .by_exponential_blocks()
            .find_map_first(|i| search(i * CHUNK, ((i + 1) * CHUNK).min(order)))
    }
}
