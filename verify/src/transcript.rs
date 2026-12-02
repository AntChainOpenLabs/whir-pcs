use alloc::vec::Vec;
use blake3::Hasher;

use crate::{Ext5, KoalaBear};

pub const TRANSCRIPT_CONTEXT: &str = "zkDTVM proof-hash transcript";
pub type Digest = [u8; 32];

#[derive(Clone, Copy)]
pub enum Sample {
    Field(u32),
    Bits { bits: u8, value: u32 },
}

pub trait TranscriptInput: Default {
    fn observe(&mut self, bytes: &[u8]);
    fn squeeze(&mut self) -> (Digest, usize);
}

/// The prover also submits the pending input to the grinding kernels.
#[derive(Clone, Debug, Default)]
pub struct BufferedInput(Vec<u8>);

impl BufferedInput {
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl TranscriptInput for BufferedInput {
    fn observe(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn squeeze(&mut self) -> (Digest, usize) {
        let bytes = self.0.len();
        let output = blake3::derive_key(TRANSCRIPT_CONTEXT, &self.0);
        self.0.clear();
        self.0.extend(output);
        (output, bytes)
    }
}

pub trait TranscriptSink {
    type Input: TranscriptInput;

    fn on_observe(&mut self, _word: u32) {}
    fn on_flush(&mut self, _digest: Digest, _bytes: usize) {}
    fn on_candidate(&mut self, _lane: u8) {}
    fn on_sample(&mut self, _sample: Sample) {}
}

/// BLAKE3 derive-key transcript. Its caller defines domain separation and
/// serialization of commitments. Squeezing reads digest bytes in LIFO order.
#[derive(Clone, Debug)]
pub struct Blake3Transcript<S: TranscriptSink> {
    input: S::Input,
    output: Digest,
    remaining: u8,
    sink: S,
}

impl<S: TranscriptSink> Blake3Transcript<S> {
    pub fn new(sink: S) -> Self {
        Self { input: S::Input::default(), output: [0; 32], remaining: 0, sink }
    }

    pub fn input(&self) -> &S::Input {
        &self.input
    }

    pub fn sink(&self) -> &S {
        &self.sink
    }

    pub fn into_sink(self) -> S {
        self.sink
    }

    pub fn observe_bytes(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.input.observe(bytes);
            self.remaining = 0;
        }
    }

    pub fn observe_word(&mut self, word: u32) {
        self.observe_bytes(&word.to_le_bytes());
        self.sink.on_observe(word);
    }

    fn sample_word(&mut self) -> u32 {
        if self.remaining == 0 {
            let (digest, bytes) = self.input.squeeze();
            self.output = digest;
            self.sink.on_flush(digest, bytes);
            self.remaining = 8;
        }
        self.remaining -= 1;
        self.sink.on_candidate(7 - self.remaining);
        let offset = 4 * usize::from(self.remaining);
        u32::from_be_bytes(self.output[offset..offset + 4].try_into().unwrap())
    }

    pub fn sample_field(&mut self) -> u32 {
        loop {
            let word = self.sample_word() & 0x7fff_ffff;
            if word < KoalaBear::ORDER {
                self.sink.on_sample(Sample::Field(word));
                return word;
            }
        }
    }

    pub fn sample_bits(&mut self, bits: u8) -> u32 {
        assert!(bits <= 30, "BLAKE transcript supports at most 30 sampled bits");
        let value = self.sample_word() & ((1u32 << bits) - 1);
        self.sink.on_sample(Sample::Bits { bits, value });
        value
    }
}

struct StreamingInput {
    hasher: Hasher,
    bytes: usize,
}

impl Default for StreamingInput {
    fn default() -> Self {
        Self { hasher: Hasher::new_derive_key(TRANSCRIPT_CONTEXT), bytes: 0 }
    }
}

impl TranscriptInput for StreamingInput {
    fn observe(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
        self.bytes += bytes.len();
    }

    fn squeeze(&mut self) -> (Digest, usize) {
        let digest = *self.hasher.finalize().as_bytes();
        self.hasher.reset();
        self.hasher.update(&digest);
        (digest, core::mem::replace(&mut self.bytes, digest.len()))
    }
}

struct VerifySink;

impl TranscriptSink for VerifySink {
    type Input = StreamingInput;
}

/// Terminal verifier transcript, initially empty.
pub struct Challenger(Blake3Transcript<VerifySink>);

impl Default for Challenger {
    fn default() -> Self {
        Self(Blake3Transcript::new(VerifySink))
    }
}

impl Challenger {
    pub fn observe_bytes(&mut self, bytes: &[u8]) {
        self.0.observe_bytes(bytes);
    }

    pub fn observe_base(&mut self, value: KoalaBear) {
        self.0.observe_word(value.canonical());
    }

    pub fn observe(&mut self, value: Ext5) {
        for coefficient in value.0 {
            self.observe_base(coefficient);
        }
    }

    pub fn sample_base(&mut self) -> KoalaBear {
        KoalaBear::from_canonical(self.0.sample_field()).unwrap()
    }

    pub fn sample(&mut self) -> Ext5 {
        Ext5(core::array::from_fn(|_| self.sample_base()))
    }

    pub(crate) fn sample_bits(&mut self, bits: u8) -> u32 {
        self.0.sample_bits(bits)
    }

    pub fn check_work(&mut self, bits: u8, witness: KoalaBear) -> bool {
        if bits > 30 {
            return false;
        }
        self.observe_base(witness);
        self.sample_bits(bits) == 0
    }
}
