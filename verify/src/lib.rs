#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
mod tests;

mod decode;
mod field;
mod merkle;
mod stacked;
mod stacking;
mod transcript;

pub use decode::{OpeningGeometry, PrunedGeometry, Reader};
pub use field::{Ext5, KoalaBear};
pub use merkle::{LEAF_CONTEXT, NODE_CONTEXT};
pub use stacked::{
    verify_stacked_functional, FunctionalClaims, VerifyError, BATCH_WORK, CODEWORD_LOG_HEIGHT,
    COLUMN_ALIGNMENT, FINAL_POLY_LOG_HEIGHT, FOLDING, FOLD_WORK, MAX_ORIGINAL_LOG_HEIGHT,
    MAX_PHYSICAL_WIDTH, NUM_ROUNDS, OOD_SAMPLES, QUERY_COUNTS, QUERY_WORK, STACKED_DOMAIN_TAG,
    STACK_LOG_HEIGHT,
};
pub use stacking::{place_columns, ColumnPlacement};
pub use transcript::{
    Blake3Transcript, BufferedInput, Challenger, Digest, Sample, TranscriptInput, TranscriptSink,
    TRANSCRIPT_CONTEXT,
};

/// The requested dimensions or transcript geometry cannot be laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutError;

impl core::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid WHIR layout")
    }
}

impl core::error::Error for LayoutError {}
