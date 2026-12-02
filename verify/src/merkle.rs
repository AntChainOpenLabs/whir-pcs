use alloc::vec::Vec;
use blake3::Hasher;

use crate::{Digest, Ext5, KoalaBear};

pub const LEAF_CONTEXT: &str = "zkDTVM proof-hash pcs-leaf";
pub const NODE_CONTEXT: &str = "zkDTVM proof-hash pcs-node";

/// The sorted, deduplicated rows of one commitment, with siblings in layer order.
pub(crate) struct PrunedRows<T> {
    pub rows: Vec<T>,
    pub siblings: Vec<Digest>,
}

pub(crate) trait LeafValue {
    fn absorb(&self, hash: &mut Hasher);
}

impl LeafValue for KoalaBear {
    fn absorb(&self, hash: &mut Hasher) {
        hash.update(&self.canonical().to_le_bytes());
    }
}

impl LeafValue for Ext5 {
    fn absorb(&self, hash: &mut Hasher) {
        for coefficient in &self.0 {
            coefficient.absorb(hash);
        }
    }
}

fn parent(base: &Hasher, left: &Digest, right: &Digest) -> Digest {
    // Derive-key mode on a single 64-byte block uses flags 0x4B
    // (DERIVE_KEY_MATERIAL | CHUNK_START | CHUNK_END | ROOT), matching CPU/GPU NodeCompressor.
    let mut hash = base.clone();
    hash.update(left);
    hash.update(right);
    *hash.finalize().as_bytes()
}

impl<T> PrunedRows<T> {
    pub(crate) fn authenticate(
        &self,
        root: &Digest,
        indices: &[u32],
        width: usize,
        depth: u8,
    ) -> Option<()>
    where
        T: LeafValue,
    {
        if indices.is_empty()
            || width == 0
            || self.rows.len() != indices.len().checked_mul(width)?
        {
            return None;
        }
        let leaf_base = Hasher::new_derive_key(LEAF_CONTEXT);
        let node_base = Hasher::new_derive_key(NODE_CONTEXT);
        let mut nodes = indices
            .iter()
            .copied()
            .zip(self.rows.chunks_exact(width).map(|row| {
                let mut hash = leaf_base.clone();
                for element in row {
                    element.absorb(&mut hash);
                }
                *hash.finalize().as_bytes()
            }))
            .collect::<Vec<_>>();
        let mut parents = Vec::with_capacity(nodes.len());
        let mut siblings = self.siblings.iter();
        for _ in 0..depth {
            let mut layer = nodes.iter().peekable();
            while let Some((index, digest)) = layer.next() {
                let neighbor = if index & 1 == 0 && layer.peek().is_some_and(|n| n.0 == index + 1) {
                    &layer.next().unwrap().1
                } else {
                    siblings.next()?
                };
                let digest = if index & 1 == 0 {
                    parent(&node_base, digest, neighbor)
                } else {
                    parent(&node_base, neighbor, digest)
                };
                parents.push((index >> 1, digest));
            }
            core::mem::swap(&mut nodes, &mut parents);
            parents.clear();
        }
        (siblings.next().is_none() && nodes.as_slice() == [(0, *root)]).then_some(())
    }
}
