//! BLAKE3 mixed-height matrix commitments and shared authentication paths.

use core::{fmt::Debug, marker::PhantomData};
use p3_field::{AbstractField, ExtensionField, Field, PackedField, PackedValue, PrimeField32};
use p3_matrix::{extension::FlatMatrixView, Dimensions, Matrix};
use p3_maybe_rayon::prelude::*;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    transparent,
    bound(serialize = "[W; N]: Serialize", deserialize = "[W; N]: Deserialize<'de>")
)]
pub struct Hash<F, W, const N: usize>([W; N], #[serde(skip)] PhantomData<fn() -> F>);

impl<F, W, const N: usize> From<[W; N]> for Hash<F, W, N> {
    fn from(words: [W; N]) -> Self {
        Self(words, PhantomData)
    }
}

impl<F, W, const N: usize> From<Hash<F, W, N>> for [W; N] {
    fn from(hash: Hash<F, W, N>) -> Self {
        hash.0
    }
}

impl<F, W, const N: usize> AsRef<[W; N]> for Hash<F, W, N> {
    fn as_ref(&self) -> &[W; N] {
        &self.0
    }
}

pub trait CryptographicHasher<T, D> {
    fn hash_iter<I: IntoIterator<Item = T>>(&self, input: I) -> D;
}

pub trait PseudoCompressionFunction<D, const ARITY: usize> {
    fn compress(&self, children: [D; ARITY]) -> D;
}

#[derive(Clone, Copy)]
pub struct SerializingHasher32<H>(H);

impl<H> SerializingHasher32<H> {
    pub const fn new(hash: H) -> Self {
        Self(hash)
    }
}

impl<F: PrimeField32, D, H: CryptographicHasher<u8, D>> CryptographicHasher<F, D>
    for SerializingHasher32<H>
{
    fn hash_iter<I: IntoIterator<Item = F>>(&self, input: I) -> D {
        self.0.hash_iter(input.into_iter().flat_map(|v| v.as_canonical_u32().to_le_bytes()))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MmcsCommitPhase {
    LeafHash,
    TreeBuild,
}

pub trait MmcsCommitObserver {
    fn start(&mut self, phase: MmcsCommitPhase);
    fn end(&mut self, phase: MmcsCommitPhase);
}

struct NoopObserver;

impl MmcsCommitObserver for NoopObserver {
    fn start(&mut self, _: MmcsCommitPhase) {}
    fn end(&mut self, _: MmcsCommitPhase) {}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrunedBatchProof<W, const N: usize> {
    pub sorted_indices: Vec<u32>,
    #[serde(bound(serialize = "[W; N]: Serialize", deserialize = "[W; N]: Deserialize<'de>"))]
    pub siblings: Vec<[W; N]>,
    pub layer_widths: Vec<u32>,
}

pub trait Mmcs<T: Send + Sync>: Clone {
    type ProverData<M>;
    type Commitment: Clone + Serialize + DeserializeOwned + Send + Sync;
    type Proof: Clone + Serialize + DeserializeOwned + Send + Sync;
    type PrunedProof: Clone + Serialize + DeserializeOwned + Send + Sync;
    type Error: Debug;

    fn commit<M: Matrix<T>>(&self, inputs: Vec<M>) -> (Self::Commitment, Self::ProverData<M>);
    fn commit_with_observer<M: Matrix<T>, O: MmcsCommitObserver>(
        &self,
        inputs: Vec<M>,
        _observer: &mut O,
    ) -> (Self::Commitment, Self::ProverData<M>) {
        self.commit(inputs)
    }

    fn commit_matrix<M: Matrix<T>>(&self, input: M) -> (Self::Commitment, Self::ProverData<M>) {
        self.commit(vec![input])
    }

    fn open_batch<M: Matrix<T>>(
        &self,
        index: usize,
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<T>>, Self::Proof);
    fn verify_batch(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        index: usize,
        rows: &[Vec<T>],
        proof: &Self::Proof,
    ) -> Result<(), Self::Error>;

    /// Open one row per distinct batch index, in strictly increasing index order.
    fn open_batch_pruned<M: Matrix<T>>(
        &self,
        indices: &[usize],
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<Vec<T>>>, Self::PrunedProof);
    /// Authenticate every supplied row against the commitment.
    ///
    /// Rows correspond one-to-one to the proof's strictly increasing batch indices.
    /// For each matrix, an index projects to the matrix row by dropping the low bits
    /// corresponding to the difference in padded log heights. A proof may authenticate
    /// one representative per projected index, but the implementation must reject if
    /// any other supplied row for that matrix and projected index differs from it.
    /// WHIR uses all these rows in its query reductions.
    fn verify_batch_pruned(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        rows: &[Vec<Vec<T>>],
        proof: &Self::PrunedProof,
    ) -> Result<(), Self::Error>;
    /// Return the sorted, distinct batch indices bound by pruned verification.
    /// WHIR requires these indices to match its transcript queries and rejects `None`.
    fn recover_pruned_indices(&self, proof: &Self::PrunedProof) -> Option<Vec<u32>>;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldMerkleTree<F, W, M, const N: usize> {
    pub leaves: Vec<M>,
    #[serde(bound(serialize = "[W; N]: Serialize", deserialize = "[W; N]: Deserialize<'de>"))]
    pub digest_layers: Vec<Vec<[W; N]>>,
    #[serde(skip)]
    field: PhantomData<fn() -> F>,
}

#[derive(Clone, Copy, Debug)]
pub struct FieldMerkleTreeMmcs<P, PW, H, C, const N: usize> {
    hash: H,
    compress: C,
    packing: PhantomData<(P, PW)>,
}

impl<P, PW, H, C, const N: usize> FieldMerkleTreeMmcs<P, PW, H, C, N> {
    pub const fn new(hash: H, compress: C) -> Self {
        Self { hash, compress, packing: PhantomData }
    }
}

pub fn first_digest_layer<P, PW, H, M, const N: usize>(
    hash: &H,
    matrices: Vec<&M>,
) -> Vec<[PW::Value; N]>
where
    P: PackedField,
    PW: PackedValue,
    H: CryptographicHasher<P::Scalar, [PW::Value; N]> + CryptographicHasher<P, [PW; N]> + Sync,
    M: Matrix<P::Scalar>,
{
    assert_eq!(P::WIDTH, PW::WIDTH);
    let rows = matrices[0].height();
    let mut layer = vec![[PW::Value::default(); N]; rows.next_power_of_two()];
    let common_padding = matrices.iter().map(|m| m.front_padding_rows()).min().unwrap();
    if common_padding != 0 {
        layer[..common_padding].fill(hash.hash_iter(matrices.iter().flat_map(|m| m.row(0))));
    }
    let start = common_padding / PW::WIDTH * PW::WIDTH;
    let packed = rows / PW::WIDTH * PW::WIDTH;
    layer[start..packed].par_chunks_exact_mut(PW::WIDTH).enumerate().for_each(|(block, dst)| {
        let row = start + block * PW::WIDTH;
        let digest: [PW; N] =
            hash.hash_iter(matrices.iter().flat_map(|m| m.vertically_packed_row(row)));
        for (lane, dst) in dst.iter_mut().enumerate() {
            *dst = core::array::from_fn(|byte| digest[byte].as_slice()[lane]);
        }
    });
    for row in packed.max(common_padding)..rows {
        layer[row] = hash.hash_iter(matrices.iter().flat_map(|m| m.row(row)));
    }
    layer
}

pub fn compress_and_inject<P, PW, H, C, M, const N: usize>(
    previous: &[[PW::Value; N]],
    matrices: Vec<&M>,
    hash: &H,
    compress: &C,
) -> Vec<[PW::Value; N]>
where
    P: PackedField,
    PW: PackedValue,
    H: CryptographicHasher<P::Scalar, [PW::Value; N]> + CryptographicHasher<P, [PW; N]> + Sync,
    C: PseudoCompressionFunction<[PW::Value; N], 2> + PseudoCompressionFunction<[PW; N], 2> + Sync,
    M: Matrix<P::Scalar>,
{
    let rows = previous.len() / 2;
    let injected = matrices.first().map_or(rows, |m| m.height());
    let packed = injected / PW::WIDTH * PW::WIDTH;
    let mut layer = vec![[PW::Value::default(); N]; rows];
    layer[..packed].par_chunks_exact_mut(PW::WIDTH).enumerate().for_each(|(block, dst)| {
        let row = block * PW::WIDTH;
        let children = core::array::from_fn(|side| {
            core::array::from_fn(|byte| PW::from_fn(|lane| previous[2 * (row + lane) + side][byte]))
        });
        let mut digest = compress.compress(children);
        if !matrices.is_empty() {
            let leaves = hash.hash_iter(matrices.iter().flat_map(|m| m.vertically_packed_row(row)));
            digest = compress.compress([digest, leaves]);
        }
        for (lane, dst) in dst.iter_mut().enumerate() {
            *dst = core::array::from_fn(|byte| digest[byte].as_slice()[lane]);
        }
    });
    for row in packed..rows {
        let mut digest = compress.compress([previous[2 * row], previous[2 * row + 1]]);
        if !matrices.is_empty() {
            let leaf = if row < injected {
                hash.hash_iter(matrices.iter().flat_map(|m| m.row(row)))
            } else {
                [PW::Value::default(); N]
            };
            digest = compress.compress([digest, leaf]);
        }
        layer[row] = digest;
    }
    layer
}

impl<P, PW, H, C, const N: usize> Mmcs<P::Scalar> for FieldMerkleTreeMmcs<P, PW, H, C, N>
where
    P: PackedField,
    PW: PackedValue,
    H: CryptographicHasher<P::Scalar, [PW::Value; N]>
        + CryptographicHasher<P, [PW; N]>
        + Clone
        + Sync,
    C: PseudoCompressionFunction<[PW::Value; N], 2>
        + PseudoCompressionFunction<[PW; N], 2>
        + Clone
        + Sync,
    PW::Value: Eq,
    [PW::Value; N]: Serialize + DeserializeOwned,
{
    type ProverData<M> = FieldMerkleTree<P::Scalar, PW::Value, M, N>;
    type Commitment = Hash<P::Scalar, PW::Value, N>;
    type Proof = Vec<[PW::Value; N]>;
    type PrunedProof = PrunedBatchProof<PW::Value, N>;
    type Error = ();

    fn commit<M: Matrix<P::Scalar>>(
        &self,
        inputs: Vec<M>,
    ) -> (Self::Commitment, Self::ProverData<M>) {
        self.commit_with_observer(inputs, &mut NoopObserver)
    }

    fn commit_with_observer<M: Matrix<P::Scalar>, O: MmcsCommitObserver>(
        &self,
        leaves: Vec<M>,
        observer: &mut O,
    ) -> (Self::Commitment, Self::ProverData<M>) {
        let dims = leaves.iter().map(Matrix::dimensions).collect::<Vec<_>>();
        let by_height = source_levels(&dims).expect("valid Merkle dimensions");
        observer.start(MmcsCommitPhase::LeafHash);
        let tallest = by_height.last().unwrap().iter().map(|&i| &leaves[i]).collect();
        let mut digest_layers = vec![first_digest_layer::<P, PW, H, _, N>(&self.hash, tallest)];
        observer.end(MmcsCommitPhase::LeafHash);
        observer.start(MmcsCommitPhase::TreeBuild);
        for sources in by_height.iter().rev().skip(1) {
            let matrices = sources.iter().map(|&i| &leaves[i]).collect();
            digest_layers.push(compress_and_inject::<P, PW, H, C, _, N>(
                digest_layers.last().unwrap(),
                matrices,
                &self.hash,
                &self.compress,
            ));
        }
        observer.end(MmcsCommitPhase::TreeBuild);
        let root = digest_layers.last().unwrap()[0].into();
        (root, FieldMerkleTree { leaves, digest_layers, field: PhantomData })
    }

    fn open_batch<M: Matrix<P::Scalar>>(
        &self,
        index: usize,
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<P::Scalar>>, Self::Proof) {
        let (mut openings, proof) = self.open_batch_pruned(&[index], data);
        (openings.pop().unwrap(), proof.siblings)
    }

    fn verify_batch(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        index: usize,
        rows: &[Vec<P::Scalar>],
        proof: &Self::Proof,
    ) -> Result<(), ()> {
        self.verify_pruned_rows(
            root,
            dims,
            &[u32::try_from(index).map_err(|_| ())?],
            &[rows],
            proof,
            core::iter::repeat_n(1, proof.len()),
        )
    }

    fn open_batch_pruned<M: Matrix<P::Scalar>>(
        &self,
        indices: &[usize],
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<Vec<P::Scalar>>>, Self::PrunedProof) {
        let depth = data.digest_layers.len() - 1;
        let mut sorted = indices.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert!(sorted.last().is_some_and(|&index| index < 1 << depth));
        let rows = sorted
            .iter()
            .map(|&index| {
                data.leaves
                    .iter()
                    .map(|matrix| {
                        let projected =
                            index >> (depth - matrix.height().next_power_of_two().ilog2() as usize);
                        if projected < matrix.height() {
                            matrix.row(projected).collect()
                        } else {
                            vec![P::Scalar::zero(); matrix.width()]
                        }
                    })
                    .collect()
            })
            .collect();
        let sorted_indices = sorted.iter().map(|&index| index as u32).collect();
        let mut active = sorted;
        let mut siblings = Vec::new();
        let mut layer_widths = Vec::with_capacity(depth);
        for layer in data.digest_layers.iter().take(depth) {
            let before = siblings.len();
            let mut indices = active.iter().copied().peekable();
            while let Some(index) = indices.next() {
                let sibling = index ^ 1;
                if indices.next_if_eq(&sibling).is_none() {
                    siblings.push(layer[sibling]);
                }
            }
            layer_widths.push((siblings.len() - before) as u32);
            active.iter_mut().for_each(|index| *index >>= 1);
            active.dedup();
        }
        (rows, PrunedBatchProof { sorted_indices, siblings, layer_widths })
    }

    fn verify_batch_pruned(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        rows: &[Vec<Vec<P::Scalar>>],
        proof: &Self::PrunedProof,
    ) -> Result<(), ()> {
        self.verify_pruned_rows(
            root,
            dims,
            &proof.sorted_indices,
            rows,
            &proof.siblings,
            proof.layer_widths.iter().copied(),
        )
    }

    fn recover_pruned_indices(&self, proof: &Self::PrunedProof) -> Option<Vec<u32>> {
        Some(proof.sorted_indices.clone())
    }
}

impl<P, PW, H, C, const N: usize> FieldMerkleTreeMmcs<P, PW, H, C, N>
where
    P: PackedField,
    PW: PackedValue,
    H: CryptographicHasher<P::Scalar, [PW::Value; N]>
        + CryptographicHasher<P, [PW; N]>
        + Clone
        + Sync,
    C: PseudoCompressionFunction<[PW::Value; N], 2>
        + PseudoCompressionFunction<[PW; N], 2>
        + Clone
        + Sync,
    PW::Value: Eq,
    [PW::Value; N]: Serialize + DeserializeOwned,
{
    fn verify_pruned_rows(
        &self,
        root: &Hash<P::Scalar, PW::Value, N>,
        dims: &[Dimensions],
        indices: &[u32],
        rows: &[impl AsRef<[Vec<P::Scalar>]>],
        siblings: &[[PW::Value; N]],
        layer_widths: impl ExactSizeIterator<Item = u32>,
    ) -> Result<(), ()> {
        let by_height = source_levels(dims)?;
        let depth = by_height.len() - 1;
        if layer_widths.len() != depth
            || rows.len() != indices.len()
            || indices.last().is_none_or(|&index| index as usize >= 1 << depth)
            || indices.windows(2).any(|pair| pair[0] >= pair[1])
            || rows.iter().any(|row| {
                row.as_ref().len() != dims.len()
                    || row.as_ref().iter().zip(dims).any(|(values, dim)| values.len() != dim.width)
            })
        {
            return Err(());
        }
        for (matrix, dim) in dims.iter().enumerate() {
            let shift = depth - dim.height.next_power_of_two().ilog2() as usize;
            if !dim.height.is_power_of_two()
                && indices.iter().zip(rows).any(|(&index, values)| {
                    (index as usize >> shift) >= dim.height
                        && values.as_ref()[matrix].iter().any(|value| !value.is_zero())
                })
            {
                return Err(());
            }
            if shift != 0
                && indices.windows(2).zip(rows.windows(2)).any(|(indices, values)| {
                    indices[0] >> shift == indices[1] >> shift
                        && values[0].as_ref()[matrix] != values[1].as_ref()[matrix]
                })
            {
                return Err(());
            }
        }
        let leaf = |index: usize, query: usize, sources: &[usize]| {
            if index >= dims[sources[0]].height {
                return [PW::Value::default(); N];
            }
            self.hash.hash_iter(
                sources.iter().flat_map(|&source| rows[query].as_ref()[source].iter().copied()),
            )
        };
        let mut active = indices
            .iter()
            .enumerate()
            .map(|(query, &index)| (index, leaf(index as usize, query, &by_height[depth]), query))
            .collect::<Vec<_>>();
        let mut siblings = siblings.iter().copied();
        for (height, expected) in (0..depth).rev().zip(layer_widths) {
            let sources = &by_height[height];
            let mut nodes = active.into_iter().peekable();
            let mut parents = Vec::with_capacity(nodes.len());
            let before = siblings.len();
            while let Some((index, digest, query)) = nodes.next() {
                let neighbour = nodes.next_if(|next| next.0 == index ^ 1);
                let sibling = match neighbour {
                    Some((_, digest, _)) => digest,
                    None => siblings.next().ok_or(())?,
                };
                let children = if index & 1 == 0 { [digest, sibling] } else { [sibling, digest] };
                let mut parent = self.compress.compress(children);
                if !sources.is_empty() {
                    let injected = leaf(index as usize >> 1, query, sources);
                    parent = self.compress.compress([parent, injected]);
                }
                parents.push((index >> 1, parent, query));
            }
            if before - siblings.len() != expected as usize {
                return Err(());
            }
            active = parents;
        }
        if let [(0, digest, _)] = active.as_slice() {
            if siblings.len() == 0 && digest == root.as_ref() {
                return Ok(());
            }
        }
        Err(())
    }
}

/// Preserve source order within a height and reject conflicting padded heights.
fn source_levels(dims: &[Dimensions]) -> Result<Vec<Vec<usize>>, ()> {
    if dims.is_empty() || dims.iter().any(|d| d.height == 0 || d.width == 0) {
        return Err(());
    }
    let padded = |d: Dimensions| d.height.checked_next_power_of_two().ok_or(());
    let top = dims.iter().max_by_key(|d| d.height).copied().ok_or(())?;
    let depth = padded(top)?.ilog2() as usize;
    if depth >= 31 {
        return Err(());
    }
    let mut levels = vec![Vec::new(); depth + 1];
    for (index, &dim) in dims.iter().enumerate() {
        let level = &mut levels[padded(dim)?.ilog2() as usize];
        if level.first().is_some_and(|&first: &usize| dims[first].height != dim.height) {
            return Err(());
        }
        level.push(index);
    }
    Ok(levels)
}

#[derive(Clone, Debug)]
pub struct ExtensionMmcs<F, E, Inner> {
    base: Inner,
    fields: PhantomData<fn() -> (F, E)>,
}

impl<F, E, Inner> ExtensionMmcs<F, E, Inner> {
    pub const fn new(base: Inner) -> Self {
        Self { base, fields: PhantomData }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtensionMmcsError<E> {
    WidthOverflow,
    Inner(E),
}

impl<F: Field, E: ExtensionField<F>, Inner: Mmcs<F>> Mmcs<E> for ExtensionMmcs<F, E, Inner> {
    type ProverData<M> = Inner::ProverData<FlatMatrixView<F, E, M>>;
    type Commitment = Inner::Commitment;
    type Proof = Inner::Proof;
    type PrunedProof = Inner::PrunedProof;
    type Error = ExtensionMmcsError<Inner::Error>;

    fn commit<M: Matrix<E>>(&self, inputs: Vec<M>) -> (Self::Commitment, Self::ProverData<M>) {
        self.base.commit(inputs.into_iter().map(FlatMatrixView::new).collect())
    }
    fn open_batch<M: Matrix<E>>(
        &self,
        index: usize,
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<E>>, Self::Proof) {
        let (rows, proof) = self.base.open_batch(index, data);
        (
            rows.into_iter()
                .map(|row| row.chunks_exact(E::D).map(E::from_base_slice).collect())
                .collect(),
            proof,
        )
    }
    fn verify_batch(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        index: usize,
        rows: &[Vec<E>],
        proof: &Self::Proof,
    ) -> Result<(), Self::Error> {
        let dims = extension_dims::<F, E>(dims).ok_or(ExtensionMmcsError::WidthOverflow)?;
        self.base
            .verify_batch(root, &dims, index, &flatten_rows(rows), proof)
            .map_err(ExtensionMmcsError::Inner)
    }
    fn open_batch_pruned<M: Matrix<E>>(
        &self,
        indices: &[usize],
        data: &Self::ProverData<M>,
    ) -> (Vec<Vec<Vec<E>>>, Self::PrunedProof) {
        let (all_rows, proof) = self.base.open_batch_pruned(indices, data);
        let rows = all_rows
            .into_iter()
            .map(|rows| {
                rows.into_iter()
                    .map(|row| row.chunks_exact(E::D).map(E::from_base_slice).collect())
                    .collect()
            })
            .collect();
        (rows, proof)
    }
    fn verify_batch_pruned(
        &self,
        root: &Self::Commitment,
        dims: &[Dimensions],
        rows: &[Vec<Vec<E>>],
        proof: &Self::PrunedProof,
    ) -> Result<(), Self::Error> {
        let dims = extension_dims::<F, E>(dims).ok_or(ExtensionMmcsError::WidthOverflow)?;
        let rows = rows.iter().map(|rows| flatten_rows(rows)).collect::<Vec<_>>();
        self.base.verify_batch_pruned(root, &dims, &rows, proof).map_err(ExtensionMmcsError::Inner)
    }
    fn recover_pruned_indices(&self, proof: &Self::PrunedProof) -> Option<Vec<u32>> {
        self.base.recover_pruned_indices(proof)
    }
}

fn extension_dims<F: Field, E: ExtensionField<F>>(dims: &[Dimensions]) -> Option<Vec<Dimensions>> {
    dims.iter()
        .map(|d| Some(Dimensions { width: d.width.checked_mul(E::D)?, height: d.height }))
        .collect()
}

fn flatten_rows<F: Field, E: ExtensionField<F>>(rows: &[Vec<E>]) -> Vec<Vec<F>> {
    rows.iter()
        .map(|row| row.iter().flat_map(|value| value.as_base_slice().iter().copied()).collect())
        .collect()
}
