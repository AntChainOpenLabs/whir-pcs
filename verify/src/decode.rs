use alloc::vec::Vec;

use crate::{
    merkle::PrunedRows,
    stacked::{
        StackedOpening, CODEWORD_LOG_HEIGHT, FINAL_POLY_LOG_HEIGHT, FOLDING, MAX_PHYSICAL_WIDTH,
        NUM_ROUNDS, OOD_SAMPLES, QUERY_COUNTS, STACK_LOG_HEIGHT,
    },
    Digest, Ext5, KoalaBear, VerifyError,
};

/// A little-endian decoder that advances only over available bytes.
pub struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { rest: bytes }
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], VerifyError> {
        let (bytes, rest) = self.rest.split_at_checked(len).ok_or(VerifyError::Encoding)?;
        self.rest = rest;
        Ok(bytes)
    }

    pub fn finish(self) -> Result<(), VerifyError> {
        self.rest.is_empty().then_some(()).ok_or(VerifyError::Encoding)
    }

    pub fn remaining(&self) -> usize {
        self.rest.len()
    }

    pub fn u8(&mut self) -> Result<u8, VerifyError> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16, VerifyError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    pub fn u32(&mut self) -> Result<u32, VerifyError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn digest(&mut self) -> Result<Digest, VerifyError> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    pub fn base(&mut self) -> Result<KoalaBear, VerifyError> {
        KoalaBear::from_canonical(self.u32()?).ok_or(VerifyError::Encoding)
    }

    pub fn extension(&mut self) -> Result<Ext5, VerifyError> {
        let mut coefficients = [KoalaBear::ZERO; 5];
        for coefficient in &mut coefficients {
            *coefficient = self.base()?;
        }
        Ok(Ext5(coefficients))
    }

    pub fn fixed<T: Default + Copy, const N: usize>(
        &mut self,
        mut read: impl FnMut(&mut Self) -> Result<T, VerifyError>,
    ) -> Result<[T; N], VerifyError> {
        let mut result = [T::default(); N];
        for element in &mut result {
            *element = read(self)?;
        }
        Ok(result)
    }

    pub fn items<T>(
        &mut self,
        count: usize,
        item_size: usize,
        mut read: impl FnMut(&mut Self) -> Result<T, VerifyError>,
    ) -> Result<Vec<T>, VerifyError> {
        if count.checked_mul(item_size).is_none_or(|bytes| bytes > self.rest.len()) {
            return Err(VerifyError::Encoding);
        }
        (0..count).map(|_| read(self)).collect()
    }
}

/// A single-matrix pruned query group in the Seal opening.
#[derive(Clone, Copy)]
pub struct PrunedGeometry {
    pub width: usize,
    pub depth: u8,
    pub queries: usize,
}
impl PrunedGeometry {
    pub fn rows(self, queries: &[u32]) -> Result<(Vec<u32>, Vec<usize>), VerifyError> {
        if queries.len() != self.queries {
            return Err(VerifyError::Shape);
        }
        let mut indices = queries.to_vec();
        indices.sort_unstable();
        indices.dedup();
        let slots = queries.iter().map(|query| indices.binary_search(query).unwrap()).collect();
        Ok((indices, slots))
    }

    /// The sorted rows determine every layer's sibling count.
    pub fn layer_widths(
        self,
        indices: &[u32],
    ) -> Result<impl Iterator<Item = u32> + Clone + '_, VerifyError> {
        if self.depth > CODEWORD_LOG_HEIGHT
            || indices.is_empty()
            || indices.len() > self.queries
            || indices.windows(2).any(|pair| pair[0] >= pair[1])
            || indices[indices.len() - 1] >= 1u32 << self.depth
        {
            return Err(VerifyError::Encoding);
        }
        let mut active = indices.len() as u32;
        Ok((1..=self.depth).map(move |level| {
            let parents =
                1 + indices.windows(2).filter(|pair| pair[0] >> level != pair[1] >> level).count()
                    as u32;
            let siblings = 2 * parents - active;
            active = parents;
            siblings
        }))
    }

    fn max_bytes(self, row_bytes: usize) -> usize {
        let leaves = self.queries.min(1 << self.depth);
        let mut active = leaves;
        let mut siblings = 0;
        for level in (0..self.depth).rev() {
            let parents = leaves.min(1 << level);
            siblings += 2 * parents - active;
            active = parents;
        }
        leaves * row_bytes + 32 * siblings
    }
}

/// The fixed fields and trusted stacked widths shared by the Seal reader and writer.
#[derive(Clone, Copy)]
pub struct OpeningGeometry {
    pub inputs: [PrunedGeometry; 2],
    pub iopp: [PrunedGeometry; NUM_ROUNDS],
}

impl OpeningGeometry {
    pub fn new(input_widths: [usize; 2]) -> Result<Self, VerifyError> {
        let width = input_widths[0].checked_add(input_widths[1]).ok_or(VerifyError::Shape)?;
        if input_widths.contains(&0) || width > MAX_PHYSICAL_WIDTH {
            return Err(VerifyError::Shape);
        }
        Ok(Self {
            inputs: input_widths.map(|width| PrunedGeometry {
                width,
                depth: CODEWORD_LOG_HEIGHT,
                queries: QUERY_COUNTS[0],
            }),
            iopp: core::array::from_fn(|round| PrunedGeometry {
                width: 1 << FOLDING,
                depth: CODEWORD_LOG_HEIGHT - round as u8 - FOLDING as u8,
                queries: QUERY_COUNTS[round],
            }),
        })
    }

    pub fn physical_width(self) -> usize {
        self.inputs.iter().map(|input| input.width).sum()
    }

    pub fn max_bytes(self) -> usize {
        let fixed = 40 * (STACK_LOG_HEIGHT + NUM_ROUNDS * FOLDING)
            + 20 * (self.physical_width()
                + (1 << FINAL_POLY_LOG_HEIGHT)
                + (NUM_ROUNDS - 1) * OOD_SAMPLES)
            + 32 * NUM_ROUNDS
            + 8 * (1 + NUM_ROUNDS * (1 + FOLDING));
        fixed
            + self.inputs.iter().map(|group| group.max_bytes(group.width * 4)).sum::<usize>()
            + self
                .iopp
                .iter()
                .enumerate()
                .map(|(i, group)| group.max_bytes((group.width - usize::from(i == 0)) * 20))
                .sum::<usize>()
    }
}

fn sumchecks(reader: &mut Reader<'_>, rounds: usize) -> Result<Vec<[Ext5; 2]>, VerifyError> {
    reader.items(rounds, 40, |reader| reader.fixed(Reader::extension))
}

pub(crate) fn pruned<'a, T>(
    reader: &mut Reader<'a>,
    group: PrunedGeometry,
    indices: &[u32],
    mut decode: impl FnMut(&mut Reader<'a>) -> Result<T, VerifyError>,
    mut restore: impl FnMut(usize, usize) -> Option<T>,
) -> Result<PrunedRows<T>, VerifyError> {
    let siblings = group.layer_widths(indices)?.sum::<u32>() as usize;
    let siblings = reader.items(siblings, 32, Reader::digest)?;
    let mut rows = Vec::with_capacity(indices.len() * group.width);
    for row in 0..indices.len() {
        for lane in 0..group.width {
            rows.push(match restore(row, lane) {
                Some(value) => value,
                None => decode(reader)?,
            });
        }
    }
    Ok(PrunedRows { siblings, rows })
}

pub(crate) fn decode_opening(
    reader: &mut Reader<'_>,
    geometry: OpeningGeometry,
) -> Result<StackedOpening, VerifyError> {
    let reduction = sumchecks(reader, STACK_LOG_HEIGHT)?;
    let physical_evaluations = reader.items(geometry.physical_width(), 20, Reader::extension)?;
    let batching_work = reader.fixed(Reader::base)?;
    let iopp_sumcheck = sumchecks(reader, NUM_ROUNDS * FOLDING)?;
    let iopp_roots = reader.fixed(Reader::digest)?;
    let ood_values = reader.fixed(|reader| reader.fixed(Reader::extension))?;
    let query_work = reader.fixed(|reader| reader.fixed(Reader::base))?;
    let folding_work = reader.fixed(|reader| reader.fixed(|reader| reader.fixed(Reader::base)))?;
    let final_poly = reader.items(1 << FINAL_POLY_LOG_HEIGHT, 20, Reader::extension)?;
    Ok(StackedOpening {
        physical_evaluations,
        reduction,
        batching_work,
        iopp_roots,
        iopp_sumcheck,
        ood_values,
        query_work,
        folding_work,
        final_poly,
    })
}
