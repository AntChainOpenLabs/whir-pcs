use crate::LayoutError;

use alloc::{vec, vec::Vec};

/// Placement of one matrix column in the shared commitment geometry.
pub struct ColumnPlacement {
    pub matrix_idx: usize,
    pub base_col: usize,
    pub stacked_col: usize,
    pub slot: usize,
    pub selector_bits: usize,
}

/// Blocked-slot bitmap for one stacked column, kept at the finest selector
/// depth probed so far. Bit `s` set means depth-`depth` slot `s` overlaps an
/// existing allocation. Items are placed in ascending `selector_bits` order,
/// so every existing allocation has depth <= the probe depth; refining the
/// bitmap one level is then exactly self-concatenation (a depth-d allocation
/// blocks the whole `s ≡ slot (mod 2^d)` congruence class), which keeps
/// first-zero-bit identical to the reference scan's first free slot.
#[derive(Debug, Clone)]
struct ColumnBitmap {
    words: Vec<u64>,
    depth: usize,
    free: usize,
}

impl ColumnBitmap {
    fn new() -> Self {
        Self { words: vec![0], depth: 0, free: 1 }
    }

    fn ensure_depth(&mut self, depth: usize) {
        while self.depth < depth {
            let slots = 1usize << self.depth;
            if slots < 64 {
                self.words[0] |= self.words[0] << slots;
            } else {
                let len = self.words.len();
                self.words.extend_from_within(0..len);
            }
            self.depth += 1;
            self.free *= 2;
        }
    }

    fn first_free_slot(&self) -> Option<usize> {
        let slots = 1usize << self.depth;
        for (idx, &word) in self.words.iter().enumerate() {
            let mut blocked = word;
            if slots < 64 {
                blocked |= !0u64 << slots;
            }
            if blocked != u64::MAX {
                return Some(idx * 64 + (!blocked).trailing_zeros() as usize);
            }
        }
        None
    }

    fn reserve(&mut self, slot: usize) {
        let (word, bit) = (slot / 64, slot % 64);
        debug_assert_eq!(self.words[word] >> bit & 1, 0, "slot already reserved");
        self.words[word] |= 1u64 << bit;
        self.free -= 1;
    }
}

/// First-fit slot allocator over stacked columns, output-identical to the
/// original per-pattern scan (same column order, same slot order) but with
/// per-column bitmaps instead of O(allocations) overlap walks.
#[derive(Debug, Default)]
struct SlotAllocator {
    columns: Vec<ColumnBitmap>,
    first_free_column: usize,
    first_aligned_group: usize,
}

impl SlotAllocator {
    fn new() -> Self {
        Self::default()
    }

    fn width(&self) -> usize {
        self.columns.len()
    }

    fn place_column(&mut self, selector_bits: usize) -> Option<(usize, usize)> {
        1usize.checked_shl(selector_bits as u32)?;
        // Refinement repeats occupied slots, so a full prefix stays full.
        while self.columns.get(self.first_free_column).is_some_and(|column| column.free == 0) {
            self.first_free_column += 1;
        }
        let col = self.first_free_column;
        if let Some(column) = self.columns.get_mut(col) {
            column.ensure_depth(selector_bits);
            debug_assert_eq!(
                column.depth, selector_bits,
                "items must be placed in ascending selector_bits order"
            );
            let slot = column.first_free_slot().expect("free > 0 must yield a slot");
            column.reserve(slot);
            return Some((col, slot));
        }
        let mut column = ColumnBitmap::new();
        column.ensure_depth(selector_bits);
        column.reserve(0);
        self.columns.push(column);
        Some((self.columns.len() - 1, 0))
    }

    fn place_column_group(&mut self, width: usize, selector_bits: usize) -> Option<(usize, usize)> {
        let slots = 1usize.checked_shl(selector_bits as u32)?;
        let max_start = self.columns.len() + width - 1;
        let mut start_col = self.first_aligned_group;
        while start_col <= max_start {
            let existing = start_col..(start_col + width).min(self.columns.len());
            if existing.clone().all(|col| self.columns[col].free != 0) {
                for col in existing {
                    self.columns[col].ensure_depth(selector_bits);
                    debug_assert_eq!(self.columns[col].depth, selector_bits);
                }
                if let Some(slot) = self.first_common_free_slot(start_col, width, slots) {
                    self.reserve_group(start_col, width, selector_bits, slot);
                    return Some((start_col, slot));
                }
            }
            // Refining the bitmaps duplicates their union. If the union
            // blocks every slot here, later placements cannot unblock it.
            start_col += width;
            self.first_aligned_group = start_col;
        }
        None
    }

    fn first_common_free_slot(
        &self,
        start_col: usize,
        width: usize,
        slots: usize,
    ) -> Option<usize> {
        let num_words = slots.div_ceil(64);
        for word_idx in 0..num_words {
            let mut blocked = 0u64;
            for col in start_col..start_col + width {
                if let Some(column) = self.columns.get(col) {
                    blocked |= column.words[word_idx];
                }
            }
            if slots < 64 {
                blocked |= !0u64 << slots;
            }
            if blocked != u64::MAX {
                return Some(word_idx * 64 + (!blocked).trailing_zeros() as usize);
            }
        }
        None
    }

    fn reserve_group(&mut self, start_col: usize, width: usize, selector_bits: usize, slot: usize) {
        while self.columns.len() < start_col + width {
            self.columns.push(ColumnBitmap::new());
        }
        for col in start_col..start_col + width {
            let column = &mut self.columns[col];
            column.ensure_depth(selector_bits);
            column.reserve(slot);
        }
    }
}

/// Place columns in canonical height and matrix order. Dimensions are (width, height).
pub fn place_columns(
    dimensions: impl IntoIterator<Item = (usize, usize)>,
    log_height: usize,
    column_alignment: usize,
    mut place: impl FnMut(ColumnPlacement),
) -> Result<usize, LayoutError> {
    if log_height > 24 {
        return Err(LayoutError);
    }
    let column_alignment = column_alignment.max(1);
    let mut matrices = Vec::new();
    let mut widths = Vec::new();
    for (matrix_idx, (width, height)) in dimensions.into_iter().enumerate() {
        widths.push(width);
        if width == 0 {
            continue;
        }
        if height == 0 || !height.is_power_of_two() {
            return Err(LayoutError);
        }
        let log_matrix_height = height.ilog2() as usize;
        if log_matrix_height > log_height {
            return Err(LayoutError);
        }
        let selector_bits = log_height - log_matrix_height;
        matrices.push((selector_bits, matrix_idx));
    }
    matrices.sort_unstable();

    let mut allocator = SlotAllocator::new();
    for (selector_bits, matrix_idx) in matrices {
        let width = widths[matrix_idx];
        let mut base_col = 0;
        while base_col < width {
            let remaining = width - base_col;
            // Keep complete extension-limb chunks consecutive so flattened
            // opened values still match the stacked column batching layout.
            let group_width = if column_alignment > 1 && remaining >= column_alignment {
                column_alignment
            } else {
                1
            };
            let (start_col, slot) = if group_width == 1 {
                allocator.place_column(selector_bits).ok_or(LayoutError)?
            } else {
                allocator.place_column_group(group_width, selector_bits).ok_or(LayoutError)?
            };
            for offset in 0..group_width {
                place(ColumnPlacement {
                    matrix_idx,
                    base_col: base_col + offset,
                    stacked_col: start_col + offset,
                    slot,
                    selector_bits,
                });
            }
            base_col += group_width;
        }
    }

    let width = allocator.width();
    (width != 0).then_some(width).ok_or(LayoutError)
}
