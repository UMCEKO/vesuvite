use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct FreeNode {
    pub(super) start: u64,
    pub(super) len: u64,
    pub(super) prev: u32,
    pub(super) next: u32,
    pub(super) bin: u16,
}

pub(super) struct TlsfFreeList {
    pub(super) fl_bitmap: u64,
    pub(super) sl_bitmaps: [u8; TLSF_FL_COUNT],
    pub(super) heads: [u32; TLSF_BIN_COUNT],
    pub(super) nodes: Vec<FreeNode>,
    pub(super) free_nodes: Vec<u32>,
    pub(super) by_offset: BTreeMap<u64, u32>,
}

impl TlsfFreeList {
    pub(super) fn new(size: u64) -> Self {
        let mut list = Self {
            fl_bitmap: 0,
            sl_bitmaps: [0u8; TLSF_FL_COUNT],
            heads: [NODE_NONE; TLSF_BIN_COUNT],
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            by_offset: BTreeMap::new(),
        };
        if size > 0 {
            list.insert_block(0, size);
        }
        list
    }

    pub(super) fn insert_block(&mut self, start: u64, len: u64) {
        debug_assert!(len > 0);
        let (fl, sl) = tlsf_mapping_insert(len);
        let bin = fl * TLSF_SL_COUNT + sl;
        let old_head = self.heads[bin];
        let node = FreeNode {
            start,
            len,
            prev: NODE_NONE,
            next: old_head,
            bin: bin as u16,
        };
        let node_idx = if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        };
        if old_head != NODE_NONE {
            self.nodes[old_head as usize].prev = node_idx;
        }
        self.heads[bin] = node_idx;
        self.sl_bitmaps[fl] |= 1u8 << sl;
        self.fl_bitmap |= 1u64 << fl;
        self.by_offset.insert(start, node_idx);
    }

    pub(super) fn remove_block(&mut self, node_idx: u32) {
        let node = self.nodes[node_idx as usize];
        let bin = node.bin as usize;
        let fl = bin / TLSF_SL_COUNT;
        let sl = bin % TLSF_SL_COUNT;
        if node.prev != NODE_NONE {
            self.nodes[node.prev as usize].next = node.next;
        } else {
            self.heads[bin] = node.next;
        }
        if node.next != NODE_NONE {
            self.nodes[node.next as usize].prev = node.prev;
        }
        if self.heads[bin] == NODE_NONE {
            self.sl_bitmaps[fl] &= !(1u8 << sl);
            if self.sl_bitmaps[fl] == 0 {
                self.fl_bitmap &= !(1u64 << fl);
            }
        }
        self.by_offset.remove(&node.start);
        self.free_nodes.push(node_idx);
    }

    #[inline]
    pub(super) fn find_suitable_bin(&self, fl: usize, sl: usize) -> Option<(usize, usize)> {
        if fl >= TLSF_FL_COUNT {
            return None;
        }
        let sl_map = self.sl_bitmaps[fl] & (!0u8 << sl);
        if sl_map != 0 {
            return Some((fl, sl_map.trailing_zeros() as usize));
        }
        if fl + 1 >= TLSF_FL_COUNT {
            return None;
        }
        let fl_map = self.fl_bitmap & (!0u64 << (fl + 1));
        if fl_map == 0 {
            return None;
        }
        let next_fl = fl_map.trailing_zeros() as usize;
        let next_sl = self.sl_bitmaps[next_fl].trailing_zeros() as usize;
        Some((next_fl, next_sl))
    }

    pub(super) fn alloc_from_node(&mut self, node_idx: u32, size: u64, aligned: u64) -> u64 {
        let node = self.nodes[node_idx as usize];
        let start = node.start;
        let end = start + node.len;
        let alloc_end = aligned + size;
        self.remove_block(node_idx);
        if aligned > start {
            self.insert_block(start, aligned - start);
        }
        if alloc_end < end {
            self.insert_block(alloc_end, end - alloc_end);
        }
        aligned
    }

    pub(super) fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || self.fl_bitmap == 0 {
            return None;
        }
        let align = align.max(1);
        let (min_fl, min_sl) = tlsf_mapping_insert(size);

        // O(1) tight-fit peek reuses aligned holes before jumping to the guaranteed-fit bin.
        if let Some((fl, sl)) = self.find_suitable_bin(min_fl, min_sl) {
            let head = self.heads[fl * TLSF_SL_COUNT + sl];
            let node = self.nodes[head as usize];
            if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                return Some(self.alloc_from_node(head, size, aligned));
            }
        }

        let guar_bin = size
            .checked_add(align - 1)
            .and_then(tlsf_mapping_search_ceil);
        if let Some((guar_fl, guar_sl)) = guar_bin
            && let Some((fl, sl)) = self.find_suitable_bin(guar_fl, guar_sl)
        {
            let head = self.heads[fl * TLSF_SL_COUNT + sl];
            let node = self.nodes[head as usize];
            if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                return Some(self.alloc_from_node(head, size, aligned));
            }
        }

        let limit_bin = guar_bin.map_or(TLSF_BIN_COUNT, |(fl, sl)| fl * TLSF_SL_COUNT + sl);
        let mut cur = Some((min_fl, min_sl));
        while let Some((fl, sl)) = cur {
            let Some((found_fl, found_sl)) = self.find_suitable_bin(fl, sl) else {
                break;
            };
            let bin = found_fl * TLSF_SL_COUNT + found_sl;
            if bin >= limit_bin {
                break;
            }
            let mut idx = self.heads[bin];
            while idx != NODE_NONE {
                let node = self.nodes[idx as usize];
                if let Some(aligned) = fits_aligned(node.start, node.len, size, align) {
                    return Some(self.alloc_from_node(idx, size, aligned));
                }
                idx = node.next;
            }
            cur = next_tlsf_bin(found_fl, found_sl);
        }
        None
    }

    pub(super) fn free_range(&mut self, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut start = offset;
        let mut end = offset + size;

        if let Some((prev_start, prev_node)) = self
            .by_offset
            .range(..=start)
            .next_back()
            .map(|(&s, &n)| (s, n))
            && prev_start + self.nodes[prev_node as usize].len == start
        {
            self.remove_block(prev_node);
            start = prev_start;
        }
        if let Some((next_start, next_node)) = self
            .by_offset
            .range(end..)
            .next()
            .map(|(&s, &n)| (s, n))
            && next_start == end
        {
            let next_len = self.nodes[next_node as usize].len;
            self.remove_block(next_node);
            end = next_start + next_len;
        }
        self.insert_block(start, end - start);
    }
}

#[inline]
pub(super) fn tlsf_mapping_insert(size: u64) -> (usize, usize) {
    debug_assert!(size > 0);
    let fl = (63 - size.leading_zeros()) as usize;
    let sl = if fl < TLSF_SL_LOG2 {
        (size - (1u64 << fl)) as usize
    } else {
        ((size >> (fl - TLSF_SL_LOG2)) as usize) & (TLSF_SL_COUNT - 1)
    };
    (fl, sl)
}

#[inline]
pub(super) fn tlsf_mapping_search_ceil(size: u64) -> Option<(usize, usize)> {
    if size == 0 {
        return Some((0, 0));
    }
    let fl = (63 - size.leading_zeros()) as usize;
    if fl <= TLSF_SL_LOG2 {
        return Some(tlsf_mapping_insert(size));
    }
    let round = (1u64 << (fl - TLSF_SL_LOG2)) - 1;
    let rounded = size.checked_add(round)?;
    Some(tlsf_mapping_insert(rounded))
}

#[inline]
pub(super) fn next_tlsf_bin(fl: usize, sl: usize) -> Option<(usize, usize)> {
    if sl + 1 < TLSF_SL_COUNT {
        Some((fl, sl + 1))
    } else if fl + 1 < TLSF_FL_COUNT {
        Some((fl + 1, 0))
    } else {
        None
    }
}

#[inline]
pub(super) fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    if align.is_power_of_two() {
        let mask = align - 1;
        value.checked_add(mask).map(|v| v & !mask)
    } else {
        value.div_ceil(align).checked_mul(align)
    }
}

#[inline]
pub(super) fn fits_aligned(start: u64, len: u64, size: u64, align: u64) -> Option<u64> {
    let end = start.checked_add(len)?;
    let aligned = checked_align_up(start, align)?;
    let alloc_end = aligned.checked_add(size)?;
    (alloc_end <= end).then_some(aligned)
}
