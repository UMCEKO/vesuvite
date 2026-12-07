use super::*;

struct RefAllocator {
    free_ranges: BTreeMap<u64, u64>,
}

impl RefAllocator {
    fn new(size: u64) -> Self {
        let mut free_ranges = BTreeMap::new();
        if size > 0 {
            free_ranges.insert(0, size);
        }
        Self { free_ranges }
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let mut chosen = None;
        for (&start, &len) in &self.free_ranges {
            let aligned = checked_align_up(start, align)?;
            let end = start.checked_add(len)?;
            let alloc_end = aligned.checked_add(size)?;
            if alloc_end <= end {
                chosen = Some((start, aligned, alloc_end, end));
                break;
            }
        }
        let (start, aligned, alloc_end, end) = chosen?;
        self.free_ranges.remove(&start);
        if aligned > start {
            self.free_ranges.insert(start, aligned - start);
        }
        if alloc_end < end {
            self.free_ranges.insert(alloc_end, end - alloc_end);
        }
        Some(aligned)
    }

    fn free_range(&mut self, offset: u64, size: u64) {
        let mut start = offset;
        let mut end = offset + size;
        if let Some((prev_start, prev_len)) = self
            .free_ranges
            .range(..=start)
            .next_back()
            .map(|(&s, &l)| (s, l))
            && prev_start + prev_len == start
        {
            self.free_ranges.remove(&prev_start);
            start = prev_start;
        }
        if let Some((next_start, next_len)) = self
            .free_ranges
            .range(end..)
            .next()
            .map(|(&s, &l)| (s, l))
            && next_start == end
        {
            self.free_ranges.remove(&next_start);
            end = next_start + next_len;
        }
        self.free_ranges.insert(start, end - start);
    }
}

fn assert_tlsf_invariants(list: &TlsfFreeList, expected_free_bytes: u64) {
    let mut visited = 0usize;
    for fl in 0..TLSF_FL_COUNT {
        let fl_bit = (list.fl_bitmap & (1u64 << fl)) != 0;
        assert_eq!(fl_bit, list.sl_bitmaps[fl] != 0, "fl_bitmap mismatch at fl={fl}");
        for sl in 0..TLSF_SL_COUNT {
            let bin = fl * TLSF_SL_COUNT + sl;
            let sl_bit = (list.sl_bitmaps[fl] & (1u8 << sl)) != 0;
            assert_eq!(
                sl_bit,
                list.heads[bin] != NODE_NONE,
                "sl_bitmap mismatch at ({fl},{sl})"
            );
            let mut prev = NODE_NONE;
            let mut cur = list.heads[bin];
            while cur != NODE_NONE {
                let node = list.nodes[cur as usize];
                assert_eq!(node.prev, prev);
                assert_eq!(node.bin as usize, bin);
                assert!(node.len > 0);
                assert_eq!(tlsf_mapping_insert(node.len), (fl, sl));
                assert_eq!(list.by_offset.get(&node.start), Some(&cur));
                visited += 1;
                prev = cur;
                cur = node.next;
            }
        }
    }
    assert_eq!(visited, list.by_offset.len());

    let mut total_free = 0u64;
    let mut prev_end: Option<u64> = None;
    for (&start, &node_idx) in &list.by_offset {
        let node = list.nodes[node_idx as usize];
        assert_eq!(node.start, start);
        if let Some(pe) = prev_end {
            assert!(pe < start, "uncoalesced or overlapping free ranges: {pe} vs {start}");
        }
        prev_end = Some(start + node.len);
        total_free += node.len;
    }
    assert_eq!(total_free, expected_free_bytes);
}

fn next_rng(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn tlsf_alignment_padding_and_front_back_splitting() {
    let mut slab = Slab::new(vk::DeviceMemory::null(), 4096, 0, None, false, BUCKET_GENERAL);
    assert_eq!(slab.try_alloc(17, 1), Some(0));
    assert_eq!(slab.try_alloc(64, 256), Some(256));
    assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64);

    // Front alignment remainder [17, 256) (len 239) must be reusable.
    assert_eq!(slab.try_alloc(200, 1), Some(17));
    assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64 - 200);

    let non_pow2 = slab.try_alloc(100, 192).expect("non-pow2 alignment fit");
    assert_eq!(non_pow2 % 192, 0);
    assert_tlsf_invariants(&slab.free_list, 4096 - 17 - 64 - 200 - 100);

    // Exact-size slab with large alignment must fit at offset 0.
    let mut exact = Slab::new(
        vk::DeviceMemory::null(),
        65536,
        0,
        None,
        false,
        BUCKET_GENERAL,
    );
    assert_eq!(exact.try_alloc(65536, 65536), Some(0));
    assert_eq!(exact.try_alloc(1, 1), None);
    assert_tlsf_invariants(&exact.free_list, 0);
    exact.free_range(0, 65536);
    assert_tlsf_invariants(&exact.free_list, 65536);
}

#[test]
fn tlsf_coalescing_prev_next_and_both_neighbors() {
    let mut slab = Slab::new(vk::DeviceMemory::null(), 1024, 0, None, false, BUCKET_GENERAL);
    let a = slab.try_alloc(256, 256).unwrap();
    let b = slab.try_alloc(256, 256).unwrap();
    let c = slab.try_alloc(256, 256).unwrap();
    let d = slab.try_alloc(256, 256).unwrap();
    assert_eq!([a, b, c, d], [0, 256, 512, 768]);
    assert_tlsf_invariants(&slab.free_list, 0);

    // Free A then B (coalesce prev).
    slab.free_range(a, 256);
    slab.free_range(b, 256);
    assert_eq!(slab.free_list.by_offset.len(), 1);
    assert_tlsf_invariants(&slab.free_list, 512);

    // Re-alloc A and B, free D then C (coalesce next).
    assert_eq!(slab.try_alloc(256, 256), Some(0));
    assert_eq!(slab.try_alloc(256, 256), Some(256));
    slab.free_range(d, 256);
    slab.free_range(c, 256);
    assert_eq!(slab.free_list.by_offset.len(), 1);
    assert_tlsf_invariants(&slab.free_list, 512);

    // Re-alloc C and D, free A and C then B (coalesce both neighbors).
    assert_eq!(slab.try_alloc(256, 256), Some(512));
    assert_eq!(slab.try_alloc(256, 256), Some(768));
    slab.free_range(a, 256);
    slab.free_range(c, 256);
    assert_eq!(slab.free_list.by_offset.len(), 2);
    slab.free_range(b, 256);
    assert_eq!(slab.free_list.by_offset.len(), 1);
    assert_tlsf_invariants(&slab.free_list, 768);
    slab.free_range(d, 256);
    assert_eq!(slab.free_list.by_offset.len(), 1);
    assert_eq!(slab.alloc_count, 0);
    assert_eq!(slab.used_bytes, 0);
    assert_tlsf_invariants(&slab.free_list, 1024);
}

#[test]
fn tlsf_reuse_after_fragmentation_and_exact_aligned_hole() {
    let mut list = TlsfFreeList::new(128 * 4096);
    let mut offs = Vec::new();
    for _ in 0..128 {
        offs.push(list.try_alloc(4096, 4096).unwrap());
    }
    assert_eq!(list.try_alloc(1, 1), None);
    for i in (0..128).step_by(2) {
        list.free_range(offs[i], 4096);
    }
    assert_tlsf_invariants(&list, 64 * 4096);
    let mut reused = Vec::new();
    for _ in 0..64 {
        reused.push(list.try_alloc(4096, 4096).expect("reuse 4 KiB hole"));
    }
    assert_eq!(list.try_alloc(1, 1), None);
    for i in (1..128).step_by(2) {
        list.free_range(offs[i], 4096);
    }
    for o in reused {
        list.free_range(o, 4096);
    }
    assert_eq!(list.by_offset.len(), 1);
    assert_tlsf_invariants(&list, 128 * 4096);

    // Exact-aligned hole fallback when head of bin is unaligned and no larger bin exists.
    let mut hole = TlsfFreeList::new(4 * 65536);
    let b0 = hole.try_alloc(65536, 65536).unwrap();
    let b1 = hole.try_alloc(65536, 65536).unwrap();
    let pad = hole.try_alloc(1, 1).unwrap();
    let b2 = hole.try_alloc(65536, 1).unwrap();
    let tail_sz = 4 * 65536 - (b2 + 65536);
    let tail = hole.try_alloc(tail_sz, 1).unwrap();
    assert_eq!([b0, b1, pad, b2], [0, 65536, 131072, 131073]);
    assert_eq!(tail, 196609);
    hole.free_range(b1, 65536);
    hole.free_range(b2, 65536);
    assert_eq!(hole.try_alloc(65536, 131072), None);
    assert_eq!(hole.try_alloc(65536, 65536), Some(65536));
    assert_tlsf_invariants(&hole, 65536);
}

#[test]
fn tlsf_o1_bin_selection_small_and_huge_sizes() {
    let bin_min_size = |fl: usize, sl: usize| -> u64 {
        if fl < TLSF_SL_LOG2 {
            (1u64 << fl) + sl as u64
        } else {
            (1u64 << fl) + (sl as u64) * (1u64 << (fl - TLSF_SL_LOG2))
        }
    };
    let mut samples: Vec<u64> = (1..=64).collect();
    samples.extend([
        127,
        128,
        129,
        255,
        256,
        4095,
        4096,
        65535,
        65536,
        1 << 20,
        (1 << 20) + 1,
        BUFFER_SLAB_SIZE,
        1u64 << 32,
        (1u64 << 40) + 777,
        (1u64 << 62) + 12345,
        u64::MAX - (1u64 << 60) + 1,
    ]);
    for s in samples {
        let (fl, sl) = tlsf_mapping_insert(s);
        assert!(bin_min_size(fl, sl) <= s, "insert bin min > s for {s}");
        if let Some((cfl, csl)) = tlsf_mapping_search_ceil(s) {
            assert!(
                bin_min_size(cfl, csl) >= s,
                "ceil bin min < s for {s}: ({cfl},{csl})"
            );
        }
    }
    assert_eq!(tlsf_mapping_search_ceil(u64::MAX), None);

    let huge_cap = 16u64 << 30;
    let mut huge = TlsfFreeList::new(huge_cap);
    let a = huge.try_alloc(16, 16).unwrap();
    let b = huge.try_alloc(4 << 30, 1 << 20).unwrap();
    let c = huge.try_alloc(8 << 30, 1 << 20).unwrap();
    let d = huge.try_alloc(4096, 4096).unwrap();
    assert_eq!(b % (1 << 20), 0);
    assert_eq!(c % (1 << 20), 0);
    huge.free_range(c, 8 << 30);
    huge.free_range(a, 16);
    huge.free_range(d, 4096);
    huge.free_range(b, 4 << 30);
    assert_eq!(huge.by_offset.len(), 1);
    assert_tlsf_invariants(&huge, huge_cap);
}

#[test]
fn tlsf_stress_parity_against_reference_allocator() {
    const CAP: u64 = 16 << 20;
    const ALIGNS: [u64; 7] = [1, 4, 16, 64, 256, 4096, 65536];
    let mut tlsf = TlsfFreeList::new(CAP);
    let mut ref_alloc = RefAllocator::new(CAP);
    let mut tlsf_live: BTreeMap<u64, u64> = BTreeMap::new();
    let mut tlsf_vec: Vec<(u64, u64)> = Vec::new();
    let mut ref_vec: Vec<(u64, u64)> = Vec::new();
    let mut tlsf_used = 0u64;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;

    for step in 0..4000u32 {
        let do_free = !tlsf_vec.is_empty() && (next_rng(&mut rng) % 100) < 42;
        if do_free {
            let idx = (next_rng(&mut rng) as usize) % tlsf_vec.len();
            let (off, sz) = tlsf_vec.swap_remove(idx);
            tlsf_live.remove(&off);
            tlsf.free_range(off, sz);
            tlsf_used -= sz;
            if !ref_vec.is_empty() {
                let ridx = idx % ref_vec.len();
                let (roff, rsz) = ref_vec.swap_remove(ridx);
                ref_alloc.free_range(roff, rsz);
            }
        } else {
            let align = ALIGNS[(next_rng(&mut rng) as usize) % ALIGNS.len()];
            let exp = (next_rng(&mut rng) % 18) as u32;
            let size = ((next_rng(&mut rng) % ((1u64 << exp).max(1))) + 1).min(256 << 10);
            if let Some(off) = tlsf.try_alloc(size, align) {
                assert_eq!(off % align, 0);
                assert!(off + size <= CAP);
                if let Some((&p_off, &p_sz)) = tlsf_live.range(..=off).next_back() {
                    assert!(p_off + p_sz <= off, "overlap with prev alloc");
                }
                if let Some((&n_off, _)) = tlsf_live.range(off..).next() {
                    assert!(off + size <= n_off, "overlap with next alloc");
                }
                tlsf_live.insert(off, size);
                tlsf_vec.push((off, size));
                tlsf_used += size;
            } else {
                // Verify zero false negatives: no free range in TLSF could satisfy (size, align).
                for (&start, &node_idx) in &tlsf.by_offset {
                    let len = tlsf.nodes[node_idx as usize].len;
                    assert_eq!(
                        fits_aligned(start, len, size, align),
                        None,
                        "TLSF missed valid free range [{start}, + {len}) for size={size} align={align}"
                    );
                }
            }
            if let Some(roff) = ref_alloc.try_alloc(size, align) {
                assert_eq!(roff % align, 0);
                ref_vec.push((roff, size));
            }
        }
        if step % 200 == 0 {
            assert_tlsf_invariants(&tlsf, CAP - tlsf_used);
        }
    }
    for (off, sz) in tlsf_vec {
        tlsf.free_range(off, sz);
    }
    for (off, sz) in ref_vec {
        ref_alloc.free_range(off, sz);
    }
    assert_eq!(tlsf.by_offset.len(), 1);
    assert_tlsf_invariants(&tlsf, CAP);
    assert_eq!(ref_alloc.free_ranges.len(), 1);
    assert_eq!(ref_alloc.free_ranges.get(&0), Some(&CAP));
}

#[test]
fn rebar_upload_card_detection_selection_and_accounting() {
    use vk::MemoryPropertyFlags as F;
    let make_props = |heaps: &[(u64, vk::MemoryHeapFlags)], types: &[(F, u32)]| {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: heaps.len() as u32,
            memory_type_count: types.len() as u32,
            ..Default::default()
        };
        for (i, &(size, flags)) in heaps.iter().enumerate() {
            props.memory_heaps[i] = vk::MemoryHeap::default().size(size).flags(flags);
        }
        for (i, &(flags, heap_index)) in types.iter().enumerate() {
            props.memory_types[i] = vk::MemoryType::default()
                .property_flags(flags)
                .heap_index(heap_index);
        }
        props
    };

    // 256 MiB BAR must NOT qualify as ReBAR UploadCard even if listed before system RAM.
    let small_bar = make_props(
        &[
            (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (256u64 << 20, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (32u64 << 30, vk::MemoryHeapFlags::empty()),
        ],
        &[
            (F::DEVICE_LOCAL, 0),
            (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 1),
            (F::HOST_VISIBLE | F::HOST_COHERENT, 2),
        ],
    );
    assert_eq!(detect_rebar_memory_type(&small_bar), None);
    assert_eq!(
        select_memory_type_from_props(&small_bar, None, u32::MAX, MemoryKind::UploadCard)
            .unwrap(),
        (2, true)
    );
    assert!(wants_mapping(MemoryKind::UploadCard));
    assert!(!is_card_place(MemoryKind::UploadCard, false));

    // Exact 1 GiB threshold boundary.
    let just_below = make_props(
        &[(REBAR_MIN_HEAP_BYTES - 1, vk::MemoryHeapFlags::DEVICE_LOCAL)],
        &[(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0)],
    );
    assert_eq!(detect_rebar_memory_type(&just_below), None);
    let exact_1g = make_props(
        &[(REBAR_MIN_HEAP_BYTES, vk::MemoryHeapFlags::DEVICE_LOCAL)],
        &[(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0)],
    );
    assert_eq!(
        detect_rebar_memory_type(&exact_1g),
        Some((0, REBAR_MIN_HEAP_BYTES))
    );

    // Full ReBAR prefers uncached DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT and falls back when type_bits excludes it.
    let full_rebar = make_props(
        &[
            (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (32u64 << 30, vk::MemoryHeapFlags::empty()),
        ],
        &[
            (F::DEVICE_LOCAL, 0),
            (F::HOST_VISIBLE | F::HOST_COHERENT, 1),
            (
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
                0,
            ),
            (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, 0),
        ],
    );
    let rebar = detect_rebar_memory_type(&full_rebar);
    assert_eq!(rebar, Some((3, 16u64 << 30)));
    assert_eq!(
        select_memory_type_from_props(
            &full_rebar,
            Some(3),
            u32::MAX,
            MemoryKind::UploadCard
        )
        .unwrap(),
        (3, true)
    );
    assert_eq!(
        select_memory_type_from_props(
            &full_rebar,
            Some(3),
            0b0111,
            MemoryKind::UploadCard
        )
        .unwrap(),
        (1, true)
    );
    assert!(is_card_place(MemoryKind::UploadCard, true));

    let base = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
    let only_forbidden = make_props(
        &[(16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL)],
        &[
            (base | F::PROTECTED, 0),
            (base | F::DEVICE_UNCACHED_AMD, 0),
            (base | F::DEVICE_COHERENT_AMD, 0),
            (base | F::LAZILY_ALLOCATED, 0),
        ],
    );
    assert_eq!(detect_rebar_memory_type(&only_forbidden), None);

    let skip_forbidden = make_props(
        &[
            (32u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (16u64 << 30, vk::MemoryHeapFlags::DEVICE_LOCAL),
        ],
        &[
            (base | F::PROTECTED, 0),
            (base | F::DEVICE_UNCACHED_AMD, 0),
            (base | F::DEVICE_COHERENT_AMD, 0),
            (base | F::LAZILY_ALLOCATED, 0),
            (base | F::HOST_CACHED, 1),
        ],
    );
    assert_eq!(
        detect_rebar_memory_type(&skip_forbidden),
        Some((4, 16u64 << 30))
    );
}
