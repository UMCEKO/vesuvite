#[allow(unused_imports)]
use super::*;

impl State {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_table_cbv(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        arena: &BdaArena,
        dst_slot: u32,
        h: u64,
        key: u64,
        addr: u64,
        size: u32,
        allow_heap_inline: bool,
    ) -> (u32, bool) {
        let _t = DumpTimer::start(&DUMP_RESOLVE_CBV_NS);
        let dumping = _t.0.is_some();
        if addr < 0x10000 || size == 0 {
            return (host.title_null(), true);
        }
        if !self.in_upload_block(addr) {
            if allow_heap_inline
                && let Some(fed) = crate::heapfeed::copy_holding(addr, u64::from(size))
                && let Some(units) = host.heap_view(addr, size)
            {
                if dumping {
                    DUMP_CBV_PATH_A.fetch_add(1, Ordering::Relaxed);
                }
                fed.refresh(list, addr, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
                return (larp_shader::emit::CONSTANTS_IN_HEAP | units, true);
            }
            if let Some(shadow) = self.memo.find(addr, u64::from(size)) {
                if allow_heap_inline
                    && shadow.fed()
                    && let Some(units) = host.heap_view(addr, size)
                {
                    if dumping {
                        DUMP_CBV_PATH_A.fetch_add(1, Ordering::Relaxed);
                    }
                    shadow.refresh(list, addr, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
                    return (larp_shader::emit::CONSTANTS_IN_HEAP | units, true);
                }
                if shadow.gpu(addr).is_multiple_of(16) {
                    if dumping {
                        DUMP_CBV_PATH_B.fetch_add(1, Ordering::Relaxed);
                    }
                    let len = u64::from(size).min(shadow.left(addr));
                    if len > 0 {
                        shadow.refresh(list, addr, len, Ask::sized(Who::TableCbv, len));
                    }
                    if dst_slot < host.count() {
                        if host.made_key(dst_slot) != key || key == 0 {
                            if key == 0 || !self.failed_mirrors.contains(&(heap_key, dst_slot, key)) {
                                let mirrored = mirror_timed(host, dst_slot, h);
                                if key != 0
                                    && (mirrored.is_none() || (host.made_key(dst_slot) == 0 && !host.keeps(dst_slot)))
                                {
                                    self.failed_mirrors.insert((heap_key, dst_slot, key));
                                }
                            }
                        }
                        let cacheable = key != 0 && !(host.made_key(dst_slot) == 0 && host.keeps(dst_slot));
                        return (dst_slot, cacheable);
                    }
                    if key != 0
                        && let Some(&cached) = self.overflow_slots.get(&(heap_key, dst_slot, key))
                    {
                        return (cached, true);
                    }
                    if let Some(dyn_slot) = host.dynamic(1) {
                        let view = crate::descriptor::View::Constant(addr, size);
                        let reusable = host.make_dynamic_on(list, dyn_slot, h, key, &view);
                        list.hold_dyn_slot(heap_key, dyn_slot);
                        if key != 0 && reusable {
                            self.overflow_slots.insert((heap_key, dst_slot, key), dyn_slot);
                        }
                        return (dyn_slot, reusable);
                    }
                    return (host.title_null(), false);
                }
            }
        }
        if dumping {
            DUMP_CBV_PATH_C.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(&cached) = self.cbv_slots.get(&(heap_key, addr, size)) {
            return (cached, true);
        }
        let bytes = size.min(64 << 10).next_multiple_of(256).max(256);
        let Some((ptr, gpu)) = self.bda_local.alloc_bytes(arena, list, bytes as usize) else {
            return (host.title_null(), false);
        };
        let copy_len = usize::min(size as usize, bytes as usize);
        let ok = unsafe {
            std::ptr::write_bytes(ptr, 0, bytes as usize);
            let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
            crate::host::read_into(addr as *const u8, dst)
        };
        if !ok {
            return (host.title_null(), false);
        }
        list.defer_fill(ptr, addr as *const u8, copy_len, crate::host::StepFrom::FillTable);
        let Some(dyn_slot) = host.dynamic(1) else {
            return (host.title_null(), false);
        };
        host.write_cbv_at(dyn_slot, gpu, bytes);
        list.hold_dyn_slot(heap_key, dyn_slot);
        self.cbv_slots.insert((heap_key, addr, size), dyn_slot);
        (dyn_slot, true)
    }

    /// What the slow path resolves `key` to, read from its memoized facts with no decode, when the slow path would mirror, refresh and allocate nothing.
    #[allow(clippy::too_many_arguments)]
    fn fast_slot(
        &self,
        key: u64,
        dst_slot: u32,
        host_count: u32,
        made_key: impl FnOnce() -> u64,
        keeps: impl FnOnce() -> bool,
        heap_key: usize,
        stores: bool,
    ) -> Option<(u32, CachedSlot)> {
        // Kind 1 (`descriptor::encode::CONSTANT`) keys name a `View::Constant` whole, which only the slow path resolves.
        if key == 0 || key >> 62 == 1 {
            return None;
        }
        let f = self.view_facts.get(&key)?;
        if f.structure || f.constant {
            return None;
        }
        let seen = self.seen_refresh_rw.contains(&key) || (!stores && self.seen_refresh_ro.contains(&key));
        if !(f.trivial_refresh || seen) {
            return None;
        }
        let hit = if dst_slot < host_count {
            if made_key() != key {
                return None;
            }
            (dst_slot, cached_slot_from(f, dst_slot, key, key, keeps(), true))
        } else {
            let &cached = self.overflow_slots.get(&(heap_key, dst_slot, key))?;
            (cached, cached_slot_from(f, dst_slot, key, 0, false, false))
        };
        crate::descriptor::key_alive(key).then_some(hit)
    }

    /// `view`'s facts, memoized for `key` when [`Self::fast_slot`] may answer for it.
    fn note_view_facts(&mut self, key: u64, view: &crate::descriptor::View) -> ViewFacts {
        let f = view_facts(view);
        if !f.constant && !f.structure {
            self.view_facts.insert(key, f);
        }
        f
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_table_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        arena: &BdaArena,
        table_plan: &crate::pipeline::host::TablePlan,
        k: u32,
        dst_slot: u32,
        h: u64,
        stores: bool,
    ) -> (u32, Option<CachedSlot>) {
        let dumping = crate::capture::is_dumping_now();
        dump_count(dumping, DumpCount::ResolvedSlots, 1);
        let key = record_key(h);
        let host_count = host.count();
        if let Some((slot_out, cs)) =
            self.fast_slot(key, dst_slot, host_count, || host.made_key(dst_slot), || host.keeps(dst_slot), heap_key, stores)
        {
            dump_count(dumping, DumpCount::FastSlots, 1);
            return (slot_out, Some(cs));
        }
        let view = (key != 0).then(|| crate::descriptor::view_of_key(key)).flatten();
        let title_null = host.title_null();
        let Some(view) = view else {
            if dst_slot < host_count && host.made_key(dst_slot) != 0 {
                let _ = mirror_timed(host, dst_slot, h);
            }
            let cs = if dst_slot < host_count {
                let keeps = host.keeps(dst_slot);
                CachedSlot {
                    dst_slot,
                    record_key: key,
                    made_key: host.made_key(dst_slot),
                    addr_start: 0,
                    addr_end: 0,
                    flags: SLOT_CHECK_HOST | if keeps { SLOT_KEEPS } else { 0 },
                }
            } else {
                CachedSlot {
                    dst_slot,
                    record_key: key,
                    made_key: 0,
                    addr_start: 0,
                    addr_end: 0,
                    flags: 0,
                }
            };
            return (title_null, Some(cs));
        };
        if let crate::descriptor::View::Constant(addr, size) = view {
            if addr >= 0x10000 && size > 0 {
                let slot_is_slot_bits = table_plan
                    .slot_bits
                    .get(k as usize / 64)
                    .is_some_and(|w| w & (1u64 << (k % 64)) != 0);
                let allow_heap_inline = !table_plan.every_slot && !slot_is_slot_bits;
                let (slot_out, entry_ok) = self.resolve_table_cbv(
                    list,
                    host,
                    heap_key,
                    arena,
                    dst_slot,
                    h,
                    key,
                    addr,
                    size,
                    allow_heap_inline,
                );
                if !entry_ok {
                    return (slot_out, None);
                }
                let check_host = dst_slot < host_count && (slot_out == dst_slot || slot_out == title_null);
                let made_key = if check_host { host.made_key(dst_slot) } else { 0 };
                let keeps = check_host && host.keeps(dst_slot);
                let mut flags = SLOT_BUFFER;
                if check_host {
                    flags |= SLOT_CHECK_HOST;
                    if keeps {
                        flags |= SLOT_KEEPS;
                    }
                }
                return (
                    slot_out,
                    Some(CachedSlot {
                        dst_slot,
                        record_key: key,
                        made_key,
                        addr_start: addr,
                        addr_end: addr.saturating_add(u64::from(size)),
                        flags,
                    }),
                );
            }
            return (
                title_null,
                Some(CachedSlot {
                    dst_slot,
                    record_key: key,
                    made_key: 0,
                    addr_start: 0,
                    addr_end: 0,
                    flags: 0,
                }),
            );
        }
        let facts = self.note_view_facts(key, &view);
        let is_structure = facts.structure;
        if dst_slot < host_count {
            if host.made_key(dst_slot) != key || key == 0 {
                if key == 0 || !self.failed_mirrors.contains(&(heap_key, dst_slot, key)) {
                    let mirrored = mirror_timed(host, dst_slot, h);
                    if key != 0 && (mirrored.is_none() || host.made_key(dst_slot) != key) {
                        self.failed_mirrors.insert((heap_key, dst_slot, key));
                    }
                }
            }
            let ok_refresh = self.refresh_view(list, key, &view, stores);
            let made_key = host.made_key(dst_slot);
            let keeps = host.keeps(dst_slot);
            let is_null = made_key == 0 && !keeps;
            let consistent = is_null || made_key == key;
            let cacheable = !is_structure && ok_refresh && key != 0 && consistent;
            let slot_out = if is_null { title_null } else { dst_slot };
            if !cacheable {
                return (slot_out, None);
            }
            return (slot_out, Some(cached_slot_from(&facts, dst_slot, key, made_key, keeps, true)));
        }
        let ok_refresh = self.refresh_view(list, key, &view, stores);
        let build_overflow_cs = || cached_slot_from(&facts, dst_slot, key, 0, false, false);
        if key != 0
            && !is_structure
            && let Some(&cached) = self.overflow_slots.get(&(heap_key, dst_slot, key))
        {
            return (cached, ok_refresh.then(build_overflow_cs));
        }
        if let Some(dyn_slot) = host.dynamic(1) {
            dump_count(dumping, DumpCount::DynMakes, 1);
            let reusable = host.make_dynamic_on(list, dyn_slot, h, key, &view);
            list.hold_dyn_slot(heap_key, dyn_slot);
            if key != 0 && reusable {
                self.overflow_slots.insert((heap_key, dst_slot, key), dyn_slot);
            }
            let cacheable = !is_structure && ok_refresh && key != 0 && reusable;
            (dyn_slot, cacheable.then(build_overflow_cs))
        } else {
            (title_null, None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_stage_tables(
        &mut self,
        list: &HostList,
        arena: &BdaArena,
        stage: &Stage,
        compute: bool,
        stores: bool,
        seq: u64,
        ended: u64,
        opened: u64,
        table_words: &mut Vec<u32>,
        made: &mut Vec<(u8, u32)>,
        bind_table_keys: &mut Vec<(TableCacheKey, u64)>,
        direct_views: &mut Vec<CachedSlot>,
        samplers: &mut Vec<CachedSamplerSlot>,
    ) -> bool {
        let _t = DumpTimer::start(&DUMP_BUILD_STAGE_TABLES_NS);
        let dumping = _t.0.is_some();
        const LIST_MOST: u32 = 1 << 14;
        let view_heap = self.view_heap();
        let view_host = view_heap.and_then(|h| h.host());
        let mut verifiable = !(view_heap.is_some() && view_host.is_none());
        for table_plan in &stage.plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            if table == 0 {
                continue;
            }
            if let (Some(vh), Some(host)) = (view_heap, view_host)
                && let Some(first) = vh.index(table)
            {
                let heap_key = std::ptr::from_ref(vh) as usize;
                if stage.plan.lists {
                    let described = self.table_described[usize::from(compute)]
                        .get(usize::from(slot))
                        .copied()
                        .filter(|&(t, _)| t == table)
                        .map_or(crate::tablefill::Described::None, |(_, d)| d);
                    let mut min_count = table_plan.named.len() as u32;
                    for idx in &table_plan.indexed {
                        let c = self.user_value(
                            compute,
                            idx.constant_slot,
                            RootType::Constants,
                            idx.constant_dword,
                        );
                        let k = idx.byte_offset.wrapping_add(c << idx.shift) / 32;
                        min_count = min_count.max(k.saturating_add(1));
                    }
                    for &h in &table_plan.halves {
                        min_count = min_count.max(h.saturating_add(1));
                    }
                    let max_avail = vh.count().saturating_sub(first);
                    let min_clamped = min_count.min(LIST_MOST).min(max_avail);

                    let cache_key = if table_plan.slot_bits.is_empty() && table_plan.half_dwords.is_empty() {
                        match described {
                            crate::tablefill::Described::Transient(layout) if layout != 0 => {
                                self.table_fill_gens.get(&table).copied().map(|write_seq| TableCacheKey {
                                    heap_key,
                                    first,
                                    stores,
                                    allow_heap_inline: !table_plan.every_slot,
                                    described_key: (1u64 << 63) | layout,
                                    write_seq,
                                })
                            }
                            crate::tablefill::Described::Persistent(i) => Some(TableCacheKey {
                                heap_key,
                                first,
                                stores,
                                allow_heap_inline: !table_plan.every_slot,
                                described_key: u64::from(i),
                                write_seq: crate::tablefill::writes(i),
                            }),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let mut cache_hit = None;
                    let mut remove_stale = false;
                    let mut miss = if cache_key.is_some() { DumpCount::MissCold } else { DumpCount::MissNoKey };
                    if let Some(key) = cache_key
                        && let Some(entry) = self.built_tables.get_mut(&key)
                    {
                        let host_count = host.count();
                        if min_clamped > entry.words_len {
                            miss = DumpCount::MissShort;
                            remove_stale = true;
                        } else if validate_built_table_with(
                            &self.built_table_slots,
                            entry,
                            seq,
                            ended,
                            opened,
                            |slot| vh.handle(slot),
                            |slot| (slot < host_count).then(|| (host.made_key(slot), host.keeps(slot))),
                        ) {
                            cache_hit = Some((key, entry.version, entry.words_start, entry.words_len));
                        } else {
                            miss = DumpCount::MissStale;
                            remove_stale = true;
                        }
                    }
                    if remove_stale
                        && let Some(key) = cache_key
                    {
                        self.built_tables.remove(&key);
                    }
                    if let Some((key, version, c_start, c_len)) = cache_hit {
                        let start_word = table_words.len() as u32;
                        let s = c_start as usize;
                        let e = s + c_len as usize;
                        table_words.extend_from_slice(&self.built_table_words[s..e]);
                        made.push((slot, start_word << 5));
                        if !bind_table_keys.contains(&(key, version)) {
                            bind_table_keys.push((key, version));
                        }
                        if dumping {
                            DUMP_TABLE_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                    if dumping {
                        DUMP_TABLE_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
                    }
                    dump_count(dumping, miss, 1);

                    let mut tf_entries = std::mem::take(&mut self.scratch_tf_entries);
                    tf_entries.clear();
                    let mut cached_slots = std::mem::take(&mut self.scratch_cached_slots);
                    cached_slots.clear();
                    let tf_count = crate::tablefill::entries(described, &mut tf_entries);
                    let mut count = min_count;
                    if let Some(n) = tf_count {
                        count = count.max(n);
                    } else if table_plan.every_slot || count == 0 {
                        count = count.max(256);
                    }
                    count = count.min(LIST_MOST).min(max_avail);

                    let start_word = table_words.len() as u32;
                    let mut table_cacheable = cache_key.is_some() && tf_count.is_some();
                    if tf_count.is_some() {
                        table_words.resize(start_word as usize + count as usize, host.title_null());
                        for &e in &tf_entries {
                            let k = e & crate::tablefill::INDEX;
                            if k >= count {
                                continue;
                            }
                            let dst_slot = first + k;
                            let Some(h) = vh.handle(dst_slot) else {
                                table_cacheable = false;
                                continue;
                            };
                            let (slot_out, entry_cs) = self.resolve_table_slot(
                                list, host, heap_key, arena, table_plan, k, dst_slot, h, stores,
                            );
                            match entry_cs {
                                Some(cs) if table_cacheable => cached_slots.push(cs),
                                None => table_cacheable = false,
                                _ => {}
                            }
                            table_words[start_word as usize + k as usize] = slot_out;
                        }
                    } else {
                        for k in 0..count {
                            let dst_slot = first + k;
                            let Some(h) = vh.handle(dst_slot) else {
                                break;
                            };
                            let (slot_out, _) = self.resolve_table_slot(
                                list, host, heap_key, arena, table_plan, k, dst_slot, h, stores,
                            );
                            table_words.push(slot_out);
                        }
                    }
                    self.scratch_tf_entries = tf_entries;

                    if !table_plan.half_dwords.is_empty() {
                        crate::halves::add(crate::halves::N::Binds, 1);
                        let mut seen_k = std::mem::take(&mut self.scratch_seen_k);
                        seen_k.clear();
                        let mut fresh = false;
                        for &dword in &table_plan.half_dwords {
                            let k = dword / 8;
                            if seen_k.contains(&k) {
                                continue;
                            }
                            let Some(h) = vh.handle(first + k) else {
                                continue;
                            };
                            let (view_key, view) = crate::descriptor::view_with_key(h);
                            if let Some(twin) = crate::halves::looked(view.as_ref())
                                && let Some(view) = view
                            {
                                seen_k.push(k);
                                let dst_slot = first + k;
                                let dyn_slot = if view_key != 0
                                    && let Some(&cached) = self.half_twin_slots.get(&(heap_key, dst_slot, view_key))
                                {
                                    Some(cached)
                                } else if let Some(ds) = host.dynamic(1) {
                                    host.make_dynamic(ds, &twin);
                                    list.hold_dyn_slot(heap_key, ds);
                                    if view_key != 0 {
                                        self.half_twin_slots.insert((heap_key, dst_slot, view_key), ds);
                                    }
                                    crate::halves::add(crate::halves::N::Twins, 1);
                                    if !fresh {
                                        crate::halves::add(crate::halves::N::Fresh, 1);
                                        fresh = true;
                                    }
                                    Some(ds)
                                } else {
                                    None
                                };
                                if let Some(dyn_slot) = dyn_slot {
                                    let _ = self.refresh_view(list, view_key, &view, stores);
                                    if let Some(w) = table_words.get_mut(start_word as usize + k as usize) {
                                        *w = dyn_slot;
                                    }
                                }
                            }
                        }
                        self.scratch_seen_k = seen_k;
                    }

                    let mut cached_this_table = false;
                    if table_cacheable
                        && let Some(key) = cache_key
                        && self.built_table_words.len() < (1 << 20)
                        && self.built_table_slots.len() < (1 << 19)
                        && let Ok(words_start) = u32::try_from(self.built_table_words.len())
                        && let Ok(slots_start) = u32::try_from(self.built_table_slots.len())
                    {
                        let built_slice = &table_words[start_word as usize..];
                        if let (Ok(words_len), Ok(slots_len)) =
                            (u32::try_from(built_slice.len()), u32::try_from(cached_slots.len()))
                        {
                            let has_resource_views =
                                cached_slots.iter().any(|s| (s.flags & SLOT_RESOURCE_VIEW) != 0);
                            let has_addr_deps = cached_slots.iter().any(|s| s.addr_end > s.addr_start);
                            let has_buffers = cached_slots.iter().any(|s| (s.flags & SLOT_BUFFER) != 0);
                            self.next_table_version = self.next_table_version.wrapping_add(1).max(1);
                            let version = self.next_table_version;
                            self.built_table_words.extend_from_slice(built_slice);
                            self.built_table_slots.extend_from_slice(&cached_slots);
                            self.built_tables.insert(
                                key,
                                BuiltTable {
                                    version,
                                    words_start,
                                    words_len,
                                    slots_start,
                                    slots_len,
                                    built_seq: seq,
                                    built_ended: ended,
                                    built_opened: opened,
                                    has_resource_views,
                                    has_addr_deps,
                                    has_buffers,
                                },
                            );
                            if !bind_table_keys.contains(&(key, version)) {
                                bind_table_keys.push((key, version));
                            }
                            cached_this_table = true;
                        }
                    }
                    self.scratch_cached_slots = cached_slots;
                    if !cached_this_table {
                        verifiable = false;
                    }

                    made.push((slot, start_word << 5));
                } else {
                    let host_count = host.count();
                    for u in &table_plan.used {
                        let k = u.table_offset_dwords / 8;
                        let dst_slot = first + k;
                        if let Some(h) = vh.handle(dst_slot) {
                            dump_count(dumping, DumpCount::ResolvedSlots, 1);
                            let key = record_key(h);
                            if dst_slot < host_count
                                && let Some((_, cs)) = self.fast_slot(
                                    key,
                                    dst_slot,
                                    host_count,
                                    || host.made_key(dst_slot),
                                    || host.keeps(dst_slot),
                                    heap_key,
                                    stores,
                                )
                            {
                                dump_count(dumping, DumpCount::FastSlots, 1);
                                direct_views.push(cs);
                                continue;
                            }
                            let view = (key != 0).then(|| crate::descriptor::view_of_key(key)).flatten();
                            if let Some(view) = view {
                                let facts = self.note_view_facts(key, &view);
                                if dst_slot < host_count && (host.made_key(dst_slot) != key || key == 0) {
                                    if key == 0 || !self.failed_mirrors.contains(&(heap_key, dst_slot, key)) {
                                        let mirrored = mirror_timed(host, dst_slot, h);
                                        let failed = mirrored.is_none()
                                            || if matches!(view, crate::descriptor::View::Constant(..)) {
                                                host.made_key(dst_slot) == 0 && !host.keeps(dst_slot)
                                            } else {
                                                host.made_key(dst_slot) != key
                                            };
                                        if key != 0 && failed {
                                            self.failed_mirrors.insert((heap_key, dst_slot, key));
                                        }
                                    }
                                }
                                let ok_refresh = self.refresh_view(list, key, &view, stores);
                                let made_key = if dst_slot < host_count { host.made_key(dst_slot) } else { 0 };
                                let keeps = dst_slot < host_count && host.keeps(dst_slot);
                                let uncached_cbv = matches!(view, crate::descriptor::View::Constant(..))
                                    && made_key == 0
                                    && keeps;
                                if dst_slot < host_count
                                    && ok_refresh
                                    && key != 0
                                    && !uncached_cbv
                                    && !facts.structure
                                    && (made_key == key || (made_key == 0 && !keeps))
                                {
                                    direct_views.push(cached_slot_from(&facts, dst_slot, key, made_key, keeps, true));
                                } else {
                                    verifiable = false;
                                }
                            } else {
                                if dst_slot < host_count && host.made_key(dst_slot) != 0 {
                                    let _ = mirror_timed(host, dst_slot, h);
                                }
                                if dst_slot < host_count {
                                    let keeps = host.keeps(dst_slot);
                                    direct_views.push(CachedSlot {
                                        dst_slot,
                                        record_key: key,
                                        made_key: host.made_key(dst_slot),
                                        addr_start: 0,
                                        addr_end: 0,
                                        flags: SLOT_CHECK_HOST | if keeps { SLOT_KEEPS } else { 0 },
                                    });
                                }
                            }
                        } else {
                            verifiable = false;
                        }
                    }
                }
                continue;
            }
            if let Some(sh) = self.heap_of(table)
                && let Some(shost) = sh.host()
                && let Some(first) = sh.index(table)
            {
                let sheap_key = std::ptr::from_ref(sh) as usize;
                let sh_count = shost.count();
                for u in &table_plan.used {
                    let k = u.table_offset_dwords / 4;
                    let dst_slot = first + k;
                    if dst_slot >= sh_count {
                        continue;
                    }
                    if let Some(h) = sh.handle(dst_slot) {
                        let [tag, i, generation] = crate::descriptor::read_record::<3>(h);
                        let is_view = tag == crate::descriptor::VIEW_TAG;
                        let key = if is_view { (u64::from(generation) << 32) | u64::from(i) } else { 0 };
                        if shost.made_key(dst_slot) != key || (is_view && key == 0) {
                            if key == 0 || !self.failed_mirrors.contains(&(sheap_key, dst_slot, key)) {
                                let mirrored = mirror_timed(shost, dst_slot, h);
                                if key != 0 && (mirrored.is_none() || shost.made_key(dst_slot) != key) {
                                    self.failed_mirrors.insert((sheap_key, dst_slot, key));
                                }
                            }
                        }
                        samplers.push(CachedSamplerSlot {
                            heap_ptr: sheap_key,
                            dst_slot,
                            record_key: key,
                            made_key: shost.made_key(dst_slot),
                        });
                    }
                }
            }
        }
        verifiable
    }

    pub(super) fn resolve_root_desc(
        &mut self,
        list: &HostList,
        compute: bool,
        kind: RootDescKind,
        slot: u8,
        biased: bool,
        writes: bool,
        zero_buf: BdaBuffer,
    ) -> BdaBuffer {
        let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return zero_buf;
        };
        if address == 0 || crate::shadow::in_null_page(address) {
            return zero_buf;
        }
        if self.in_upload_block(address) {
            let Some((gpu, left)) = self.upload_view(list, address) else {
                return zero_buf;
            };
            let bias = if biased && !matches!(kind, RootDescKind::Cbv) { gpu & 15 } else { 0 };
            return BdaBuffer {
                addr: gpu.saturating_sub(bias),
                size_bytes: left.saturating_add(bias).min(u64::from(u32::MAX)) as u32,
                _pad: 0,
            };
        }
        let Some(s) = self.memo.find(address, 1) else {
            return zero_buf;
        };
        let left = s.left(address);
        if left == 0 {
            return zero_buf;
        }
        match kind {
            RootDescKind::Cbv => {
                let len = if size != 0 { size.min(left) } else { left.min(65536) };
                s.refresh(list, address, len, Ask::sized(Who::RootCbv, len));
                BdaBuffer {
                    addr: s.gpu(address),
                    size_bytes: left.min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
            RootDescKind::Srv => {
                if size != 0 {
                    let len = size.min(left);
                    s.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
                } else {
                    s.refresh(list, address, left, Ask::sizeless(Who::RootSrv));
                }
                let bias = if biased { s.offset(address) & 15 } else { 0 };
                BdaBuffer {
                    addr: s.gpu(address).saturating_sub(bias),
                    size_bytes: left.saturating_add(bias).min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
            RootDescKind::Uav => {
                s.refresh(list, address, left, Ask::sizeless(Who::RootUav));
                if writes {
                    s.gpu_writes(list, address, left);
                }
                let bias = if biased { s.offset(address) & 15 } else { 0 };
                BdaBuffer {
                    addr: s.gpu(address).saturating_sub(bias),
                    size_bytes: left.saturating_add(bias).min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
