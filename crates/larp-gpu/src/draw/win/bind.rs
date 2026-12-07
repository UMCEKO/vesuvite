#[allow(unused_imports)]
use super::*;

impl State {
    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    pub(super) fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    pub(super) fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    pub(super) fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                crate::descriptor::host::find_in_list(a, 1)
            });
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    pub(super) fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    pub(super) fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    pub(super) fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, p, false) {
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    pub(super) fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
            if stands {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex) else {
                    whole = false;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow, v.address, u64::from(v.size)));
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.input_copies.push((true, shadow, v.address, u64::from(v.size)));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    pub(super) fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    pub(super) fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // Scope thread-local weak shadow lookups (`descriptor::host::find_in_list`)
        // to this list while binding this draw/dispatch (zero TLS traffic when off).
        let _memo = crate::descriptor::host::copy_memo()
            .then(|| crate::descriptor::host::memo_scope(std::ptr::from_ref(list) as usize));
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.set_again(list);
        }
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let l = &list.list;
        CAST_USE.with_borrow_mut(CastUse::clear);
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    if n < heaps.len() {
                        heaps[n] = Some(host_heap.heap.clone());
                        n += 1;
                    }
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash);
            }
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            let list_view = if plan.lists {
                match self.table_lists(list, t, plan, compute, &mut made) {
                    Some(view) => Some(view),
                    None => {
                        made.clear();
                        made.push((0, u32::MAX));
                        None
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let mut values = std::mem::take(&mut self.scratch.values);
                values.clear();
                values.resize(dwords as usize, 0);
                for u in &t.host.user_data {
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        let roots = if compute { &self.compute } else { &self.graphics };
                        values[u.index as usize] = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            self.memo.find(a, 1, Asker::ViewBias)
                        });
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let listed = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, &values) };
                self.scratch.values = values;
            }
            self.scratch.made = made;
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader picks buffers from one that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        match self.view_shifts(list) {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader reads buffers through one that is not set"),
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        if srv && !root_srv_at(&mut self.sent, list, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let gpu = self.root_srv(list, address, size, plan.biased(slot));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = self
                        .upload_view(list, address)
                        .map(|(_, _, gpu, _)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let Some(gpu) = block.or_else(|| root_view(list, &mut self.memo, address, size)) else {
                        continue;
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    pub(super) fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            let s = crate::descriptor::host::find_in_list(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(*a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                    #[cfg(feature = "diagnostics")]
                    if let Some(a) = address {
                        use crate::descriptor::host::buffer_null as w;
                        crate::nullviews::path(crate::nullviews::PATH_ROOT);
                        crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                    }
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    pub(super) fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((_, offset, gpu, _)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, &s, address, size, s.left(address));
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            (s.gpu(address), s.gpu(address) - base)
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// `LARP_FAST_HEAP_TABLES=0` disables the early `(list.id(), heaps)` cache
    /// check in `heap_buffers` and `view_shifts` (default: on).
    #[inline]
    pub(super) fn fast_heap_tables() -> bool {
        crate::perf_flags::fast_heap_tables()
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    pub(super) fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }
}
