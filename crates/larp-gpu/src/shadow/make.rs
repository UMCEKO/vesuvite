#[allow(unused_imports)]
use super::*;

impl Shadow {
    #[cfg(target_os = "linux")]
    pub(crate) fn note_read_in(&self, flight: u64) {
        self.read_in.fetch_max(flight, Ordering::Release);
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn race_stats() -> (u64, u64) {
        (
            READ_RACE[0].swap(0, Ordering::Relaxed),
            READ_RACE[1].swap(0, Ordering::Relaxed),
        )
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer` holds the pieces at addresses `[start, start + len)` (`start`
    /// on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: HostBuffer, start: u64, len: u64) -> Shadow {
        #[cfg(windows)]
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        #[cfg(target_os = "linux")]
        let gpu = crate::backend::backend().map_or(0, |b| b.buffer_gpu_address(buffer));
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.pieces = true;
        shadow
    }

    /// Whether this is a buffer of pieces (`crate::pieces`).
    pub(crate) fn pieces_buffer(&self) -> bool {
        self.pieces
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed.
    pub(super) fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        #[cfg(windows)]
        let (buffer, gpu) = {
            let pooled = if window { None } else { crate::poolheap::buffer(start as usize, size) }.and_then(|(heap, offset)| {
                let buffer = host()?.owned_title_buffer(size, Some((&heap, offset))).filter(|buffer| crate::poolheap::hold(buffer, &heap));
                if buffer.is_none() {
                    crate::poolheap::refused();
                }
                buffer
            });
            let buffer = match pooled {
                Some(buffer) => buffer,
                None => host()?.owned_title_buffer(size, None)?,
            };
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}, the GPU's"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, gpu)
        };
        #[cfg(target_os = "linux")]
        let (buffer, gpu, pool_heap) = {
            let backend = crate::backend::backend()?;
            let pooled = if window { None } else { crate::poolheap::buffer(start as usize, size) }.and_then(|(heap, offset)| {
                let buffer = backend.create_placed_buffer(heap.id(), offset, size, true).ok();
                if buffer.is_none() {
                    crate::poolheap::refused();
                }
                buffer.map(|buffer| (buffer, heap))
            });
            let (buffer, pool_heap) = match pooled {
                Some((buffer, heap)) => (buffer, Some(heap)),
                None => (backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, size, true, false).ok()?, None),
            };
            backend.set_buffer_debug_name(buffer, &format!("title memory {start:#x}+{len:#x}, the GPU's"));
            let gpu = backend.buffer_gpu_address(buffer);
            (buffer, gpu, pool_heap)
        };
        #[cfg(windows)]
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        #[cfg(target_os = "linux")]
        let mut shadow = Shadow::new_with_pool_heap(buffer, gpu, start, len, pool_heap);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.taken = !window && crate::regions::in_taken(start as usize, len as usize);
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if shadow.taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(size, Ordering::Relaxed);
            shadow.readback = crate::copyback::readbacks::of(start as usize, len as usize);
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, that no CPU maps, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    pub(super) fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        #[cfg(windows)]
        let (buffer, heap, gpu) = {
            let (buffer, heap) = host()?.uav_buffer_in_heap(crate::hostmem::Pool::FedHeap, size, LEAD)?;
            crate::host::name(&buffer, || format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, heap, gpu)
        };
        #[cfg(target_os = "linux")]
        let (buffer, heap, gpu) = {
            let backend = crate::backend::backend()?;
            let heap = backend.create_heap(MemoryKind::Card, MemoryPool::FedHeap, size + LEAD, false).ok()?;
            let Ok(buffer) = backend.create_placed_buffer(heap, LEAD, size, true) else {
                backend.destroy_heap(heap);
                return None;
            };
            backend.set_buffer_debug_name(
                buffer,
                &format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory"),
            );
            let gpu = backend.buffer_gpu_address(buffer);
            (buffer, heap, gpu)
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.lines = Some(Lines { heap, bytes: size, made: Mutex::new(Vec::new()) });
        Some(shadow)
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed in a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), [`LEAD`] bytes up: the buffers from its other
    /// lines take no memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the copy's first lines has no line above the copy's start
    /// below it: its buffer starts in the [`LEAD`] lines below the copy,
    /// whose bytes no view reads (a view begins in the copy). Every other
    /// copy is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Option<(HostBuffer, u64, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let from = grid_start(offset, element, LEAD)?;
        let end = LEAD + lines.bytes;
        if from >= end {
            return None;
        }
        let bytes = end - from;
        let at = LEAD + offset - from;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            return Some((buffer.1.clone(), at, bytes));
        }
        #[cfg(windows)]
        let buffer = {
            let buffer = host()?.uav_buffer_from(&lines.heap, from, bytes)?;
            crate::host::name(&buffer, || {
                format!("the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element")
            });
            buffer
        };
        #[cfg(target_os = "linux")]
        let buffer = {
            let backend = crate::backend::backend()?;
            let buffer = backend.create_placed_buffer(lines.heap, from, bytes, true).ok()?;
            backend.set_buffer_debug_name(
                buffer,
                &format!("the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element"),
            );
            buffer
        };
        tracing::debug!(
            "fed graphics heap: a buffer of {} MB placed at {from:#x} of its host heap of {} MB for typed buffer views of \
             {element}-byte elements on its element grid",
            bytes >> 20,
            end >> 20
        );
        made.push((from, buffer.clone()));
        Some((buffer, at, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed, that no CPU maps; counted
    /// apart from the copies of memory the GPU owns.
    pub(super) fn uploaded_copy(object: Arc<crate::bufobj::Object>) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        #[cfg(windows)]
        let (buffer, gpu) = {
            let buffer = host()?.uav_buffer(crate::hostmem::Pool::Copies, size)?;
            crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, gpu)
        };
        #[cfg(target_os = "linux")]
        let (buffer, gpu) = {
            let backend = crate::backend::backend()?;
            let buffer = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, size, true, false).ok()?;
            backend.set_buffer_debug_name(buffer, &format!("buffer object {start:#x}+{len:#x}, uploaded"));
            let gpu = backend.buffer_gpu_address(buffer);
            (buffer, gpu)
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.uploaded = Some(object);
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        Some(shadow)
    }

    #[cfg(target_os = "linux")]
    fn new_with_pool_heap(
        buffer: BufferId,
        gpu: u64,
        start: u64,
        len: u64,
        pool_heap: Option<Arc<crate::poolheap::HeapGuard>>,
    ) -> Shadow {
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        shadow.pool_heap = pool_heap;
        shadow
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn placed_for_test(buffer: BufferId, heap: Arc<crate::poolheap::HeapGuard>) -> Shadow {
        let mut shadow = Shadow::new_with_pool_heap(buffer, 0, 0, 1 << 16, Some(heap));
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(1 << 16, Ordering::Relaxed);
        shadow
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    pub(super) fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }
}
