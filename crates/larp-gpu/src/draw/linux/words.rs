#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn set_again(&mut self, list: &HostList) {
        self.bound_pipeline = [None; 2];
        self.bound_heaps = false;
        self.invalidate_binds();
        self.vb_bound = None;
        self.ib_bound = None;
        self.vb_shadows.clear();
        self.ib_shadow = None;
        if self.topology != 0 {
            self.set_topology(list, self.topology);
        }
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_set_render_targets(list.list, &self.target_views, self.depth_view);
        }
        if !self.viewports.is_empty() {
            viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend_factor {
            blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil_ref {
            stencil_ref(list, reference);
        }
        if let Some((min, max)) = self.depth_bounds {
            depth_bounds(list, min, max);
        }
    }

    pub(super) fn roots_ref(&self, compute: bool) -> &[Root] {
        if compute { &self.compute_roots } else { &self.graphics_roots }
    }

    pub(super) fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
    }

    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    pub(super) fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |heap| (handle - heap.start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }

    pub(super) fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4)
            .as_ref()
            .and_then(crate::bvh::structure_view)
    }

    pub(super) fn view_bias(&mut self, compute: bool, slot: u8) -> u32 {
        let Some(&Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return 0;
        };
        if address == 0 || crate::shadow::in_null_page(address) {
            return 0;
        }
        if let Some(b) = self.upload_blocks.iter().find(|b| b.start <= address && address - b.start < b.len) {
            return ((address - b.start) & 15) as u32;
        }
        self.memo.find(address, 1).map_or(0, |s| (s.offset(address) & 15) as u32)
    }

    pub(super) fn host_word(
        &mut self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        samples: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        };
        if kind == USER_GROUP_BASE {
            return self.group_base;
        }
        if kind == USER_QUAD_MASK {
            return self.quad_bits(samples);
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            return self.view_bias(compute, slot);
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS)
            < u32::from(larp_shader::emit::sites::RTAS_VIEWS)
        {
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            return 0;
        }
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|v| {
                crate::descriptor::host::buffer_range(v)
                    .map(|r| r.0)
                    .or_else(|| crate::bvh::structure_view(v))
            })
            .unwrap_or(0);
        if kind == USER_VIEW_ADDRESS { address as u32 } else { (address >> 32) as u32 }
    }

    pub(super) fn memory_ready(&mut self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = self.view_heap()?.host()?;
        let mut addresses = std::mem::take(&mut self.scratch_addresses);
        let mut constants = std::mem::take(&mut self.scratch_constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(addr, _) if *addr != 0 => addresses.push(*addr),
                Root::Constants(vals) => constants.extend_from_slice(vals),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch_addresses = addresses;
        self.scratch_constants = constants;
        ready
    }
}
