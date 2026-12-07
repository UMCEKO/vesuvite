#[allow(unused_imports)]
use super::*;

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) first: This,
    pub(super) second: u64,
    pub(super) last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
#[cfg(windows)]
pub(super) fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    // A title texture's host texture is named by enhanced barriers alone
    // (`crate::barriers`): a legacy barrier that names one names no
    // resource on the host, which is every resource. A texture of the
    // layer's own (an object at a loaded handle) is named as it is.
    let host = |r: This| -> Option<This> {
        let (copy, _) = crate::resource::host_side(r)?;
        Some(if copy.rest().is_some() { copy.texture.as_raw().cast_const().cast() } else { std::ptr::null() })
    };
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            if crate::resource::host_side(b.first).is_some() {
                let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
                crate::barriers::title_transition(list, b.first as usize, subresource, before, b.last as u32);
            }
            None
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write, one of the layer's own.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
pub(super) const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

#[cfg(target_os = "linux")]
pub(super) struct SmallBuf<T: Copy + Default, const N: usize> {
    pub(super) inline: [T; N],
    pub(super) len: usize,
    pub(super) heap: Vec<T>,
}

#[cfg(target_os = "linux")]
impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    pub(super) fn new() -> Self {
        Self { inline: [T::default(); N], len: 0, heap: Vec::new() }
    }

    pub(super) fn push(&mut self, value: T) {
        if !self.heap.is_empty() {
            self.heap.push(value);
        } else if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            self.heap.reserve(N + 1);
            self.heap.extend_from_slice(&self.inline[..self.len]);
            self.heap.push(value);
        }
    }

    pub(super) fn as_slice(&self) -> &[T] {
        if self.heap.is_empty() { &self.inline[..self.len] } else { self.heap.as_slice() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0 && self.heap.is_empty()
    }
}

#[cfg(target_os = "linux")]
pub(super) fn collect_barrier_linux(b: &Barrier, transitions: &mut SmallBuf<(usize, u32, u32, u32), 8>) -> bool {
    match b.kind {
        0 => {
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return false;
            }
            if crate::resource::host_exists(b.first) {
                let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
                transitions.push((b.first as usize, subresource, before, b.last as u32));
            }
            false
        }
        2 => true,
        _ => false,
    }
}

pub(super) extern "win64" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = larp_tracy::zone_fine!("list: barrier");
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        #[cfg(windows)]
        {
            let mut host: Vec<Barrier> = barriers.iter().filter_map(|b| host_barrier(list, b)).collect();
            if barriers.iter().any(|b| {
                b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
            }) {
                host.push(UAV_BARRIER);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            if !host.is_empty() {
                #[cfg(feature = "diagnostics")]
                crate::barriers::other_barrier(list);
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
                let host = unsafe {
                    std::slice::from_raw_parts(
                        host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                        host.len(),
                    )
                };
                unsafe { list.list.ResourceBarrier(host) };
            }
        }
        #[cfg(target_os = "linux")]
        {
            let mut need_uav = false;
            let mut transitions: SmallBuf<(usize, u32, u32, u32), 8> = SmallBuf::new();
            for b in barriers {
                need_uav |= collect_barrier_linux(b, &mut transitions);
            }
            if !transitions.is_empty() {
                crate::barriers::title_transitions(list, transitions.as_slice());
            }
            if barriers.iter().any(|b| {
                b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
            }) {
                need_uav = true;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            if need_uav
                && let Some(backend) = crate::backend::backend()
            {
                backend.cmd_legacy_barriers(list.list, &[larp_gpu_abi::LegacyBarrier::Uav { buffer: None }]);
            }
        }
    }
    0
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.uses(resource, &copy, state);
    }
}
