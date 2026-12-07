use super::{This, with_state};
use crate::draw::{IndexView, VertexView};
#[cfg(windows)]
use windows::Win32::Foundation::RECT;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;
#[cfg(target_os = "linux")]
use larp_gpu_abi::{Rect as RECT, Viewport as D3D12_VIEWPORT};

/// `count` items at `items`, or none.
fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items, count as usize) }
}

pub(super) extern "win64" fn topology(this: This, topology: u32) {
    with_state(this, |list, s| s.set_topology(list, topology));
}
pub(super) extern "win64" fn viewports(
    this: This,
    count: u32,
    viewports: *const D3D12_VIEWPORT,
) {
    // (Through the draw state, which keeps them for the host list
    // that continues this one after a cut: `State::replay`.)
    with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
}
pub(super) extern "win64" fn scissors(this: This, count: u32, rects: *const RECT) {
    with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
}
pub(super) extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
    with_state(this, |list, s| {
        // SAFETY: the title passes four floats or null.
        s.set_blend_factor(list, unsafe { factor.as_ref() })
    });
}
pub(super) extern "win64" fn stencil_ref(this: This, reference: u32) {
    with_state(this, |list, s| s.set_stencil_ref(list, reference));
}
pub(super) extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
    with_state(this, |list, s| s.set_depth_bounds(list, min, max));
}
pub(super) extern "win64" fn quad_mask(this: This, mask: u64) {
    with_state(this, |_, s| s.set_quad_mask(mask));
}
pub(super) extern "win64" fn heaps(this: This, count: u32, heaps: *const This) {
    with_state(this, |_, s| s.set_heaps(items(heaps, count)));
}
pub(super) extern "win64" fn compute_table(this: This, slot: u32, handle: u64) {
    let _zone = larp_tracy::zone_fine!("list: table");
    with_state(this, |_, s| s.set_table(true, slot, handle));
}
pub(super) extern "win64" fn graphics_table(this: This, slot: u32, handle: u64) {
    let _zone = larp_tracy::zone_fine!("list: table");
    with_state(this, |_, s| s.set_table(false, slot, handle));
}
pub(super) extern "win64" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
}
pub(super) extern "win64" fn graphics_constant(
    this: This,
    slot: u32,
    value: u32,
    offset: u32,
) {
    with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
}
pub(super) extern "win64" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: constants");
    with_state(this, |_, s| {
        s.set_constants(true, slot, items(values, count), offset)
    });
}
pub(super) extern "win64" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: constants");
    with_state(this, |_, s| {
        s.set_constants(false, slot, items(values, count), offset)
    });
}
/// Root constant buffer, shader resource and unordered access views.
pub(super) extern "win64" fn compute_view(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    #[cfg(feature = "diagnostics")]
    crate::writers::view(true, slot, address, false);
    with_state(this, |_, s| s.set_view(true, slot, address, 0));
}
pub(super) extern "win64" fn graphics_view(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    #[cfg(feature = "diagnostics")]
    crate::writers::view(false, slot, address, false);
    with_state(this, |_, s| s.set_view(false, slot, address, 0));
}
/// The size the engine's setter stored for a root view bound now on
/// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
/// build without the hooks): it goes with the view to the draws that
/// use it. Diagnostics: the bind is counted, and with
/// `LARP_WRITERS=1` its binder noted, apart if the hooks are in and
/// gave no size.
fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
    let size = crate::rootsize::bound(compute, uav, slot, address);
    #[cfg(feature = "diagnostics")]
    {
        let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
        crate::writers::view(compute, slot, address, sizeless);
    }
    size.unwrap_or(0)
}
/// Root shader resource and unordered access views have entries of
/// their own: bound as the views above, with the size the engine has
/// for a shader resource view (`crate::rootsize`).
pub(super) extern "win64" fn compute_srv(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    let size = root_size(true, false, slot, address);
    with_state(this, |_, s| s.set_view(true, slot, address, size));
}
pub(super) extern "win64" fn graphics_srv(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    let size = root_size(false, false, slot, address);
    with_state(this, |_, s| s.set_view(false, slot, address, size));
}
pub(super) extern "win64" fn compute_uav(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    let size = root_size(true, true, slot, address);
    with_state(this, |_, s| s.set_view(true, slot, address, size));
}
pub(super) extern "win64" fn graphics_uav(this: This, slot: u32, address: u64) {
    let _zone = larp_tracy::zone_fine!("list: root view");
    let size = root_size(false, true, slot, address);
    with_state(this, |_, s| s.set_view(false, slot, address, size));
}
pub(super) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    let _zone = larp_tracy::zone_fine!("list: index buffer");
    // SAFETY: the title passes a view or null.
    with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
}
pub(super) extern "win64" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    views: *const VertexView,
) {
    let _zone = larp_tracy::zone_fine!("list: vertex buffers");
    with_state(this, |_, s| {
        if views.is_null() {
            s.clear_vertex_buffers(start, count);
        } else {
            s.set_vertex_buffers(start, items(views, count));
        }
    });
}
/// `(count, handles, one range, depth)`: with one range, the handles
/// follow the first at the render target view size (128 bytes).
pub(super) extern "win64" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    let _zone = larp_tracy::zone_fine!("list: targets");
    // A copy of the handles, on the stack up to the eight targets a
    // list sets at most.
    let mut fixed = [0u64; 8];
    let more: Vec<u64>;
    let handles: &[u64] = if one_range != 0 && !handles.is_null() {
        // SAFETY: the title passes the first handle.
        let first = unsafe { *handles };
        match fixed.get_mut(..count as usize) {
            Some(fixed) => {
                for (i, h) in fixed.iter_mut().enumerate() {
                    *h = first + 128 * i as u64;
                }
                fixed
            }
            None => {
                more = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                &more
            }
        }
    } else {
        let given = items(handles, count);
        match fixed.get_mut(..given.len()) {
            Some(fixed) => {
                fixed.copy_from_slice(given);
                fixed
            }
            None => {
                more = given.to_vec();
                &more
            }
        }
    };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    with_state(this, |list, s| s.set_targets(list, &handles, depth));
}
pub(super) extern "win64" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: draw");
    super::count_draw();
    with_state(this, |list, s| {
        s.draw(list, vertices, instances, first, first_instance)
    });
}
pub(super) extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    let _zone = larp_tracy::zone_fine!("list: dispatch");
    super::count_dispatch();
    with_state(this, |list, s| s.dispatch(list, x, y, z, false));
}
/// `DispatchX`; `threads`: x, y and z count threads.
pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
    super::count_dispatch();
    with_state(this, |list, s| s.dispatch(list, x, y, z, threads));
}
/// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
/// programs take `x` groups only.
pub(super) extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
    super::count_draw();
    if y * z != 1 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)"));
    }
    with_state(this, |list, s| s.dispatch_mesh(list, x));
}
/// `DispatchMeshX(x, flags, indirect arguments, payload)`.
/// shortcut: dispatches whose group count is in GPU memory (indirect)
/// are dropped; make them ExecuteIndirect when the title uses them.
pub(super) extern "win64" fn dispatch_mesh_x(
    this: This,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
    super::count_draw();
    if indirect != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
        return;
    }
    with_state(this, |list, s| s.dispatch_mesh(list, x));
}
pub(super) extern "win64" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: draw");
    super::count_draw();
    with_state(this, |list, s| {
        s.draw_indexed(list, indices, instances, first, base, first_instance)
    });
}
