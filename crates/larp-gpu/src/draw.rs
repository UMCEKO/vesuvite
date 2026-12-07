//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}

pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

#[cfg(windows)]
mod win;

#[cfg(windows)]
pub(crate) use win::{
    HEAP_BUFFER_MICROS, HEAP_BUFFER_PASSES, HEAP_PASS_VIEWS, HEAP_PASS_WHY,
    State, blend_factor, depth_bounds, dispatched, drawn, dropped_now, forget_heap,
    scissors, stencil_ref, take_dropped, viewports,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) use win::{
    HEAP_SWEEP_FOUND, HEAP_VIEWS_ELSEWHERE, input_report, quad_variant_made,
    quad_variant_translated, take_frame, window_report,
};

#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "linux")]
pub(crate) use linux::{
    HEAP_BUFFER_MICROS, HEAP_BUFFER_PASSES, HEAP_PASS_VIEWS, HEAP_PASS_WHY, HEAP_SWEEP_FOUND, HEAP_VIEWS_ELSEWHERE,
    State, blend_factor, depth_bounds, dispatched, drawn, dropped_now, forget_heap, log_dump_cpu_stats,
    quad_variant_made, quad_variant_translated, reset_dump_cpu_stats, scissors, stencil_ref, take_dropped, take_frame,
    viewports,
};
#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) use linux::{input_report, window_report};
