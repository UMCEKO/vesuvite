#[allow(unused_imports)]
use super::*;

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
#[cfg(windows)]
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    /// Whether the camera came from the title's viewport record (else a
    /// projection of the dispatch's planes and field of view, the camera's
    /// motion left to the motion vectors, as Darner does).
    pub camera: bool,
    pub(super) view: View,
    pub(super) earlier: View,
    pub(super) jitter: [f32; 2],
    pub(super) vectors_scale: [f32; 2],
    pub(super) reset: bool,
    pub(super) depth_inverted: bool,
    pub(super) vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The view of the last frame given to Streamline, and whether it was the
/// title's camera.
#[cfg(windows)]
pub(super) static SL_EARLIER: Mutex<Option<(View, bool)>> = Mutex::new(None);

#[cfg(windows)]
impl View {
    /// No camera record: the camera at the origin looking down its negative
    /// third axis, with the dispatch's planes, field of view and the render
    /// size's aspect.
    pub(super) fn projection_only(inputs: &Inputs) -> Option<View> {
        let (near, far) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let fov = f64::from(inputs.fov);
        let aspect = f64::from(inputs.render[0].max(1)) / f64::from(inputs.render[1].max(1));
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1) {
            return None;
        }
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View {
            to_world: identity,
            from_world: identity,
            to_clip,
            from_clip,
            near: near as f32,
            far: far as f32,
            fov: fov as f32,
            aspect: aspect as f32,
        })
    }
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation; `None` without one or without a usable
/// camera.
#[cfg(windows)]
pub(crate) fn for_streamline() -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    let recorded = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs));
    let camera = recorded.is_some();
    let Some(view) = recorded.or_else(|| View::projection_only(&inputs)) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        *held(&SL_EARLIER) = None;
        return None;
    };
    let mut earlier_slot = held(&SL_EARLIER);
    // A change between the title's camera and none starts anew.
    let earlier = earlier_slot.filter(|(_, was)| *was == camera).map(|(v, _)| v);
    *earlier_slot = Some((view, camera));
    drop(earlier_slot);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        camera,
        view,
        earlier: earlier.unwrap_or(view),
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || earlier.is_none(),
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

#[cfg(windows)]
impl ForStreamline {
    /// Streamline's common constants of the frame. As Darner gives them
    /// (which shows generated frames under Proton): the jitter in render
    /// pixels as the title's upscaler takes it, and the motion vector scale
    /// to normalised screen space (FidelityFX's scale over the vectors'
    /// size).
    pub(crate) fn constants(&self) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let [right, up, forward, at] = self.view.axes();
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: single(&self.view.to_clip),
            clip_to_camera_view: single(&self.view.from_clip),
            clip_to_lens_clip: identity,
            clip_to_prev_clip: single(&self.view.clip_to_clip_of(&self.earlier)),
            prev_clip_to_clip: single(&self.earlier.clip_to_clip_of(&self.view)),
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i].max(1) as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: self.view.near,
            camera_far: self.view.far,
            camera_fov: self.view.fov,
            camera_aspect_ratio: self.view.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}
