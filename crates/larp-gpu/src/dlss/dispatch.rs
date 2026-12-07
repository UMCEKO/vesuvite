#[allow(unused_imports)]
use super::*;

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "win64" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    let mut jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    #[cfg(windows)]
    let negate_jitter = ctx.fsr.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter);
    #[cfg(target_os = "linux")]
    let negate_jitter = ctx.fsr.is_none() && BACKEND_NEGATE_JITTER.load(Relaxed);
    if negate_jitter {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() { "FSR" } else { "DLSS" },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    #[cfg(windows)]
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    #[cfg(target_os = "linux")]
    let Some(backend) = crate::backend::backend().filter(|_| BACKEND_READY.load(Relaxed)) else {
        return FFX_ERROR;
    };
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let mut code = FFX_ERROR;
    let mut ran = false;
    let (title_depth, title_vectors) = (depth, vectors);
    #[cfg(windows)]
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (input(list, color), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        let raw = list.list.as_raw();
        let wanted_render = [ctx.max_render[0].max(render[0]), ctx.max_render[1].max(render[1])];
        let mut made_here = false;
        let (feature, old) = {
            let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
            let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
            let fits = slot.as_ref().is_some_and(|f| {
                f.output == upscale
                    && render[0] <= f.render[0]
                    && render[1] <= f.render[1]
                    && (f.auto_exposure || !auto_exposure)
            });
            let asked = (wanted_render, upscale, auto_exposure);
            let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
            if fits {
                (slot.clone(), None)
            } else if *refused == Some(asked) {
                (None, slot.take())
            } else {
                made_here = true;
                crate::cardzones::own(list, CARD_UPSCALING);
                let made = {
                    let _held = lock();
                    make_feature(ngx, ctx, raw, wanted_render, upscale, auto_exposure)
                };
                *refused = made.is_none().then_some(asked);
                let feature = made.map(Arc::new);
                let old = std::mem::replace(&mut *slot, feature.clone());
                (feature, old)
            }
        };
        drop(old);
        let Some(feature) = feature else {
            if made_here {
                state.after_foreign(list);
                crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            }
            return;
        };
        crate::cardzones::own(list, "layer: upscaler (DLSS)");
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        crate::cardzones::own(list, CARD_UPSCALING);
        let (result, reset) = {
            let _held = lock();
            if feature.history.skipped(dispatch) && !reset {
                // Said for the first few: a release build counts resets nowhere else.
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 3 {
                    tracing::info!(
                        dispatch,
                        "DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                    );
                }
            }
            let reset = feature.history.needs_reset(dispatch, reset);
            map.set_resource(c"Color", color);
            map.set_resource(c"Output", out);
            map.set_resource(c"Depth", depth);
            map.set_resource(c"MotionVectors", vectors);
            map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
            map.set_f32(c"Jitter.Offset.X", jitter[0]);
            map.set_f32(c"Jitter.Offset.Y", jitter[1]);
            map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
            map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
            map.set_i32(c"Reset", i32::from(reset));
            map.set_f32(c"Sharpness", 0.0);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
            map.set_f32(c"DLSS.Pre.Exposure", if pre_exposure == 0.0 { 1.0 } else { pre_exposure });
            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
            map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
            // SAFETY: an open host list, a live feature and its map.
            let result = unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) };
            feature.history.evaluated(dispatch, result);
            (result, reset)
        };
        state.after_foreign(list);
        list.hold(Box::new(feature));
        if succeeded(result) {
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            code = FFX_OK;
            crate::sharpen::record(list, state, out, ctx.flags & FFX_HDR != 0);
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        } else {
            once_failed("evaluating", result);
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    #[cfg(target_os = "linux")]
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (
            input_image(list, color),
            input_image(list, depth),
            input_image(list, vectors),
            output_image(list, out),
        );
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            return;
        };
        let exposure = input_image(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        let wanted_render = [ctx.max_render[0].max(render[0]), ctx.max_render[1].max(render[1])];
        let mut made_here = false;
        let (feature, old) = {
            let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
            let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
            let fits = slot.as_ref().is_some_and(|f| {
                f.output == upscale
                    && render[0] <= f.render[0]
                    && render[1] <= f.render[1]
                    && (f.auto_exposure || !auto_exposure)
            });
            let asked = (wanted_render, upscale, auto_exposure);
            let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
            if fits {
                (slot.clone(), None)
            } else if *refused == Some(asked) {
                (None, slot.take())
            } else {
                made_here = true;
                let create_desc = larp_gpu_abi::UpscalerCreateDesc {
                    render_width: wanted_render[0],
                    render_height: wanted_render[1],
                    output_width: upscale[0],
                    output_height: upscale[1],
                    hdr: ctx.flags & FFX_HDR != 0,
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    auto_exposure,
                    mv_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    preset: preset(),
                };
                let made = match backend.upscaler_create(list.list, &create_desc) {
                    Ok(handle) => {
                        CREATED.fetch_add(1, Relaxed);
                        Some(Feature { handle, history: History::default(), render: wanted_render, output: upscale, auto_exposure })
                    }
                    Err(_) => {
                        once_failed("creating the feature", FFX_ERROR);
                        None
                    }
                };
                *refused = made.is_none().then_some(asked);
                let feature = made.map(Arc::new);
                let old = std::mem::replace(&mut *slot, feature.clone());
                (feature, old)
            }
        };
        drop(old);
        let Some(feature) = feature else {
            if made_here {
                state.after_foreign(list);
            }
            return;
        };
        if feature.history.skipped(dispatch) && !reset {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 3 {
                tracing::info!(
                    dispatch,
                    "DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                );
            }
        }
        let reset = feature.history.needs_reset(dispatch, reset);
        let eval_desc = larp_gpu_abi::UpscalerEvalDesc {
            color,
            depth,
            motion_vectors: vectors,
            output: out,
            exposure,
            render_size: render,
            jitter,
            mv_scale: [if scale[0] == 0.0 { 1.0 } else { scale[0] }, if scale[1] == 0.0 { 1.0 } else { scale[1] }],
            reset,
            sharpness: 0.0,
            pre_exposure: if pre_exposure == 0.0 { 1.0 } else { pre_exposure },
        };
        let eval_res = backend.upscaler_evaluate(list.list, feature.handle, &eval_desc);
        feature.history.evaluated(dispatch, if eval_res.is_ok() { 1 } else { 0xBAD0_0000 });
        state.after_foreign(list);
        list.hold(Box::new(feature));
        if eval_res.is_ok() {
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            code = FFX_OK;
            crate::sharpen::record(list.list, out, ctx.flags & FFX_HDR != 0);
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        } else {
            once_failed("evaluating", FFX_ERROR);
        }
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    code
}
