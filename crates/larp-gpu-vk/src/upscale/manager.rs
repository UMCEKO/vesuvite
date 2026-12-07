use super::*;

impl UpscaleManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        swapchain: Arc<SwapchainManager>,
        cmd: Arc<CmdManager>,
    ) -> Self {
        let low_latency = LowLatency2::load(&device);
        let (ngx, ngx_reason) = probe_ngx(&device);
        Self {
            device,
            resources,
            swapchain,
            cmd,
            ngx,
            ngx_reason,
            low_latency,
            upscalers: Mutex::new(SlotTable::new()),
            framegens: Mutex::new(SlotTable::new()),
        }
    }

    pub(super) fn build_ngx_image_resource(
        &self,
        id: ImageId,
        read_write: bool,
    ) -> BackendResult<NgxResourceVk> {
        let entry = self
            .resources
            .get_image(id)
            .ok_or(BackendError::InvalidHandle("image"))?;
        let aspect = if entry.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let image_view = self.resources.get_or_create_image_view(
            id,
            vk::ImageViewType::TYPE_2D,
            entry.vk_format,
            aspect,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        Ok(NgxResourceVk {
            image_view_info: NgxImageViewInfoVk {
                image_view,
                image: entry.image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                format: entry.vk_format,
                width: entry.desc.width as u32,
                height: entry.desc.height,
            },
            res_type: NGX_RESOURCE_VK_TYPE_IMAGEVIEW,
            read_write,
        })
    }

    pub fn upscaler_prepare(&self) -> UpscalerCaps {
        if let Some(ngx) = self.ngx.as_ref() {
            UpscalerCaps {
                dlss: ngx.dlss_available,
                fsr: false,
                reason: if ngx.dlss_available {
                    None
                } else {
                    ngx.dlss_reason.clone()
                },
            }
        } else {
            UpscalerCaps {
                dlss: false,
                fsr: false,
                reason: self.ngx_reason.clone(),
            }
        }
    }

    pub fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self.ngx.as_ref().filter(|n| n.dlss_available) else {
            let reason = self
                .ngx
                .as_ref()
                .and_then(|n| n.dlss_reason.clone())
                .or_else(|| self.ngx_reason.clone())
                .unwrap_or_else(|| "NVIDIA Vulkan NGX DLSS unavailable".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        let quality = perf_quality(desc.render_width as f32 / desc.output_width.max(1) as f32);
        let mut flags = DLSS_MV_LOW_RES;
        if desc.hdr {
            flags |= DLSS_IS_HDR;
        }
        if desc.mv_jittered {
            flags |= DLSS_MV_JITTERED;
        }
        if desc.depth_inverted {
            flags |= DLSS_DEPTH_INVERTED;
        }
        if desc.auto_exposure {
            flags |= DLSS_AUTO_EXPOSURE;
        }

        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", desc.render_width);
        map.set_u32(c"Height", desc.render_height);
        map.set_u32(c"OutWidth", desc.output_width);
        map.set_u32(c"OutHeight", desc.output_height);
        map.set_i32(c"PerfQualityValue", quality);
        map.set_i32(c"DLSS.Feature.Create.Flags", flags);
        map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        for hint in [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ] {
            map.set_u32(hint, desc.preset);
        }

        let mut handle = std::ptr::null_mut();
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_SUPER_SAMPLING, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(SuperSampling) failed ({create_res:#x})"),
            });
        }

        let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(UpscalerState { handle, params });
        Ok(UpscalerHandle::from_parts(index, generation))
    }

    pub fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self.ngx.as_ref().filter(|n| n.dlss_available) else {
            return Err(BackendError::Unsupported(
                "NVIDIA Vulkan NGX DLSS unavailable".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let color_res = self.build_ngx_image_resource(eval.color, false)?;
        let output_res = self.build_ngx_image_resource(eval.output, true)?;
        let depth_res = self.build_ngx_image_resource(eval.depth, false)?;
        let mv_res = self.build_ngx_image_resource(eval.motion_vectors, false)?;
        let exposure_res = match eval.exposure {
            Some(img) => Some(self.build_ngx_image_resource(img, false)?),
            None => None,
        };

        let table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let state = table
            .get(handle.index(), handle.generation())
            .ok_or(BackendError::InvalidHandle("upscaler"))?;
        let feat_handle = state.handle;
        let feat_params = state.params;
        drop(table);

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        map.set_ptr(c"Color", (&raw const color_res).cast());
        map.set_ptr(c"Output", (&raw const output_res).cast());
        map.set_ptr(c"Depth", (&raw const depth_res).cast());
        map.set_ptr(c"MotionVectors", (&raw const mv_res).cast());
        map.set_ptr(
            c"ExposureTexture",
            exposure_res
                .as_ref()
                .map_or(std::ptr::null(), |r| (r as *const NgxResourceVk).cast()),
        );
        map.set_f32(c"Jitter.Offset.X", eval.jitter[0]);
        map.set_f32(c"Jitter.Offset.Y", eval.jitter[1]);
        map.set_f32(
            c"MV.Scale.X",
            if eval.mv_scale[0] == 0.0 {
                1.0
            } else {
                eval.mv_scale[0]
            },
        );
        map.set_f32(
            c"MV.Scale.Y",
            if eval.mv_scale[1] == 0.0 {
                1.0
            } else {
                eval.mv_scale[1]
            },
        );
        map.set_i32(c"Reset", i32::from(eval.reset));
        map.set_f32(c"Sharpness", eval.sharpness);
        map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", eval.render_size[0]);
        map.set_u32(
            c"DLSS.Render.Subrect.Dimensions.Height",
            eval.render_size[1],
        );
        map.set_f32(
            c"DLSS.Pre.Exposure",
            if eval.pre_exposure == 0.0 {
                1.0
            } else {
                eval.pre_exposure
            },
        );
        map.set_f32(c"DLSS.Exposure.Scale", 1.0);

        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(SuperSampling) failed ({eval_res:#x})"),
            });
        }
        Ok(())
    }

    pub fn upscaler_destroy(&self, handle: UpscalerHandle) {
        let removed = {
            let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        if let (Some(state), Some(ngx)) = (removed, self.ngx.as_ref()) {
            let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (ngx.release)(state.handle);
                let _ = (ngx.destroy)(state.params);
            }
        }
    }

    pub fn framegen_caps(&self) -> FrameGenCaps {
        if let Some(ngx) = self.ngx.as_ref() {
            if ngx.dlss_fg_available && self.device.has_optical_flow {
                return FrameGenCaps {
                    dlss_max_generated: ngx.dlss_fg_max_generated,
                    fsr_supported: false,
                    reason: None,
                };
            }
            return FrameGenCaps {
                dlss_max_generated: 0,
                fsr_supported: false,
                reason: ngx
                    .dlss_fg_reason
                    .clone()
                    .or_else(|| Some("DLSS Frame Generation unavailable".into())),
            };
        }
        FrameGenCaps {
            dlss_max_generated: 0,
            fsr_supported: false,
            reason: Some(
                self.ngx_reason
                    .clone()
                    .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into()),
            ),
        }
    }

    pub fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self
            .ngx
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            let reason = self
                .ngx
                .as_ref()
                .and_then(|n| n.dlss_fg_reason.clone())
                .or_else(|| self.ngx_reason.clone())
                .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters(FG) failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        let vk_fmt = dxgi_to_vk_format(desc.color_format, false);
        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"DLSSG.BackbufferFormat", vk_fmt.as_raw() as u32);
        map.set_u32(c"DLSSG.InternalWidth", desc.width);
        map.set_u32(c"DLSSG.InternalHeight", desc.height);
        map.set_u32(c"DLSSG.DynamicResolution", 0);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);

        let mut handle = std::ptr::null_mut();
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(FrameGeneration) failed ({create_res:#x})"),
            });
        }

        let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(FrameGenState {
            handle,
            params,
            desc: *desc,
        });
        Ok(FrameGenHandle::from_parts(index, generation))
    }

    pub fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()> {
        self.cmd.end_rendering_and_invalidate(cmd);
        let Some(ngx) = self
            .ngx
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            return Err(BackendError::Unsupported(
                "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let back_res = self.build_ngx_image_resource(eval.backbuffer, false)?;
        let depth_res = self.build_ngx_image_resource(eval.depth, false)?;
        let mv_res = self.build_ngx_image_resource(eval.motion_vectors, false)?;
        let out_res = self.build_ngx_image_resource(eval.output, true)?;

        let table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let state = table
            .get(handle.index(), handle.generation())
            .ok_or(BackendError::InvalidHandle("framegen"))?;
        let feat_handle = state.handle;
        let feat_params = state.params;
        let desc = state.desc;
        drop(table);

        let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        let w = eval.width.max(1) as f32;
        let h = eval.height.max(1) as f32;
        map.set_ptr(c"DLSSG.Backbuffer", (&raw const back_res).cast());
        map.set_ptr(c"DLSSG.MVecs", (&raw const mv_res).cast());
        map.set_ptr(c"DLSSG.Depth", (&raw const depth_res).cast());
        map.set_ptr(c"DLSSG.HUDLess", std::ptr::null());
        map.set_ptr(c"DLSSG.UI", std::ptr::null());
        map.set_ptr(c"DLSSG.UIAlpha", std::ptr::null());
        map.set_ptr(c"DLSSG.BidirectionalDistortionField", std::ptr::null());
        map.set_ptr(c"DLSSG.OutputInterpolated", (&raw const out_res).cast());
        map.set_ptr(c"DLSSG.OutputReal", std::ptr::null());
        map.set_ptr(c"DLSSG.OutputDisableInterpolation", std::ptr::null());
        map.set_u32(c"DLSSG.MultiFrameCount", desc.max_generated.max(1));
        map.set_u32(c"DLSSG.MultiFrameIndex", 1);
        map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * eval.jitter[0] / w);
        map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * eval.jitter[1] / h);
        map.set_f32(c"DLSSG.MvecScaleX", eval.mv_scale[0]);
        map.set_f32(c"DLSSG.MvecScaleY", eval.mv_scale[1]);
        map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
        map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
        map.set_f32(c"DLSSG.CameraPosX", eval.camera_pos[0]);
        map.set_f32(c"DLSSG.CameraPosY", eval.camera_pos[1]);
        map.set_f32(c"DLSSG.CameraPosZ", eval.camera_pos[2]);
        map.set_f32(c"DLSSG.CameraUpX", eval.camera_up[0]);
        map.set_f32(c"DLSSG.CameraUpY", eval.camera_up[1]);
        map.set_f32(c"DLSSG.CameraUpZ", eval.camera_up[2]);
        map.set_f32(c"DLSSG.CameraRightX", eval.camera_right[0]);
        map.set_f32(c"DLSSG.CameraRightY", eval.camera_right[1]);
        map.set_f32(c"DLSSG.CameraRightZ", eval.camera_right[2]);
        map.set_f32(c"DLSSG.CameraFwdX", eval.camera_fwd[0]);
        map.set_f32(c"DLSSG.CameraFwdY", eval.camera_fwd[1]);
        map.set_f32(c"DLSSG.CameraFwdZ", eval.camera_fwd[2]);
        map.set_f32(c"DLSSG.CameraNear", eval.camera_near);
        map.set_f32(c"DLSSG.CameraFar", eval.camera_far);
        map.set_f32(c"DLSSG.CameraFOV", eval.camera_fov);
        map.set_f32(c"DLSSG.CameraAspectRatio", w / h);
        map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(desc.hdr));
        map.set_u32(c"DLSSG.DepthInverted", u32::from(desc.depth_inverted));
        map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
        map.set_u32(c"DLSSG.Reset", u32::from(eval.reset));
        map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
        map.set_u32(c"DLSSG.OrthoProjection", 0);
        map.set_u32(c"DLSSG.MvecDilated", 0);
        map.set_u32(c"DLSSG.MvecJittered", 0);
        map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
        map.set_u32(c"DLSSG.MVecsSubrectBaseX", 0);
        map.set_u32(c"DLSSG.MVecsSubrectBaseY", 0);
        map.set_u32(c"DLSSG.MVecsSubrectWidth", eval.width);
        map.set_u32(c"DLSSG.MVecsSubrectHeight", eval.height);
        map.set_u32(c"DLSSG.DepthSubrectBaseX", 0);
        map.set_u32(c"DLSSG.DepthSubrectBaseY", 0);
        map.set_u32(c"DLSSG.DepthSubrectWidth", eval.width);
        map.set_u32(c"DLSSG.DepthSubrectHeight", eval.height);

        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(FrameGeneration) failed ({eval_res:#x})"),
            });
        }
        Ok(())
    }

    pub fn framegen_destroy(&self, handle: FrameGenHandle) {
        let removed = {
            let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        if let (Some(state), Some(ngx)) = (removed, self.ngx.as_ref()) {
            let _guard = ngx.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = (ngx.release)(state.handle);
                let _ = (ngx.destroy)(state.params);
            }
        }
    }

    pub fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(low_latency)
            .low_latency_boost(boost)
            .minimum_interval_us(min_interval_us);
        let res = unsafe { (ll.set_sleep_mode)(self.device.raw.handle(), vk_sc, &info) };
        res == vk::Result::SUCCESS
    }

    pub fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let value = ll.sleep_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(ll.sleep_sem)
            .value(value);
        let res = unsafe { (ll.sleep)(self.device.raw.handle(), vk_sc, &info) };
        if res != vk::Result::SUCCESS {
            return false;
        }
        let sems = [ll.sleep_sem];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.raw.wait_semaphores(&wait_info, u64::MAX) }.is_ok()
    }

    pub fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let marker = match kind {
            LatencyMarkerKind::SimulationStart => vk::LatencyMarkerNV::SIMULATION_START,
            LatencyMarkerKind::SimulationEnd => vk::LatencyMarkerNV::SIMULATION_END,
            LatencyMarkerKind::SubmitStart => vk::LatencyMarkerNV::RENDERSUBMIT_START,
            LatencyMarkerKind::SubmitEnd => vk::LatencyMarkerNV::RENDERSUBMIT_END,
            LatencyMarkerKind::PresentStart => vk::LatencyMarkerNV::PRESENT_START,
            LatencyMarkerKind::PresentEnd => vk::LatencyMarkerNV::PRESENT_END,
        };
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(frame_id)
            .marker(marker);
        unsafe { (ll.set_marker)(self.device.raw.handle(), vk_sc, &info) };
        true
    }
}
