use super::*;

impl PipelineManager {
    pub fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle> {
        Ok(self.cmd_sigs.insert(
            CmdSigHandle::from_parts,
            CmdSigInfo { kind, byte_stride },
        ))
    }

    pub fn destroy_command_signature(&self, sig: CmdSigHandle) {
        let _ = self.cmd_sigs.remove(sig, cmd_sig_parts);
    }

    pub fn get_command_signature(&self, sig: CmdSigHandle) -> Option<CmdSigInfo> {
        self.cmd_sigs.get(sig, cmd_sig_parts)
    }

    pub(super) fn create_gpl_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<(vk::Pipeline, Vec<Arc<GplLib>>)> {
        let pre_rast_layout = self
            .descriptors
            .create_pre_rast_pipeline_layout(&desc.stage0_schema.static_samplers)?;
        let frag_layout = self
            .descriptors
            .create_frag_pipeline_layout(&desc.ps_schema.static_samplers)?;
        let mut libs = Vec::with_capacity(4);
        if !is_mesh {
            libs.push(self.get_or_create_vi_lib(desc)?);
        }
        libs.push(self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh)?);
        libs.push(self.get_or_create_frag_lib(desc, frag_layout)?);
        libs.push(self.get_or_create_frag_out_lib(desc)?);

        let raw_libs: Vec<vk::Pipeline> = libs.iter().map(|l| l.pipeline).collect();
        let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw_libs);
        let create_info = [vk::GraphicsPipelineCreateInfo::default()
            .flags(desc_create_flags(&self.device))
            .layout(layout)
            .push_next(&mut lib_info)];
        let (_cache_guard, cache) = self.current_cache();
        let vk_pipeline = unsafe {
            self.device
                .raw
                .create_graphics_pipelines(cache, &create_info, None)
                .map_err(|(_, e)| vk_err("fast-link gpl graphics pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty gpl pipeline result".into()))?
        };
        self.cache_dirty.store(true, Ordering::Release);
        Ok((vk_pipeline, libs))
    }

    pub(super) fn get_or_create_vi_lib(&self, desc: &GraphicsPipelineDesc) -> BackendResult<Arc<GplLib>> {
        let key = VertexInputKey {
            elements: desc
                .input_layout
                .iter()
                .map(|e| {
                    (
                        e.format.0,
                        e.input_slot,
                        e.aligned_byte_offset,
                        e.input_slot_class,
                        e.instance_data_step_rate,
                    )
                })
                .collect(),
            topology_type: desc.topology_type,
            strip_cut: desc.strip_cut,
        };
        self.vi_libs.get_or_try_init(key, || {
            let (bindings, attrs, divisors) = build_vertex_input(&desc.input_layout);
            let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
                .vertex_binding_divisors(&divisors);
            let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attrs);
            if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
                vi_state = vi_state.push_next(&mut div_info);
            }
            let strip_cut = desc.strip_cut != IndexStripCut::Disabled;
            let (ia_topo, ia_restart) = resolve_ia_topology(desc.topology_type, strip_cut);
            let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(ia_topo)
                .primitive_restart_enable(ia_restart);
            let dyn_states = [
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
                vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
            ];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags(&self.device))
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create vi gpl library", e))?[0]
            };
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    pub(super) fn get_or_create_pre_rast_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<Arc<GplLib>> {
        let stage0 = if is_mesh {
            desc.ms
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let key = PreRastKey {
            stage0_hash: stage0.hash,
            stage0_subgroup: stage0.required_subgroup_size,
            is_mesh,
            gs_hash: desc.gs.as_ref().map(|g| g.hash),
            rasterizer: rasterizer_key(&desc.rasterizer),
            layout_raw: layout.as_raw(),
        };
        self.pre_rast_libs.get_or_try_init(key, || {
            let (stage0_mod, wg_x) = create_shader_module_with_wg_x(&self.device, stage0)?;
            let gs_mod = match desc.gs.as_ref() {
                Some(gs) => match create_shader_module(&self.device, gs) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        unsafe {
                            self.device.raw.destroy_shader_module(stage0_mod, None);
                        }
                        return Err(e);
                    }
                },
                None => None,
            };

            let mut req_sg0 = stage0.required_subgroup_size.filter(|&s| s > 0).map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s)
            });
            let mut s0 = vk::PipelineShaderStageCreateInfo::default()
                .stage(if is_mesh {
                    vk::ShaderStageFlags::MESH_EXT
                } else {
                    vk::ShaderStageFlags::VERTEX
                })
                .module(stage0_mod)
                .name(c"main");
            if let Some(sg) = req_sg0.as_mut() {
                if is_mesh && wg_x.is_some_and(|lx| lx > 0 && lx % sg.required_subgroup_size == 0) {
                    s0 = s0.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
                s0 = s0.push_next(sg);
            }

            let mut stages = vec![s0];
            if let Some(gm) = gs_mod {
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::GEOMETRY)
                        .module(gm)
                        .name(c"main"),
                );
            }

            let vp_state = vk::PipelineViewportStateCreateInfo::default();
            let mut depth_clip_state =
                vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
                    .depth_clip_enable(desc.rasterizer.depth_clip_enable != 0);
            let mut rast_state = build_rasterizer(&desc.rasterizer, self.device.has_depth_clip);
            if self.device.has_depth_clip {
                rast_state = rast_state.push_next(&mut depth_clip_state);
            }
            let dyn_states = [
                vk::DynamicState::VIEWPORT_WITH_COUNT,
                vk::DynamicState::SCISSOR_WITH_COUNT,
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::DEPTH_BIAS_ENABLE,
                vk::DynamicState::DEPTH_BIAS,
            ];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags(&self.device))
                .stages(&stages)
                .viewport_state(&vp_state)
                .rasterization_state(&rast_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut gpl_info)];

            let res = {
                let _slot = acquire_gfx_compile_slot();
                let (_cache_guard, cache) = self.current_cache();
                unsafe {
                    self.device
                        .raw
                        .create_graphics_pipelines(cache, &create_info, None)
                }
            };
            unsafe {
                self.device.raw.destroy_shader_module(stage0_mod, None);
                if let Some(gm) = gs_mod {
                    self.device.raw.destroy_shader_module(gm, None);
                }
            }
            let created = res.map_err(|(_, e)| vk_err("create pre-rast gpl library", e))?[0];
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    pub(super) fn get_or_create_frag_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
    ) -> BackendResult<Arc<GplLib>> {
        let sample_count = desc.sample_desc.count.max(1);
        let norm_mask = normalize_sample_mask(desc.sample_mask, sample_count);
        let key = FragShaderKey {
            ps_hash: desc.ps.as_ref().map(|p| p.hash),
            ps_subgroup: desc.ps.as_ref().and_then(|p| p.required_subgroup_size),
            dsv_format: desc.dsv_format,
            sample_count,
            sample_mask: norm_mask,
            alpha_to_coverage: desc.blend.alpha_to_coverage_enable != 0,
            layout_raw: layout.as_raw(),
        };
        self.frag_libs.get_or_try_init(key, || {
            let ps_mod = match desc.ps.as_ref() {
                Some(ps) => Some(create_shader_module(&self.device, ps)?),
                None => None,
            };
            let mut req_sg = desc
                .ps
                .as_ref()
                .and_then(|p| p.required_subgroup_size)
                .filter(|&s| s > 0)
                .map(|s| {
                    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                        .required_subgroup_size(s)
                });

            let mut stages = Vec::with_capacity(1);
            if let Some(pm) = ps_mod {
                let mut ps_stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(c"main");
                if let Some(sg) = req_sg.as_mut() {
                    ps_stage = ps_stage.push_next(sg);
                }
                stages.push(ps_stage);
            }

            let ds_state = vk::PipelineDepthStencilStateCreateInfo::default();
            let sample_mask = [norm_mask];
            let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_count_flags(desc.sample_desc.count))
                .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
                .sample_mask(&sample_mask);

            let mut dyn_states = vec![
                vk::DynamicState::STENCIL_REFERENCE,
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
                vk::DynamicState::STENCIL_COMPARE_MASK,
                vk::DynamicState::STENCIL_WRITE_MASK,
            ];
            if self.device.caps.depth_bounds {
                dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
                dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
            }
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

            let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags(&self.device))
                .stages(&stages)
                .depth_stencil_state(&ds_state)
                .multisample_state(&ms_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info)];

            let res = {
                let _slot = acquire_gfx_compile_slot();
                let (_cache_guard, cache) = self.current_cache();
                unsafe {
                    self.device
                        .raw
                        .create_graphics_pipelines(cache, &create_info, None)
                }
            };
            if let Some(pm) = ps_mod {
                unsafe {
                    self.device.raw.destroy_shader_module(pm, None);
                }
            }
            let created = res.map_err(|(_, e)| vk_err("create frag gpl library", e))?[0];
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    pub(super) fn get_or_create_frag_out_lib(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<Arc<GplLib>> {
        let sample_count = desc.sample_desc.count.max(1);
        let norm_mask = normalize_sample_mask(desc.sample_mask, sample_count);
        let key = FragOutputKey {
            rt_formats: desc.rt_formats,
            dsv_format: desc.dsv_format,
            blend: desc.blend,
            sample_count,
            sample_mask: norm_mask,
        };
        self.frag_out_libs.get_or_try_init(key, || {
            let num_rts = (desc.rt_formats.num_render_targets as usize).min(8);
            let color_formats: Vec<vk::Format> = (0..num_rts)
                .map(|i| dxgi_to_vk_format(desc.rt_formats.rt_formats[i], false))
                .collect();
            let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
            let blend_attachments = build_blend_attachments(&desc.blend, num_rts);
            let blend_state = build_color_blend_state(&desc.blend, &blend_attachments);
            let sample_mask = [norm_mask];
            let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_count_flags(desc.sample_desc.count))
                .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
                .sample_mask(&sample_mask);
            let dyn_states = [vk::DynamicState::BLEND_CONSTANTS];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_formats)
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags(&self.device))
                .color_blend_state(&blend_state)
                .multisample_state(&ms_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create frag-out gpl library", e))?[0]
            };
            self.cache_dirty.store(true, Ordering::Release);
            Ok(Arc::new(GplLib {
                device: Arc::clone(&self.device),
                pipeline: created,
            }))
        })
    }

    pub(super) fn create_monolithic_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<vk::Pipeline> {
        let stage0 = if is_mesh {
            desc.ms
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let (stage0_mod, wg_x) = create_shader_module_with_wg_x(&self.device, stage0)?;
        let gs_mod = match desc.gs.as_ref() {
            Some(gs) => match create_shader_module(&self.device, gs) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        self.device.raw.destroy_shader_module(stage0_mod, None);
                    }
                    return Err(e);
                }
            },
            None => None,
        };
        let ps_mod = match desc.ps.as_ref() {
            Some(ps) => match create_shader_module(&self.device, ps) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        self.device.raw.destroy_shader_module(stage0_mod, None);
                        if let Some(gm) = gs_mod {
                            self.device.raw.destroy_shader_module(gm, None);
                        }
                    }
                    return Err(e);
                }
            },
            None => None,
        };

        let mut req_sg0 = stage0.required_subgroup_size.filter(|&s| s > 0).map(|s| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(s)
        });
        let mut req_sg_ps = desc
            .ps
            .as_ref()
            .and_then(|p| p.required_subgroup_size)
            .filter(|&s| s > 0)
            .map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s)
            });

        let mut stages = Vec::with_capacity(3);
        let mut s0 = vk::PipelineShaderStageCreateInfo::default()
            .stage(if is_mesh {
                vk::ShaderStageFlags::MESH_EXT
            } else {
                vk::ShaderStageFlags::VERTEX
            })
            .module(stage0_mod)
            .name(c"main");
        if let Some(sg) = req_sg0.as_mut() {
            if is_mesh && wg_x.is_some_and(|lx| lx > 0 && lx % sg.required_subgroup_size == 0) {
                s0 = s0.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            s0 = s0.push_next(sg);
        }
        stages.push(s0);

        if let Some(gm) = gs_mod {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(c"main"),
            );
        }
        if let Some(pm) = ps_mod {
            let mut ps_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(pm)
                .name(c"main");
            if let Some(sg) = req_sg_ps.as_mut() {
                ps_stage = ps_stage.push_next(sg);
            }
            stages.push(ps_stage);
        }

        let (bindings, attrs, divisors) = build_vertex_input(&desc.input_layout);
        let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&divisors);
        let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
            vi_state = vi_state.push_next(&mut div_info);
        }
        let strip_cut = desc.strip_cut != IndexStripCut::Disabled;
        let (ia_topo, ia_restart) = resolve_ia_topology(desc.topology_type, strip_cut);
        let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(ia_topo)
            .primitive_restart_enable(ia_restart);
        let vp_state = vk::PipelineViewportStateCreateInfo::default();
        let mut depth_clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(desc.rasterizer.depth_clip_enable != 0);
        let mut rast_state = build_rasterizer(&desc.rasterizer, self.device.has_depth_clip);
        if self.device.has_depth_clip {
            rast_state = rast_state.push_next(&mut depth_clip_state);
        }
        let sample_mask = [desc.sample_mask];
        let ms_state = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(sample_count_flags(desc.sample_desc.count))
            .alpha_to_coverage_enable(desc.blend.alpha_to_coverage_enable != 0)
            .sample_mask(&sample_mask);
        let ds_state = build_depth_stencil(&desc.depth_stencil, self.device.caps.depth_bounds);

        let num_rts = (desc.rt_formats.num_render_targets as usize).min(8);
        let color_formats: Vec<vk::Format> = (0..num_rts)
            .map(|i| dxgi_to_vk_format(desc.rt_formats.rt_formats[i], false))
            .collect();
        let (depth_fmt, stencil_fmt) = resolve_dsv_formats(desc.dsv_format);
        let blend_attachments = build_blend_attachments(&desc.blend, num_rts);
        let blend_state = build_color_blend_state(&desc.blend, &blend_attachments);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        if !is_mesh {
            dyn_states.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            dyn_states.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
            dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        if self.device.caps.depth_bounds {
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        }
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(stencil_fmt);

        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(desc_create_flags(&self.device))
            .stages(&stages)
            .viewport_state(&vp_state)
            .rasterization_state(&rast_state)
            .multisample_state(&ms_state)
            .depth_stencil_state(&ds_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        if !is_mesh {
            info = info
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state);
        }

        let res = {
            let _slot = acquire_gfx_compile_slot();
            let (_cache_guard, cache) = self.current_cache();
            unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &[info], None)
            }
        };
        unsafe {
            self.device.raw.destroy_shader_module(stage0_mod, None);
            if let Some(gm) = gs_mod {
                self.device.raw.destroy_shader_module(gm, None);
            }
            if let Some(pm) = ps_mod {
                self.device.raw.destroy_shader_module(pm, None);
            }
        }
        let vk_pipeline = res
            .map_err(|(_, e)| vk_err("create monolithic graphics pipeline", e))?
            .into_iter()
            .next()
            .ok_or_else(|| BackendError::Other("empty graphics pipeline result".into()))?;
        self.cache_dirty.store(true, Ordering::Release);
        Ok(vk_pipeline)
    }
}
