#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn prepare_graphics(&mut self, list: &HostList, indexed: bool) -> bool {
        let Some(backend) = crate::backend::backend() else { return false };
        if self.pipeline == 0 || crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.rects && self.topology != RECTANGLES {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(topology = self.topology, "rectangle pipeline: drawn with another topology");
            });
        } else if self.topology == RECTANGLES && !p.rects {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(pipeline = %p.name, "rectangle list draw without rectangle geometry stage");
            });
        }
        let bits = self.quad_bits(p.samples);
        let p = if bits != 0xf {
            match crate::pipeline::quad_pipeline(self.pipeline as This) {
                Some(v) if v.rects == p.rects && v.mesh == p.mesh => v,
                _ => p,
            }
        } else {
            p
        };
        if !self.bind(list, p, false) {
            return false;
        }
        let list_id = list.id();
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        let opened = crate::bufobj::opened();
        let input_key = (list_id, seq, frame, opened);
        if !self.vertex_buffers.is_empty() {
            if self.vb_bound == Some(input_key) {
                for s in &self.vb_shadows {
                    s.used_again();
                }
            } else {
                self.vb_bound = None;
                self.vb_shadows.clear();
                let mut views = std::mem::take(&mut self.scratch_vb_views);
                views.clear();
                let mut whole = true;
                for i in 0..self.vertex_buffers.len() {
                    if let Some(vb) = self.vertex_buffers[i] {
                        let va = if self.in_upload_block(vb.address) {
                            match self.upload_view(list, vb.address) {
                                Some((gpu, _)) => gpu,
                                None => {
                                    whole = false;
                                    0
                                }
                            }
                        } else if let Some(s) = self.memo.find(vb.address, u64::from(vb.size)) {
                            s.refresh(list, vb.address, u64::from(vb.size), Ask::sized(Who::Vertex, u64::from(vb.size)));
                            let gpu = s.gpu(vb.address);
                            if !s.fed() {
                                self.vb_shadows.push(std::sync::Arc::clone(s));
                            }
                            gpu
                        } else {
                            whole = false;
                            0
                        };
                        views.push(VertexBufferView {
                            buffer_location: va,
                            size_in_bytes: vb.size,
                            stride_in_bytes: vb.stride,
                        });
                    } else {
                        views.push(VertexBufferView::default());
                    }
                }
                backend.cmd_set_vertex_buffers(list.list, 0, &views);
                self.scratch_vb_views = views;
                if whole {
                    self.vb_bound = Some(input_key);
                }
            }
        }
        if indexed {
            if self.ib_bound == Some(input_key) {
                if let Some(s) = &self.ib_shadow {
                    s.used_again();
                }
            } else {
                self.ib_bound = None;
                self.ib_shadow = None;
                let Some(ib) = self.index_buffer else {
                    return false;
                };
                let va = if self.in_upload_block(ib.address) {
                    let Some((gpu, _)) = self.upload_view(list, ib.address) else {
                        return false;
                    };
                    gpu
                } else {
                    let Some(s) = self.memo.find(ib.address, u64::from(ib.size)) else {
                        return false;
                    };
                    s.refresh(list, ib.address, u64::from(ib.size), Ask::sized(Who::Index, u64::from(ib.size)));
                    let gpu = s.gpu(ib.address);
                    if !s.fed() {
                        self.ib_shadow = Some(std::sync::Arc::clone(s));
                    }
                    gpu
                };
                let view = IndexBufferView {
                    buffer_location: va,
                    size_in_bytes: ib.size,
                    format: DxgiFormat(ib.format),
                };
                backend.cmd_set_index_buffer(list.list, Some(view));
                self.ib_bound = Some(input_key);
            }
        }
        self.targets_used(list);
        true
    }

    pub(super) fn trace_pass(
        &self,
        backend: &dyn larp_gpu_abi::HostBackend,
        kind: &str,
        p: &HostPipeline,
        compute: bool,
        work: String,
    ) {
        let stages: Vec<String> = p
            .stages
            .iter()
            .map(|s| format!("{}:{}:{}", s.shader.stage, s.shader.hash, u8::from(s.translated().replaced)))
            .collect();
        let (rtvs, dsv) = if compute {
            (String::new(), "none".to_string())
        } else {
            let mut rtv_parts = Vec::new();
            for &h in &self.targets {
                if let Some((img, rtv)) = crate::descriptor::host_rtv(h) {
                    let desc = backend.image_desc(img);
                    let fmt = if rtv.format.0 != 0 { rtv.format.0 } else { desc.format.0 };
                    rtv_parts.push(format!("{}:{}:{}x{}", img.index(), fmt, desc.width, desc.height));
                }
            }
            let dsv_str = if self.depth != 0 {
                crate::descriptor::dsv_record(self.depth)
                    .and_then(|r| crate::resource::host_resource(r.resource))
                    .map_or_else(|| "none".to_string(), |img| img.index().to_string())
            } else {
                "none".to_string()
            };
            (rtv_parts.join(","), dsv_str)
        };
        crate::capture::record_pass(format!(
            "kind={kind} name={} stages=[{}] work={work} rtvs=[{rtvs}] dsv={dsv}",
            p.name,
            stages.join(",")
        ));
    }

    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if list.queries().open() {
            crate::query::drawn(list, ran, || format!("pipeline {:#x}", self.pipeline));
        }
    }
}
