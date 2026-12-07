#[allow(unused_imports)]
use super::*;

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
#[cfg(windows)]
pub(super) struct Presenting {
    pub(super) swap_chain: IDXGISwapChain3,
    pub(super) window: ([u32; 2], DXGI_FORMAT),
    pub(super) fence: ID3D12Fence,
    pub(super) sent: u64,
    pub(super) lists: Vec<OwnList>,
    pub(super) pictures: Option<Arc<Pictures>>,
    pub(super) feature: Option<Arc<Feature>>,
    pub(super) refused: Option<Made>,
    pub(super) retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    pub(super) waiting: VecDeque<(Instant, Shown)>,
    pub(super) last: Option<Instant>,
    pub(super) interval: Duration,
    pub(super) earlier: Option<View>,
    pub(super) anew: bool,
    pub(super) step: Duration,
    pub(super) failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: our fence's value behind it, and the title's present.
    /// The pictures that wait are shown at their steps from when it is made
    /// ([`pacer`]), not from the present: it is shown the moment it is made,
    /// a generation's time after the present, and the title's own picture,
    /// ready long before its time, would otherwise follow it by that much
    /// less than a step (short and long steps in turn).
    pub(super) anchor: Option<(u64, Instant)>,
}

#[cfg(target_os = "linux")]
pub(super) struct Presenting {
    pub(super) swap_chain: larp_gpu_abi::SwapchainHandle,
    pub(super) window: ([u32; 2], larp_gpu_abi::DxgiFormat),
    pub(super) fence: larp_gpu_abi::FenceHandle,
    pub(super) sent: u64,
    pub(super) frame_index: u64,
    pub(super) lists: Vec<OwnList>,
    pub(super) pictures: Option<Arc<Pictures>>,
    pub(super) feature: Option<Arc<Feature>>,
    pub(super) refused: Option<Made>,
    pub(super) retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    pub(super) waiting: VecDeque<(Instant, Shown)>,
    pub(super) last: Option<Instant>,
    pub(super) interval: Duration,
    pub(super) earlier: Option<View>,
    pub(super) anew: bool,
    pub(super) step: Duration,
    pub(super) failures: u32,
    pub(super) anchor: Option<(u64, Instant)>,
}

#[cfg(target_os = "linux")]
impl Drop for Presenting {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_fence(self.fence);
        }
    }
}

unsafe impl Send for Presenting {}
#[cfg(windows)]
unsafe impl Send for NgxFeature {}
#[cfg(windows)]
unsafe impl Sync for NgxFeature {}

pub(super) static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

pub(super) static WAITING: Condvar = Condvar::new();

#[cfg(windows)]
impl Presenting {
    pub(super) fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            pictures: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
        })
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    pub(super) fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        self.retiring.retain(|(value, _)| *value > finished);
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0 })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()?;
                host.run_own(&own.list, &self.fence, self.sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                false
            }
        }
    }

    /// Keeps `thing` until the list of ours run last has finished.
    pub(super) fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented.
    pub(super) fn show(&mut self, host: &Host, shown: Shown) {
        let Some(pictures) = self.pictures.clone() else { return };
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let ran = self.run(host, |list| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        if ran {
            self.present();
        }
    }

    pub(super) fn present(&self) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        // SAFETY: our swap chain, whose current buffer a list on the queue writes.
        crate::host::presented(unsafe { self.swap_chain.Present(0, crate::host::present_flags()) });
        PRESENTED.fetch_add(1, Relaxed);
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture is shown now.
    pub(super) fn catch_up(&mut self, host: &Host) {
        self.anchor = None;
        let waiting = std::mem::take(&mut self.waiting);
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept);
                }
            }
        }
    }

    /// Waits until every list of ours has run (bounded: a removed device
    /// never signals).
    pub(super) fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence.
        while unsafe { self.fence.GetCompletedValue() } < self.sent && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    pub(super) fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) =
            self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

#[cfg(target_os = "linux")]
impl Presenting {
    pub(super) fn new(swap_chain: larp_gpu_abi::SwapchainHandle, window: ([u32; 2], larp_gpu_abi::DxgiFormat)) -> Option<Presenting> {
        let fence = crate::backend::backend()?.create_fence(0).ok()?;
        Some(Presenting {
            swap_chain,
            window,
            fence,
            sent: 0,
            frame_index: 0,
            lists: Vec::new(),
            pictures: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
        })
    }

    pub(super) fn run(&mut self, record: impl FnOnce(larp_gpu_abi::CmdListHandle)) -> bool {
        let Some(backend) = crate::backend::backend() else { return false };
        let finished = backend.fence_completed_value(self.fence);
        self.retiring.retain(|(value, _)| *value > finished);
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => match backend.create_cmd_list(larp_gpu_abi::QueueKind::Graphics, false) {
                Ok(list) => {
                    self.lists.push(OwnList { list, sent: 0 });
                    self.lists.len() - 1
                }
                Err(e) => {
                    tracing::warn!(error = %e, "frame generation: no host cmd list");
                    return false;
                }
            },
        };
        let own = &mut self.lists[index];
        if backend.open_cmd_list(own.list).is_err() {
            return false;
        }
        record(own.list);
        if backend.close_cmd_list(own.list).is_err() {
            return false;
        }
        match backend.queue_submit(
            larp_gpu_abi::QueueKind::Graphics,
            &[own.list],
            &[],
            &[(self.fence, self.sent + 1)],
        ) {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: submit failed");
                false
            }
        }
    }

    pub(super) fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    pub(super) fn show(&mut self, host: &Host, shown: Shown) {
        let Some(backend) = crate::backend::backend() else { return };
        let Some(pictures) = self.pictures.clone() else { return };
        let source = match shown {
            Shown::Kept => pictures.kept,
            Shown::Generated(i) => pictures.generated[i],
        };
        let Ok((image_index, back)) = backend.swapchain_acquire_next(self.swap_chain) else {
            return;
        };
        let (size, format) = self.window;
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        let mut panel = None;
        let ran = self.run(|cmd| {
            let mut state = STATE_PRESENT;
            let to = |state: &mut u32, next: u32| {
                if *state != next {
                    backend.cmd_legacy_barriers(
                        cmd,
                        &[larp_gpu_abi::LegacyBarrier::ImageTransition {
                            image: back,
                            subresource: u32::MAX,
                            before: *state,
                            after: next,
                        }],
                    );
                    *state = next;
                }
            };
            if whole {
                to(&mut state, STATE_COPY_DEST);
                backend.cmd_copy_image_whole(cmd, back, source);
            }
            if !whole || !pictures.over.is_empty() {
                to(&mut state, STATE_RENDER_TARGET);
                if !whole {
                    crate::planes::record(cmd, back, size, format, source, larp_gpu_abi::DxgiFormat(pictures.made_for.2), false);
                }
                for &(plane, viewed) in &pictures.over {
                    crate::planes::record(cmd, back, size, format, plane, viewed, true);
                }
            }
            if crate::overlay::shown() {
                to(&mut state, STATE_COPY_DEST);
                panel = crate::overlay::record(cmd, back, format, size[0], size[1]);
            }
            to(&mut state, STATE_PRESENT);
        });
        if let Some(panel) = panel {
            self.retire(Box::new(panel));
        }
        if ran {
            let _zone = larp_tracy::zone!("frame generation: swap chain Present");
            let _ = backend.swapchain_present(self.swap_chain, image_index, true, self.frame_index);
            PRESENTED.fetch_add(1, Relaxed);
        }
    }

    pub(super) fn catch_up(&mut self, host: &Host) {
        self.anchor = None;
        let waiting = std::mem::take(&mut self.waiting);
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept);
                }
            }
        }
    }

    pub(super) fn wait(&self) {
        if let Some(backend) = crate::backend::backend() {
            let _ = backend.fence_wait_cpu(self.fence, self.sent, 2_000_000_000);
        }
    }

    pub(super) fn pictures_for(
        &mut self,
        size: [u32; 2],
        format: larp_gpu_abi::DxgiFormat,
        count: usize,
        over: &[Over],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let mut over_descs = Vec::with_capacity(over.len());
        let mut over_for = Vec::with_capacity(over.len());
        for plane in over {
            let (d, k) = describe_image(plane.0.image)?;
            over_descs.push(d);
            over_for.push(k);
        }
        if let Some(p) =
            self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = larp_gpu_abi::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(size[0]),
            height: size[1],
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: larp_gpu_abi::SampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0x4,
        };
        let kept = make_image(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| make_image(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.alignment = 0;
                desc.flags = 0;
                Some((make_image(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}
