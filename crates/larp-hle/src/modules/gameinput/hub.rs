use super::*;

pub(super) fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
pub(super) fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumbler: Mutex::new(source.rumbler()),
            rumble: [const { AtomicU64::new(0) }; PADS],
            source: Mutex::new(source),
            state: Mutex::new(State {
                mapped: true,
                taps: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    pub(super) fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        larp_gpu::on_every_report(stats::report);
        larp_gpu::queue::on_present(stats::presented);
        hub.poll();
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: poll");
            super::super::placement::title_thread();
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: rumble");
            loop {
                std::thread::sleep(POLL);
                hub.rumble();
            }
        });
        hub
    }

    /// Sets on the host the motor levels the title asked for since the last
    /// time, the newest per pad.
    fn rumble(&self) {
        for (slot, wanted) in self.rumble.iter().enumerate() {
            let wanted = wanted.swap(0, Ordering::Relaxed);
            if wanted & RUMBLE_SET != 0 {
                (lock(&self.rumbler))(slot, (wanted >> 16) as u16, wanted as u16);
            }
        }
    }

    pub(super) fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        stats::poll_begins();
        let (pads, keys) = {
            let asked = Instant::now();
            let mut source = lock(&self.source);
            let wait = asked.elapsed();
            let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            // `LARP_TRAINER=1`: publish host pad buttons to Z-ROX's shared page and hold menu buttons while open.
            let all_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            let held_by_trainer = menu_share::exchange(all_buttons);
            if held_by_trainer != 0 {
                for pad in pads.iter_mut().flatten() {
                    pad.buttons &= !held_by_trainer;
                }
            }
            let typed = Instant::now();
            let keys = source.keys();
            stats::poll_host(wait, typed.elapsed());
            (pads, keys)
        };
        #[cfg(feature = "diagnostics")]
        let keys = record_keys(keys);
        let keys = perf_key(keys);
        // Neutralise mapped mouse buttons as well as host keys/pads while
        // the settings overlay or pipeline prewarm owns input.
        let blocked = menu_input(&pads, &keys) || larp_gpu::pipeline::holding_input();
        let events = self.state().poll(&self.devices, pads, keys, blocked);
        stats::polled();
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    pub(super) fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    pub(super) fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        blocked: bool,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        if blocked {
            pads = pads.map(|p| p.map(|_| PadState::default()));
            keys.clear();
        }
        let any_pad = pads.iter().any(Option::is_some);
        let mapped = !blocked && maps_keys();
        if std::mem::replace(&mut self.mapped, mapped) != mapped {
            // Relative mouse packets received during the other device's turn
            // must not all become one turn of the camera on hand-off.
            mouse::discard_motion();
        }
        let typed = if mapped { fallback(&keys) } else { PadState::default() };
        let capture = mapped && mouse::mouse_captured();
        let fallback = (!any_pad).then(PadState::default);
        for (slot, pad) in pads.into_iter().chain([fallback]).enumerate() {
            // The keyboard also presses every connected pad: hosts list
            // pads that press nothing (a keyboard's analog-joystick
            // interface, a virtual copy of a pad), and with one listed the
            // stand-in is gone, so a title waiting on "its" pad (at its
            // start screen) never heard the keyboard.
            let keys = self.taps[slot].poll(typed, capture && pad.is_some(), now);
            let pad = pad.map(|p| with_keys(p, &keys));
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if let Value::Pad(pad) = &value {
                stats::changed(index, slot.sequence, now, pad);
            }
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::debug!(device = index, connected = !was, "input device: connection changed");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}
