use std::sync::RwLock;

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

struct Inner<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
}

pub struct HandleTable<T> {
    inner: RwLock<Inner<T>>,
}

impl<T> Default for HandleTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HandleTable<T> {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                slots: Vec::new(),
                free: Vec::new(),
            }),
        }
    }

    pub fn insert<H>(&self, make: fn(u32, u32) -> H, val: T) -> H {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = inner.free.pop() {
            let slot = &mut inner.slots[idx as usize];
            slot.value = Some(val);
            make(idx, slot.generation)
        } else {
            let idx = u32::try_from(inner.slots.len()).expect("handle table overflow");
            inner.slots.push(Slot {
                generation: 1,
                value: Some(val),
            });
            make(idx, 1)
        }
    }

    pub fn get<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<T>
    where
        T: Clone,
    {
        let (idx, generation) = parts(h);
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let slot = inner.slots.get(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        slot.value.clone()
    }

    pub fn with<H: Copy, R>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        f: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        let (idx, generation) = parts(h);
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let slot = inner.slots.get(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        slot.value.as_ref().map(f)
    }

    pub fn with_mut<H: Copy, R>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        f: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let (idx, generation) = parts(h);
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let slot = inner.slots.get_mut(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        slot.value.as_mut().map(f)
    }

    pub fn remove<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<T> {
        let (idx, generation) = parts(h);
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let slot = inner.slots.get_mut(idx as usize)?;
        if slot.generation != generation {
            return None;
        }
        let val = slot.value.take()?;
        let next = slot.generation.wrapping_add(1);
        slot.generation = if next == 0 { 1 } else { next };
        inner.free.push(idx);
        Some(val)
    }

    pub(crate) fn drain_all(&self) -> Vec<T> {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *inner;
        let mut out = Vec::new();
        for (i, slot) in inner.slots.iter_mut().enumerate() {
            if let Some(val) = slot.value.take() {
                let next = slot.generation.wrapping_add(1);
                slot.generation = if next == 0 { 1 } else { next };
                inner.free.push(i as u32);
                out.push(val);
            }
        }
        out
    }
}
