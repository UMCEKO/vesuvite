use super::*;

impl RawInst {
    pub(super) fn new(opcode: u16, operands: Vec<u32>) -> Self {
        Self { opcode, operands }
    }

    pub(super) fn emit(&self, out: &mut Vec<u32>) {
        let wc = (1 + self.operands.len()) as u32;
        out.push((wc << 16) | u32::from(self.opcode));
        out.extend_from_slice(&self.operands);
    }
}

impl RemapModule {
    pub(super) fn alloc_id(&mut self) -> SpvId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(super) fn ensure_cap(&mut self, c: u32) {
        if self.cap_set.insert(c) {
            self.caps.push(RawInst::new(op::CAPABILITY, vec![c]));
        }
    }

    pub(super) fn ensure_ext(&mut self, name: &str) {
        if self.ext_set.insert(name.to_string()) {
            self.exts
                .push(RawInst::new(op::EXTENSION, encode_str(name)));
        }
    }

    pub(super) fn ensure_ty_bool(&mut self) -> SpvId {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.alloc_id();
        self.globals.push(RawInst::new(op::TYPE_BOOL, vec![id]));
        self.ty_bool = Some(id);
        id
    }

    pub(super) fn ensure_ty_u32(&mut self) -> SpvId {
        if let Some(id) = self.ty_u32 {
            return id;
        }
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_INT, vec![id, 32, 0]));
        self.ty_u32 = Some(id);
        id
    }

    pub(super) fn ensure_ty_i32(&mut self) -> SpvId {
        if let Some(id) = self.ty_i32 {
            return id;
        }
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_INT, vec![id, 32, 1]));
        self.ty_i32 = Some(id);
        id
    }

    pub(super) fn ensure_ty_u64(&mut self) -> SpvId {
        if let Some(id) = self.ty_u64 {
            return id;
        }
        self.ensure_cap(cap::INT64);
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_INT, vec![id, 64, 0]));
        self.ty_u64 = Some(id);
        id
    }

    pub(super) fn ensure_ty_as(&mut self) -> SpvId {
        if let Some(id) = self.ty_as {
            return id;
        }
        self.ensure_cap(cap::RAY_QUERY_KHR);
        self.ensure_ext("SPV_KHR_ray_query");
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_ACCELERATION_STRUCTURE_KHR, vec![id]));
        self.ty_as = Some(id);
        id
    }

    pub(super) fn ensure_ty_ptr(&mut self, sc: u32, pointee: SpvId) -> SpvId {
        if let Some(&id) = self.ptr_cache.get(&(sc, pointee)) {
            return id;
        }
        if sc == storage::PHYSICAL_STORAGE_BUFFER {
            self.ensure_cap(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        }
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_POINTER, vec![id, sc, pointee]));
        self.ptr_cache.insert((sc, pointee), id);
        id
    }

    pub(super) fn ensure_const_u32(&mut self, v: u32) -> SpvId {
        if let Some(&id) = self.const_u32.get(&v) {
            return id;
        }
        let ty = self.ensure_ty_u32();
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::CONSTANT, vec![ty, id, v]));
        self.const_u32.insert(v, id);
        id
    }

    pub(super) fn ensure_const_i32(&mut self, v: i32) -> SpvId {
        if let Some(&id) = self.const_i32.get(&v) {
            return id;
        }
        let ty = self.ensure_ty_i32();
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::CONSTANT, vec![ty, id, v as u32]));
        self.const_i32.insert(v, id);
        id
    }

    pub(super) fn ensure_const_u64(&mut self, v: u64) -> SpvId {
        if let Some(&id) = self.const_u64.get(&v) {
            return id;
        }
        let ty = self.ensure_ty_u64();
        let id = self.alloc_id();
        self.globals.push(RawInst::new(
            op::CONSTANT,
            vec![ty, id, v as u32, (v >> 32) as u32],
        ));
        self.const_u64.insert(v, id);
        id
    }

    pub(super) fn serialize(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.globals.len() * 4 + self.annotations.len() * 4 + self.functions.len() * 4,
        );
        out.extend_from_slice(&[
            SPIRV_MAGIC,
            SPIRV_VERSION_1_6,
            self.generator,
            self.next_id,
            0,
        ]);
        for inst in &self.caps {
            inst.emit(&mut out);
        }
        for inst in &self.exts {
            inst.emit(&mut out);
        }
        for inst in &self.ext_imports {
            inst.emit(&mut out);
        }
        self.mem_model.emit(&mut out);
        for inst in &self.entry_points {
            inst.emit(&mut out);
        }
        for inst in &self.exec_modes {
            inst.emit(&mut out);
        }
        for inst in &self.debug {
            inst.emit(&mut out);
        }
        for inst in &self.annotations {
            inst.emit(&mut out);
        }
        for inst in &self.globals {
            inst.emit(&mut out);
        }
        for inst in &self.functions {
            inst.emit(&mut out);
        }
        out
    }
}
