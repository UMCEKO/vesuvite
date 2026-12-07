use super::*;

impl SpvBuilder {
    pub fn const_bool(&mut self, v: bool) -> SpvId {
        let key = ConstKey::Bool(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_bool();
        let id = self.alloc_id();
        let opc = if v {
            op::CONSTANT_TRUE
        } else {
            op::CONSTANT_FALSE
        };
        push_inst(&mut self.globals, opc, &[ty, id]);
        self.consts.insert(key, id);
        id
    }

    pub fn const_u32(&mut self, v: u32) -> SpvId {
        let key = ConstKey::U32(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_u32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, v]);
        self.consts.insert(key, id);
        self.u32_consts.insert(id, v);
        id
    }

    pub fn const_i32(&mut self, v: i32) -> SpvId {
        let key = ConstKey::I32(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_i32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, v as u32]);
        self.consts.insert(key, id);
        self.u32_consts.insert(id, v as u32);
        id
    }

    pub fn const_u64(&mut self, v: u64) -> SpvId {
        let key = ConstKey::U64(v);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_u64();
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::CONSTANT,
            &[ty, id, v as u32, (v >> 32) as u32],
        );
        self.consts.insert(key, id);
        id
    }

    pub fn const_f32(&mut self, bits: u32) -> SpvId {
        let key = ConstKey::F32(bits);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_f32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::CONSTANT, &[ty, id, bits]);
        self.consts.insert(key, id);
        id
    }

    pub fn const_f64(&mut self, bits: u64) -> SpvId {
        let key = ConstKey::F64(bits);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_f64();
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.consts.insert(key, id);
        id
    }

    pub fn const_u32_value(&self, id: SpvId) -> Option<u32> {
        self.u32_consts.get(&id).copied()
    }

    pub fn const_composite(&mut self, ty: SpvId, elems: &[SpvId]) -> SpvId {
        let key = ConstKey::Composite(ty, elems.to_vec());
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst_with_prefix(&mut self.globals, op::CONSTANT_COMPOSITE, &[ty, id], elems);
        self.consts.insert(key, id);
        id
    }

    pub fn undef(&mut self, ty: SpvId) -> SpvId {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, op::UNDEF, &[ty, id]);
        self.undefs.insert(ty, id);
        id
    }
}
