use super::*;

impl SpvBuilder {
    pub fn add_global_var(&mut self, ptr_ty: SpvId, storage_class: u32) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::VARIABLE,
            &[ptr_ty, id, storage_class],
        );
        self.add_interface(id);
        id
    }

    pub(in crate::emit_spirv) fn add_private_var_init(&mut self, ptr_ty: SpvId, init: SpvId) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.globals,
            op::VARIABLE,
            &[ptr_ty, id, storage::PRIVATE, init],
        );
        self.add_interface(id);
        id
    }

    pub fn add_local_var(&mut self, ptr_ty: SpvId) -> SpvId {
        let id = self.alloc_id();
        push_inst(
            &mut self.local_vars,
            op::VARIABLE,
            &[ptr_ty, id, storage::FUNCTION],
        );
        id
    }

    pub fn new_block(&mut self) -> BlockId {
        let id = self.alloc_id();
        self.blocks.insert(id, BlockData::new());
        id
    }

    pub fn emit(&mut self, block: BlockId, opcode: u16, words: &[u32]) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst(&mut b.insts, opcode, words);
    }

    pub fn emit_res(&mut self, block: BlockId, opcode: u16, res_ty: SpvId, args: &[u32]) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst_with_prefix(&mut b.insts, opcode, &[res_ty, id], args);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_res_front(
        &mut self,
        block: BlockId,
        opcode: u16,
        res_ty: SpvId,
        args: &[u32],
    ) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut inst = Vec::with_capacity(3 + args.len());
        push_inst_with_prefix(&mut inst, opcode, &[res_ty, id], args);
        b.insts.splice(0..0, inst);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_glsl(
        &mut self,
        block: BlockId,
        ext_op: u32,
        res_ty: SpvId,
        args: &[SpvId],
    ) -> SpvId {
        let ext = self.glsl_ext();
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        push_inst_with_prefix(&mut b.insts, op::EXT_INST, &[res_ty, id, ext, ext_op], args);
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn emit_phi(&mut self, block: BlockId, res_ty: SpvId) -> SpvId {
        let id = self.alloc_id();
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        b.phis.push(PhiNode {
            id,
            res_ty,
            incoming: Vec::new(),
        });
        self.defs.insert(id, (block, res_ty));
        id
    }

    pub fn set_phi_operands(
        &mut self,
        block: BlockId,
        phi_id: SpvId,
        incoming: &[(SpvId, BlockId)],
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let phi = b
            .phis
            .iter_mut()
            .find(|p| p.id == phi_id)
            .expect("unknown SPIR-V phi");
        phi.incoming.clear();
        phi.incoming.extend_from_slice(incoming);
    }

    pub fn terminate_branch(&mut self, block: BlockId, target: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(2);
        push_inst(&mut w, op::BRANCH, &[target]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(target);
    }

    pub fn terminate_cond_branch(&mut self, block: BlockId, cond: SpvId, t: BlockId, f: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(4);
        push_inst(&mut w, op::BRANCH_CONDITIONAL, &[cond, t, f]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(t);
        if f != t {
            b.succs.push(f);
        }
    }

    pub fn terminate_selection(
        &mut self,
        block: BlockId,
        cond: SpvId,
        t: BlockId,
        f: BlockId,
        merge: BlockId,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(3);
        push_inst(&mut m, op::SELECTION_MERGE, &[merge, sel_ctrl::NONE]);
        b.merge = Some(m);
        let mut w = Vec::with_capacity(4);
        push_inst(&mut w, op::BRANCH_CONDITIONAL, &[cond, t, f]);
        b.term = Some(w);
        b.succs.clear();
        b.succs.push(t);
        if f != t {
            b.succs.push(f);
        }
    }

    pub fn terminate_loop_branch(
        &mut self,
        block: BlockId,
        merge: BlockId,
        cont: BlockId,
        cond: Option<(SpvId, BlockId, BlockId)>,
        target: Option<BlockId>,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(4);
        push_inst(&mut m, op::LOOP_MERGE, &[merge, cont, loop_ctrl::NONE]);
        b.merge = Some(m);
        b.succs.clear();
        if let Some((c, t, f)) = cond {
            let mut w = Vec::with_capacity(4);
            push_inst(&mut w, op::BRANCH_CONDITIONAL, &[c, t, f]);
            b.term = Some(w);
            b.succs.push(t);
            if f != t {
                b.succs.push(f);
            }
        } else if let Some(t) = target {
            let mut w = Vec::with_capacity(2);
            push_inst(&mut w, op::BRANCH, &[t]);
            b.term = Some(w);
            b.succs.push(t);
        }
    }

    pub fn terminate_switch(
        &mut self,
        block: BlockId,
        selector: SpvId,
        default: BlockId,
        targets: &[(u32, BlockId)],
        merge: BlockId,
    ) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut m = Vec::with_capacity(3);
        push_inst(&mut m, op::SELECTION_MERGE, &[merge, sel_ctrl::NONE]);
        b.merge = Some(m);
        let mut ops = Vec::with_capacity(2 + targets.len() * 2);
        ops.push(selector);
        ops.push(default);
        b.succs.clear();
        b.succs.push(default);
        for &(val, lbl) in targets {
            ops.push(val);
            ops.push(lbl);
            if !b.succs.contains(&lbl) {
                b.succs.push(lbl);
            }
        }
        let mut w = Vec::with_capacity(1 + ops.len());
        push_inst(&mut w, op::SWITCH, &ops);
        b.term = Some(w);
    }

    pub fn terminate_return(&mut self, block: BlockId) {
        let b = self.blocks.get_mut(&block).expect("unknown SPIR-V block");
        let mut w = Vec::with_capacity(1);
        push_inst(&mut w, op::RETURN, &[]);
        b.term = Some(w);
        b.succs.clear();
    }

    pub fn block_is_terminated(&self, block: BlockId) -> bool {
        self.blocks.get(&block).is_some_and(|b| b.term.is_some())
    }

    pub fn block_successors(&self, block: BlockId) -> &[BlockId] {
        self.blocks.get(&block).map_or(&[], |b| b.succs.as_slice())
    }

    pub fn block_merge_targets(&self, block: BlockId) -> Option<(BlockId, Option<BlockId>)> {
        let m = self.blocks.get(&block)?.merge.as_ref()?;
        let opc = (m[0] & 0xFFFF) as u16;
        match opc {
            op::SELECTION_MERGE if m.len() >= 2 => Some((m[1], None)),
            op::LOOP_MERGE if m.len() >= 3 => Some((m[1], Some(m[2]))),
            _ => None,
        }
    }
}
