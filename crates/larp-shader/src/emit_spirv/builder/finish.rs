use super::*;

impl SpvBuilder {
    pub fn finish(mut self, block_order: &[BlockId]) -> (Vec<u32>, SpirvCapabilities) {
        let order = self.optimize_order(block_order);
        self.serialize(&order)
    }

    pub fn optimize_order(&mut self, block_order: &[BlockId]) -> Vec<BlockId> {
        super::super::opt::optimize(self, block_order)
    }

    pub fn serialize(mut self, block_order: &[BlockId]) -> (Vec<u32>, SpirvCapabilities) {
        let void_ty = self.ty_void();
        let fn_ty = self.ty(TypeKey::Function {
            ret: void_ty,
            params: Vec::new(),
        });

        let mut out = Vec::with_capacity(
            64 + self.names.len() + self.annotations.len() + self.globals.len() + 256,
        );
        out.extend_from_slice(&[
            SPIRV_MAGIC,
            SPIRV_VERSION_1_6,
            SPIRV_GENERATOR_MAGIC,
            self.next_id,
            0,
        ]);

        for &c in &self.caps {
            push_inst(&mut out, op::CAPABILITY, &[c]);
        }
        for &ext in &self.exts {
            let encoded = encode_str(ext);
            push_inst(&mut out, op::EXTENSION, &encoded);
        }
        if let Some(ext_id) = self.glsl_ext_id {
            let encoded = encode_str("GLSL.std.450");
            push_inst_with_prefix(&mut out, op::EXT_INST_IMPORT, &[ext_id], &encoded);
        }

        push_inst(
            &mut out,
            op::MEMORY_MODEL,
            &[self.addr_model, self.mem_model],
        );

        let entry_name = encode_str("main");
        let mut ep_words = Vec::with_capacity(2 + entry_name.len() + self.interfaces.len());
        ep_words.push(self.exec_model);
        ep_words.push(self.main_id);
        ep_words.extend_from_slice(&entry_name);
        ep_words.extend_from_slice(&self.interfaces);
        push_inst(&mut out, op::ENTRY_POINT, &ep_words);

        for (mode, operands) in &self.exec_modes {
            push_inst_with_prefix(
                &mut out,
                op::EXECUTION_MODE,
                &[self.main_id, *mode],
                operands,
            );
        }

        out.extend_from_slice(&self.names);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.helper_funcs);

        push_inst(&mut out, op::FUNCTION, &[void_ty, self.main_id, 0, fn_ty]);
        for (idx, &blk_id) in block_order.iter().enumerate() {
            let Some(b) = self.blocks.get(&blk_id) else {
                continue;
            };
            push_inst(&mut out, op::LABEL, &[blk_id]);
            if idx == 0 {
                out.extend_from_slice(&self.local_vars);
            }
            for phi in &b.phis {
                let mut operands = Vec::with_capacity(2 + phi.incoming.len() * 2);
                operands.push(phi.res_ty);
                operands.push(phi.id);
                for &(val, pred) in &phi.incoming {
                    operands.push(val);
                    operands.push(pred);
                }
                push_inst(&mut out, op::PHI, &operands);
            }
            out.extend_from_slice(&b.insts);
            if let Some(merge) = &b.merge {
                out.extend_from_slice(merge);
            }
            if let Some(term) = &b.term {
                out.extend_from_slice(term);
            } else {
                push_inst(&mut out, op::UNREACHABLE, &[]);
            }
        }
        push_inst(&mut out, op::FUNCTION_END, &[]);

        (out, self.cap_flags)
    }
}
