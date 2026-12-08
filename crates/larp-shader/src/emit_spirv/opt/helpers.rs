use super::*;

pub(in crate::emit_spirv) fn opt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SHADER_OPT").is_none_or(|v| v != "0"))
}

pub(super) fn opt_ssa_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_ssa_flag(std::env::var_os("LARP_SHADER_OPT_SSA").as_deref()))
}

pub(super) fn parse_ssa_flag(v: Option<&std::ffi::OsStr>) -> bool {
    let Some(v) = v else {
        return true;
    };
    let v = v.to_string_lossy();
    !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

pub(super) fn resolve(alias: &mut [SpvId], mut id: SpvId) -> SpvId {
    let start = id;
    while (id as usize) < alias.len() {
        let next = alias[id as usize];
        if next == 0 || next == id {
            break;
        }
        id = next;
    }
    let mut cur = start;
    while (cur as usize) < alias.len() {
        let next = alias[cur as usize];
        if next == 0 || next == id {
            break;
        }
        alias[cur as usize] = id;
        cur = next;
    }
    id
}

pub(super) fn is_pure_op(opc: u16, ptr_is_local: bool, is_bda_load: bool) -> bool {
    match opc {
        op::LOAD => ptr_is_local,
        op::FUNCTION_CALL => is_bda_load,
        op::UNDEF
        | op::ACCESS_CHAIN
        | op::IN_BOUNDS_ACCESS_CHAIN
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::VECTOR_INSERT_DYNAMIC
        | op::VECTOR_SHUFFLE
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_INSERT
        | op::COPY_OBJECT
        | op::TRANSPOSE
        | op::SAMPLED_IMAGE
        | op::IMAGE
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::QUANTIZE_TO_F16
        | op::CONVERT_PTR_TO_U
        | op::CONVERT_U_TO_PTR
        | op::BITCAST
        | op::S_NEGATE
        | op::F_NEGATE
        | op::I_ADD
        | op::F_ADD
        | op::I_SUB
        | op::F_SUB
        | op::I_MUL
        | op::F_MUL
        | op::U_DIV
        | op::S_DIV
        | op::F_DIV
        | op::U_MOD
        | op::S_REM
        | op::S_MOD
        | op::F_REM
        | op::F_MOD
        | op::VECTOR_TIMES_SCALAR
        | op::DOT
        | op::I_ADD_CARRY
        | op::I_SUB_BORROW
        | op::U_MUL_EXTENDED
        | op::S_MUL_EXTENDED
        | op::ANY
        | op::ALL
        | op::IS_NAN
        | op::IS_INF
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::LOGICAL_NOT
        | op::SELECT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::S_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::S_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_UNORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_UNORD_LESS_THAN
        | op::F_ORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_UNORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_UNORD_GREATER_THAN_EQUAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::NOT
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_REVERSE
        | op::BIT_COUNT
        | op::EXT_INST
        | op::GROUP_NON_UNIFORM_ELECT
        | op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_ALL_EQUAL
        | op::GROUP_NON_UNIFORM_BROADCAST
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_INVERSE_BALLOT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB
        | op::GROUP_NON_UNIFORM_SHUFFLE
        | op::GROUP_NON_UNIFORM_SHUFFLE_XOR
        | op::GROUP_NON_UNIFORM_SHUFFLE_UP
        | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN
        | op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_QUAD_SWAP => true,
        _ => false,
    }
}

impl OptTables {
    pub(super) fn new(n_ids: usize) -> Self {
        Self {
            val_ty: vec![0; n_ids],
            const_u32: vec![None; n_ids],
            const_u64: vec![None; n_ids],
            const_bool: vec![None; n_ids],
            is_local_var: vec![false; n_ids],
            is_decorated: vec![false; n_ids],
            is_u32_ty: vec![false; n_ids],
            is_i32_ty: vec![false; n_ids],
            is_u64_ty: vec![false; n_ids],
            alias: vec![0; n_ids],
            removed: vec![false; n_ids],
            def_bitcast: vec![0; n_ids],
            def_not: vec![0; n_ids],
        }
    }

    pub(super) fn ensure_len(&mut self, len: usize) {
        if len <= self.val_ty.len() {
            return;
        }
        self.val_ty.resize(len, 0);
        self.const_u32.resize(len, None);
        self.const_u64.resize(len, None);
        self.const_bool.resize(len, None);
        self.is_local_var.resize(len, false);
        self.is_decorated.resize(len, false);
        self.is_u32_ty.resize(len, false);
        self.is_i32_ty.resize(len, false);
        self.is_u64_ty.resize(len, false);
        self.alias.resize(len, 0);
        self.removed.resize(len, false);
        self.def_bitcast.resize(len, 0);
        self.def_not.resize(len, 0);
    }

    pub(super) fn mk_bool(&mut self, b: &mut SpvBuilder, v: bool) -> SpvId {
        let ty = b.ty_bool();
        let id = b.const_bool(v);
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = ty;
        self.const_bool[id as usize] = Some(v);
        id
    }

    pub(super) fn mk_int32(&mut self, b: &mut SpvBuilder, res_ty: SpvId, bits: u32) -> Option<SpvId> {
        let rt = res_ty as usize;
        let id = if rt < self.is_u32_ty.len() && self.is_u32_ty[rt] {
            b.const_u32(bits)
        } else if rt < self.is_i32_ty.len() && self.is_i32_ty[rt] {
            b.const_i32(bits as i32)
        } else {
            return None;
        };
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = res_ty;
        self.const_u32[id as usize] = Some(bits);
        Some(id)
    }

    pub(super) fn mk_u64(&mut self, b: &mut SpvBuilder, res_ty: SpvId, v: u64) -> Option<SpvId> {
        let rt = res_ty as usize;
        if rt >= self.is_u64_ty.len() || !self.is_u64_ty[rt] {
            return None;
        }
        let id = b.const_u64(v);
        self.ensure_len(b.next_id as usize);
        self.val_ty[id as usize] = res_ty;
        self.const_u64[id as usize] = Some(v);
        Some(id)
    }
}

pub(super) fn term_succs(term: &[u32]) -> Vec<BlockId> {
    if term.is_empty() {
        return Vec::new();
    }
    let opc = (term[0] & 0xFFFF) as u16;
    match opc {
        op::BRANCH if term.len() >= 2 => vec![term[1]],
        op::BRANCH_CONDITIONAL if term.len() >= 4 => vec![term[2], term[3]],
        op::SWITCH if term.len() >= 3 => {
            let mut out = vec![term[2]];
            let mut k = 4;
            while k < term.len() {
                out.push(term[k]);
                k += 2;
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(super) fn resolve_all_uses(b: &mut SpvBuilder, active_blocks: &[BlockId], t: &mut OptTables) {
    for &blk_id in active_blocks {
        let Some(blk) = b.blocks.get_mut(&blk_id) else {
            continue;
        };
        for phi in &mut blk.phis {
            for (val, _) in &mut phi.incoming {
                *val = resolve(&mut t.alias, *val);
            }
        }
        let mut p = 0usize;
        while p < blk.insts.len() {
            let len = (blk.insts[p] >> 16) as usize;
            let opc = (blk.insts[p] & 0xFFFF) as u16;
            if len == 0 || p + len > blk.insts.len() {
                break;
            }
            for_each_id_operand(opc, len, |k| {
                blk.insts[p + k] = resolve(&mut t.alias, blk.insts[p + k]);
            });
            p += len;
        }
        if let Some(ref mut term) = blk.term
            && term.len() > 1
        {
            let opc = (term[0] & 0xFFFF) as u16;
            if matches!(opc, op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE) {
                term[1] = resolve(&mut t.alias, term[1]);
            }
        }
    }
}
