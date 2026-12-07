use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::native::HwStage;

use super::builder::encode_str;
use super::types::{
    ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP,
    BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
    GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_SHIFTS,
    GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES, MEM_MODEL_VULKAN, PC_OFF_CS_UD,
    PC_OFF_PS_UD, PC_OFF_STAGE0_UD, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, SET_BINDLESS,
    SET_SAMPLERS_PS, SET_SAMPLERS_STAGE0, SPIRV_MAGIC, SPIRV_VERSION_1_6, SpvId, cap, dec, dim,
    img_fmt, mem_op, op, storage,
};

const OP_TYPE_FORWARD_POINTER: u16 = 39;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_EMIT_STREAM_VERTEX: u16 = 220;
const OP_END_STREAM_PRIMITIVE: u16 = 221;
const OP_LIFETIME_START: u16 = 256;
const OP_LIFETIME_STOP: u16 = 257;
const OP_NO_LINE: u16 = 317;
const OP_MODULE_PROCESSED: u16 = 330;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_DECORATE_ID: u16 = 332;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DECORATE_STRING: u16 = 5632;
const OP_MEMBER_DECORATE_STRING: u16 = 5633;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockPhase {
    Vars,
    Phis,
    Body,
    AfterMerge(u16),
    Terminated,
}

fn result_type_and_id(opcode: u16, operands: &[u32]) -> (Option<SpvId>, Option<SpvId>) {
    match opcode {
        op::NOP
        | op::SOURCE_CONTINUED
        | op::SOURCE
        | op::SOURCE_EXTENSION
        | op::NAME
        | op::MEMBER_NAME
        | op::LINE
        | OP_NO_LINE
        | OP_MODULE_PROCESSED
        | op::EXTENSION
        | op::MEMORY_MODEL
        | op::ENTRY_POINT
        | op::EXECUTION_MODE
        | OP_EXECUTION_MODE_ID
        | op::CAPABILITY
        | OP_TYPE_FORWARD_POINTER
        | op::FUNCTION_END
        | op::STORE
        | op::COPY_MEMORY
        | OP_COPY_MEMORY_SIZED
        | op::DECORATE
        | op::MEMBER_DECORATE
        | op::GROUP_DECORATE
        | op::GROUP_MEMBER_DECORATE
        | OP_DECORATE_ID
        | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING
        | op::IMAGE_WRITE
        | op::EMIT_VERTEX
        | op::END_PRIMITIVE
        | OP_EMIT_STREAM_VERTEX
        | OP_END_STREAM_PRIMITIVE
        | op::CONTROL_BARRIER
        | op::MEMORY_BARRIER
        | op::ATOMIC_STORE
        | op::LOOP_MERGE
        | op::SELECTION_MERGE
        | op::BRANCH
        | op::BRANCH_CONDITIONAL
        | op::SWITCH
        | op::KILL
        | op::RETURN
        | op::RETURN_VALUE
        | op::UNREACHABLE
        | OP_LIFETIME_START
        | OP_LIFETIME_STOP
        | op::RAY_QUERY_INITIALIZE_KHR
        | op::RAY_QUERY_TERMINATE_KHR
        | op::RAY_QUERY_GENERATE_INTERSECTION_KHR
        | op::RAY_QUERY_CONFIRM_INTERSECTION_KHR
        | op::SET_MESH_OUTPUTS_EXT
        | op::BEGIN_INVOCATION_INTERLOCK_EXT
        | op::END_INVOCATION_INTERLOCK_EXT
        | op::DEMOTE_TO_HELPER_INVOCATION
        | OP_TERMINATE_INVOCATION => (None, None),
        op::STRING
        | op::EXT_INST_IMPORT
        | op::DECORATION_GROUP
        | op::LABEL
        | 19..=38
        | op::TYPE_RAY_QUERY_KHR
        | op::TYPE_ACCELERATION_STRUCTURE_KHR => (None, operands.first().copied()),
        _ => (operands.first().copied(), operands.get(1).copied()),
    }
}

fn module_section(opcode: u16) -> Option<u8> {
    match opcode {
        op::CAPABILITY => Some(0),
        op::EXTENSION => Some(1),
        op::EXT_INST_IMPORT => Some(2),
        op::MEMORY_MODEL => Some(3),
        op::ENTRY_POINT => Some(4),
        op::EXECUTION_MODE | OP_EXECUTION_MODE_ID => Some(5),
        op::STRING | op::SOURCE_EXTENSION | op::SOURCE | op::SOURCE_CONTINUED => Some(6),
        op::NAME | op::MEMBER_NAME => Some(7),
        OP_MODULE_PROCESSED => Some(8),
        op::DECORATE
        | op::MEMBER_DECORATE
        | op::DECORATION_GROUP
        | op::GROUP_DECORATE
        | op::GROUP_MEMBER_DECORATE
        | OP_DECORATE_ID
        | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING => Some(9),
        19..=52
        | op::TYPE_RAY_QUERY_KHR
        | op::TYPE_ACCELERATION_STRUCTURE_KHR
        | op::VARIABLE
        | op::UNDEF
        | op::LINE
        | OP_NO_LINE => Some(10),
        op::FUNCTION => Some(11),
        _ => None,
    }
}

pub fn validate_spirv(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err(format!(
            "SPIR-V stream too short: {} words (need >= 5)",
            words.len()
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!(
            "invalid SPIR-V magic: {:#010x} (expected {:#010x})",
            words[0], SPIRV_MAGIC
        ));
    }
    let version = words[1];
    if version < 0x0001_0000 || version > SPIRV_VERSION_1_6 || (version & 0xFF00_00FF) != 0 {
        return Err(format!("unsupported SPIR-V version: {version:#010x}"));
    }
    let bound = words[3];
    if bound == 0 {
        return Err("SPIR-V ID bound must be non-zero".to_string());
    }
    if words[4] != 0 {
        return Err(format!("SPIR-V schema must be 0, got {}", words[4]));
    }

    let mut defined = vec![false; bound as usize];
    let mut image_formats: HashMap<SpvId, u32> = HashMap::new();
    let mut ptr_types: HashMap<SpvId, (u32, SpvId)> = HashMap::new();
    let mut val_types: HashMap<SpvId, SpvId> = HashMap::new();

    let mut cur_section: u8 = 0;
    let mut mem_model_count: u32 = 0;
    let mut entry_point_count: u32 = 0;

    let mut in_function = false;
    let mut in_block = false;
    let mut block_idx: usize = 0;
    let mut block_phase = BlockPhase::Vars;
    let mut func_labels: HashSet<SpvId> = HashSet::new();
    let mut branch_targets: Vec<(usize, SpvId)> = Vec::new();

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if wc == 0 {
            return Err(format!("word {pos}: instruction word count is 0"));
        }
        if pos + wc > words.len() {
            return Err(format!(
                "word {pos}: instruction opcode {opcode} claims {wc} words, exceeds stream length {}",
                words.len()
            ));
        }
        let operands = &words[pos + 1..pos + wc];

        let (res_ty, res_id) = result_type_and_id(opcode, operands);
        if let Some(id) = res_id {
            if id == 0 || id >= bound {
                return Err(format!(
                    "word {pos}: result ID {id} out of bounds (bound {bound})"
                ));
            }
            if defined[id as usize] {
                return Err(format!("word {pos}: duplicate definition of ID {id}"));
            }
            defined[id as usize] = true;
            if let Some(ty) = res_ty {
                val_types.insert(id, ty);
            }
        }

        if !in_function {
            let Some(sec) = module_section(opcode) else {
                return Err(format!(
                    "word {pos}: unexpected opcode {opcode} outside function body"
                ));
            };
            if sec < cur_section {
                return Err(format!(
                    "word {pos}: opcode {opcode} (section {sec}) violates canonical section order (current {cur_section})"
                ));
            }
            cur_section = sec;

            match opcode {
                op::MEMORY_MODEL => {
                    if operands.len() != 2 {
                        return Err(format!("word {pos}: OpMemoryModel requires 2 operands"));
                    }
                    mem_model_count += 1;
                }
                op::ENTRY_POINT => {
                    if operands.len() < 3 {
                        return Err(format!("word {pos}: OpEntryPoint too short"));
                    }
                    entry_point_count += 1;
                }
                op::TYPE_IMAGE => {
                    if operands.len() < 8 {
                        return Err(format!("word {pos}: OpTypeImage requires >= 8 operands"));
                    }
                    image_formats.insert(operands[0], operands[7]);
                }
                op::TYPE_POINTER => {
                    if operands.len() != 3 {
                        return Err(format!("word {pos}: OpTypePointer requires 3 operands"));
                    }
                    ptr_types.insert(operands[0], (operands[1], operands[2]));
                }
                op::VARIABLE => {
                    if operands.len() < 3 || operands[2] == storage::FUNCTION {
                        return Err(format!(
                            "word {pos}: global OpVariable cannot use Function storage class"
                        ));
                    }
                }
                op::FUNCTION => {
                    if operands.len() != 4 {
                        return Err(format!("word {pos}: OpFunction requires 4 operands"));
                    }
                    in_function = true;
                    in_block = false;
                    block_idx = 0;
                    block_phase = BlockPhase::Vars;
                    func_labels.clear();
                    branch_targets.clear();
                }
                _ => {}
            }
        } else {
            match opcode {
                op::FUNCTION => {
                    return Err(format!("word {pos}: nested OpFunction"));
                }
                op::FUNCTION_END => {
                    if in_block && block_phase != BlockPhase::Terminated {
                        return Err(format!(
                            "word {pos}: OpFunctionEnd reached with unterminated block"
                        ));
                    }
                    for &(ref_pos, target) in &branch_targets {
                        if !func_labels.contains(&target) {
                            return Err(format!(
                                "word {ref_pos}: branch/merge target %{target} is not a label in this function"
                            ));
                        }
                    }
                    in_function = false;
                    in_block = false;
                }
                op::FUNCTION_PARAMETER => {
                    if in_block || block_idx > 0 {
                        return Err(format!(
                            "word {pos}: OpFunctionParameter must precede all blocks"
                        ));
                    }
                }
                op::LABEL => {
                    if operands.len() != 1 {
                        return Err(format!("word {pos}: OpLabel requires 1 operand"));
                    }
                    if in_block && block_phase != BlockPhase::Terminated {
                        return Err(format!("word {pos}: block before OpLabel lacks terminator"));
                    }
                    in_block = true;
                    block_phase = if block_idx == 0 {
                        BlockPhase::Vars
                    } else {
                        BlockPhase::Phis
                    };
                    block_idx += 1;
                    func_labels.insert(operands[0]);
                }
                op::LINE | OP_NO_LINE => {}
                _ => {
                    if !in_block {
                        return Err(format!(
                            "word {pos}: opcode {opcode} inside function before first OpLabel"
                        ));
                    }
                    if block_phase == BlockPhase::Terminated {
                        return Err(format!(
                            "word {pos}: opcode {opcode} appears after block terminator"
                        ));
                    }
                    if let BlockPhase::AfterMerge(merge_op) = block_phase {
                        let valid_next = match merge_op {
                            op::SELECTION_MERGE => {
                                matches!(opcode, op::BRANCH_CONDITIONAL | op::SWITCH)
                            }
                            op::LOOP_MERGE => {
                                matches!(opcode, op::BRANCH | op::BRANCH_CONDITIONAL)
                            }
                            _ => false,
                        };
                        if !valid_next {
                            return Err(format!(
                                "word {pos}: opcode {opcode} cannot immediately follow merge op {merge_op}"
                            ));
                        }
                    }

                    match opcode {
                        op::VARIABLE => {
                            if operands.len() < 3 || operands[2] != storage::FUNCTION {
                                return Err(format!(
                                    "word {pos}: local OpVariable must use Function storage class"
                                ));
                            }
                            if block_idx != 1 || block_phase != BlockPhase::Vars {
                                return Err(format!(
                                    "word {pos}: Function OpVariable must be at entry block start before non-variable ops"
                                ));
                            }
                        }
                        op::PHI => {
                            if !matches!(block_phase, BlockPhase::Vars | BlockPhase::Phis) {
                                return Err(format!(
                                    "word {pos}: OpPhi must appear at block start before non-phi ops"
                                ));
                            }
                            block_phase = BlockPhase::Phis;
                        }
                        op::LOOP_MERGE => {
                            if operands.len() < 3 {
                                return Err(format!(
                                    "word {pos}: OpLoopMerge requires >= 3 operands"
                                ));
                            }
                            if operands[0] == operands[1] {
                                return Err(format!(
                                    "word {pos}: OpLoopMerge merge and continue targets must differ"
                                ));
                            }
                            branch_targets.push((pos, operands[0]));
                            branch_targets.push((pos, operands[1]));
                            block_phase = BlockPhase::AfterMerge(op::LOOP_MERGE);
                        }
                        op::SELECTION_MERGE => {
                            if operands.len() < 2 {
                                return Err(format!(
                                    "word {pos}: OpSelectionMerge requires >= 2 operands"
                                ));
                            }
                            branch_targets.push((pos, operands[0]));
                            block_phase = BlockPhase::AfterMerge(op::SELECTION_MERGE);
                        }
                        op::BRANCH => {
                            if operands.len() != 1 {
                                return Err(format!("word {pos}: OpBranch requires 1 operand"));
                            }
                            branch_targets.push((pos, operands[0]));
                            block_phase = BlockPhase::Terminated;
                        }
                        op::BRANCH_CONDITIONAL => {
                            if operands.len() < 3 {
                                return Err(format!(
                                    "word {pos}: OpBranchConditional requires >= 3 operands"
                                ));
                            }
                            branch_targets.push((pos, operands[1]));
                            branch_targets.push((pos, operands[2]));
                            block_phase = BlockPhase::Terminated;
                        }
                        op::SWITCH => {
                            if operands.len() < 2 {
                                return Err(format!("word {pos}: OpSwitch requires >= 2 operands"));
                            }
                            branch_targets.push((pos, operands[1]));
                            let mut idx = 3usize;
                            while idx < operands.len() {
                                branch_targets.push((pos, operands[idx]));
                                idx += 2;
                            }
                            block_phase = BlockPhase::Terminated;
                        }
                        op::KILL
                        | op::RETURN
                        | op::RETURN_VALUE
                        | op::UNREACHABLE
                        | OP_TERMINATE_INVOCATION => {
                            block_phase = BlockPhase::Terminated;
                        }
                        _ => {
                            block_phase = BlockPhase::Body;
                        }
                    }

                    match opcode {
                        op::IMAGE_TEXEL_POINTER => {
                            if operands.len() < 5 {
                                return Err(format!(
                                    "word {pos}: OpImageTexelPointer requires 5 operands"
                                ));
                            }
                            let img_ptr = operands[2];
                            if let Some(&ptr_ty) = val_types.get(&img_ptr)
                                && let Some(&(_, pointee)) = ptr_types.get(&ptr_ty)
                                && let Some(&fmt) = image_formats.get(&pointee)
                                && fmt == img_fmt::UNKNOWN
                            {
                                return Err(format!(
                                    "word {pos}: OpImageTexelPointer targets ImageFormat::Unknown (VUID-StandaloneSpirv-OpImageTexelPointer-04658)"
                                ));
                            }
                        }
                        op::LOAD => {
                            if operands.len() < 3 {
                                return Err(format!("word {pos}: OpLoad requires >= 3 operands"));
                            }
                            let ptr = operands[2];
                            if let Some(&ptr_ty) = val_types.get(&ptr)
                                && let Some(&(sc, _)) = ptr_types.get(&ptr_ty)
                                && sc == storage::PHYSICAL_STORAGE_BUFFER
                            {
                                let has_aligned =
                                    operands.get(3).is_some_and(|&m| (m & mem_op::ALIGNED) != 0);
                                if !has_aligned {
                                    return Err(format!(
                                        "word {pos}: PhysicalStorageBuffer OpLoad missing Aligned operand"
                                    ));
                                }
                            }
                        }
                        op::STORE => {
                            if operands.len() < 2 {
                                return Err(format!("word {pos}: OpStore requires >= 2 operands"));
                            }
                            let ptr = operands[0];
                            if let Some(&ptr_ty) = val_types.get(&ptr)
                                && let Some(&(sc, _)) = ptr_types.get(&ptr_ty)
                                && sc == storage::PHYSICAL_STORAGE_BUFFER
                            {
                                let has_aligned =
                                    operands.get(2).is_some_and(|&m| (m & mem_op::ALIGNED) != 0);
                                if !has_aligned {
                                    return Err(format!(
                                        "word {pos}: PhysicalStorageBuffer OpStore missing Aligned operand"
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        pos += wc;
    }

    if in_function {
        return Err("unterminated OpFunction at end of SPIR-V stream".to_string());
    }
    if mem_model_count != 1 {
        return Err(format!(
            "expected exactly 1 OpMemoryModel, found {mem_model_count}"
        ));
    }
    if entry_point_count == 0 {
        return Err("missing OpEntryPoint".to_string());
    }
    Ok(())
}

#[derive(Clone)]
struct RawInst {
    opcode: u16,
    operands: Vec<u32>,
}

impl RawInst {
    fn new(opcode: u16, operands: Vec<u32>) -> Self {
        Self { opcode, operands }
    }

    fn emit(&self, out: &mut Vec<u32>) {
        let wc = (1 + self.operands.len()) as u32;
        out.push((wc << 16) | u32::from(self.opcode));
        out.extend_from_slice(&self.operands);
    }
}

#[derive(Clone)]
enum TypeInfo {
    Bool,
    Int { width: u32, signed: bool },
    Pointer { _storage: u32, pointee: SpvId },
    RuntimeArray { elem: SpvId },
    Image { dim: u32, sampled: u32 },
    Sampler,
    Struct { fields: Vec<SpvId> },
    AccelerationStructure,
    Other,
}

#[derive(Clone, Copy)]
enum BdaSource {
    Global(u32),
    Root(u32),
}

fn decode_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for shift in [0, 8, 16, 24] {
            let b = ((w >> shift) & 0xFF) as u8;
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn string_word_len(words: &[u32]) -> usize {
    for (i, &w) in words.iter().enumerate() {
        if (w & 0xFF) == 0
            || ((w >> 8) & 0xFF) == 0
            || ((w >> 16) & 0xFF) == 0
            || ((w >> 24) & 0xFF) == 0
        {
            return i + 1;
        }
    }
    words.len()
}

fn is_core_1_6_extension(name: &str) -> bool {
    matches!(
        name,
        "SPV_KHR_vulkan_memory_model"
            | "SPV_KHR_physical_storage_buffer"
            | "SPV_EXT_descriptor_indexing"
            | "SPV_KHR_shader_draw_parameters"
            | "SPV_EXT_demote_to_helper_invocation"
    )
}

fn ensure_aligned_operand(operands: &mut Vec<u32>, mem_op_idx: usize, align: u32) {
    if operands.len() <= mem_op_idx {
        operands.push(mem_op::ALIGNED);
        operands.push(align);
    } else if (operands[mem_op_idx] & mem_op::ALIGNED) == 0 {
        operands[mem_op_idx] |= mem_op::ALIGNED;
        // Volatile (bit 0) carries no literal, so Aligned's literal always sits at mem_op_idx + 1.
        operands.insert(mem_op_idx + 1, align);
    }
}

struct RemapModule {
    generator: u32,
    next_id: SpvId,
    caps: Vec<RawInst>,
    cap_set: HashSet<u32>,
    exts: Vec<RawInst>,
    ext_set: HashSet<String>,
    ext_imports: Vec<RawInst>,
    mem_model: RawInst,
    entry_points: Vec<RawInst>,
    exec_modes: Vec<RawInst>,
    debug: Vec<RawInst>,
    annotations: Vec<RawInst>,
    globals: Vec<RawInst>,
    functions: Vec<RawInst>,
    ty_bool: Option<SpvId>,
    ty_u32: Option<SpvId>,
    ty_i32: Option<SpvId>,
    ty_u64: Option<SpvId>,
    ty_as: Option<SpvId>,
    ptr_cache: HashMap<(u32, SpvId), SpvId>,
    const_u32: HashMap<u32, SpvId>,
    const_i32: HashMap<i32, SpvId>,
    const_u64: HashMap<u64, SpvId>,
}

impl RemapModule {
    fn alloc_id(&mut self) -> SpvId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn ensure_cap(&mut self, c: u32) {
        if self.cap_set.insert(c) {
            self.caps.push(RawInst::new(op::CAPABILITY, vec![c]));
        }
    }

    fn ensure_ext(&mut self, name: &str) {
        if self.ext_set.insert(name.to_string()) {
            self.exts
                .push(RawInst::new(op::EXTENSION, encode_str(name)));
        }
    }

    fn ensure_ty_bool(&mut self) -> SpvId {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.alloc_id();
        self.globals.push(RawInst::new(op::TYPE_BOOL, vec![id]));
        self.ty_bool = Some(id);
        id
    }

    fn ensure_ty_u32(&mut self) -> SpvId {
        if let Some(id) = self.ty_u32 {
            return id;
        }
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_INT, vec![id, 32, 0]));
        self.ty_u32 = Some(id);
        id
    }

    fn ensure_ty_i32(&mut self) -> SpvId {
        if let Some(id) = self.ty_i32 {
            return id;
        }
        let id = self.alloc_id();
        self.globals
            .push(RawInst::new(op::TYPE_INT, vec![id, 32, 1]));
        self.ty_i32 = Some(id);
        id
    }

    fn ensure_ty_u64(&mut self) -> SpvId {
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

    fn ensure_ty_as(&mut self) -> SpvId {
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

    fn ensure_ty_ptr(&mut self, sc: u32, pointee: SpvId) -> SpvId {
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

    fn ensure_const_u32(&mut self, v: u32) -> SpvId {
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

    fn ensure_const_i32(&mut self, v: i32) -> SpvId {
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

    fn ensure_const_u64(&mut self, v: u64) -> SpvId {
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

    fn serialize(&self) -> Vec<u32> {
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

pub fn remap_dxc_spirv(raw_spv: &[u32], stage: HwStage) -> Result<Vec<u32>, ShaderError> {
    if raw_spv.len() < 5 || raw_spv[0] != SPIRV_MAGIC || raw_spv[3] == 0 {
        return Err(ShaderError::Malformed("invalid DXC SPIR-V header"));
    }

    let mut module = RemapModule {
        generator: raw_spv[2],
        next_id: raw_spv[3],
        caps: Vec::new(),
        cap_set: HashSet::new(),
        exts: Vec::new(),
        ext_set: HashSet::new(),
        ext_imports: Vec::new(),
        mem_model: RawInst::new(
            op::MEMORY_MODEL,
            vec![ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        ),
        entry_points: Vec::new(),
        exec_modes: Vec::new(),
        debug: Vec::new(),
        annotations: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        ty_bool: None,
        ty_u32: None,
        ty_i32: None,
        ty_u64: None,
        ty_as: None,
        ptr_cache: HashMap::new(),
        const_u32: HashMap::new(),
        const_i32: HashMap::new(),
        const_u64: HashMap::new(),
    };

    let mut var_set: HashMap<SpvId, u32> = HashMap::new();
    let mut var_binding: HashMap<SpvId, u32> = HashMap::new();
    let mut struct_member_offsets: HashMap<(SpvId, u32), u32> = HashMap::new();
    let mut struct_member_decs: HashMap<(SpvId, u32), Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut type_info: HashMap<SpvId, TypeInfo> = HashMap::new();
    let mut global_vars: HashMap<SpvId, (SpvId, u32)> = HashMap::new();
    let mut const_int_val: HashMap<SpvId, u32> = HashMap::new();

    let mut pos = 5usize;
    let mut in_func = false;
    while pos < raw_spv.len() {
        let header = raw_spv[pos];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if wc == 0 || pos + wc > raw_spv.len() {
            return Err(ShaderError::Malformed("truncated DXC SPIR-V instruction"));
        }
        let ops = raw_spv[pos + 1..pos + wc].to_vec();
        pos += wc;

        if in_func || opcode == op::FUNCTION {
            if opcode == op::FUNCTION {
                in_func = true;
            }
            if opcode == op::FUNCTION_END {
                in_func = false;
            }
            module.functions.push(RawInst::new(opcode, ops));
            continue;
        }

        match opcode {
            op::CAPABILITY => {
                if let Some(&c) = ops.first() {
                    module.ensure_cap(c);
                }
            }
            op::EXTENSION => {
                let name = decode_str(&ops);
                if !is_core_1_6_extension(&name) {
                    module.ensure_ext(&name);
                }
            }
            op::EXT_INST_IMPORT => module.ext_imports.push(RawInst::new(opcode, ops)),
            op::MEMORY_MODEL => {}
            op::ENTRY_POINT => module.entry_points.push(RawInst::new(opcode, ops)),
            op::EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                module.exec_modes.push(RawInst::new(opcode, ops));
            }
            op::STRING
            | op::SOURCE_EXTENSION
            | op::SOURCE
            | op::SOURCE_CONTINUED
            | op::NAME
            | op::MEMBER_NAME
            | OP_MODULE_PROCESSED => module.debug.push(RawInst::new(opcode, ops)),
            op::DECORATE => {
                if ops.len() >= 3 {
                    match ops[1] {
                        dec::DESCRIPTOR_SET => {
                            var_set.insert(ops[0], ops[2]);
                        }
                        dec::BINDING => {
                            var_binding.insert(ops[0], ops[2]);
                        }
                        _ => {}
                    }
                }
                module.annotations.push(RawInst::new(opcode, ops));
            }
            op::MEMBER_DECORATE => {
                if ops.len() >= 3 {
                    if ops[2] == dec::OFFSET && ops.len() >= 4 {
                        struct_member_offsets.insert((ops[0], ops[1]), ops[3]);
                    } else {
                        struct_member_decs
                            .entry((ops[0], ops[1]))
                            .or_default()
                            .push((ops[2], ops[3..].to_vec()));
                    }
                }
                module.annotations.push(RawInst::new(opcode, ops));
            }
            op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING => module.annotations.push(RawInst::new(opcode, ops)),
            _ => {
                match opcode {
                    op::TYPE_BOOL if !ops.is_empty() => {
                        module.ty_bool.get_or_insert(ops[0]);
                        type_info.insert(ops[0], TypeInfo::Bool);
                    }
                    op::TYPE_INT if ops.len() >= 3 => {
                        let signed = ops[2] != 0;
                        match (ops[1], signed) {
                            (32, false) => {
                                module.ty_u32.get_or_insert(ops[0]);
                            }
                            (32, true) => {
                                module.ty_i32.get_or_insert(ops[0]);
                            }
                            (64, false) => {
                                module.ty_u64.get_or_insert(ops[0]);
                            }
                            _ => {}
                        }
                        type_info.insert(
                            ops[0],
                            TypeInfo::Int {
                                width: ops[1],
                                signed,
                            },
                        );
                    }
                    op::TYPE_POINTER if ops.len() >= 3 => {
                        module.ptr_cache.entry((ops[1], ops[2])).or_insert(ops[0]);
                        type_info.insert(
                            ops[0],
                            TypeInfo::Pointer {
                                _storage: ops[1],
                                pointee: ops[2],
                            },
                        );
                    }
                    op::TYPE_RUNTIME_ARRAY if ops.len() >= 2 => {
                        type_info.insert(ops[0], TypeInfo::RuntimeArray { elem: ops[1] });
                    }
                    op::TYPE_IMAGE if ops.len() >= 8 => {
                        type_info.insert(
                            ops[0],
                            TypeInfo::Image {
                                dim: ops[2],
                                sampled: ops[6],
                            },
                        );
                    }
                    op::TYPE_SAMPLER if !ops.is_empty() => {
                        type_info.insert(ops[0], TypeInfo::Sampler);
                    }
                    op::TYPE_STRUCT if !ops.is_empty() => {
                        type_info.insert(
                            ops[0],
                            TypeInfo::Struct {
                                fields: ops[1..].to_vec(),
                            },
                        );
                    }
                    op::TYPE_ACCELERATION_STRUCTURE_KHR if !ops.is_empty() => {
                        module.ty_as.get_or_insert(ops[0]);
                        type_info.insert(ops[0], TypeInfo::AccelerationStructure);
                    }
                    op::CONSTANT if ops.len() >= 3 => match type_info.get(&ops[0]) {
                        Some(TypeInfo::Int {
                            width: 32,
                            signed: false,
                        }) => {
                            module.const_u32.entry(ops[2]).or_insert(ops[1]);
                            const_int_val.insert(ops[1], ops[2]);
                        }
                        Some(TypeInfo::Int {
                            width: 32,
                            signed: true,
                        }) => {
                            module.const_i32.entry(ops[2] as i32).or_insert(ops[1]);
                            const_int_val.insert(ops[1], ops[2]);
                        }
                        Some(TypeInfo::Int {
                            width: 64,
                            signed: false,
                        }) if ops.len() >= 4 => {
                            let v = u64::from(ops[2]) | (u64::from(ops[3]) << 32);
                            module.const_u64.entry(v).or_insert(ops[1]);
                        }
                        _ => {}
                    },
                    op::VARIABLE if ops.len() >= 3 => {
                        global_vars.insert(ops[1], (ops[0], ops[2]));
                    }
                    _ => {
                        if let Some(&id) = ops.first()
                            && matches!(opcode, 19..=38 | op::TYPE_RAY_QUERY_KHR)
                        {
                            type_info.insert(id, TypeInfo::Other);
                        }
                    }
                }
                module.globals.push(RawInst::new(opcode, ops));
            }
        }
    }

    module.ensure_cap(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    module.ensure_cap(cap::VULKAN_MEMORY_MODEL);
    module.ensure_cap(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);

    let sampler_set = if stage == HwStage::Ps {
        SET_SAMPLERS_PS
    } else {
        SET_SAMPLERS_STAGE0
    };

    let mut bindless_remap: HashMap<SpvId, u32> = HashMap::new();
    let mut sampler_remap: HashMap<SpvId, (u32, u32)> = HashMap::new();
    let mut user_data_var: Option<SpvId> = None;
    let mut bda_vars: HashMap<SpvId, BdaSource> = HashMap::new();
    let mut rtas_vars: HashMap<SpvId, u32> = HashMap::new();
    let mut existing_tlas_heap: Option<SpvId> = None;

    let mut sorted_vars: Vec<SpvId> = global_vars.keys().copied().collect();
    sorted_vars.sort_unstable();

    for var_id in sorted_vars {
        let (ptr_ty, sc) = global_vars[&var_id];
        let Some(&set) = var_set.get(&var_id) else {
            continue;
        };
        let Some(&binding) = var_binding.get(&var_id) else {
            continue;
        };
        let pointee = match type_info.get(&ptr_ty) {
            Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
            _ => continue,
        };

        if set == 0 && binding == 0 {
            if let Some(TypeInfo::RuntimeArray { elem }) = type_info.get(&pointee) {
                let new_bind = match type_info.get(elem) {
                    Some(TypeInfo::Image { dim: d, sampled }) => match (*d, *sampled) {
                        (d, 1) if d != dim::BUFFER => BIND_SAMPLED_IMAGE,
                        (d, 2) if d != dim::BUFFER => BIND_STORAGE_IMAGE,
                        (dim::BUFFER, 1) => BIND_UNIFORM_TEXEL,
                        (dim::BUFFER, 2) => BIND_STORAGE_TEXEL,
                        _ => BIND_SAMPLED_IMAGE,
                    },
                    Some(TypeInfo::Struct { .. }) => BIND_STORAGE_BUFFER,
                    Some(TypeInfo::Sampler) => BIND_SAMPLER_HEAP,
                    Some(TypeInfo::AccelerationStructure) => {
                        existing_tlas_heap.get_or_insert(var_id);
                        BIND_TLAS
                    }
                    _ => BIND_STORAGE_BUFFER,
                };
                bindless_remap.insert(var_id, new_bind);
            } else if sc == storage::UNIFORM
                && matches!(type_info.get(&pointee), Some(TypeInfo::Struct { .. }))
            {
                user_data_var = Some(var_id);
            }
        } else if set == 0 && binding == 4 {
            bindless_remap.insert(var_id, BIND_SAMPLER_HEAP);
        } else if set == 0 && binding == 100 && sc == storage::UNIFORM {
            user_data_var = Some(var_id);
        } else if set == 0 && (200..264).contains(&binding) {
            sampler_remap.insert(var_id, (sampler_set, binding - 200));
        } else if set == 1 {
            match binding {
                252 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_TABLES));
                }
                253 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_SHIFTS));
                }
                254 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_MEMORY));
                }
                255 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_STRIDES));
                }
                552 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_RT_COUNTS));
                }
                553 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_FAULTS));
                }
                554 => {
                    bda_vars.insert(var_id, BdaSource::Global(GLOBAL_OFF_POOL));
                }
                548..=551 => {
                    let k = binding - 548;
                    bda_vars.insert(var_id, BdaSource::Root(ROOT_OFF_INSTANCES + 16 * k));
                }
                248..=251 => {
                    rtas_vars.insert(var_id, binding - 248);
                }
                _ => {}
            }
        }
    }

    let needs_globals_bda = !bda_vars.is_empty();
    let needs_root_bda =
        !rtas_vars.is_empty() || bda_vars.values().any(|s| matches!(s, BdaSource::Root(_)));
    let needs_pc = user_data_var.is_some() || needs_globals_bda || needs_root_bda;

    let mut removed_vars: HashSet<SpvId> = HashSet::new();
    if let Some(ud) = user_data_var {
        removed_vars.insert(ud);
    }
    for &v in bda_vars.keys() {
        removed_vars.insert(v);
    }
    for &v in rtas_vars.keys() {
        removed_vars.insert(v);
    }

    for ann in &mut module.annotations {
        if ann.opcode == op::DECORATE && ann.operands.len() >= 3 {
            let target = ann.operands[0];
            if let Some(&new_bind) = bindless_remap.get(&target) {
                match ann.operands[1] {
                    dec::DESCRIPTOR_SET => ann.operands[2] = SET_BINDLESS,
                    dec::BINDING => ann.operands[2] = new_bind,
                    _ => {}
                }
            } else if let Some(&(new_set, new_bind)) = sampler_remap.get(&target) {
                match ann.operands[1] {
                    dec::DESCRIPTOR_SET => ann.operands[2] = new_set,
                    dec::BINDING => ann.operands[2] = new_bind,
                    _ => {}
                }
            }
        }
    }

    if !removed_vars.is_empty() {
        module.annotations.retain(|ann| {
            !(ann.opcode == op::DECORATE
                && ann
                    .operands
                    .first()
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        module.debug.retain(|dbg| {
            !(dbg.opcode == op::NAME
                && dbg
                    .operands
                    .first()
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        module.globals.retain(|g| {
            !(g.opcode == op::VARIABLE
                && g.operands
                    .get(1)
                    .is_some_and(|id| removed_vars.contains(id)))
        });
        for ep in &mut module.entry_points {
            if ep.operands.len() >= 3 {
                let name_words = string_word_len(&ep.operands[2..]);
                let iface_start = 2 + name_words;
                let mut kept = ep.operands[..iface_start].to_vec();
                for &id in &ep.operands[iface_start..] {
                    if !removed_vars.contains(&id) {
                        kept.push(id);
                    }
                }
                ep.operands = kept;
            }
        }
    }

    let (ud_member_base, ud_byte_base, root_member_idx) = match stage {
        HwStage::Cs => (2u32, PC_OFF_CS_UD, 1u32),
        HwStage::Ps => (4u32, PC_OFF_PS_UD, 2u32),
        _ => (4u32, PC_OFF_STAGE0_UD, 1u32),
    };

    let pc_var = if needs_pc {
        let u64_ty = module.ensure_ty_u64();
        let mut fields = Vec::new();
        let mut offsets = Vec::new();
        fields.push(u64_ty);
        offsets.push(0u32);
        fields.push(u64_ty);
        offsets.push(8u32);
        if stage != HwStage::Cs {
            fields.push(u64_ty);
            offsets.push(16u32);
            fields.push(u64_ty);
            offsets.push(24u32);
        }

        let mut extra_member_decs: Vec<(u32, u32, Vec<u32>)> = Vec::new();
        if let Some(ud_id) = user_data_var {
            let (ud_ptr_ty, _) = global_vars[&ud_id];
            let orig_cb_ty = match type_info.get(&ud_ptr_ty) {
                Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                _ => {
                    return Err(ShaderError::Malformed(
                        "b0 UserData variable lacks pointer type",
                    ));
                }
            };
            let orig_fields = match type_info.get(&orig_cb_ty) {
                Some(TypeInfo::Struct { fields }) => fields.clone(),
                _ => {
                    return Err(ShaderError::Malformed(
                        "b0 UserData pointee is not a struct",
                    ));
                }
            };
            for (m, &fty) in orig_fields.iter().enumerate() {
                let m_u32 = m as u32;
                let new_m = ud_member_base + m_u32;
                let orig_off = struct_member_offsets
                    .get(&(orig_cb_ty, m_u32))
                    .copied()
                    .unwrap_or(0);
                fields.push(fty);
                offsets.push(ud_byte_base + orig_off);
                if let Some(decs) = struct_member_decs.get(&(orig_cb_ty, m_u32)) {
                    for (d, extra) in decs {
                        extra_member_decs.push((new_m, *d, extra.clone()));
                    }
                }
            }
        }

        let pc_struct_ty = module.alloc_id();
        let mut struct_ops = Vec::with_capacity(1 + fields.len());
        struct_ops.push(pc_struct_ty);
        struct_ops.extend_from_slice(&fields);
        module
            .globals
            .push(RawInst::new(op::TYPE_STRUCT, struct_ops));
        module
            .annotations
            .push(RawInst::new(op::DECORATE, vec![pc_struct_ty, dec::BLOCK]));
        for (i, &off) in offsets.iter().enumerate() {
            module.annotations.push(RawInst::new(
                op::MEMBER_DECORATE,
                vec![pc_struct_ty, i as u32, dec::OFFSET, off],
            ));
        }
        for (m, d, extra) in extra_member_decs {
            let mut mops = vec![pc_struct_ty, m, d];
            mops.extend_from_slice(&extra);
            module
                .annotations
                .push(RawInst::new(op::MEMBER_DECORATE, mops));
        }

        let ptr_pc_struct = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pc_struct_ty);
        let var_id = module.alloc_id();
        module.globals.push(RawInst::new(
            op::VARIABLE,
            vec![ptr_pc_struct, var_id, storage::PUSH_CONSTANT],
        ));
        for ep in &mut module.entry_points {
            ep.operands.push(var_id);
        }
        Some(var_id)
    } else {
        None
    };

    let tlas_heap_var = if !rtas_vars.is_empty() {
        if let Some(existing) = existing_tlas_heap {
            Some(existing)
        } else {
            module.ensure_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
            let as_ty = module.ensure_ty_as();
            let rarr_ty = module.alloc_id();
            module
                .globals
                .push(RawInst::new(op::TYPE_RUNTIME_ARRAY, vec![rarr_ty, as_ty]));
            let ptr_ty = module.ensure_ty_ptr(storage::UNIFORM_CONSTANT, rarr_ty);
            let var_id = module.alloc_id();
            module.globals.push(RawInst::new(
                op::VARIABLE,
                vec![ptr_ty, var_id, storage::UNIFORM_CONSTANT],
            ));
            module.annotations.push(RawInst::new(
                op::DECORATE,
                vec![var_id, dec::DESCRIPTOR_SET, SET_BINDLESS],
            ));
            module.annotations.push(RawInst::new(
                op::DECORATE,
                vec![var_id, dec::BINDING, BIND_TLAS],
            ));
            for ep in &mut module.entry_points {
                ep.operands.push(var_id);
            }
            Some(var_id)
        }
    } else {
        None
    };

    let entry_fn_id = module
        .entry_points
        .first()
        .and_then(|ep| ep.operands.get(1).copied())
        .unwrap_or(0);

    let mut bda_var_list: Vec<(SpvId, BdaSource)> =
        bda_vars.iter().map(|(&k, &v)| (k, v)).collect();
    bda_var_list.sort_by_key(|&(id, _)| id);
    let mut rtas_var_list: Vec<(SpvId, u32)> = rtas_vars.iter().map(|(&k, &v)| (k, v)).collect();
    rtas_var_list.sort_by_key(|&(id, _)| id);

    let mut prelude: Vec<RawInst> = Vec::new();
    let mut bda_loaded: HashMap<SpvId, (SpvId, SpvId)> = HashMap::new();
    let mut rtas_slot_loaded: HashMap<SpvId, SpvId> = HashMap::new();
    let mut sink_va: Option<SpvId> = None;

    if needs_globals_bda || needs_root_bda {
        let pc_id = pc_var.expect("pc_var required for BDA");
        let u64_ty = module.ensure_ty_u64();
        let u32_ty = module.ensure_ty_u32();
        let ptr_pc_u64 = module.ensure_ty_ptr(storage::PUSH_CONSTANT, u64_ty);
        let ptr_psb_u64 = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, u64_ty);
        let ptr_psb_u32 = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, u32_ty);

        let globals_bda_val = if needs_globals_bda {
            let c0 = module.ensure_const_u32(0);
            let p = module.alloc_id();
            prelude.push(RawInst::new(
                op::ACCESS_CHAIN,
                vec![ptr_pc_u64, p, pc_id, c0],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(op::LOAD, vec![u64_ty, v, p]));
            Some(v)
        } else {
            None
        };

        let root_bda_val = if needs_root_bda {
            let cm = module.ensure_const_u32(root_member_idx);
            let p = module.alloc_id();
            prelude.push(RawInst::new(
                op::ACCESS_CHAIN,
                vec![ptr_pc_u64, p, pc_id, cm],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(op::LOAD, vec![u64_ty, v, p]));
            Some(v)
        } else {
            None
        };

        if !bda_var_list.is_empty() {
            let base_bda = globals_bda_val.expect("globals_bda");
            let c_off = module.ensure_const_u64(u64::from(GLOBAL_OFF_SINK_VA));
            let sink_off_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::I_ADD,
                vec![u64_ty, sink_off_addr, base_bda, c_off],
            ));
            let sink_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u64, sink_ptr, sink_off_addr],
            ));
            let v = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u64_ty, v, sink_ptr, mem_op::ALIGNED, 8],
            ));
            sink_va = Some(v);
        }

        for (var_id, src) in bda_var_list {
            let (base_bda, off) = match src {
                BdaSource::Global(o) => (globals_bda_val.expect("globals_bda"), o),
                BdaSource::Root(o) => (root_bda_val.expect("root_bda"), o),
            };
            let desc_addr = if off == 0 {
                base_bda
            } else {
                let c_off = module.ensure_const_u64(u64::from(off));
                let a = module.alloc_id();
                prelude.push(RawInst::new(op::I_ADD, vec![u64_ty, a, base_bda, c_off]));
                a
            };
            let addr_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u64, addr_ptr, desc_addr],
            ));
            let buf_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u64_ty, buf_addr, addr_ptr, mem_op::ALIGNED, 8],
            ));

            let c8 = module.ensure_const_u64(8);
            let size_addr = module.alloc_id();
            prelude.push(RawInst::new(
                op::I_ADD,
                vec![u64_ty, size_addr, desc_addr, c8],
            ));
            let size_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u32, size_ptr, size_addr],
            ));
            let buf_size = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u32_ty, buf_size, size_ptr, mem_op::ALIGNED, 4],
            ));
            bda_loaded.insert(var_id, (buf_addr, buf_size));
        }

        for (var_id, k) in rtas_var_list {
            let base_bda = root_bda_val.expect("root_bda");
            let off = ROOT_OFF_RTAS_SLOTS + 4 * k;
            let slot_addr = if off == 0 {
                base_bda
            } else {
                let c_off = module.ensure_const_u64(u64::from(off));
                let a = module.alloc_id();
                prelude.push(RawInst::new(op::I_ADD, vec![u64_ty, a, base_bda, c_off]));
                a
            };
            let slot_ptr = module.alloc_id();
            prelude.push(RawInst::new(
                op::CONVERT_U_TO_PTR,
                vec![ptr_psb_u32, slot_ptr, slot_addr],
            ));
            let slot_val = module.alloc_id();
            prelude.push(RawInst::new(
                op::LOAD,
                vec![u32_ty, slot_val, slot_ptr, mem_op::ALIGNED, 4],
            ));
            rtas_slot_loaded.insert(var_id, slot_val);
        }
    }

    let old_funcs = std::mem::take(&mut module.functions);
    let mut new_funcs: Vec<RawInst> = Vec::with_capacity(old_funcs.len() + prelude.len() + 64);
    let mut remapped_ud_ptrs: HashSet<SpvId> = HashSet::new();
    let mut bda_ptrs: HashMap<SpvId, SpvId> = HashMap::new();

    let mut in_entry_fn = false;
    let mut in_entry_block = false;
    let mut prelude_inserted = false;

    for mut inst in old_funcs {
        match inst.opcode {
            op::FUNCTION => {
                in_entry_fn = inst.operands.get(1).copied() == Some(entry_fn_id);
                in_entry_block = false;
                new_funcs.push(inst);
                continue;
            }
            op::FUNCTION_END => {
                in_entry_fn = false;
                in_entry_block = false;
                new_funcs.push(inst);
                continue;
            }
            op::LABEL => {
                if in_entry_fn && !prelude_inserted {
                    in_entry_block = true;
                } else {
                    in_entry_block = false;
                }
                new_funcs.push(inst);
                continue;
            }
            op::VARIABLE if in_entry_block => {
                new_funcs.push(inst);
                continue;
            }
            _ => {
                if in_entry_block && !prelude_inserted {
                    new_funcs.extend(prelude.iter().cloned());
                    prelude_inserted = true;
                    in_entry_block = false;
                }
            }
        }

        if matches!(inst.opcode, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN)
            && inst.operands.len() >= 4
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let base = inst.operands[2];

            if user_data_var == Some(base) {
                let pc_id = pc_var.expect("pc_var");
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => {
                        return Err(ShaderError::Malformed(
                            "b0 UserData OpAccessChain result is not a pointer",
                        ));
                    }
                };
                let new_ptr_ty = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pointee);
                let orig_member = const_int_val.get(&inst.operands[3]).copied().unwrap_or(0);
                let shifted_member = module.ensure_const_i32((ud_member_base + orig_member) as i32);
                inst.operands[0] = new_ptr_ty;
                inst.operands[2] = pc_id;
                inst.operands[3] = shifted_member;
                remapped_ud_ptrs.insert(res_id);
                new_funcs.push(inst);
                continue;
            }

            if remapped_ud_ptrs.contains(&base) {
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => {
                        return Err(ShaderError::Malformed(
                            "chained UserData OpAccessChain result is not a pointer",
                        ));
                    }
                };
                let new_ptr_ty = module.ensure_ty_ptr(storage::PUSH_CONSTANT, pointee);
                inst.operands[0] = new_ptr_ty;
                remapped_ud_ptrs.insert(res_id);
                new_funcs.push(inst);
                continue;
            }

            if let Some(&(buf_addr, buf_size)) = bda_loaded.get(&base)
                && inst.operands.len() >= 5
            {
                let elem_idx = inst.operands[4];
                let pointee = match type_info.get(&res_ty) {
                    Some(TypeInfo::Pointer { pointee, .. }) => *pointee,
                    _ => module.ensure_ty_u32(),
                };
                let u32_ty = module.ensure_ty_u32();
                let u64_ty = module.ensure_ty_u64();
                let bool_ty = module.ensure_ty_bool();
                let ptr_psb = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, pointee);
                let c2 = module.ensure_const_u32(2);

                let num_elems = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SHIFT_RIGHT_LOGICAL,
                    vec![u32_ty, num_elems, buf_size, c2],
                ));
                let in_bounds = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::U_LESS_THAN,
                    vec![bool_ty, in_bounds, elem_idx, num_elems],
                ));
                let byte_off = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SHIFT_LEFT_LOGICAL,
                    vec![u32_ty, byte_off, elem_idx, c2],
                ));
                let off64 = module.alloc_id();
                new_funcs.push(RawInst::new(op::U_CONVERT, vec![u64_ty, off64, byte_off]));
                let elem_addr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::I_ADD,
                    vec![u64_ty, elem_addr, buf_addr, off64],
                ));
                let sink_addr = sink_va.expect("sink_va");
                let safe_addr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::SELECT,
                    vec![u64_ty, safe_addr, in_bounds, elem_addr, sink_addr],
                ));
                new_funcs.push(RawInst::new(
                    op::CONVERT_U_TO_PTR,
                    vec![ptr_psb, res_id, safe_addr],
                ));
                bda_ptrs.insert(res_id, in_bounds);
                continue;
            }
        }

        if inst.opcode == op::COPY_OBJECT && inst.operands.len() >= 3 {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let src = inst.operands[2];
            if remapped_ud_ptrs.contains(&src)
                && let Some(TypeInfo::Pointer { pointee, .. }) = type_info.get(&res_ty)
            {
                inst.operands[0] = module.ensure_ty_ptr(storage::PUSH_CONSTANT, *pointee);
                remapped_ud_ptrs.insert(res_id);
            } else if let Some(&in_bounds) = bda_ptrs.get(&src)
                && let Some(TypeInfo::Pointer { pointee, .. }) = type_info.get(&res_ty)
            {
                inst.operands[0] = module.ensure_ty_ptr(storage::PHYSICAL_STORAGE_BUFFER, *pointee);
                bda_ptrs.insert(res_id, in_bounds);
            }
        }

        if inst.opcode == op::ARRAY_LENGTH
            && inst.operands.len() >= 4
            && let Some(&(_, buf_size)) = bda_loaded.get(&inst.operands[2])
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let c2 = module.ensure_const_u32(2);
            new_funcs.push(RawInst::new(
                op::SHIFT_RIGHT_LOGICAL,
                vec![res_ty, res_id, buf_size, c2],
            ));
            continue;
        }

        if inst.opcode == op::LOAD && inst.operands.len() >= 3 {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let ptr = inst.operands[2];

            if let Some(&tlas_slot) = rtas_slot_loaded.get(&ptr) {
                let heap_var = tlas_heap_var.expect("tlas_heap_var");
                let ptr_as = module.ensure_ty_ptr(storage::UNIFORM_CONSTANT, res_ty);
                let as_ptr = module.alloc_id();
                new_funcs.push(RawInst::new(
                    op::ACCESS_CHAIN,
                    vec![ptr_as, as_ptr, heap_var, tlas_slot],
                ));
                inst.operands[2] = as_ptr;
                new_funcs.push(inst);
                continue;
            }

            if let Some(&in_bounds) = bda_ptrs.get(&ptr) {
                ensure_aligned_operand(&mut inst.operands, 3, 4);
                let u32_ty = module.ensure_ty_u32();
                if res_ty == u32_ty {
                    let raw_id = module.alloc_id();
                    inst.operands[1] = raw_id;
                    let c0 = module.ensure_const_u32(0);
                    new_funcs.push(inst);
                    new_funcs.push(RawInst::new(
                        op::SELECT,
                        vec![u32_ty, res_id, in_bounds, raw_id, c0],
                    ));
                    continue;
                }
                new_funcs.push(inst);
                continue;
            }
        }

        if inst.opcode == op::ATOMIC_LOAD
            && inst.operands.len() >= 5
            && let Some(&in_bounds) = bda_ptrs.get(&inst.operands[2])
        {
            let res_ty = inst.operands[0];
            let res_id = inst.operands[1];
            let u32_ty = module.ensure_ty_u32();
            if res_ty == u32_ty {
                let raw_id = module.alloc_id();
                inst.operands[1] = raw_id;
                let c0 = module.ensure_const_u32(0);
                new_funcs.push(inst);
                new_funcs.push(RawInst::new(
                    op::SELECT,
                    vec![u32_ty, res_id, in_bounds, raw_id, c0],
                ));
                continue;
            }
        }

        if inst.opcode == op::STORE
            && inst.operands.len() >= 2
            && bda_ptrs.contains_key(&inst.operands[0])
        {
            ensure_aligned_operand(&mut inst.operands, 2, 4);
        }

        new_funcs.push(inst);
    }

    module.functions = new_funcs;
    let out = module.serialize();
    if validate_spirv(&out).is_err() {
        return Err(ShaderError::Malformed(
            "remapped DXC SPIR-V failed structural validation",
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_spirv::builder::SpvBuilder;
    use crate::emit_spirv::types::{ImageKey, ScalarTy, TypeKey, exec_mode, exec_model};

    fn minimal_compute_spv() -> Vec<u32> {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
        let entry = b.new_block();
        b.terminate_return(entry);
        b.finish(&[entry]).0
    }

    #[test]
    fn validates_minimal_compute_module() {
        let spv = minimal_compute_spv();
        assert_eq!(validate_spirv(&spv), Ok(()));
    }

    #[test]
    fn rejects_bad_header_fields() {
        assert!(validate_spirv(&[SPIRV_MAGIC, SPIRV_VERSION_1_6]).is_err());

        let mut spv = minimal_compute_spv();
        spv[0] = 0x1234_5678;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[1] = 0x0001_0700;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[3] = 0;
        assert!(validate_spirv(&spv).is_err());

        let mut spv = minimal_compute_spv();
        spv[4] = 1;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_truncated_instruction() {
        let mut spv = minimal_compute_spv();
        spv.pop();
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_texel_pointer_on_unknown_format() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let img_ty = b.ty(TypeKey::Image(ImageKey {
            sampled_ty: ScalarTy::U32,
            dim: dim::DIM_2D,
            depth: 0,
            arrayed: false,
            ms: false,
            sampled: 2,
            format: img_fmt::UNKNOWN,
        }));
        let ptr_img = b.ty_ptr(storage::UNIFORM_CONSTANT, img_ty);
        let var = b.add_global_var(ptr_img, storage::UNIFORM_CONSTANT);
        let u32_ty = b.ty_u32();
        let ptr_u32 = b.ty_ptr(storage::UNIFORM_CONSTANT, u32_ty);
        let v2u = b.ty_vec(ScalarTy::U32, 2);
        let c0 = b.const_u32(0);
        let coord = b.const_composite(v2u, &[c0, c0]);
        let entry = b.new_block();
        b.emit_res(entry, op::IMAGE_TEXEL_POINTER, ptr_u32, &[var, coord, c0]);
        b.terminate_return(entry);
        let spv = b.finish(&[entry]).0;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn rejects_psb_load_without_aligned() {
        let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[1, 1, 1]);
        let u32_ty = b.ty_u32();
        let ptr_psb = b.ty_psb_ptr(u32_ty, false);
        let addr = b.const_u64(0x1000);
        let entry = b.new_block();
        let p = b.emit_res(entry, op::CONVERT_U_TO_PTR, ptr_psb, &[addr]);
        b.emit_res(entry, op::LOAD, u32_ty, &[p]);
        b.terminate_return(entry);
        let spv = b.finish(&[entry]).0;
        assert!(validate_spirv(&spv).is_err());
    }

    #[test]
    fn remaps_dxc_bindings_ud_and_bda() {
        let mut b = SpvBuilder::new_logical(exec_model::GL_COMPUTE);
        b.require_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
        b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);

        let u32_ty = b.ty_u32();
        let v4u_ty = b.ty_vec(ScalarTy::U32, 4);
        let ud_arr = b.ty(TypeKey::Array(v4u_ty, 2));
        b.decorate(ud_arr, dec::ARRAY_STRIDE, &[16]);
        let ud_st = b.ty(TypeKey::Struct {
            fields: vec![ud_arr],
            block: true,
            offsets: vec![0],
        });
        let ud_ptr = b.ty_ptr(storage::UNIFORM, ud_st);
        let ud_var = b.add_global_var(ud_ptr, storage::UNIFORM);
        b.decorate(ud_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(ud_var, dec::BINDING, &[100]);

        let samp_ty = b.ty(TypeKey::Sampler);
        let samp_ptr = b.ty_ptr(storage::UNIFORM_CONSTANT, samp_ty);
        let s0_var = b.add_global_var(samp_ptr, storage::UNIFORM_CONSTANT);
        b.decorate(s0_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(s0_var, dec::BINDING, &[200]);

        let rarr_u32 = b.ty(TypeKey::RuntimeArray {
            elem: u32_ty,
            stride: Some(4),
        });
        let bab_st = b.ty(TypeKey::Struct {
            fields: vec![rarr_u32],
            block: true,
            offsets: vec![0],
        });
        let bab_ptr = b.ty_ptr(storage::STORAGE_BUFFER, bab_st);
        let t252_var = b.add_global_var(bab_ptr, storage::STORAGE_BUFFER);
        b.decorate(t252_var, dec::DESCRIPTOR_SET, &[1]);
        b.decorate(t252_var, dec::BINDING, &[252]);

        let img_ty = b.ty(TypeKey::Image(ImageKey {
            sampled_ty: ScalarTy::F32,
            dim: dim::DIM_2D,
            depth: 0,
            arrayed: false,
            ms: false,
            sampled: 2,
            format: img_fmt::R32F,
        }));
        let rarr_img = b.ty(TypeKey::RuntimeArray {
            elem: img_ty,
            stride: None,
        });
        let ptr_heap = b.ty_ptr(storage::UNIFORM_CONSTANT, rarr_img);
        let heap_var = b.add_global_var(ptr_heap, storage::UNIFORM_CONSTANT);
        b.decorate(heap_var, dec::DESCRIPTOR_SET, &[0]);
        b.decorate(heap_var, dec::BINDING, &[0]);

        let entry = b.new_block();
        let c0 = b.const_u32(0);
        let ptr_ud_v4 = b.ty_ptr(storage::UNIFORM, v4u_ty);
        let ud_p = b.emit_res(entry, op::ACCESS_CHAIN, ptr_ud_v4, &[ud_var, c0, c0]);
        let _ud_v = b.emit_res(entry, op::LOAD, v4u_ty, &[ud_p]);

        let ptr_sb_u32 = b.ty_ptr(storage::STORAGE_BUFFER, u32_ty);
        let tab_p = b.emit_res(entry, op::ACCESS_CHAIN, ptr_sb_u32, &[t252_var, c0, c0]);
        let _tab_v = b.emit_res(entry, op::LOAD, u32_ty, &[tab_p]);
        b.terminate_return(entry);

        let raw = b.finish(&[entry]).0;
        let remapped = remap_dxc_spirv(&raw, HwStage::Cs).expect("remap succeeds");
        assert_eq!(validate_spirv(&remapped), Ok(()));
    }
}
