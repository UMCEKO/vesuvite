use super::*;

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
