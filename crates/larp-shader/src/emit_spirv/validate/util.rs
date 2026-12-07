use super::*;

pub(super) fn decode_str(words: &[u32]) -> String {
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

pub(super) fn string_word_len(words: &[u32]) -> usize {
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

pub(super) fn is_core_1_6_extension(name: &str) -> bool {
    matches!(
        name,
        "SPV_KHR_vulkan_memory_model"
            | "SPV_KHR_physical_storage_buffer"
            | "SPV_EXT_descriptor_indexing"
            | "SPV_KHR_shader_draw_parameters"
            | "SPV_EXT_demote_to_helper_invocation"
    )
}

pub(super) fn ensure_aligned_operand(operands: &mut Vec<u32>, mem_op_idx: usize, align: u32) {
    if operands.len() <= mem_op_idx {
        operands.push(mem_op::ALIGNED);
        operands.push(align);
    } else if (operands[mem_op_idx] & mem_op::ALIGNED) == 0 {
        operands[mem_op_idx] |= mem_op::ALIGNED;
        // Volatile (bit 0) carries no literal, so Aligned's literal always sits at mem_op_idx + 1.
        operands.insert(mem_op_idx + 1, align);
    }
}
