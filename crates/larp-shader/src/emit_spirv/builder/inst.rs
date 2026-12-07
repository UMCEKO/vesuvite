
pub(super) fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = (1 + operands.len()) as u32;
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

pub(super) fn push_inst_with_prefix(out: &mut Vec<u32>, opcode: u16, prefix: &[u32], tail: &[u32]) {
    let count = (1 + prefix.len() + tail.len()) as u32;
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(prefix);
    out.extend_from_slice(tail);
}

pub(in crate::emit_spirv) fn encode_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_len = (bytes.len() + 1).div_ceil(4);
    let mut words = vec![0u32; word_len];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}
