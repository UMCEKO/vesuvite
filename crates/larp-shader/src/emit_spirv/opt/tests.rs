
    use super::super::builder::SpvBuilder;
    use super::super::types::{ScalarTy, TypeKey, builtin, cap, dec, exec_mode, op, storage};
    use super::super::validate::validate_spirv;

    fn count_fn_vars(spv: &[u32]) -> usize {
        let mut n = 0;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::VARIABLE && wc >= 4 && spv[i + 3] == storage::FUNCTION {
                n += 1;
            }
            i += wc;
        }
        n
    }

    fn count_op(spv: &[u32], target: u16) -> usize {
        let mut n = 0;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == target {
                n += 1;
            }
            i += wc;
        }
        n
    }

    fn run_spirv_val(spv: &[u32]) {
        let path = std::path::Path::new("/usr/bin/spirv-val");
        if !path.exists() {
            return;
        }
        let mut bytes = Vec::with_capacity(spv.len() * 4);
        for &w in spv {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut child = std::process::Command::new(path)
            .args(["--target-env", "vulkan1.3"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn spirv-val");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .expect("stdin")
                .write_all(&bytes)
                .expect("write spirv");
        }
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn main_block_ops(spv: &[u32]) -> std::collections::HashMap<u32, Vec<u16>> {
        let mut out: std::collections::HashMap<u32, Vec<u16>> = std::collections::HashMap::new();
        let mut main_id = 0u32;
        let mut in_main = false;
        let mut cur_blk = 0u32;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            let opc = (spv[i] & 0xffff) as u16;
            if opc == op::ENTRY_POINT && wc >= 3 {
                main_id = spv[i + 2];
            } else if opc == op::FUNCTION && wc >= 3 {
                in_main = spv[i + 2] == main_id;
                cur_blk = 0;
            } else if opc == op::FUNCTION_END {
                in_main = false;
            } else if in_main {
                if opc == op::LABEL && wc >= 2 {
                    cur_blk = spv[i + 1];
                    out.entry(cur_blk).or_default();
                } else if cur_blk != 0 {
                    out.entry(cur_blk).or_default().push(opc);
                }
            }
            i += wc;
        }
        out
    }

#[cfg(test)]
mod folding;
#[cfg(test)]
mod cfg_mem;
#[cfg(test)]
mod licm_bda;
#[cfg(test)]
mod sweep;
#[cfg(test)]
mod precise;
#[cfg(test)]
mod ssa_default;
