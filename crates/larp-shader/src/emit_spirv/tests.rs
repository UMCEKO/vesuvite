use super::*;

mod basics;
mod bench;
mod guard_reuse;
mod images;
mod sweeps;
mod wave_barriers;

    pub(super) fn run_spirv_val(words: &[u32]) {
        let path = std::path::Path::new("/usr/bin/spirv-val");
        if !path.exists() {
            return;
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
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

    pub(super) fn minimal_osg1_dxbc() -> Vec<u8> {
        let mut osg1 = Vec::new();
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&40u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&3u32.to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
        osg1.extend_from_slice(&0u32.to_le_bytes());
        osg1.extend_from_slice(b"SV_Position\0");

        let mut dxbc = Vec::new();
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        let part_off = 36u32;
        let total = part_off + 8 + osg1.len() as u32;
        dxbc.extend_from_slice(&total.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"OSG1");
        dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&osg1);
        dxbc
    }

    pub(super) fn with_host_wave32<R>(wave32: bool, f: impl FnOnce() -> R) -> R {
        let was = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(wave32));
        let r = f();
        crate::emit::lower::TEST_HOST_WAVE32.set(was);
        r
    }

    pub(super) fn count_spv_op(words: &[u32], target_op: u16) -> usize {
        let mut n = 0usize;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == target_op {
                n += 1;
            }
            i += wc;
        }
        n
    }

    pub(super) fn count_spv_op_in_entry(words: &[u32], target_op: u16) -> usize {
        let mut entry_fn = None;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::ENTRY_POINT && wc >= 3 {
                entry_fn = Some(words[i + 2]);
                break;
            }
            i += wc;
        }
        let Some(entry_fn) = entry_fn else {
            return 0;
        };
        let mut in_entry = false;
        let mut n = 0usize;
        i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::FUNCTION && wc >= 3 {
                in_entry = words[i + 2] == entry_fn;
            } else if opc == op::FUNCTION_END {
                in_entry = false;
            } else if in_entry && opc == target_op {
                n += 1;
            }
            i += wc;
        }
        n
    }

    pub(super) fn collect_barriers(words: &[u32]) -> Vec<(Option<u32>, Option<u32>, Option<u32>)> {
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if opc == op::CONSTANT && wc >= 4 {
                const_u32.insert(words[i + 2], words[i + 3]);
            } else if opc == op::CONTROL_BARRIER && wc >= 4 {
                out.push((
                    const_u32.get(&words[i + 1]).copied(),
                    const_u32.get(&words[i + 2]).copied(),
                    const_u32.get(&words[i + 3]).copied(),
                ));
            }
            i += wc;
        }
        out
    }

    pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut code = Vec::with_capacity(words.len() * 4);
        for &w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        code
    }

