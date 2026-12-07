use super::*;
use crate::emit_spirv::types::{exec_mode, exec_model};
use crate::emit_spirv::validate::validate_spirv;

fn edge_offs() -> Vec<u32> {
    (0..=20u32).chain(0xFFFF_FFE0..=0xFFFF_FFFF).collect()
}

fn edge_sizes() -> Vec<u32> {
    (0..=24u32).chain(0xFFFF_FFE0..=0xFFFF_FFFF).collect()
}

fn old_all(aligned: u32, size: u32, non_null: bool, c: u32) -> bool {
    let end = aligned.wrapping_add(4 * c);
    (end >= aligned) && (end <= size) && non_null
}

fn new_scalar(aligned: u32, size: u32, non_null: bool) -> bool {
    (aligned < (size & !3u32)) && non_null
}

fn new_vec(aligned: u32, size: u32, non_null: bool, c: u32) -> bool {
    let has_room = size >= 4 * c;
    let in_off = aligned <= size.wrapping_sub(4 * c);
    has_room && in_off && non_null
}

fn old_elem(aligned: u32, size: u32, non_null: bool, k: u32) -> bool {
    let off_k = aligned.wrapping_add(4 * k);
    let end_k = off_k.wrapping_add(4);
    (off_k >= aligned) && (end_k >= off_k) && (end_k <= size) && non_null
}

fn new_elem(aligned: u32, size: u32, non_null: bool, k: u32) -> bool {
    let off_k = aligned.wrapping_add(4 * k);
    (off_k >= aligned) && (off_k < (size & !3u32)) && non_null
}

#[test]
fn bounds_test_models_agree_exhaustively() {
    let mut checked = 0u64;
    for off in edge_offs() {
        let aligned = off & !3u32;
        for size in edge_sizes() {
            for non_null in [false, true] {
                for c in [1u32, 2, 3, 4] {
                    let old = old_all(aligned, size, non_null, c);
                    assert_eq!(
                        old,
                        new_vec(aligned, size, non_null, c),
                        "vec off={off:#x} size={size:#x} nn={non_null} c={c}"
                    );
                    if c == 1 {
                        assert_eq!(
                            old,
                            new_scalar(aligned, size, non_null),
                            "scalar off={off:#x} size={size:#x} nn={non_null}"
                        );
                    }
                    assert_eq!(
                        old_elem(aligned, size, non_null, c - 1),
                        new_elem(aligned, size, non_null, c - 1),
                        "elem off={off:#x} size={size:#x} nn={non_null} k={}",
                        c - 1
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 53 * 57 * 2 * 4);
}

fn build_all_helpers_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new(exec_model::GL_COMPUTE);
    b.add_exec_mode(exec_mode::LOCAL_SIZE, &[32, 1, 1]);
    let addr = b.const_u64(0x1000);
    let zero_va = b.const_u64(0);
    let size = b.const_u32(64);
    let off = b.const_u32(8);
    let val = b.const_u32(7);
    let entry = b.new_block();
    for ro in [true, false] {
        b.call_bda_load_u32(entry, addr, size, off, zero_va, ro);
    }
    b.call_bda_store_u32(entry, addr, size, off, val, zero_va);
    for count in 2..=4u32 {
        let vec_ty = b.ty_vec(ScalarTy::U32, count as u8);
        let elems = vec![val; count as usize];
        let vec_val = b.const_composite(vec_ty, &elems);
        for ro in [true, false] {
            b.call_bda_load_vec(entry, addr, size, off, zero_va, ro, count);
        }
        b.call_bda_store_vec(entry, addr, size, off, vec_val, zero_va, count);
    }
    b.terminate_return(entry);
    b.finish(&[entry]).0
}

#[test]
fn all_bda_helpers_validate() {
    let spv = build_all_helpers_spv();
    assert_eq!(validate_spirv(&spv), Ok(()));

    let tool = std::path::Path::new("/usr/bin/spirv-val");
    if !tool.exists() {
        return;
    }
    let path = std::env::temp_dir().join(format!("larp_bda_helpers_{}.spv", std::process::id()));
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("write spv");
    let out = std::process::Command::new(tool)
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
