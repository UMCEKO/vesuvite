use super::*;

use crate::emit_spirv::ctx_eval::{
    GUARD_REUSE_HITS, GUARD_REUSE_OFF, GUARD_UP_MAX, GuardScope, atom_block_invariant,
};

type Cache = HashMap<(BlockId, bool, Bool), SpvId>;

fn cond() -> Bool {
    Bool::FALSE
}

fn selection(scope: &mut GuardScope, header: BlockId, then_blk: BlockId, merge_blk: BlockId) {
    scope.record_child(then_blk, header);
    scope.record_child(merge_blk, header);
}

#[test]
fn header_guard_is_visible_in_then_and_merge() {
    let mut scope = GuardScope::default();
    selection(&mut scope, 1, 2, 3);
    let mut cache = Cache::new();
    cache.insert((1, false, cond()), 100);
    assert_eq!(scope.lookup(&cache, 2, cond(), true), Some(100));
    assert_eq!(scope.lookup(&cache, 3, cond(), true), Some(100));
    assert_eq!(scope.lookup(&cache, 4, cond(), true), None);
}

#[test]
fn then_arm_guard_is_not_visible_in_merge() {
    let mut scope = GuardScope::default();
    selection(&mut scope, 1, 2, 3);
    selection(&mut scope, 2, 4, 5);
    let mut cache = Cache::new();
    cache.insert((2, false, cond()), 200);
    assert_eq!(scope.lookup(&cache, 4, cond(), true), Some(200));
    assert_eq!(scope.lookup(&cache, 5, cond(), true), Some(200));
    assert_eq!(scope.lookup(&cache, 3, cond(), true), None);
    assert_eq!(scope.ancestors(3).collect::<Vec<_>>(), vec![1]);
}

#[test]
fn ancestor_walk_stops_after_cap() {
    let mut scope = GuardScope::default();
    let depth = GUARD_UP_MAX as BlockId + 2;
    for b in 1..=depth {
        scope.record_child(b, b - 1);
    }
    let leaf = depth;
    assert_eq!(scope.ancestors(leaf).count(), GUARD_UP_MAX);
    let mut cache = Cache::new();
    cache.insert((leaf - GUARD_UP_MAX as BlockId, false, cond()), 7);
    assert_eq!(scope.lookup(&cache, leaf, cond(), true), Some(7));
    let mut cache = Cache::new();
    cache.insert((leaf - GUARD_UP_MAX as BlockId - 1, false, cond()), 8);
    assert_eq!(scope.lookup(&cache, leaf, cond(), true), None);
}

#[test]
fn ancestor_walk_survives_cycles() {
    let mut scope = GuardScope::default();
    scope.record_child(1, 1);
    assert!(!scope.has_parent(1));
    scope.record_child(2, 3);
    scope.record_child(3, 2);
    assert_eq!(scope.ancestors(2).collect::<Vec<_>>(), vec![3]);
}

#[test]
fn quad_atoms_never_cross_blocks() {
    let v = Value(9);
    for atom in [Atom::Quad(v), Atom::QuadLive(v)] {
        assert!(!atom_block_invariant(atom), "{atom:?}");
    }
    for atom in [
        Atom::Lane(v),
        Atom::Uniform(v),
        Atom::Phi(v),
        Atom::Opaque(v, v),
        Atom::Constant(0xF0),
    ] {
        assert!(atom_block_invariant(atom), "{atom:?}");
    }
    let mut scope = GuardScope::default();
    selection(&mut scope, 1, 2, 3);
    let mut cache = Cache::new();
    cache.insert((1, false, cond()), 100);
    let cross = atom_block_invariant(Atom::QuadLive(v));
    assert_eq!(scope.lookup(&cache, 2, cond(), cross), None);
    assert_eq!(scope.lookup(&cache, 3, cond(), cross), None);
    cache.insert((3, false, cond()), 300);
    assert_eq!(scope.lookup(&cache, 3, cond(), cross), Some(300));
}

#[test]
fn unguarded_entries_never_cross_blocks() {
    let mut scope = GuardScope::default();
    selection(&mut scope, 1, 2, 3);
    let mut cache = Cache::new();
    cache.insert((1, false, cond()), 100);
    assert_eq!(scope.lookup(&cache, 2, cond(), false), None);
    scope.pin(1, cond());
    assert_eq!(scope.lookup(&cache, 2, cond(), true), None);
    assert_eq!(scope.lookup(&cache, 1, cond(), true), Some(100));
}

fn two_store_cs(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![crate::RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: vec![crate::native::UsedResource {
            kind: crate::native::ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 0,
            user_data: 4,
            slot: 0,
        }],
        io: StageIo::Cs(crate::native::ComputeIo {
            threads: [64, 1, 1],
            rsrc2: 0,
        }),
        code: words_to_bytes(words),
    }
}

fn translate_counted(c: &Container, words: &[u32], off: bool) -> (SpirvShader, usize) {
    let nat = two_store_cs(words);
    let p = crate::spill::build(&nat).expect("build guard reuse cs");
    let was = GUARD_REUSE_OFF.replace(off);
    GUARD_REUSE_HITS.set(0);
    let sh = translate_spirv_built(c, &nat, &p, &SpirvOptions::default());
    let hits = GUARD_REUSE_HITS.replace(0);
    GUARD_REUSE_OFF.set(was);
    (sh.expect("translate guard reuse cs"), hits)
}

#[test]
fn guarded_stores_reuse_the_dominating_exec_guard() {
    let dxbc = minimal_osg1_dxbc();
    let c = Container::parse(&dxbc).expect("parse minimal dxbc");
    let store_v2: [u32; 2] = [
        (0x37 << 26) | (0x1c << 18) | (2 << 14),
        (4 << 16) | (2 << 8),
    ];
    let words: &[u32] = &[
        (0x35 << 26) | (0x0d2 << 16),
        (128 << 9) | 256,
        (0x35 << 26) | (0x0d5 << 16),
        (128 << 9) | 257,
        store_v2[0],
        store_v2[1],
        store_v2[0],
        store_v2[1],
        0xbf81_0000,
    ];
    for wave32 in [false, true] {
        with_host_wave32(wave32, || {
            let (base, base_hits) = translate_counted(&c, words, true);
            let (reuse, hits) = translate_counted(&c, words, false);
            assert_eq!(base_hits, 0, "wave32={wave32}");
            assert!(hits >= 1, "wave32={wave32}: no dominating guard reused");
            for sh in [&base, &reuse] {
                validate_spirv(&sh.spirv).expect("self-validate guard reuse");
                run_spirv_val(&sh.spirv);
            }
            assert!(
                count_spv_op(&base.spirv, op::LOGICAL_AND) >= 1,
                "wave32={wave32}: trivial guard"
            );
            assert_eq!(
                count_spv_op_in_entry(&base.spirv, op::VARIABLE),
                0,
                "wave32={wave32}"
            );
            assert_eq!(
                count_spv_op_in_entry(&reuse.spirv, op::VARIABLE),
                0,
                "wave32={wave32}: reused guards forced Function-variable spills"
            );
            assert!(
                count_spv_op(&reuse.spirv, op::LOGICAL_AND)
                    <= count_spv_op(&base.spirv, op::LOGICAL_AND),
                "wave32={wave32}"
            );
        });
    }
}
