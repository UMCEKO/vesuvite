use super::*;

pub(super) fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(r) => 257 + usize::from(r),
    }
}

pub(super) fn reg_at(i: usize) -> Reg {
    match i {
        0..256 => Reg::S(i as u8),
        256 => Reg::Scc,
        _ => Reg::V((i - 257) as u8),
    }
}

pub(super) fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

pub(super) fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order. Ported from slatefield's
/// sparse register-set walk in VIctory/Darner: most blocks use only a
/// handful of the 513 possible registers.
pub(super) fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    let (mut word, mut bits) = (0, set[0]);
    std::iter::from_fn(move || loop {
        if bits != 0 {
            let at = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            return (at < REGS).then(|| reg_at(at));
        }
        word += 1;
        bits = *set.get(word)?;
    })
}

#[cfg(test)]
#[test]
pub(super) fn sparse_members_match_a_full_scan_in_register_order() {
    let verify = |set: RegSet| {
        let scan = (0..REGS).filter(|&i| (set[i / 64] >> (i % 64)) & 1 != 0).map(reg_at);
        assert!(members(&set).eq(scan));
    };
    verify([0; REGS.div_ceil(64)]);
    verify([u64::MAX; REGS.div_ceil(64)]); // Includes padding in the final word.
    let mut spread = [0; REGS.div_ceil(64)];
    for i in [0, 63, 64, 255, 256, 257, 319, 320, REGS - 1] {
        insert(&mut spread, reg_at(i));
        verify(spread);
    }
}

/// `outs` is sorted by register, and holds every register live out.
pub(super) fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}
