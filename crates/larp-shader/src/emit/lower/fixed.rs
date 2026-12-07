use super::*;

/// What [`Lower::new`] takes from the program alone, made once per [`lower`] and borrowed by every attempt (each field is the [`Lower`] field of its name).
pub(super) struct Fixed<'a> {
    pub(super) phi_at: HashMap<Value, (usize, usize)>,
    pub(super) readers: Readers,
    pub(super) params: HashMap<Value, (usize, u32)>,
    pub(super) descriptors: HashMap<(Site, bool), &'a Source>,
    pub(super) scalar: HashMap<Site, Address>,
    pub(super) exports: HashMap<Site, &'a Export>,
    pub(super) interps: HashMap<Site, &'a Interp>,
    pub(super) def_block: HashMap<Value, usize>,
    pub(super) round16: Vec<Option<u8>>,
    /// [`all_lane_blocks`], made at the first attempt that needs it ([`Fixed::whole_blocks`]).
    pub(super) whole_blocks: std::cell::OnceCell<Option<Vec<bool>>>,
    pub(super) every: Option<Vec<bool>>,
    pub(super) left: Vec<crate::ir::Left>,
    pub(super) half_outputs: HashMap<u8, (bool, Option<u8>)>,
    pub(super) writes_uavs: bool,
}

impl<'a> Fixed<'a> {
    pub(super) fn new(x: &'a Parts<'a>) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let whole_blocks = std::cell::OnceCell::new();
        let left = crate::ir::left(p);
        Fixed {
            phi_at,
            readers: Readers::of(p, x.res),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> =
                    x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half also read as data (an f16 second half keeps the other half of its dst) is evaluated as the pair it starts.
                for (_, i) in &x.io.interps {
                    if let Interp::Interpolated { first, .. } = i {
                        for s in first {
                            m.entry(*s).or_insert(i);
                        }
                    }
                }
                m
            },
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            round16: round16(p),
            every: if left.is_empty() {
                None
            } else {
                whole_blocks.get_or_init(|| all_lane_blocks(x.st)).clone()
            },
            whole_blocks,
            left: if crate::ir::gone_on() {
                left
            } else {
                Vec::new()
            },
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            writes_uavs: p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                    && (i.name().contains("store") || i.name().contains("atomic"))
            }),
        }
    }

    /// [`all_lane_blocks`] of `st` (the program's structure), made once for every attempt.
    pub(super) fn whole_blocks(&self, st: &Structured) -> Option<&[bool]> {
        self.whole_blocks
            .get_or_init(|| all_lane_blocks(st))
            .as_deref()
    }
}
