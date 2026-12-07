use super::*;

/// Per scalar load, the resource descriptors with a leaf made of its dwords: (descriptor, first dword of its first such leaf), in descriptor order.
pub(crate) fn loaded_uses(res: &Resources) -> HashMap<Site, Vec<(Site, u8)>> {
    let mut uses: HashMap<Site, Vec<(Site, u8)>> = HashMap::new();
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let mut mine: Vec<Site> = Vec::new();
        for leaf in d.source.leaves() {
            if let Source::Loaded { load, first } = *leaf
                && !mine.contains(&load)
            {
                mine.push(load);
                uses.entry(load).or_default().push((d.site, first));
            }
        }
    }
    uses
}

impl Readers {
    pub(super) fn of(p: &Program, res: &Resources) -> Self {
        let mut r = Readers::from_blocks(p);
        r.loaded_uses = loaded_uses(res);
        for d in &res.descriptors {
            for leaf in d.source.leaves() {
                if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = leaf {
                    r.taken.entry(*load).or_default().insert(d.site);
                }
                if let Source::Loaded { load, .. } = leaf
                    && d.role == Role::Sampler
                {
                    r.sampler_loads.insert(*load);
                }
            }
        }
        r
    }

    #[cfg(test)]
    pub(in crate::emit) fn from_program(p: &Program) -> Self {
        Readers::from_blocks(p)
    }

    fn from_blocks(p: &Program) -> Self {
        let mut r = Readers {
            phis: HashMap::new(),
            insts: HashMap::new(),
            taken: HashMap::new(),
            loaded_uses: HashMap::new(),
            sampler_loads: HashSet::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        r
    }
}
