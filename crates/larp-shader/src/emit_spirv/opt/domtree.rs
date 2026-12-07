use super::*;

impl DomTree {
    pub(super) fn build(b: &SpvBuilder, entry: BlockId) -> Self {
        let mut visited: HashSet<BlockId> = HashSet::new();
        let mut post: Vec<BlockId> = Vec::new();
        let mut stack: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
        if visited.insert(entry) {
            let succs = b
                .blocks
                .get(&entry)
                .and_then(|blk| blk.term.as_deref())
                .map(term_succs)
                .unwrap_or_default();
            stack.push((entry, 0, succs));
        }
        while let Some((blk_id, idx, succs)) = stack.last_mut() {
            if *idx < succs.len() {
                let s = succs[*idx];
                *idx += 1;
                if b.blocks.contains_key(&s) && visited.insert(s) {
                    let s_succs = b
                        .blocks
                        .get(&s)
                        .and_then(|blk| blk.term.as_deref())
                        .map(term_succs)
                        .unwrap_or_default();
                    stack.push((s, 0, s_succs));
                }
            } else {
                post.push(*blk_id);
                stack.pop();
            }
        }
        post.reverse();
        let rpo = post;
        let m = rpo.len();
        let mut pos = HashMap::with_capacity(m);
        for (i, &blk) in rpo.iter().enumerate() {
            pos.insert(blk, i);
        }
        let mut preds = vec![Vec::new(); m];
        for (i, &blk) in rpo.iter().enumerate() {
            if let Some(term) = b.blocks.get(&blk).and_then(|bd| bd.term.as_deref()) {
                for s in term_succs(term) {
                    if let Some(&si) = pos.get(&s)
                        && !preds[si].contains(&i)
                    {
                        preds[si].push(i);
                    }
                }
            }
        }
        let mut idom = vec![None; m];
        if m > 0 {
            idom[0] = Some(0);
        }
        let mut changed = true;
        while changed {
            changed = false;
            for u in 1..m {
                let mut new_idom = None;
                for &p in &preds[u] {
                    if idom[p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(mut cur) => {
                            let mut a = p;
                            while a != cur {
                                while a > cur {
                                    a = idom[a].expect("idom");
                                }
                                while cur > a {
                                    cur = idom[cur].expect("idom");
                                }
                            }
                            a
                        }
                    });
                }
                if new_idom.is_some() && idom[u] != new_idom {
                    idom[u] = new_idom;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); m];
        for u in 1..m {
            if let Some(p) = idom[u] {
                children[p].push(u);
            }
        }
        Self {
            rpo,
            pos,
            idom,
            preds,
            children,
        }
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        while let Some(p) = self.idom[b] {
            if p == a {
                return true;
            }
            if p == b {
                break;
            }
            b = p;
        }
        false
    }
}
