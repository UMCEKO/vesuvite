#[allow(unused_imports)]
use super::*;

pub(super) struct Entry {
    pub(super) end: u64,
    pub(super) shadow: Option<Arc<Shadow>>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    pub(super) taken: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    pub(super) upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
}

pub(super) const NO_NODE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct IntervalNode {
    pub(super) key: (u64, usize),
    pub(super) end: u64,
    pub(super) max_end: u64,
    pub(super) left: u32,
    pub(super) right: u32,
    pub(super) height: u8,
}

pub(super) struct IntervalTree {
    pub(super) nodes: Vec<IntervalNode>,
    pub(super) free: Vec<u32>,
    pub(super) root: u32,
}

impl IntervalTree {
    pub(super) const fn new() -> Self {
        Self { nodes: Vec::new(), free: Vec::new(), root: NO_NODE }
    }

    #[inline]
    pub(super) fn node_height(&self, idx: u32) -> u8 {
        if idx == NO_NODE { 0 } else { self.nodes[idx as usize].height }
    }

    #[inline]
    pub(super) fn node_max_end(&self, idx: u32) -> u64 {
        if idx == NO_NODE { 0 } else { self.nodes[idx as usize].max_end }
    }

    #[inline]
    pub(super) fn update(&mut self, idx: u32) {
        let n = self.nodes[idx as usize];
        let lh = self.node_height(n.left);
        let rh = self.node_height(n.right);
        let lm = self.node_max_end(n.left);
        let rm = self.node_max_end(n.right);
        let node = &mut self.nodes[idx as usize];
        node.height = 1 + lh.max(rh);
        node.max_end = n.end.max(lm).max(rm);
    }

    #[inline]
    pub(super) fn balance_factor(&self, idx: u32) -> i32 {
        let n = self.nodes[idx as usize];
        i32::from(self.node_height(n.left)) - i32::from(self.node_height(n.right))
    }

    pub(super) fn rotate_right(&mut self, y: u32) -> u32 {
        let x = self.nodes[y as usize].left;
        let t2 = self.nodes[x as usize].right;
        self.nodes[x as usize].right = y;
        self.nodes[y as usize].left = t2;
        self.update(y);
        self.update(x);
        x
    }

    pub(super) fn rotate_left(&mut self, x: u32) -> u32 {
        let y = self.nodes[x as usize].right;
        let t2 = self.nodes[y as usize].left;
        self.nodes[y as usize].left = x;
        self.nodes[x as usize].right = t2;
        self.update(x);
        self.update(y);
        y
    }

    pub(super) fn rebalance(&mut self, idx: u32) -> u32 {
        self.update(idx);
        let bf = self.balance_factor(idx);
        if bf > 1 {
            let left = self.nodes[idx as usize].left;
            if self.balance_factor(left) < 0 {
                let rotated = self.rotate_left(left);
                self.nodes[idx as usize].left = rotated;
            }
            return self.rotate_right(idx);
        }
        if bf < -1 {
            let right = self.nodes[idx as usize].right;
            if self.balance_factor(right) > 0 {
                let rotated = self.rotate_right(right);
                self.nodes[idx as usize].right = rotated;
            }
            return self.rotate_left(idx);
        }
        idx
    }

    pub(super) fn alloc_node(&mut self, key: (u64, usize), end: u64) -> u32 {
        let node = IntervalNode { key, end, max_end: end, left: NO_NODE, right: NO_NODE, height: 1 };
        if let Some(idx) = self.free.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    pub(super) fn insert(&mut self, key: (u64, usize), end: u64) {
        self.root = self.insert_at(self.root, key, end);
    }

    pub(super) fn insert_at(&mut self, idx: u32, key: (u64, usize), end: u64) -> u32 {
        if idx == NO_NODE {
            return self.alloc_node(key, end);
        }
        match key.cmp(&self.nodes[idx as usize].key) {
            std::cmp::Ordering::Less => {
                let left = self.insert_at(self.nodes[idx as usize].left, key, end);
                self.nodes[idx as usize].left = left;
            }
            std::cmp::Ordering::Greater => {
                let right = self.insert_at(self.nodes[idx as usize].right, key, end);
                self.nodes[idx as usize].right = right;
            }
            std::cmp::Ordering::Equal => {
                self.nodes[idx as usize].end = end;
                self.update(idx);
                return idx;
            }
        }
        self.rebalance(idx)
    }

    pub(super) fn remove(&mut self, key: (u64, usize)) {
        self.root = self.remove_at(self.root, key);
    }

    pub(super) fn take_min(&mut self, idx: u32) -> (u32, (u64, usize), u64) {
        let left = self.nodes[idx as usize].left;
        if left == NO_NODE {
            let n = self.nodes[idx as usize];
            self.free.push(idx);
            return (n.right, n.key, n.end);
        }
        let (new_left, min_key, min_end) = self.take_min(left);
        self.nodes[idx as usize].left = new_left;
        (self.rebalance(idx), min_key, min_end)
    }

    pub(super) fn remove_at(&mut self, idx: u32, key: (u64, usize)) -> u32 {
        if idx == NO_NODE {
            return NO_NODE;
        }
        match key.cmp(&self.nodes[idx as usize].key) {
            std::cmp::Ordering::Less => {
                let left = self.remove_at(self.nodes[idx as usize].left, key);
                self.nodes[idx as usize].left = left;
                self.rebalance(idx)
            }
            std::cmp::Ordering::Greater => {
                let right = self.remove_at(self.nodes[idx as usize].right, key);
                self.nodes[idx as usize].right = right;
                self.rebalance(idx)
            }
            std::cmp::Ordering::Equal => {
                let n = self.nodes[idx as usize];
                if n.left == NO_NODE {
                    self.free.push(idx);
                    return n.right;
                }
                if n.right == NO_NODE {
                    self.free.push(idx);
                    return n.left;
                }
                let (new_right, succ_key, succ_end) = self.take_min(n.right);
                let node = &mut self.nodes[idx as usize];
                node.key = succ_key;
                node.end = succ_end;
                node.right = new_right;
                self.rebalance(idx)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.free.clear();
        self.root = NO_NODE;
    }

    pub(super) fn holding(&self, address: u64, end: u64) -> Option<(u64, usize)> {
        self.holding_in(self.root, (address, usize::MAX), end)
    }

    pub(super) fn holding_in(&self, idx: u32, limit: (u64, usize), end: u64) -> Option<(u64, usize)> {
        if idx == NO_NODE {
            return None;
        }
        let n = self.nodes[idx as usize];
        if n.max_end < end {
            return None;
        }
        if n.key > limit {
            return self.holding_in(n.left, limit, end);
        }
        if let Some(found) = self.holding_in(n.right, limit, end) {
            return Some(found);
        }
        if n.end >= end {
            return Some(n.key);
        }
        self.rightmost_with_end(n.left, end)
    }

    pub(super) fn rightmost_with_end(&self, mut idx: u32, end: u64) -> Option<(u64, usize)> {
        while idx != NO_NODE {
            let n = self.nodes[idx as usize];
            if n.max_end < end {
                return None;
            }
            if n.right != NO_NODE && self.nodes[n.right as usize].max_end >= end {
                idx = n.right;
            } else if n.end >= end {
                return Some(n.key);
            } else {
                idx = n.left;
            }
        }
        None
    }

    pub(super) fn max_key_le(&self, limit: (u64, usize)) -> Option<(u64, usize)> {
        let mut idx = self.root;
        let mut best = None;
        while idx != NO_NODE {
            let n = self.nodes[idx as usize];
            if n.key <= limit {
                best = Some(n.key);
                idx = n.right;
            } else {
                idx = n.left;
            }
        }
        best
    }

    pub(super) fn min_key_gt(&self, limit: (u64, usize)) -> Option<(u64, usize)> {
        let mut idx = self.root;
        let mut best = None;
        while idx != NO_NODE {
            let n = self.nodes[idx as usize];
            if n.key > limit {
                best = Some(n.key);
                idx = n.left;
            } else {
                idx = n.right;
            }
        }
        best
    }

    pub(super) fn range_max_end(&self, lo_excl: (u64, usize), hi_incl: (u64, usize)) -> u64 {
        if lo_excl >= hi_incl {
            return 0;
        }
        let mut cur = self.root;
        while cur != NO_NODE {
            let n = self.nodes[cur as usize];
            if n.key <= lo_excl {
                cur = n.right;
            } else if n.key > hi_incl {
                cur = n.left;
            } else {
                let mut ans = n.end;
                let mut l = n.left;
                while l != NO_NODE {
                    let ln = self.nodes[l as usize];
                    if ln.key > lo_excl {
                        ans = ans.max(ln.end).max(self.node_max_end(ln.right));
                        l = ln.left;
                    } else {
                        l = ln.right;
                    }
                }
                let mut r = n.right;
                while r != NO_NODE {
                    let rn = self.nodes[r as usize];
                    if rn.key <= hi_incl {
                        ans = ans.max(rn.end).max(self.node_max_end(rn.left));
                        r = rn.right;
                    } else {
                        r = rn.left;
                    }
                }
                return ans;
            }
        }
        0
    }

    pub(super) fn holding_span(&self, address: u64, end: u64) -> Option<((u64, usize), u64, u64)> {
        let limit = (address, usize::MAX);
        let key = self.holding_in(self.root, limit, end)?;
        let last = self.max_key_le(limit)?;
        let passed = self.range_max_end(key, last);
        let until = self.min_key_gt(limit).map_or(u64::MAX, |k| k.0);
        Some((key, last.0.max(passed), until))
    }
}
