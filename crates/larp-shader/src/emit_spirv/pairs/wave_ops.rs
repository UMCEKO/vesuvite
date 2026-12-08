// Lane pairs: combining wave operations across the two lanes (W28 lane P3).
use super::super::types::{cap, glsl_op, group_op, op, BlockId, ScalarTy, SpvId};
use super::{Inst, Pairing, Why, MALFORMED, NOT_KNOWN, REDUCTION};

#[derive(Clone, Copy)]
enum Combine {
    Core(u16),
    Glsl(u32),
}

fn arg(inst: &Inst, i: usize) -> Result<u32, Why> {
    inst.words.get(i).copied().ok_or(MALFORMED)
}

fn combine_of(opc: u16) -> Option<Combine> {
    Some(match opc {
        op::GROUP_NON_UNIFORM_I_ADD => Combine::Core(op::I_ADD),
        op::GROUP_NON_UNIFORM_F_ADD => Combine::Core(op::F_ADD),
        op::GROUP_NON_UNIFORM_I_MUL => Combine::Core(op::I_MUL),
        op::GROUP_NON_UNIFORM_F_MUL => Combine::Core(op::F_MUL),
        op::GROUP_NON_UNIFORM_S_MIN => Combine::Glsl(glsl_op::S_MIN),
        op::GROUP_NON_UNIFORM_U_MIN => Combine::Glsl(glsl_op::U_MIN),
        op::GROUP_NON_UNIFORM_F_MIN => Combine::Glsl(glsl_op::N_MIN),
        op::GROUP_NON_UNIFORM_S_MAX => Combine::Glsl(glsl_op::S_MAX),
        op::GROUP_NON_UNIFORM_U_MAX => Combine::Glsl(glsl_op::U_MAX),
        op::GROUP_NON_UNIFORM_F_MAX => Combine::Glsl(glsl_op::N_MAX),
        op::GROUP_NON_UNIFORM_BITWISE_AND => Combine::Core(op::BITWISE_AND),
        op::GROUP_NON_UNIFORM_BITWISE_OR => Combine::Core(op::BITWISE_OR),
        op::GROUP_NON_UNIFORM_BITWISE_XOR => Combine::Core(op::BITWISE_XOR),
        op::GROUP_NON_UNIFORM_LOGICAL_AND => Combine::Core(op::LOGICAL_AND),
        op::GROUP_NON_UNIFORM_LOGICAL_OR => Combine::Core(op::LOGICAL_OR),
        op::GROUP_NON_UNIFORM_LOGICAL_XOR => Combine::Core(op::LOGICAL_NOT_EQUAL),
        _ => return None,
    })
}

impl<'b> Pairing<'b> {
    pub(super) fn emit_wave_op(&mut self, blk: BlockId, inst: &Inst) -> Result<(), Why> {
        let res = inst.result.ok_or(MALFORMED)?;
        let ty = inst.ty.ok_or(MALFORMED)?;
        let scope = arg(inst, 3)?;
        self.b.require_cap(cap::GROUP_NON_UNIFORM);
        match inst.opc {
            op::GROUP_NON_UNIFORM_BALLOT => self.ballot(blk, ty, res, scope, arg(inst, 4)?),
            op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                self.bit_count(blk, ty, res, arg(inst, 4)?, arg(inst, 5)?)
            }
            op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB => {
                self.find_bit(blk, ty, res, arg(inst, 4)?, false)
            }
            op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
                self.find_bit(blk, ty, res, arg(inst, 4)?, true)
            }
            op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
                self.bit_extract(blk, res, arg(inst, 4)?, arg(inst, 5)?)
            }
            op::GROUP_NON_UNIFORM_INVERSE_BALLOT => self.inverse_ballot(blk, res, arg(inst, 4)?),
            op::GROUP_NON_UNIFORM_ELECT => {
                let zero = self.b.const_u32(0);
                let a = self.emit2(blk, op::I_EQUAL, ty, self.lane[0], zero);
                let b = self.b.const_bool(false);
                self.finish(res, a, b);
                Ok(())
            }
            op::GROUP_NON_UNIFORM_ALL | op::GROUP_NON_UNIFORM_ANY => {
                self.vote(blk, inst.opc, ty, res, scope, arg(inst, 4)?)
            }
            op::GROUP_NON_UNIFORM_ALL_EQUAL => self.all_equal(blk, ty, res, scope, arg(inst, 4)?),
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                let xa = self.val(arg(inst, 4)?, 0);
                let out = self.group(blk, inst.opc, ty, &[scope, xa]);
                self.set_uniform(res, out);
                Ok(())
            }
            op::GROUP_NON_UNIFORM_BROADCAST => {
                self.broadcast(blk, ty, res, scope, arg(inst, 4)?, arg(inst, 5)?)
            }
            op::GROUP_NON_UNIFORM_SHUFFLE => {
                self.shuffle(blk, ty, res, scope, arg(inst, 4)?, arg(inst, 5)?)
            }
            op::GROUP_NON_UNIFORM_SHUFFLE_XOR
            | op::GROUP_NON_UNIFORM_SHUFFLE_UP
            | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                self.shuffle_relative(blk, inst.opc, ty, res, scope, arg(inst, 4)?, arg(inst, 5)?)
            }
            op::GROUP_NON_UNIFORM_QUAD_BROADCAST | op::GROUP_NON_UNIFORM_QUAD_SWAP => {
                self.quad(blk, inst.opc, ty, res, scope, arg(inst, 4)?, arg(inst, 5)?)
            }
            opc => match combine_of(opc) {
                Some(c) => self.reduction(blk, inst, c, ty, res, scope),
                None => Err(NOT_KNOWN),
            },
        }
    }

    fn finish(&mut self, res: SpvId, a: SpvId, b: SpvId) {
        if a == b {
            self.set_uniform(res, a);
        } else {
            self.set_pair(res, [a, b]);
        }
    }

    fn halves(&mut self, x: SpvId) -> [SpvId; 2] {
        [self.val(x, 0), self.val(x, 1)]
    }

    fn emit2(&mut self, blk: BlockId, opc: u16, ty: SpvId, a: SpvId, b: SpvId) -> SpvId {
        self.b.emit_res(blk, opc, ty, &[a, b])
    }

    fn group(&mut self, blk: BlockId, opc: u16, ty: SpvId, args: &[u32]) -> SpvId {
        self.b.emit_res(blk, opc, ty, args)
    }

    fn extract(&mut self, blk: BlockId, v: SpvId, i: u32) -> SpvId {
        let u32_ty = self.b.ty_u32();
        self.b.emit_res(blk, op::COMPOSITE_EXTRACT, u32_ty, &[v, i])
    }

    fn select(&mut self, blk: BlockId, ty: SpvId, c: SpvId, a: SpvId, b: SpvId) -> SpvId {
        if a == b {
            return a;
        }
        self.b.emit_res(blk, op::SELECT, ty, &[c, a, b])
    }

    fn below_32(&mut self, blk: BlockId, i: SpvId) -> SpvId {
        let bool_ty = self.b.ty_bool();
        let k32 = self.b.const_u32(32);
        self.emit2(blk, op::U_LESS_THAN, bool_ty, i, k32)
    }

    fn nonzero(&mut self, blk: BlockId, x: SpvId) -> SpvId {
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        self.emit2(blk, op::I_NOT_EQUAL, bool_ty, x, zero)
    }

    fn low5(&mut self, blk: BlockId, i: SpvId) -> SpvId {
        let u32_ty = self.b.ty_u32();
        let k31 = self.b.const_u32(31);
        self.emit2(blk, op::BITWISE_AND, u32_ty, i, k31)
    }

    fn bit_at(&mut self, blk: BlockId, word: SpvId, sh: SpvId) -> SpvId {
        let u32_ty = self.b.ty_u32();
        let one = self.b.const_u32(1);
        let shifted = self.emit2(blk, op::SHIFT_RIGHT_LOGICAL, u32_ty, word, sh);
        let bit = self.emit2(blk, op::BITWISE_AND, u32_ty, shifted, one);
        self.nonzero(blk, bit)
    }

    fn bit_count_of(&mut self, blk: BlockId, ty: SpvId, x: SpvId) -> SpvId {
        self.b.emit_res(blk, op::BIT_COUNT, ty, &[x])
    }

    fn ballot(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        p: SpvId,
    ) -> Result<(), Why> {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let [pa, pb] = self.halves(p);
        let ba = self.group(blk, op::GROUP_NON_UNIFORM_BALLOT, ty, &[scope, pa]);
        let bb = if pa == pb {
            ba
        } else {
            self.group(blk, op::GROUP_NON_UNIFORM_BALLOT, ty, &[scope, pb])
        };
        let xa = self.extract(blk, ba, 0);
        let xb = if bb == ba {
            xa
        } else {
            self.extract(blk, bb, 0)
        };
        let zero = self.b.const_u32(0);
        let out = self
            .b
            .emit_res(blk, op::COMPOSITE_CONSTRUCT, ty, &[xa, xb, zero, zero]);
        self.set_uniform(res, out);
        Ok(())
    }

    fn bit_count(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        gop: u32,
        v: SpvId,
    ) -> Result<(), Why> {
        let u32_ty = self.b.ty_u32();
        let vs = self.halves(v);
        let mask = match gop {
            group_op::REDUCE => None,
            group_op::INCLUSIVE_SCAN => {
                let (all, k31) = (self.b.const_u32(u32::MAX), self.b.const_u32(31));
                let sh = self.emit2(blk, op::I_SUB, u32_ty, k31, self.lane[0]);
                Some(self.emit2(blk, op::SHIFT_RIGHT_LOGICAL, u32_ty, all, sh))
            }
            group_op::EXCLUSIVE_SCAN => {
                let one = self.b.const_u32(1);
                let bit = self.emit2(blk, op::SHIFT_LEFT_LOGICAL, u32_ty, one, self.lane[0]);
                Some(self.emit2(blk, op::I_SUB, u32_ty, bit, one))
            }
            _ => return Err(REDUCTION),
        };
        let mut out = [0; 2];
        for k in 0..2 {
            if k == 1 && mask.is_none() && vs[1] == vs[0] {
                out[1] = out[0];
                continue;
            }
            let x = self.extract(blk, vs[k], 0);
            let y = self.extract(blk, vs[k], 1);
            out[k] = match (mask, k) {
                (None, _) => {
                    let (cx, cy) = (self.bit_count_of(blk, ty, x), self.bit_count_of(blk, ty, y));
                    self.emit2(blk, op::I_ADD, ty, cx, cy)
                }
                (Some(m), 0) => {
                    let xm = self.emit2(blk, op::BITWISE_AND, u32_ty, x, m);
                    self.bit_count_of(blk, ty, xm)
                }
                (Some(m), _) => {
                    let ym = self.emit2(blk, op::BITWISE_AND, u32_ty, y, m);
                    let (cx, cy) = (
                        self.bit_count_of(blk, ty, x),
                        self.bit_count_of(blk, ty, ym),
                    );
                    self.emit2(blk, op::I_ADD, ty, cx, cy)
                }
            };
        }
        self.finish(res, out[0], out[1]);
        Ok(())
    }

    fn find_bit(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        v: SpvId,
        msb: bool,
    ) -> Result<(), Why> {
        let vs = self.halves(v);
        let k32 = self.b.const_u32(32);
        let mut out = [0; 2];
        for k in 0..2 {
            if k == 1 && vs[1] == vs[0] {
                out[1] = out[0];
                continue;
            }
            let x = self.extract(blk, vs[k], 0);
            let y = self.extract(blk, vs[k], 1);
            let find = if msb {
                glsl_op::FIND_U_MSB
            } else {
                glsl_op::FIND_I_LSB
            };
            let fx = self.b.emit_glsl(blk, find, ty, &[x]);
            let fy = self.b.emit_glsl(blk, find, ty, &[y]);
            let hy = self.emit2(blk, op::I_ADD, ty, fy, k32);
            let y_set = self.nonzero(blk, y);
            out[k] = if msb {
                self.select(blk, ty, y_set, hy, fx)
            } else {
                // an empty ballot keeps FindILsb's all-ones answer from the high word
                let high = self.select(blk, ty, y_set, hy, fy);
                let x_set = self.nonzero(blk, x);
                self.select(blk, ty, x_set, fx, high)
            };
        }
        self.finish(res, out[0], out[1]);
        Ok(())
    }

    fn bit_extract(&mut self, blk: BlockId, res: SpvId, v: SpvId, index: SpvId) -> Result<(), Why> {
        let u32_ty = self.b.ty_u32();
        let (vs, is) = (self.halves(v), self.halves(index));
        let mut out = [0; 2];
        for k in 0..2 {
            if k == 1 && vs[1] == vs[0] && is[1] == is[0] {
                out[1] = out[0];
                continue;
            }
            let k5 = self.b.const_u32(5);
            let at = self.emit2(blk, op::SHIFT_RIGHT_LOGICAL, u32_ty, is[k], k5);
            let word = self.emit2(blk, op::VECTOR_EXTRACT_DYNAMIC, u32_ty, vs[k], at);
            let sh = self.low5(blk, is[k]);
            out[k] = self.bit_at(blk, word, sh);
        }
        self.finish(res, out[0], out[1]);
        Ok(())
    }

    fn inverse_ballot(&mut self, blk: BlockId, res: SpvId, v: SpvId) -> Result<(), Why> {
        let vs = self.halves(v);
        let mut out = [0; 2];
        for k in 0..2 {
            let word = self.extract(blk, vs[k], k as u32);
            out[k] = self.bit_at(blk, word, self.lane[0]);
        }
        self.finish(res, out[0], out[1]);
        Ok(())
    }

    fn vote(
        &mut self,
        blk: BlockId,
        opc: u16,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        p: SpvId,
    ) -> Result<(), Why> {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_VOTE);
        let [pa, pb] = self.halves(p);
        let join = if opc == op::GROUP_NON_UNIFORM_ALL {
            op::LOGICAL_AND
        } else {
            op::LOGICAL_OR
        };
        let both = if pa == pb {
            pa
        } else {
            self.emit2(blk, join, ty, pa, pb)
        };
        let out = self.group(blk, opc, ty, &[scope, both]);
        self.set_uniform(res, out);
        Ok(())
    }

    fn all_equal(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        x: SpvId,
    ) -> Result<(), Why> {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_VOTE);
        let [xa, xb] = self.halves(x);
        let ea = self.group(blk, op::GROUP_NON_UNIFORM_ALL_EQUAL, ty, &[scope, xa]);
        if xa == xb {
            self.set_uniform(res, ea);
            return Ok(());
        }
        self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let xty = self
            .v
            .type_of
            .get(&x)
            .copied()
            .or_else(|| self.b.block_def_ty(xa))
            .ok_or(NOT_KNOWN)?;
        let (comp, n) = self.shape(xty).ok_or(NOT_KNOWN)?;
        let eq = match comp {
            op::TYPE_BOOL => op::LOGICAL_EQUAL,
            op::TYPE_INT => op::I_EQUAL,
            op::TYPE_FLOAT => op::F_ORD_EQUAL,
            _ => return Err(NOT_KNOWN),
        };
        let eb = self.group(blk, op::GROUP_NON_UNIFORM_ALL_EQUAL, ty, &[scope, xb]);
        let fa = self.group(
            blk,
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
            xty,
            &[scope, xa],
        );
        let fb = self.group(
            blk,
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
            xty,
            &[scope, xb],
        );
        let same = if n > 1 {
            let bvec = self.b.ty_vec(ScalarTy::Bool, n as u8);
            let lanes = self.emit2(blk, eq, bvec, fa, fb);
            self.b.emit_res(blk, op::ALL, ty, &[lanes])
        } else {
            self.emit2(blk, eq, ty, fa, fb)
        };
        let halves = self.emit2(blk, op::LOGICAL_AND, ty, ea, eb);
        let out = self.emit2(blk, op::LOGICAL_AND, ty, halves, same);
        self.set_uniform(res, out);
        Ok(())
    }

    // (component type opcode, component count) of a scalar or vector type, read from its declaration
    fn shape(&self, ty: SpvId) -> Option<(u16, u32)> {
        let g = &self.b.globals;
        let mut i = 0;
        while i < g.len() {
            let wc = (g[i] >> 16) as usize;
            let opc = (g[i] & 0xffff) as u16;
            if wc == 0 {
                return None;
            }
            let is_type = matches!(
                opc,
                op::TYPE_BOOL | op::TYPE_INT | op::TYPE_FLOAT | op::TYPE_VECTOR
            );
            if is_type && g.get(i + 1) == Some(&ty) {
                if opc != op::TYPE_VECTOR {
                    return Some((opc, 1));
                }
                let (elem, n) = (*g.get(i + 2)?, *g.get(i + 3)?);
                return self.shape(elem).map(|(c, _)| (c, n));
            }
            i += wc;
        }
        None
    }

    fn broadcast(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        x: SpvId,
        id: SpvId,
    ) -> Result<(), Why> {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
        let fixed = self.v.const_u32.get(&id).copied().or_else(|| self.b.u32_const_value(id));
        if let Some(k) = fixed {
            if k >= 64 {
                return Err(NOT_KNOWN);
            }
            let src = self.val(x, (k / 32) as usize);
            let at = self.b.const_u32(k & 31);
            let out = self.group(blk, op::GROUP_NON_UNIFORM_BROADCAST, ty, &[scope, src, at]);
            self.set_uniform(res, out);
            return Ok(());
        }
        let [ka, kb] = self.halves(id);
        if ka != kb {
            return Err(NOT_KNOWN);
        }
        let [xa, xb] = self.halves(x);
        let at = self.low5(blk, ka);
        let ba = self.group(blk, op::GROUP_NON_UNIFORM_BROADCAST, ty, &[scope, xa, at]);
        let bb = if xb == xa {
            ba
        } else {
            self.group(blk, op::GROUP_NON_UNIFORM_BROADCAST, ty, &[scope, xb, at])
        };
        let low = self.below_32(blk, ka);
        let out = self.select(blk, ty, low, ba, bb);
        self.set_uniform(res, out);
        Ok(())
    }

    // value at console lane `i`: the host lane `i & 31` read from the half that holds it
    fn read_lane(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        scope: SpvId,
        xs: [SpvId; 2],
        i: SpvId,
    ) -> SpvId {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE);
        let w = self.low5(blk, i);
        let sa = self.group(blk, op::GROUP_NON_UNIFORM_SHUFFLE, ty, &[scope, xs[0], w]);
        let sb = if xs[1] == xs[0] {
            sa
        } else {
            self.group(blk, op::GROUP_NON_UNIFORM_SHUFFLE, ty, &[scope, xs[1], w])
        };
        if sa == sb {
            return sa;
        }
        let low = self.below_32(blk, i);
        self.select(blk, ty, low, sa, sb)
    }

    fn shuffle(
        &mut self,
        blk: BlockId,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        x: SpvId,
        id: SpvId,
    ) -> Result<(), Why> {
        let (xs, is) = (self.halves(x), self.halves(id));
        let a = self.read_lane(blk, ty, scope, xs, is[0]);
        let b = if is[1] == is[0] {
            a
        } else {
            self.read_lane(blk, ty, scope, xs, is[1])
        };
        self.finish(res, a, b);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn shuffle_relative(
        &mut self,
        blk: BlockId,
        opc: u16,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        x: SpvId,
        d: SpvId,
    ) -> Result<(), Why> {
        let xs = self.halves(x);
        let fixed = self
            .v
            .const_u32
            .get(&d)
            .copied()
            .or_else(|| self.b.u32_const_value(d));
        if let (op::GROUP_NON_UNIFORM_SHUFFLE_XOR, Some(m)) = (opc, fixed) {
            if m >= 64 {
                return Err(NOT_KNOWN);
            }
            // a constant xor mask never leaves the host lane's pair of halves
            self.b.require_cap(cap::GROUP_NON_UNIFORM_SHUFFLE);
            let w = self.b.const_u32(m & 31);
            let sa = self.group(blk, opc, ty, &[scope, xs[0], w]);
            let sb = if xs[1] == xs[0] {
                sa
            } else {
                self.group(blk, opc, ty, &[scope, xs[1], w])
            };
            let (a, b) = if m < 32 { (sa, sb) } else { (sb, sa) };
            self.finish(res, a, b);
            return Ok(());
        }
        let step = match opc {
            op::GROUP_NON_UNIFORM_SHUFFLE_XOR => op::BITWISE_XOR,
            op::GROUP_NON_UNIFORM_SHUFFLE_UP => op::I_SUB,
            _ => op::I_ADD,
        };
        let u32_ty = self.b.ty_u32();
        let ds = self.halves(d);
        let mut out = [0; 2];
        for k in 0..2 {
            let idx = self.emit2(blk, step, u32_ty, self.lane[k], ds[k]);
            out[k] = self.read_lane(blk, ty, scope, xs, idx);
        }
        self.finish(res, out[0], out[1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn quad(
        &mut self,
        blk: BlockId,
        opc: u16,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
        x: SpvId,
        which: SpvId,
    ) -> Result<(), Why> {
        self.b.require_cap(cap::GROUP_NON_UNIFORM_QUAD);
        let (xs, ws) = (self.halves(x), self.halves(which));
        let a = self.group(blk, opc, ty, &[scope, xs[0], ws[0]]);
        let b = if xs[1] == xs[0] && ws[1] == ws[0] {
            a
        } else {
            self.group(blk, opc, ty, &[scope, xs[1], ws[1]])
        };
        self.finish(res, a, b);
        Ok(())
    }

    fn combine(&mut self, blk: BlockId, c: Combine, ty: SpvId, a: SpvId, b: SpvId) -> SpvId {
        match c {
            Combine::Core(opc) => self.emit2(blk, opc, ty, a, b),
            Combine::Glsl(g) => self.b.emit_glsl(blk, g, ty, &[a, b]),
        }
    }

    fn reduction(
        &mut self,
        blk: BlockId,
        inst: &Inst,
        c: Combine,
        ty: SpvId,
        res: SpvId,
        scope: SpvId,
    ) -> Result<(), Why> {
        let gop = arg(inst, 4)?;
        let [xa, xb] = self.halves(arg(inst, 5)?);
        let opc = inst.opc;
        let whole = |p: &mut Self| {
            let ra = p.group(blk, opc, ty, &[scope, group_op::REDUCE, xa]);
            let rb = if xb == xa {
                ra
            } else {
                p.group(blk, opc, ty, &[scope, group_op::REDUCE, xb])
            };
            p.combine(blk, c, ty, ra, rb)
        };
        match gop {
            group_op::REDUCE => {
                let out = whole(self);
                self.set_uniform(res, out);
            }
            group_op::INCLUSIVE_SCAN | group_op::EXCLUSIVE_SCAN => {
                let sa = self.group(blk, opc, ty, &[scope, gop, xa]);
                let sb = if xb == xa {
                    sa
                } else {
                    self.group(blk, opc, ty, &[scope, gop, xb])
                };
                let ra = self.group(blk, opc, ty, &[scope, group_op::REDUCE, xa]);
                let mut b = self.combine(blk, c, ty, ra, sb);
                if gop == group_op::EXCLUSIVE_SCAN {
                    // lane B's first lane sees exactly half A, not half A folded with the identity (NaN-safe)
                    let (bool_ty, zero) = (self.b.ty_bool(), self.b.const_u32(0));
                    let first = self.emit2(blk, op::I_EQUAL, bool_ty, self.lane[0], zero);
                    b = self.select(blk, ty, first, ra, b);
                }
                self.set_pair(res, [sa, b]);
            }
            group_op::CLUSTERED_REDUCE => {
                let size = arg(inst, 6)?;
                let n = self
                    .v
                    .const_u32
                    .get(&size)
                    .copied()
                    .or_else(|| self.b.u32_const_value(size))
                    .ok_or(REDUCTION)?;
                match n {
                    1..=32 => {
                        let a = self.group(blk, opc, ty, &[scope, gop, xa, size]);
                        let b = if xb == xa {
                            a
                        } else {
                            self.group(blk, opc, ty, &[scope, gop, xb, size])
                        };
                        self.finish(res, a, b);
                    }
                    64 => {
                        let out = whole(self);
                        self.set_uniform(res, out);
                    }
                    _ => return Err(REDUCTION),
                }
            }
            _ => return Err(REDUCTION),
        }
        Ok(())
    }
}
