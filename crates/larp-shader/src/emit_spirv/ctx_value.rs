use super::*;

impl<'a> LowerCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        native: &'a NativeProgram,
        p: &'a Program,
        st: &'a Structured,
        io: &'a Io,
        res: &'a Resources,
        inputs: Vec<SigElement>,
        outputs: Vec<SigElement>,
        prims: Vec<SigElement>,
        mesh_stride: u32,
        opts: SpirvOptions,
        rules: by_hash::Rules,
    ) -> Self {
        let model = match native.stage {
            HwStage::Vs => exec_model::VERTEX,
            HwStage::Ps => exec_model::FRAGMENT,
            HwStage::Cs => exec_model::GL_COMPUTE,
            HwStage::Ms => exec_model::MESH_EXT,
            _ => exec_model::GL_COMPUTE,
        };
        let mut b = SpvBuilder::new(model);
        let entry = b.new_block();

        let mut def_block = HashMap::new();
        for (bi, blk) in p.blocks.iter().enumerate() {
            for phi in &blk.phis {
                def_block.insert(phi.value, bi);
            }
            for inst in &blk.insts {
                for &(_, v) in &inst.writes {
                    def_block.insert(v, bi);
                }
            }
        }

        let descriptors = res
            .descriptors
            .iter()
            .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
            .collect();
        let scalar = res.scalar.iter().map(|&(s, a)| (s, a)).collect();
        let exports = io.exports.iter().map(|e| (e.site, e)).collect();
        let interps = io.interps.iter().map(|(s, i)| (*s, i)).collect();

        let (threads, mesh_info) = match &native.io {
            StageIo::Cs(cs) => (Some(cs.threads), None),
            StageIo::Ms(ms) => (
                Some([ms.threads, 1, 1]),
                Some(SpirvMeshInfo {
                    max_vertices: ms.max_vertices,
                    max_primitives: ms.max_primitives,
                    topology: 2,
                }),
            ),
            _ => (None, None),
        };
        let lds_dwords = match &native.io {
            StageIo::Cs(cs) => cs.lds_bytes().div_ceil(4),
            StageIo::Ms(ms) => ms.lds_bytes.div_ceil(4),
            _ => 0,
        };
        let user_first = if crate::spill::is_spilled(native) {
            16
        } else {
            0
        };
        let n_blocks = p.blocks.len();

        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &native.io {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        Self {
            b,
            entry,
            cur: entry,
            native,
            p,
            st,
            io,
            res,
            opts,
            inputs,
            outputs,
            prims,
            mesh_stride,
            rules,
            block_map: vec![None; n_blocks],
            tail_map: vec![None; n_blocks],
            vals: HashMap::new(),
            floats: HashMap::new(),
            bools: HashMap::new(),
            reordered: Reordered::new(&st.bools),
            lane_bits: HashMap::new(),
            mask_phis: HashMap::new(),
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block,
            cur_ir: 0,
            cur_inst: 0,
            src0: None,
            dpp_guard: None,
            unguarded: false,
            mode16: Some(0),
            round16: crate::emit::lower::round16(p),
            abort: None,
            exported: vec![false; n_blocks],
            descriptors,
            loaded_uses: crate::emit::lower::loaded_uses(res),
            scalar,
            exports,
            interps,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            pc_var: None,
            globals_bda: None,
            root_bda: None,
            zero_va: None,
            sink_va: None,
            bda_desc_cache: HashMap::new(),
            uses_bda_user_data: false,
            uses_globals_table: false,
            user_first,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            cmp_samplers: 0,
            root_bindings: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            rtas_mask: 0,
            rt_instances_mask: 0,
            ordered_views: false,
            writes_uavs: program_writes_uavs(p),
            device_barrier: program_needs_device_barrier(p, native),
            half_views: BTreeSet::new(),
            half_accesses: 0,
            constant_reads: BTreeMap::new(),
            slot_entries: BTreeSet::new(),
            set0_vars: HashMap::new(),
            static_sampler_vars: HashMap::new(),
            lds_dwords,
            lds_var_id: None,
            threads,
            wave_size: None,
            console_lanes: false,
            split_lds: false,
            local: false,
            local_any: false,
            local_mask_ok: false,
            local_fail: None,
            lds_meet: None,
            split_facts: lower_wave::SplitFacts::default(),
            made: HashMap::new(),
            made_read_vals: HashSet::new(),
            lds_meetings: [0; 2],
            exchange: None,
            exchange_pairs: 1,
            lane_batch: HashMap::new(),
            mask_scc: HashMap::new(),
            scc_evaling: HashSet::new(),
            read_vals: HashSet::new(),
            in_guard: 0,
            pre_guard_block: None,
            clane: None,
            pair: None,
            no_barrier,
            flat_tid: None,
            guard_scope: Default::default(),
            vote_memo: Default::default(),
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            builtin_vars: HashMap::new(),
            io_input_vars: HashMap::new(),
            io_output_vars: HashMap::new(),
            io_prim_vars: HashMap::new(),
            mesh_info,
            depth_mode: None,
            early_depth: false,
            open_queries: HashMap::new(),
            code_table: None,
        }
    }

    pub fn cur(&self) -> BlockId {
        self.cur
    }

    pub fn set_cur(&mut self, block: BlockId) {
        self.cur = block;
    }

    pub fn get(&self, v: Value) -> SVal {
        self.vals
            .get(&v)
            .copied()
            .unwrap_or(SVal::Missing("undefined value"))
    }

    pub fn u32_of(&mut self, v: Value) -> Result<SpvId, &'static str> {
        self.read_vals.insert(v);
        match self.get(v) {
            SVal::U32(id) => Ok(id),
            SVal::Bool(id) => {
                let u32_ty = self.b.ty_u32();
                let one = self.b.const_u32(1);
                let zero = self.b.const_u32(0);
                Ok(self
                    .b
                    .emit_res(self.cur, op::SELECT, u32_ty, &[id, one, zero]))
            }
            SVal::Missing(why) => {
                if self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v) {
                    return self.mask_dword(v);
                }
                if self.mask_scc.contains_key(&v) {
                    let b = self.mask_scc_bool(v)?;
                    let u32_ty = self.b.ty_u32();
                    let one = self.b.const_u32(1);
                    let zero = self.b.const_u32(0);
                    return Ok(self
                        .b
                        .emit_res(self.cur, op::SELECT, u32_ty, &[b, one, zero]));
                }
                Err(why)
            }
        }
    }

    pub fn bool_of(&mut self, v: Value) -> Result<SpvId, &'static str> {
        self.read_vals.insert(v);
        match self.get(v) {
            SVal::Bool(id) => Ok(id),
            SVal::U32(id) => {
                let bool_ty = self.b.ty_bool();
                let zero = self.b.const_u32(0);
                Ok(self
                    .b
                    .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[id, zero]))
            }
            SVal::Missing(why) => {
                if self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v) {
                    let w = self.mask_dword(v)?;
                    let bool_ty = self.b.ty_bool();
                    let zero = self.b.const_u32(0);
                    return Ok(self
                        .b
                        .emit_res(self.cur, op::I_NOT_EQUAL, bool_ty, &[w, zero]));
                }
                if self.mask_scc.contains_key(&v) {
                    return self.mask_scc_bool(v);
                }
                Err(why)
            }
        }
    }

    pub(super) fn mask_scc_bool(&mut self, v: Value) -> Result<SpvId, &'static str> {
        let &cond = self.mask_scc.get(&v).ok_or("SCC of a mask op")?;
        if self.local {
            return Err("a lane mask read as data");
        }
        let made = self.def_block.get(&v).copied();
        if lower_wave::is_split_exchange(self)
            && !made.is_none_or(|b| lower_wave::all_lanes(self, b))
        {
            crate::emit::lower::need(made.unwrap_or(0));
            return Err("SCC of a mask op where not every lane runs");
        }
        if !self.scc_evaling.insert(v) {
            return Err("SCC of a mask op depending on itself");
        }
        let at = match made {
            None => self.entry,
            Some(b) if b == self.cur_ir => {
                if self.in_guard > 0 {
                    self.pre_guard_block.unwrap_or(self.cur)
                } else {
                    self.cur
                }
            }
            Some(b) => match self.tail_map.get(b).copied().flatten() {
                Some(t) => t,
                None => {
                    self.scc_evaling.remove(&v);
                    return Err("SCC of an unlowered mask op");
                }
            },
        };
        let was_cur = at == self.cur;
        let saved = self.cur;
        self.cur = at;
        let bit = self.eval_bool(cond);
        let at = if was_cur { self.cur } else { at };
        if !was_cur {
            self.cur = saved;
        }
        self.scc_evaling.remove(&v);
        let any = lower_wave::lower_wide_branch_cond(self, at, bit, true);
        self.vals.insert(v, SVal::Bool(any));
        Ok(any)
    }

    pub fn prebatch_mask_dwords(&mut self, values: &[Value]) {
        if !lower_wave::is_split_exchange(self) || self.exchange_pairs < 2 {
            return;
        }
        let mut by_block: BTreeMap<BlockId, Vec<Value>> = BTreeMap::new();
        let mut seen: HashSet<Value> = HashSet::new();
        for &v in values {
            let lo = self.st.highs.get(&v).copied().unwrap_or(v);
            if !seen.insert(lo) || self.ballots.contains_key(&lo) {
                continue;
            }
            if !self.st.masks.contains_key(&lo) {
                continue;
            }
            let made = self.def_block.get(&lo).copied();
            let whole = self.exchange.is_some()
                && made.is_none_or(|b| lower_wave::all_lanes(self, b));
            if !self.st.active.contains(&lo) && !whole {
                continue;
            }
            if let Some((_, false, ref all)) = self.exchange {
                let ok = made.is_none_or(|b| all.get(b).copied().unwrap_or(false));
                if !ok {
                    continue;
                }
            }
            let Some(at) = (match made {
                None => Some(self.entry),
                Some(b) if b == self.cur_ir => Some(if self.in_guard > 0 {
                    self.pre_guard_block.unwrap_or(self.cur)
                } else {
                    self.cur
                }),
                Some(b) => self.tail_map.get(b).copied().flatten(),
            }) else {
                continue;
            };
            by_block.entry(at).or_default().push(lo);
        }
        for (at, los) in by_block {
            if los.len() < 2 {
                continue;
            }
            self.b.require_cap(cap::GROUP_NON_UNIFORM);
            self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
            let u32_ty = self.b.ty_u32();
            let v4_u32 = self.b.ty_vec(ScalarTy::U32, 4);
            let sg = self.b.const_u32(scope::SUBGROUP);
            let mut ready: Vec<(Value, SpvId)> = Vec::with_capacity(los.len());
            for lo in los {
                if self.ballots.contains_key(&lo) {
                    continue;
                }
                let Some(&m) = self.st.masks.get(&lo) else {
                    continue;
                };
                if !self.balloting.insert(lo) {
                    continue;
                }
                let saved = self.cur;
                self.cur = at;
                let bit = self.eval_bool(m);
                self.cur = saved;
                self.balloting.remove(&lo);
                if self.ballots.contains_key(&lo) {
                    continue;
                }
                let ballot = self
                    .b
                    .emit_res(at, op::GROUP_NON_UNIFORM_BALLOT, v4_u32, &[sg, bit]);
                let lo_half = self
                    .b
                    .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]);
                ready.push((lo, lo_half));
            }
            if ready.is_empty() {
                continue;
            }
            let mines: Vec<SpvId> = ready.iter().map(|&(_, h)| h).collect();
            let mut at_mut = at;
            let ex = lower_wave::exchange_halves_batch(self, &mut at_mut, &mines);
            for ((lo, _), xy) in ready.into_iter().zip(ex) {
                self.ballots.insert(lo, xy);
            }
        }
    }

    pub(super) fn mask_dword(&mut self, v: Value) -> Result<SpvId, &'static str> {
        let (lo, high) = match self.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.st.masks.get(&lo).ok_or("a lane mask")?;
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some()
            && made.is_none_or(|b| lower_wave::all_lanes(self, b));
        if !self.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() {
                crate::emit::lower::need(made.unwrap_or(0));
            }
            return Err(crate::emit::lower::MASK_ELSEWHERE);
        }
        if self.local && !self.local_any && !self.local_mask_ok {
            return Err("a lane mask read as data in a half-wave");
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    None => self.entry,
                    Some(&b) if b == self.cur_ir => {
                        if self.in_guard > 0 {
                            self.pre_guard_block.unwrap_or(self.cur)
                        } else {
                            self.cur
                        }
                    }
                    Some(&b) => self.tail_map.get(b).copied().flatten().unwrap_or(self.cur),
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let was_cur = at == self.cur;
                let saved = self.cur;
                self.cur = at;
                let bit = self.eval_bool(m);
                let at = if was_cur { self.cur } else { at };
                if !was_cur {
                    self.cur = saved;
                }
                self.balloting.remove(&lo);

                self.b.require_cap(cap::GROUP_NON_UNIFORM);
                self.b.require_cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let u32_ty = self.b.ty_u32();
                let v4_u32 = self.b.ty_vec(ScalarTy::U32, 4);
                let sg = self.b.const_u32(scope::SUBGROUP);
                let ballot = self
                    .b
                    .emit_res(at, op::GROUP_NON_UNIFORM_BALLOT, v4_u32, &[sg, bit]);
                let mut xy = (
                    self.b
                        .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 0]),
                    self.b
                        .emit_res(at, op::COMPOSITE_EXTRACT, u32_ty, &[ballot, 1]),
                );
                if self.exchange.is_some() {
                    if let Some((_, false, ref all)) = self.exchange {
                        let ok = match self.def_block.get(&lo) {
                            None => true,
                            Some(&b) => all.get(b).copied().unwrap_or(false),
                        };
                        if !ok {
                            if let Some(&b) = self.def_block.get(&lo) {
                                crate::emit::lower::need(b);
                            }
                            return Err("a lane mask ballot where not every lane runs");
                        }
                    }
                    let mut at_mut = at;
                    xy = lower_wave::exchange_halves(self, &mut at_mut, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }
}
