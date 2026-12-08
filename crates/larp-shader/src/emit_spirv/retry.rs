use super::*;

pub(super) fn emit_spirv_with_retries(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    use crate::emit::lower as dxil_lower;
    dxil_lower::take_needs();
    let wave64_cs_on_wave32 =
        native.stage == HwStage::Cs && native.wave64 && crate::emit::host_uses_wave32();
    // the rule's form comes before the original, which can translate with the host waves exchanging
    if by_hash::rule(c) == Some(by_hash::Rule::LanePairs) && wave64_cs_on_wave32 {
        let paired = lane_pairs_spirv(c, native, p, opts);
        if matches!(&paired, Ok(s) if s.required_subgroup_size != Some(64)) {
            return paired;
        }
    }
    if by_hash::rule(c) == Some(by_hash::Rule::LocalWaves)
        && wave64_cs_on_wave32
        && dxil_lower::wave_local(p, st).is_ok()
    {
        let local =
            dxil_lower::with_local_waves(|| emit_spirv_program(c, native, p, st, io, res, opts));
        if matches!(&local, Ok(s) if s.required_subgroup_size != Some(64)) {
            return local;
        }
    }
    let original = emit_spirv_program(c, native, p, st, io, res, opts);
    let stuck = match &original {
        Ok(s) => s.required_subgroup_size == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => dxil_lower::needs_every_lane(what),
        Err(_) => false,
    };
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == dxil_lower::MASK_ELSEWHERE);
    if stuck && wave64_cs_on_wave32 {
        let done = |r: &Result<SpirvShader, ShaderError>| {
            matches!(r, Ok(s) if s.required_subgroup_size != Some(64))
        };
        let idiom = |p: &Program, st: &Structured| dxil_lower::wave_local(p, st).is_ok();
        let form = |p: Option<Program>| {
            p.and_then(|p| {
                let st = crate::structure::structure(&p).ok()?;
                let io = crate::io::raise(&p, native).ok()?;
                let res =
                    crate::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        if matches!(
            by_hash::rule(c),
            Some(by_hash::Rule::WaveWide | by_hash::Rule::WaveWideMade)
        ) {
            let again = widen_spirv(c, native, p, Some((st, io, res)), false, opts);
            if done(&again) {
                return again;
            }
        }
        let forms = [
            form(crate::ir::without_early_outs(p)),
            form(crate::ir::without_skips(p, false)),
        ];
        for f in &forms {
            if let Some((fp, fst, fio, fres)) = f {
                let again = emit_spirv_program(c, native, fp, fst, fio, fres, opts);
                if done(&again) {
                    return again;
                }
            }
        }
        let deep = form(crate::ir::without_skips(p, true));
        for exact in [true, false] {
            if !exact {
                if let Some((fp, fst, fio, fres)) = &deep {
                    let again = emit_spirv_program(c, native, fp, fst, fio, fres, opts);
                    if done(&again) {
                        return again;
                    }
                }
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again =
                        dxil_lower::with_console_branches(|| {
                            widen_spirv(c, native, p, Some((st, io, res)), true, opts)
                        });
                    if done(&again) {
                        return again;
                    }
                }
            }
            if exact_only {
                continue;
            }
            if idiom(p, st) == exact {
                let local = dxil_lower::with_local_waves(|| {
                    emit_spirv_program(c, native, p, st, io, res, opts)
                });
                if done(&local) {
                    return local;
                }
            }
            for f in &forms {
                if let Some((fp, fst, fio, fres)) = f
                    && idiom(fp, fst) == exact
                {
                    let local = dxil_lower::with_local_waves(|| {
                        emit_spirv_program(c, native, fp, fst, fio, fres, opts)
                    });
                    if done(&local) {
                        return local;
                    }
                }
            }
        }
        if !exact_only {
            for f in &forms {
                if let Some((fp, fst, fio, fres)) = f {
                    let local = dxil_lower::with_local_waves_any(|| {
                        emit_spirv_program(c, native, fp, fst, fio, fres, opts)
                    });
                    if done(&local) {
                        return local;
                    }
                }
            }
            let local = dxil_lower::with_local_waves_any(|| {
                emit_spirv_program(c, native, p, st, io, res, opts)
            });
            if done(&local) {
                return local;
            }
        }
        let bases = [
            deep.as_ref().map(|f| (&f.0, None)),
            forms[1].as_ref().map(|f| (&f.0, None)),
            forms[0].as_ref().map(|f| (&f.0, None)),
            Some((p, Some((st, io, res)))),
        ];
        if let Some((base, cached)) = bases.into_iter().flatten().next() {
            let again = widen_spirv(c, native, base, cached, false, opts);
            if done(&again) {
                return again;
            }
        }
        if matches!(&original, Ok(s) if s.required_subgroup_size == Some(64)) {
            if crate::ir::stall_guard_off() {
                crate::ir::note_still_wide();
            } else {
                let (again, wide) = crate::ir::without_stall_guard(|| {
                    emit_spirv_with_retries(c, native, p, st, io, res, opts)
                });
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    original
}

pub(super) fn lane_pairs_spirv(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    use crate::emit::lower as dxil_lower;
    let per_lane = crate::structure::structure(p)?;
    let wide: HashSet<usize> = (0..p.blocks.len())
        .filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some())
        .collect();
    let st = crate::structure::structure_wide(p, &wide)?;
    let io = crate::io::raise(p, native)?;
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st))?;
    dxil_lower::take_needs();
    let o = SpirvOptions {
        pair_lanes: true,
        ..*opts
    };
    let r = dxil_lower::with_lane_pairs(|| emit_spirv_program(c, native, p, &st, &io, &res, &o));
    dxil_lower::take_needs();
    r
}

pub(super) fn widen_spirv(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    cached: Option<(&Structured, &Io, &Resources)>,
    per_lane_resources: bool,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    use crate::emit::lower as dxil_lower;
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "widen",
    };
    match native.io {
        StageIo::Cs(_) if !(native.wave64 && crate::emit::host_uses_wave32()) => {}
        StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        _ => return Err(NOT),
    }
    let mut wide = HashSet::new();
    let per_lane_built;
    let per_lane: Option<&Resources> = match cached {
        Some((_, _, res)) if per_lane_resources => Some(res),
        None if per_lane_resources => {
            let st = crate::structure::structure(p)?;
            per_lane_built = crate::resource::track(p, &native.layout, native.stage, Some(&st))?;
            Some(&per_lane_built)
        }
        _ => None,
    };
    let mut first = cached;
    loop {
        let reused = first.take();
        let built_st;
        let built_io;
        let (st, io) = match reused {
            Some((st, io, _)) => (st, io),
            None => {
                built_st = crate::structure::structure_wide(p, &wide)?;
                built_io = crate::io::raise(p, native)?;
                (&built_st, &built_io)
            }
        };
        let tracked;
        let res = match (per_lane, reused) {
            (Some(res), _) => res,
            (None, Some((_, _, res))) => res,
            (None, None) => {
                tracked = crate::resource::track(p, &native.layout, native.stage, Some(st))?;
                &tracked
            }
        };
        dxil_lower::take_needs();
        let r = emit_spirv_program(c, native, p, st, io, res, opts);
        let needs = dxil_lower::take_needs();
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. }) if dxil_lower::needs_every_lane(what))
            || matches!(&r, Ok(s) if s.required_subgroup_size == Some(64)) && !needs.is_empty();
        if !stuck {
            return r;
        }
        let more: Vec<usize> = dxil_lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            return r;
        }
        wide.extend(more);
    }
}
