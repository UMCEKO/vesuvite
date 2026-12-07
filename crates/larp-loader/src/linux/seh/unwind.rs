use super::*;

unsafe fn try_unwind_epilog(
    image_base: u64,
    entry: &RuntimeFunction,
    control_pc: u64,
    ctx: &mut Win64Context,
) -> bool {
    let mut p = control_pc as *const u8;
    let mut sim_rsp = ctx.rsp;
    let mut pops: [u8; 16] = [0; 16];
    let mut pop_count = 0usize;

    let b0 = unsafe { p.read() };
    let b1 = unsafe { p.add(1).read() };
    let b2 = unsafe { p.add(2).read() };

    if b0 == 0x48 && b1 == 0x83 && b2 == 0xC4 {
        let imm = unsafe { p.add(3).read() as i8 as i64 as u64 };
        sim_rsp = sim_rsp.wrapping_add(imm);
        p = unsafe { p.add(4) };
    } else if b0 == 0x48 && b1 == 0x81 && b2 == 0xC4 {
        let imm = unsafe { (p.add(3) as *const i32).read_unaligned() as i64 as u64 };
        sim_rsp = sim_rsp.wrapping_add(imm);
        p = unsafe { p.add(7) };
    } else if (b0 == 0x48 || b0 == 0x49) && b1 == 0x8D && (b2 & 0x38) == 0x20 {
        let mode = b2 >> 6;
        let rm = b2 & 7;
        let reg = rm | ((b0 & 1) << 3);
        if rm == 4 {
            let sib = unsafe { p.add(3).read() };
            if sib != 0x24 {
                return false;
            }
            match mode {
                1 => {
                    let disp = unsafe { p.add(4).read() as i8 as i64 as u64 };
                    sim_rsp = ctx.rsp.wrapping_add(disp);
                    p = unsafe { p.add(5) };
                }
                2 => {
                    let disp = unsafe { (p.add(4) as *const i32).read_unaligned() as i64 as u64 };
                    sim_rsp = ctx.rsp.wrapping_add(disp);
                    p = unsafe { p.add(8) };
                }
                _ => return false,
            }
        } else {
            let base_val = ctx.gpr(reg);
            match mode {
                0 if rm != 5 => {
                    sim_rsp = base_val;
                    p = unsafe { p.add(3) };
                }
                1 => {
                    let disp = unsafe { p.add(3).read() as i8 as i64 as u64 };
                    sim_rsp = base_val.wrapping_add(disp);
                    p = unsafe { p.add(4) };
                }
                2 => {
                    let disp = unsafe { (p.add(3) as *const i32).read_unaligned() as i64 as u64 };
                    sim_rsp = base_val.wrapping_add(disp);
                    p = unsafe { p.add(7) };
                }
                _ => return false,
            }
        }
    }

    loop {
        let op = unsafe { p.read() };
        if (0x58..=0x5F).contains(&op) {
            if pop_count >= pops.len() {
                return false;
            }
            pops[pop_count] = op - 0x58;
            pop_count += 1;
            p = unsafe { p.add(1) };
        } else if op == 0x41 {
            let op2 = unsafe { p.add(1).read() };
            if (0x58..=0x5F).contains(&op2) {
                if pop_count >= pops.len() {
                    return false;
                }
                pops[pop_count] = (op2 - 0x58) + 8;
                pop_count += 1;
                p = unsafe { p.add(2) };
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let term = unsafe { p.read() };
    let is_epilog_end = match term {
        0xC3 | 0xC2 => true,
        0xF3 => unsafe { p.add(1).read() == 0xC3 },
        0xEB => {
            let rel = unsafe { p.add(1).read() as i8 as i64 };
            let target = (p as usize).wrapping_add(2).wrapping_add(rel as usize) as u64;
            let start = image_base + entry.begin_address as u64;
            let end = image_base + entry.end_address as u64;
            target < start || target >= end
        }
        0xE9 => {
            let rel = unsafe { (p.add(1) as *const i32).read_unaligned() as i64 };
            let target = (p as usize).wrapping_add(5).wrapping_add(rel as usize) as u64;
            let start = image_base + entry.begin_address as u64;
            let end = image_base + entry.end_address as u64;
            target < start || target >= end
        }
        0x48 | 0x41 => {
            let op2 = unsafe { p.add(1).read() };
            let op3 = unsafe { p.add(2).read() };
            op2 == 0xFF && (op3 == 0x25 || (0xE0..=0xE7).contains(&op3))
        }
        0xFF => {
            let op2 = unsafe { p.add(1).read() };
            op2 == 0x25 || (0xE0..=0xE7).contains(&op2)
        }
        _ => false,
    };

    if !is_epilog_end {
        return false;
    }

    ctx.rsp = sim_rsp;
    for &reg in &pops[..pop_count] {
        let val = unsafe { (ctx.rsp as *const u64).read_unaligned() };
        *ctx.gpr_mut(reg) = val;
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }
    ctx.rip = unsafe { (ctx.rsp as *const u64).read_unaligned() };
    ctx.rsp = ctx.rsp.wrapping_add(8);
    true
}

pub unsafe extern "win64" fn rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const RuntimeFunction,
    context_record: *mut Win64Context,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    _context_pointers: *mut c_void,
) -> *mut c_void {
    if function_entry.is_null() || context_record.is_null() {
        return null_mut();
    }
    let ctx = unsafe { &mut *context_record };
    let mut cur_entry = unsafe { *function_entry };
    while cur_entry.unwind_data & 1 != 0 {
        let indirect = (image_base + (cur_entry.unwind_data & !1) as u64) as *const RuntimeFunction;
        cur_entry = unsafe { *indirect };
    }

    let first_info = (image_base + cur_entry.unwind_data as u64) as *const u8;
    let first_prolog_size = unsafe { first_info.add(1).read() as u64 };
    let mut cur_prolog_offset =
        control_pc.saturating_sub(image_base + cur_entry.begin_address as u64);

    if cur_prolog_offset >= first_prolog_size
        && unsafe { try_unwind_epilog(image_base, &cur_entry, control_pc, ctx) }
    {
        if !establisher_frame.is_null() {
            unsafe { establisher_frame.write(ctx.rsp) };
        }
        if !handler_data.is_null() {
            unsafe { handler_data.write(null_mut()) };
        }
        return null_mut();
    }

    let (stack_low, stack_high) = current_stack_bounds();
    let in_stack = |addr: u64, size: usize| -> bool {
        let a = addr as usize;
        a >= stack_low && a.checked_add(size).is_some_and(|e| e <= stack_high)
    };
    let read_u64_checked = |addr: u64| -> Option<u64> {
        in_stack(addr, 8).then(|| unsafe { (addr as *const u64).read_unaligned() })
    };
    let read_m128_checked = |addr: u64| -> Option<M128A> {
        in_stack(addr, 16).then(|| unsafe { (addr as *const M128A).read_unaligned() })
    };

    let mut est_frame: Option<u64> = None;
    let mut mach_frame = false;
    let mut stack_bad = false;
    let mut out_handler: *mut c_void = null_mut();
    let mut out_handler_data: *mut c_void = null_mut();
    let mut chain_depth = 0usize;

    loop {
        if chain_depth > 32 {
            break;
        }
        chain_depth += 1;

        let info = (image_base + cur_entry.unwind_data as u64) as *const u8;
        let byte0 = unsafe { info.read() };
        let flags = (byte0 >> 3) as u32;
        let count_of_codes = unsafe { info.add(2).read() as usize };
        let byte3 = unsafe { info.add(3).read() };
        let frame_reg = byte3 & 0x0F;
        let frame_offset = ((byte3 >> 4) as u64) * 16;

        let codes_ptr = unsafe { info.add(4) as *const u16 };
        let mut i = 0usize;

        if est_frame.is_none() {
            if frame_reg == 0 {
                est_frame = Some(ctx.rsp);
            } else {
                let mut fpreg_set = false;
                let mut scan = 0usize;
                while scan < count_of_codes {
                    let word = unsafe { codes_ptr.add(scan).read_unaligned() };
                    let code_off = (word & 0xFF) as u64;
                    let op = ((word >> 8) & 0x0F) as u8;
                    let op_info = ((word >> 12) & 0x0F) as u8;
                    if op == 3 && code_off <= cur_prolog_offset {
                        fpreg_set = true;
                        break;
                    }
                    scan += unwind_code_slots(op, op_info);
                }
                est_frame = Some(if fpreg_set {
                    ctx.gpr(frame_reg).wrapping_sub(frame_offset)
                } else {
                    ctx.rsp
                });
            }
        }

        while i < count_of_codes {
            let word = unsafe { codes_ptr.add(i).read_unaligned() };
            let code_off = (word & 0xFF) as u64;
            let op = ((word >> 8) & 0x0F) as u8;
            let op_info = ((word >> 12) & 0x0F) as u8;
            let slots = unwind_code_slots(op, op_info);
            let exec = code_off <= cur_prolog_offset;

            if exec {
                match op {
                    0 => {
                        let Some(val) = read_u64_checked(ctx.rsp) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                        ctx.rsp = ctx.rsp.wrapping_add(8);
                    }
                    1 => {
                        let alloc = if op_info == 0 {
                            (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 8
                        } else {
                            let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                            let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                            lo | (hi << 16)
                        };
                        ctx.rsp = ctx.rsp.wrapping_add(alloc);
                    }
                    2 => {
                        ctx.rsp = ctx.rsp.wrapping_add((op_info as u64) * 8 + 8);
                    }
                    3 => {
                        let next_rsp = ctx.gpr(frame_reg).wrapping_sub(frame_offset);
                        if !in_stack(next_rsp, 8) {
                            stack_bad = true;
                            break;
                        }
                        ctx.rsp = next_rsp;
                    }
                    4 => {
                        let off = (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 8;
                        let Some(val) = read_u64_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                    }
                    5 => {
                        let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                        let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                        let off = lo | (hi << 16);
                        let Some(val) = read_u64_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        *ctx.gpr_mut(op_info) = val;
                    }
                    6 | 7 => {}
                    8 => {
                        let off = (unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64) * 16;
                        let Some(val) = read_m128_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        ctx.xmm[op_info as usize] = val;
                    }
                    9 => {
                        let lo = unsafe { codes_ptr.add(i + 1).read_unaligned() } as u64;
                        let hi = unsafe { codes_ptr.add(i + 2).read_unaligned() } as u64;
                        let off = lo | (hi << 16);
                        let Some(val) = read_m128_checked(ctx.rsp.wrapping_add(off)) else {
                            stack_bad = true;
                            break;
                        };
                        ctx.xmm[op_info as usize] = val;
                    }
                    10 => {
                        mach_frame = true;
                        let base = ctx.rsp.wrapping_add(if op_info != 0 { 8 } else { 0 });
                        let (Some(rip), Some(rsp)) =
                            (read_u64_checked(base), read_u64_checked(base.wrapping_add(24)))
                        else {
                            stack_bad = true;
                            break;
                        };
                        ctx.rip = rip;
                        ctx.rsp = rsp;
                    }
                    _ => break,
                }
            }
            i += slots;
        }
        if stack_bad {
            ctx.rip = 0;
            return null_mut();
        }

        let aligned_codes = (count_of_codes + 1) & !1;
        let tail = unsafe { info.add(4 + aligned_codes * 2) };

        if (flags & UNW_FLAG_CHAININFO) != 0 {
            let chained = tail as *const RuntimeFunction;
            cur_entry = unsafe { *chained };
            while cur_entry.unwind_data & 1 != 0 {
                let indirect =
                    (image_base + (cur_entry.unwind_data & !1) as u64) as *const RuntimeFunction;
                cur_entry = unsafe { *indirect };
            }
            cur_prolog_offset = u64::MAX;
        } else {
            if (flags & handler_type) != 0 {
                let handler_rva = unsafe { (tail as *const u32).read_unaligned() };
                if handler_rva != 0 {
                    out_handler = (image_base + handler_rva as u64) as *mut c_void;
                    out_handler_data = unsafe { tail.add(4) as *mut c_void };
                }
            }
            break;
        }
    }

    if !mach_frame {
        let Some(ret_rip) = read_u64_checked(ctx.rsp) else {
            ctx.rip = 0;
            return null_mut();
        };
        ctx.rip = ret_rip;
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }

    if !establisher_frame.is_null() {
        unsafe { establisher_frame.write(est_frame.unwrap_or(ctx.rsp)) };
    }
    if !handler_data.is_null() {
        unsafe { handler_data.write(out_handler_data) };
    }
    out_handler
}

fn unwind_code_slots(op: u8, op_info: u8) -> usize {
    match op {
        0 | 2 | 3 | 6 | 10 => 1,
        1 => {
            if op_info == 0 {
                2
            } else {
                3
            }
        }
        4 | 7 | 8 => 2,
        5 | 9 => 3,
        _ => 1,
    }
}

pub(super) unsafe fn bridge_non_pdata_frame(
    ctx: &mut Win64Context,
    rsp: usize,
    high: usize,
    history_table: *mut c_void,
) {
    let mut bridged = false;
    let rbp = ctx.rbp as usize;
    if rbp >= rsp && rbp + 16 <= high && rbp.is_multiple_of(8) {
        let next_rbp = unsafe { (rbp as *const u64).read_unaligned() };
        let ret_rip = unsafe { ((rbp + 8) as *const u64).read_unaligned() };
        if ret_rip != 0 {
            ctx.rip = ret_rip;
            ctx.rsp = (rbp + 16) as u64;
            ctx.rbp = next_rbp;
            bridged = true;
        }
    }
    if !bridged {
        let scan_end = rsp.saturating_add(8192).min(high.saturating_sub(8));
        let mut slot = (rsp + 7) & !7;
        while slot <= scan_end {
            let cand = unsafe { (slot as *const u64).read_unaligned() };
            let mut cand_base = 0u64;
            if cand != 0
                && !unsafe { rtl_lookup_function_entry(cand, &mut cand_base, history_table) }
                    .is_null()
            {
                ctx.rip = cand;
                ctx.rsp = (slot + 8) as u64;
                bridged = true;
                break;
            }
            slot += 8;
        }
    }
    if !bridged {
        ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
        ctx.rsp = ctx.rsp.wrapping_add(8);
    }
}

pub(crate) fn unwind_into(
    mut ctx: Win64Context,
    low: usize,
    high: usize,
    out: &mut [u64],
) -> usize {
    let mut n = 0usize;
    if n < out.len() && ctx.rip != 0 {
        out[n] = ctx.rip;
        n += 1;
    }
    if low == 0x1000 && high == usize::MAX - 8 {
        return n;
    }
    while n < out.len() {
        let rsp = ctx.rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(ctx.rip, &mut image_base, null_mut()) };
        if entry.is_null() {
            // Win64 leaf functions in PE images have no .pdata entry and leave return IP at [rsp].
            if is_in_pe_image(ctx.rip) {
                ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
                ctx.rsp = ctx.rsp.wrapping_add(8);
            } else {
                let rbp = ctx.rbp as usize;
                if rbp >= rsp && rbp.is_multiple_of(8) && rbp + 16 <= high {
                    let next_rbp = unsafe { (rbp as *const u64).read_unaligned() };
                    let ret_ip = unsafe { ((rbp + 8) as *const u64).read_unaligned() };
                    ctx.rbp = next_rbp;
                    ctx.rsp = (rbp + 16) as u64;
                    ctx.rip = ret_ip;
                } else {
                    ctx.rip = unsafe { (rsp as *const u64).read_unaligned() };
                    ctx.rsp = ctx.rsp.wrapping_add(8);
                }
            }
        } else {
            let mut data = null_mut();
            let mut frame = 0u64;
            unsafe {
                rtl_virtual_unwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    ctx.rip,
                    entry,
                    &mut ctx,
                    &mut data,
                    &mut frame,
                    null_mut(),
                );
            }
        }
        if ctx.rip == 0 {
            break;
        }
        out[n] = ctx.rip;
        n += 1;
    }
    n
}
