use super::*;

type LanguageHandler = unsafe extern "win64" fn(
    *mut ExceptionRecord,
    u64,
    *mut Win64Context,
    *mut DispatcherContext,
) -> i32;

pub unsafe fn rtl_dispatch_exception(record: *mut ExceptionRecord, ctx: *mut Win64Context) -> bool {
    if record.is_null() || ctx.is_null() {
        return false;
    }
    let (low, high) = current_stack_bounds();
    let mut unwind_ctx = unsafe { *ctx };
    let mut history_table: *mut c_void = null_mut();

    for _ in 0..MAX_UNWIND_FRAMES {
        let rsp = unwind_ctx.rsp as usize;
        if rsp < low || rsp + 8 > high || unwind_ctx.rip == 0 {
            break;
        }
        let pc = unwind_ctx.rip;
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(pc, &mut image_base, history_table) };
        if entry.is_null() {
            unsafe { bridge_non_pdata_frame(&mut unwind_ctx, rsp, high, history_table) };
            continue;
        }
        let mut handler_data = null_mut();
        let mut establisher_frame = 0u64;
        let handler = unsafe {
            rtl_virtual_unwind(
                UNW_FLAG_EHANDLER,
                image_base,
                pc,
                entry,
                &mut unwind_ctx,
                &mut handler_data,
                &mut establisher_frame,
                null_mut(),
            )
        };
        if !handler.is_null() {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base,
                function_entry: entry,
                establisher_frame,
                target_ip: 0,
                context_record: ctx,
                language_handler: handler,
                handler_data,
                history_table,
                scope_index: 0,
                fill0: 0,
            };
            let func: LanguageHandler = unsafe { std::mem::transmute(handler) };
            let disp = unsafe { func(record, establisher_frame, ctx, &mut dc) };
            history_table = dc.history_table;
            match disp {
                EXCEPTION_CONTINUE_EXECUTION => return true,
                EXCEPTION_CONTINUE_SEARCH => {}
                EXCEPTION_COLLIDED_UNWIND_DISP => {
                    if !dc.context_record.is_null() {
                        unwind_ctx = unsafe { *dc.context_record };
                    }
                }
                _ => break,
            }
        }
    }
    false
}

pub unsafe extern "win64" fn rtl_raise_exception(record: *mut ExceptionRecord) {
    let mut ctx = Win64Context::default();
    unsafe { rtl_capture_context(&mut ctx) };
    if !record.is_null() {
        unsafe { (*record).exception_address = ctx.rip as *mut c_void };
    }
    let mut ptrs = ExceptionPointers {
        exception_record: record,
        context_record: &mut ctx,
    };
    if unsafe { super::super::signal::dispatch_veh(&mut ptrs) } {
        unsafe { rtl_restore_context(&ctx, record) };
    }
    if unsafe { rtl_dispatch_exception(record, &mut ctx) } {
        unsafe { rtl_restore_context(&ctx, record) };
    }
    unsafe { super::super::signal::dispatch_unhandled(&mut ptrs) };
    unsafe { libc::_exit(1) };
}

pub unsafe extern "win64" fn rtl_unwind_ex(
    target_frame: *mut c_void,
    target_ip: *mut c_void,
    record: *mut ExceptionRecord,
    return_value: *mut c_void,
    original_ctx: *mut Win64Context,
    history_table: *mut c_void,
) {
    let mut local_ctx = Win64Context::default();
    let ctx_ptr = if original_ctx.is_null() {
        &mut local_ctx as *mut Win64Context
    } else {
        original_ctx
    };
    unsafe { rtl_capture_context(ctx_ptr) };

    let mut local_rec = ExceptionRecord {
        exception_code: STATUS_UNWIND,
        exception_flags: EXCEPTION_UNWINDING
            | if target_frame.is_null() {
                EXCEPTION_EXIT_UNWIND
            } else {
                0
            },
        exception_address: unsafe { (*ctx_ptr).rip as *mut c_void },
        ..ExceptionRecord::default()
    };
    let rec_ptr = if record.is_null() {
        &mut local_rec as *mut ExceptionRecord
    } else {
        unsafe {
            (*record).exception_flags |= EXCEPTION_UNWINDING
                | if target_frame.is_null() {
                    EXCEPTION_EXIT_UNWIND
                } else {
                    0
                };
        }
        record
    };

    let (low, high) = current_stack_bounds();
    let ctx = unsafe { &mut *ctx_ptr };
    let target_frame_addr = target_frame as u64;
    let mut final_target_ip = target_ip as u64;

    for _ in 0..MAX_UNWIND_FRAMES {
        let rsp = ctx.rsp as usize;
        if rsp < low || rsp + 8 > high || ctx.rip == 0 {
            break;
        }
        let pc = ctx.rip;
        let mut image_base = 0u64;
        let entry = unsafe { rtl_lookup_function_entry(pc, &mut image_base, history_table) };
        if entry.is_null() {
            unsafe { bridge_non_pdata_frame(ctx, rsp, high, history_table) };
            continue;
        }
        let pre_unwind_ctx = *ctx;
        let mut handler_data = null_mut();
        let mut establisher_frame = 0u64;
        let handler = unsafe {
            rtl_virtual_unwind(
                UNW_FLAG_UHANDLER,
                image_base,
                pc,
                entry,
                ctx,
                &mut handler_data,
                &mut establisher_frame,
                null_mut(),
            )
        };
        let reached = target_frame_addr != 0 && establisher_frame >= target_frame_addr;
        if reached {
            *ctx = pre_unwind_ctx;
            unsafe { (*rec_ptr).exception_flags |= EXCEPTION_TARGET_UNWIND };
        }
        if !handler.is_null() {
            let mut dc = DispatcherContext {
                control_pc: pc,
                image_base,
                function_entry: entry,
                establisher_frame,
                target_ip: final_target_ip,
                context_record: ctx,
                language_handler: handler,
                handler_data,
                history_table,
                scope_index: 0,
                fill0: 0,
            };
            let func: LanguageHandler = unsafe { std::mem::transmute(handler) };
            let disp = unsafe { func(rec_ptr, establisher_frame, ctx, &mut dc) };
            if reached && dc.target_ip != 0 {
                final_target_ip = dc.target_ip;
            }
            if disp == EXCEPTION_COLLIDED_UNWIND_DISP && !dc.context_record.is_null() {
                *ctx = unsafe { *dc.context_record };
            }
        }
        if reached {
            break;
        }
    }

    ctx.rax = return_value as u64;
    if final_target_ip != 0 {
        ctx.rip = final_target_ip;
    }
    super::super::signal::unblock_fault_signals();
    unsafe { rtl_restore_context(ctx, rec_ptr) };
}

pub unsafe extern "win64" fn rtl_capture_stack_back_trace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    backtrace: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if backtrace.is_null() || frames_to_capture == 0 {
        return 0;
    }
    let mut ctx = Win64Context::default();
    unsafe { rtl_capture_context(&mut ctx) };
    let (low, high) = current_stack_bounds();
    let mut buf = [0u64; MAX_UNWIND_FRAMES];
    let total = unwind_into(ctx, low, high, &mut buf);
    let skip = (frames_to_skip as usize).saturating_add(1).min(total);
    let max_out = (frames_to_capture as usize)
        .min(total - skip)
        .min(u16::MAX as usize);
    let mut acc = 0u32;
    for i in 0..max_out {
        let addr = buf[skip + i] as usize;
        unsafe { backtrace.add(i).write(addr as *mut c_void) };
        acc = acc.wrapping_add((addr as u32) ^ ((addr >> 32) as u32));
    }
    if !hash.is_null() {
        unsafe { hash.write(acc) };
    }
    max_out as u16
}
