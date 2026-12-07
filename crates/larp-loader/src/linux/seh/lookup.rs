use super::*;

pub fn register_image(base: usize, size: usize, pdata_rva: u32, pdata_size: u32, name: String) {
    let entries_ptr = if pdata_rva != 0 && pdata_size as usize >= size_of::<RuntimeFunction>() {
        base.saturating_add(pdata_rva as usize)
    } else {
        0
    };
    let entries_len = if entries_ptr != 0 {
        pdata_size as usize / size_of::<RuntimeFunction>()
    } else {
        0
    };
    let mut modules = PDATA_MODULES.write().unwrap_or_else(|e| e.into_inner());
    modules.retain(|m| m.base != base);
    let pos = modules.partition_point(|m| m.base < base);
    modules.insert(
        pos,
        PdataModule {
            base,
            end: base.saturating_add(size),
            entries_ptr,
            entries_len,
            _name: name,
        },
    );
}

pub fn unregister_image(base: usize) {
    let mut modules = PDATA_MODULES.write().unwrap_or_else(|e| e.into_inner());
    modules.retain(|m| m.base != base);
}

pub(super) fn is_in_pe_image(pc: u64) -> bool {
    let addr = pc as usize;
    PDATA_MODULES
        .try_read()
        .is_ok_and(|modules| modules.iter().any(|m| addr >= m.base && addr < m.end))
}

pub unsafe extern "win64" fn rtl_add_function_table(
    table: *const RuntimeFunction,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    if table.is_null() || entry_count == 0 {
        return 0;
    }
    let mut tables = DYNAMIC_TABLES.write().unwrap_or_else(|e| e.into_inner());
    tables.push(DynamicTable {
        base: base_address,
        table: table as usize,
        count: entry_count as usize,
    });
    1
}

pub unsafe extern "win64" fn rtl_delete_function_table(table: *const RuntimeFunction) -> u8 {
    if table.is_null() {
        return 0;
    }
    let mut tables = DYNAMIC_TABLES.write().unwrap_or_else(|e| e.into_inner());
    let before = tables.len();
    tables.retain(|t| t.table != table as usize);
    u8::from(tables.len() != before)
}

unsafe fn search_entries(
    entries_ptr: usize,
    entries_len: usize,
    rva: u32,
) -> *const RuntimeFunction {
    if entries_ptr == 0 || entries_len == 0 {
        return null_mut();
    }
    let slice =
        unsafe { std::slice::from_raw_parts(entries_ptr as *const RuntimeFunction, entries_len) };
    let idx = slice.partition_point(|e| e.begin_address <= rva);
    if idx > 0 {
        let entry = &slice[idx - 1];
        if rva >= entry.begin_address && rva < entry.end_address {
            return entry as *const RuntimeFunction;
        }
    }
    null_mut()
}

pub unsafe extern "win64" fn rtl_lookup_function_entry(
    control_pc: u64,
    image_base: *mut u64,
    _history_table: *mut c_void,
) -> *const RuntimeFunction {
    let pc = control_pc as usize;
    if let Ok(modules) = PDATA_MODULES.try_read() {
        let idx = modules.partition_point(|m| m.base <= pc);
        if idx > 0 {
            let m = &modules[idx - 1];
            if pc < m.end {
                if !image_base.is_null() {
                    unsafe { image_base.write(m.base as u64) };
                }
                let rva = (pc - m.base) as u32;
                return unsafe { search_entries(m.entries_ptr, m.entries_len, rva) };
            }
        }
    }
    if let Ok(tables) = DYNAMIC_TABLES.try_read() {
        for t in tables.iter() {
            if control_pc >= t.base {
                let delta = control_pc - t.base;
                if delta <= u32::MAX as u64 {
                    let found = unsafe { search_entries(t.table, t.count, delta as u32) };
                    if !found.is_null() {
                        if !image_base.is_null() {
                            unsafe { image_base.write(t.base) };
                        }
                        return found;
                    }
                }
            }
        }
    }
    if !image_base.is_null() {
        unsafe { image_base.write(0) };
    }
    null_mut()
}

pub unsafe extern "win64" fn rtl_pc_to_file_header(
    pc: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    let addr = pc as usize;
    if let Ok(modules) = PDATA_MODULES.try_read() {
        let idx = modules.partition_point(|m| m.base <= addr);
        if idx > 0 {
            let m = &modules[idx - 1];
            if addr < m.end {
                let base = m.base as *mut c_void;
                if !base_of_image.is_null() {
                    unsafe { base_of_image.write(base) };
                }
                return base;
            }
        }
    }
    if !base_of_image.is_null() {
        unsafe { base_of_image.write(null_mut()) };
    }
    null_mut()
}

pub(crate) fn current_stack_bounds() -> (usize, usize) {
    if let Some(teb) = super::super::teb::current_teb() {
        let (low, high) = unsafe { ((*teb).stack_limit, (*teb).stack_base) };
        if low < high {
            return (low, high);
        }
    }
    (0x1000, usize::MAX - 8)
}
