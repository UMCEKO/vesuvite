use super::*;

#[test]
fn heap_range_check_rejects_overflow_and_out_of_bounds() {
    assert!(heap_range_fits(16, 8, 8));
    assert!(heap_range_fits(16, 16, 0));
    assert!(!heap_range_fits(16, 8, 9));
    assert!(!heap_range_fits(16, usize::MAX - 7, 16));
}

#[test]
fn audio_lock_is_off_until_asked() {
    assert!(!env_switch_on_value(None));
    assert!(!env_switch_on_value(Some("")));
    assert!(!env_switch_on_value(Some("0")));
    assert!(!env_switch_on_value(Some(" off ")));
    assert!(!env_switch_on_value(Some("False")));
    assert!(env_switch_on_value(Some("1")));
    assert!(env_switch_on_value(Some("on")));
    assert!(env_switch_on_value(Some("TRUE")));
}

#[test]
fn the_coprocessor_table_has_room_after_its_last_method() {
    let bytes = size_of::<AcpMethods>();
    assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
    let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
    let mut seen = Vec::new();
    for index in 6..6 + 8 {
        // SAFETY: a `repr(C)` table of function pointers, of at least this many.
        let entry = unsafe { table.add(index).read() };
        assert!(!entry.is_null(), "entry {index}");
        assert!(!seen.contains(&entry), "entry {index} repeats");
        seen.push(entry);
        type Spare = extern "win64" fn(*mut Acp) -> HRESULT;
        // SAFETY: a spare entry, which takes the object and returns a result.
        let spare: Spare = unsafe { std::mem::transmute(entry) };
        assert_eq!(
            spare(std::ptr::null_mut()),
            crate::modules::xasync::E_NOTIMPL
        );
    }
}

#[test]
fn heap_maps_every_byte_of_a_block() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
    assert!(apu != 0 && apu.is_multiple_of(128));
    let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
    assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
    assert!(ApuIsVirtualAddressValid(ptr, 128));
    assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
    ApuFree(ptr);
    assert_eq!(ApuMapVirtualAddress(ptr), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
}

/// The context arrays and the heap exist once per process: tests that
/// allocate from them run one at a time (a concurrent allocation could
/// take a freed range a test expects back).
static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

#[test]
fn heap_reuses_freed_addresses() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut a, mut b, mut c) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
    assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
    assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
    ApuFree(a);
    assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
    // The freed range is free again, whichever part `c` took.
    assert!(
        lock(&HEAP)
            .free
            .iter()
            .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
            || apu_c == apu_a
    );
    assert_eq!(
        ApuMapApuAddress(apu_b + 8),
        b.cast::<u8>().wrapping_add(8).cast()
    );
    assert!(ApuMapApuAddress(0).is_null());
    assert_eq!(
        ApuCreateHeap(64 << 20, 0),
        0x8ACA_0001_u32 as i32,
        "too late"
    );
    ApuFree(b);
    ApuFree(c);
}

/// The state of each heap counts what was allocated from it. (Other
/// tests share the heap, so the counts are lower bounds.)
#[test]
fn heap_state_counts_each_heap() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut ptr = std::ptr::null_mut();
    assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
    let mut state = ApuHeapState::default();
    assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
    assert!(state.allocations >= 1 && state.bytes_allocated >= 100, "{state:?}");
    assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
    assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
    assert_eq!(size_of::<ApuHeapState>(), 20);
    ApuFree(ptr);
}

/// Two packets of three silent mono frames each: a fixed one-subframe
/// layout, no transmitted coefficients.
fn silent_stream() -> Vec<u8> {
    let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
    let mut put = |at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    for packet in 0..2 {
        let base = packet * xma::PACKET_BYTES * 8;
        put(base, 3 << 26, 32);
        for frame in 0..3 {
            let at = base + 32 + frame * 31;
            put(at, 31, 15); // length
            put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
            put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
        }
    }
    data
}

fn observed_context(index: u32) -> ContextWords {
    let xma = xma();
    let ring = lock(&xma.slots[index as usize].ring);
    xma.context(index).unwrap().snapshot(&ring)
}

fn set_context_field(index: u32, word: usize, shift: u32, bits: u32, value: u32) {
    let xma = xma();
    let _ring = lock(&xma.slots[index as usize].ring);
    xma.context(index).unwrap().set_field(word, shift, bits, value);
}

mod contexts_carry;
mod loops_queues;
mod rings;
