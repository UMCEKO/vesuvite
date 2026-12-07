use super::*;
use std::sync::Barrier;

fn manual_queue() -> *const Queue {
    let mut q = std::ptr::null();
    assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
    assert!(!q.is_null());
    q
}

#[test]
fn pending_with_cancel_before_worker_finishes_does_not_uaf_or_corrupt_reused_block() {
    let q = manual_queue();
    let mut block = Box::new(AsyncBlock {
        queue: q,
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    });
    let identity = 0x1111usize as *const c_void;
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

    assert_eq!(
        pending_with(&mut *block, identity, move || {
            let _ = rx.recv();
            let _ = done_tx.send(());
            Ok(vec![1, 2, 3, 4])
        }),
        S_OK
    );
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

    // Cancel while the worker is still blocked: triggers OP_CLEANUP immediately.
    XAsyncCancel(&mut *block);
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_ABORT);

    // Immediately reuse the exact same AsyncBlock for a new pending call.
    let (tx2, rx2) = std::sync::mpsc::channel::<()>();
    let identity2 = 0x2222usize as *const c_void;
    assert_eq!(
        pending_with(&mut *block, identity2, move || {
            let _ = rx2.recv();
            Ok(vec![9, 8])
        }),
        S_OK
    );

    // Let the first (canceled) worker complete; it must not UAF or complete call #2.
    tx.send(()).unwrap();
    done_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

    // Now complete call #2 and verify its exact result.
    tx2.send(()).unwrap();
    assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
    let mut out = [0u8; 2];
    let mut used = 0usize;
    assert_eq!(XAsyncGetResult(&mut *block, identity2, out.len(), out.as_mut_ptr().cast(), &mut used), S_OK);
    assert_eq!(used, 2);
    assert_eq!(out, [9, 8]);
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_result_claims_call_exclusively_under_concurrent_callers() {
    let q = manual_queue();
    let identity = 0x3333usize as *const c_void;
    for _ in 0..32 {
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        assert_eq!(finished_with(&mut *block, identity, Ok(vec![0xDE, 0xAD, 0xBE, 0xEF])), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);

        // A too-small buffer must fail without consuming the call.
        let mut tiny = [0u8; 2];
        assert_eq!(
            XAsyncGetResult(&mut *block, identity, tiny.len(), tiny.as_mut_ptr().cast(), std::ptr::null_mut()),
            E_NOT_SUFFICIENT_BUFFER
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let id_addr = identity as usize;
        let barrier = Arc::new(Barrier::new(2));
        let b1 = barrier.clone();
        let t1 = std::thread::spawn(move || {
            let mut buf = [0u8; 4];
            b1.wait();
            let hr = XAsyncGetResult(
                block_addr as *mut AsyncBlock,
                id_addr as *const c_void,
                buf.len(),
                buf.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            );
            (hr, buf)
        });
        let mut buf2 = [0u8; 4];
        barrier.wait();
        let hr2 = XAsyncGetResult(&mut *block, identity, buf2.len(), buf2.as_mut_ptr().cast(), std::ptr::null_mut());
        let (hr1, buf1) = t1.join().unwrap();

        assert!(
            (hr1 == S_OK && buf1 == [0xDE, 0xAD, 0xBE, 0xEF] && hr2 == E_ILLEGAL_METHOD_CALL)
                || (hr2 == S_OK && buf2 == [0xDE, 0xAD, 0xBE, 0xEF] && hr1 == E_ILLEGAL_METHOD_CALL),
            "unexpected results: hr1={hr1:#x} hr2={hr2:#x}"
        );
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn delayed_callback_on_terminated_queue_runs_canceled_and_is_not_enqueued() {
    extern "win64" fn cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: points to an `AtomicUsize` kept alive until after join/wait.
        let flag = unsafe { &*ctx.cast::<AtomicUsize>() };
        flag.store(if canceled { 2 } else { 1 }, Ordering::Release);
    }

    let q = manual_queue();
    let state = Box::new(AtomicUsize::new(0));
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q, WORK, 25, (&*state as *const AtomicUsize).cast_mut().cast(), Some(cb)),
        S_OK
    );
    assert_eq!(XTaskQueueTerminate(q, true, std::ptr::null_mut(), None), S_OK);

    // Wait for the delayed thread to wake and see termination.
    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    while state.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(state.load(Ordering::Acquire), 2, "delayed callback must run with canceled=true");
    assert!(!XTaskQueueDispatch(q, WORK, 0), "terminated queue must not enqueue delayed task");
    XTaskQueueCloseHandle(q);
}
