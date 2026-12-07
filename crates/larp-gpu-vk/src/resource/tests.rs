use super::*;

#[test]
fn resolve_texel_buffer_view_range_aligns_offset_and_expands_range() {
    assert_eq!(resolve_texel_buffer_view_range(4, 16, 256, 16, 4), (0, 20));
    assert_eq!(resolve_texel_buffer_view_range(24, 32, 256, 16, 8), (16, 40));
    assert_eq!(
        resolve_texel_buffer_view_range(4, 252, 256, 16, 4),
        (0, vk::WHOLE_SIZE)
    );
    assert_eq!(
        resolve_texel_buffer_view_range(4, vk::WHOLE_SIZE, 256, 16, 4),
        (0, vk::WHOLE_SIZE)
    );
    assert_eq!(resolve_texel_buffer_view_range(4, 12, 256, 16, 12), (0, 24));
    assert_eq!(resolve_texel_buffer_view_range(16, 64, 256, 16, 4), (16, 64));
}

#[test]
fn view_cache_deduplicates_concurrent_creation_outside_lock() {
    use std::sync::{Barrier, Condvar};
    use std::thread;

    let cache = Arc::new(ViewCache::<u32, u64>::new());
    let barrier = Arc::new(Barrier::new(2));
    let destroyed = Arc::new(Mutex::new(Vec::new()));

    let spawn_creator = |val: u64| {
        let cache = Arc::clone(&cache);
        let barrier = Arc::clone(&barrier);
        let destroyed = Arc::clone(&destroyed);
        thread::spawn(move || {
            cache
                .get_or_create(
                    42,
                    "image",
                    || {
                        barrier.wait();
                        Ok(val)
                    },
                    |dup| destroyed.lock().unwrap().push(dup),
                )
                .expect("view creation should succeed")
        })
    };

    let t1 = spawn_creator(100);
    let t2 = spawn_creator(101);
    let v1 = t1.join().unwrap();
    let v2 = t2.join().unwrap();
    assert_eq!(v1, v2);
    assert!(v1 == 100 || v1 == 101);
    {
        let d = destroyed.lock().unwrap();
        assert_eq!(d.len(), 1);
        assert_ne!(d[0], v1);
    }
    cache.destroy_all(|v| destroyed.lock().unwrap().push(v));
    let mut all = destroyed.lock().unwrap().clone();
    all.sort_unstable();
    assert_eq!(all, vec![100, 101]);

    let gate = Arc::new((Mutex::new((false, false, false)), Condvar::new()));
    let destroy_done = Arc::new(AtomicBool::new(false));
    let cache2 = Arc::new(ViewCache::<u32, u64>::new());
    let destroyed2 = Arc::new(Mutex::new(Vec::new()));

    let t_create = {
        let cache2 = Arc::clone(&cache2);
        let gate = Arc::clone(&gate);
        let destroyed2 = Arc::clone(&destroyed2);
        thread::spawn(move || {
            cache2.get_or_create(
                7,
                "image",
                || {
                    let mut st = gate.0.lock().unwrap();
                    st.0 = true;
                    gate.1.notify_all();
                    while !st.2 {
                        st = gate.1.wait(st).unwrap();
                    }
                    Ok(55)
                },
                |dup| destroyed2.lock().unwrap().push(dup),
            )
        })
    };

    {
        let mut st = gate.0.lock().unwrap();
        while !st.0 {
            st = gate.1.wait(st).unwrap();
        }
    }

    let t_destroy = {
        let cache2 = Arc::clone(&cache2);
        let gate = Arc::clone(&gate);
        let destroyed2 = Arc::clone(&destroyed2);
        let destroy_done = Arc::clone(&destroy_done);
        thread::spawn(move || {
            {
                let mut st = gate.0.lock().unwrap();
                st.1 = true;
                gate.1.notify_all();
            }
            cache2.destroy_all(|v| destroyed2.lock().unwrap().push(v));
            destroy_done.store(true, Ordering::Release);
        })
    };

    {
        let mut st = gate.0.lock().unwrap();
        while !st.1 {
            st = gate.1.wait(st).unwrap();
        }
        assert!(!destroy_done.load(Ordering::Acquire));
        st.2 = true;
        gate.1.notify_all();
    }

    assert_eq!(t_create.join().unwrap().unwrap(), 55);
    t_destroy.join().unwrap();
    assert!(destroy_done.load(Ordering::Acquire));
    assert_eq!(*destroyed2.lock().unwrap(), vec![55]);
    let post = cache2.get_or_create(
        8,
        "image",
        || panic!("must not invoke create after destroy_all"),
        |_| {},
    );
    assert!(matches!(post, Err(BackendError::InvalidHandle("image"))));
}

#[test]
fn upload_card_skips_gpu_zero_init_and_unmapped_rt_pool() {
    assert!(buffer_uses_rt_pool(
        MemoryKind::Card,
        MemoryPool::RayTracing,
        11,
        4096
    ));
    assert!(!buffer_uses_rt_pool(
        MemoryKind::UploadCard,
        MemoryPool::RayTracing,
        11,
        4096
    ));
    assert!(buffer_needs_gpu_zero_init(
        MemoryKind::Card,
        true,
        4096,
        false,
        MemoryPool::Copies
    ));
    assert!(!buffer_needs_gpu_zero_init(
        MemoryKind::UploadCard,
        true,
        4096,
        false,
        MemoryPool::Upload
    ));
    assert!(!buffer_needs_gpu_zero_init(
        MemoryKind::CardMapped,
        true,
        4096,
        false,
        MemoryPool::Copies
    ));
}
