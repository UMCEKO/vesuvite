use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Barrier, Mutex};
use std::thread;

use ash::vk;
use larp_gpu_abi::BackendError;

use super::super::{BufferViewKey, ImageViewKey};
use super::{ViewCache, hash_key, tag_of};

fn buffer_key(format: vk::Format, offset: u64, range: u64) -> BufferViewKey {
    BufferViewKey {
        format: format.as_raw(),
        offset,
        range,
    }
}

fn image_key(base_mip: u32, base_layer: u32) -> ImageViewKey {
    ImageViewKey {
        view_type: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(),
        format: vk::Format::R8G8B8A8_UNORM.as_raw(),
        aspect: vk::ImageAspectFlags::COLOR.as_raw(),
        base_mip,
        mip_count: 1,
        base_layer,
        layer_count: 1,
        slice_offset: 0,
        slice_count: 0,
        swizzle: [0; 4],
        usage: vk::ImageUsageFlags::SAMPLED,
    }
}

fn assert_spreads(label: &str, hashes: &[u64]) {
    const BITS: u32 = 12;
    let mask = (1usize << BITS) - 1;
    let mut counts = vec![0usize; 1 << BITS];
    for &h in hashes {
        counts[h as usize & mask] += 1;
    }
    let used = counts.iter().filter(|&&c| c > 0).count();
    let worst = counts.iter().copied().max().unwrap_or(0);
    // 4096 uniform keys into 4096 buckets occupy ~2589 buckets with a worst bucket of ~7.
    assert!(
        used >= 2400,
        "{label}: only {used}/4096 low-bit buckets used"
    );
    assert!(worst <= 12, "{label}: worst bucket holds {worst} keys");
    for bit in 0..BITS {
        let ones = hashes.iter().filter(|&&h| h >> bit & 1 == 1).count();
        let share = ones as f64 / hashes.len() as f64;
        assert!(
            (0.4..=0.6).contains(&share),
            "{label}: low bit {bit} set in {share:.3}"
        );
    }
    let tags: HashSet<u32> = hashes.iter().map(|&h| tag_of(h)).collect();
    assert!(
        tags.len() >= hashes.len() - 4,
        "{label}: {} distinct tags",
        tags.len()
    );
}

#[test]
fn view_key_hash_spreads_aligned_offsets_and_ranges() {
    let n = 4096u64;
    let hash_all = |keys: Vec<BufferViewKey>| keys.iter().map(hash_key).collect::<Vec<_>>();
    let r32 = vk::Format::R32_UINT;
    assert_spreads(
        "256-aligned offsets",
        &hash_all((0..n).map(|i| buffer_key(r32, i * 256, 4096)).collect()),
    );
    assert_spreads(
        "64KiB-aligned offsets, whole size",
        &hash_all(
            (0..n)
                .map(|i| buffer_key(r32, i << 16, vk::WHOLE_SIZE))
                .collect(),
        ),
    );
    assert_spreads(
        "256-aligned ranges",
        &hash_all((1..=n).map(|i| buffer_key(r32, 0, i * 256)).collect()),
    );
    let images: Vec<u64> = (0..16u32)
        .flat_map(|mip| (0..256u32).map(move |layer| hash_key(&image_key(mip, layer))))
        .collect();
    assert_spreads("image mips x layers", &images);
}

#[test]
fn view_key_equality_covers_every_field() {
    let base = buffer_key(vk::Format::R32_UINT, 256, 4096);
    assert!(base == buffer_key(vk::Format::R32_UINT, 256, 4096));
    assert_eq!(
        hash_key(&base),
        hash_key(&buffer_key(vk::Format::R32_UINT, 256, 4096))
    );
    let variants = [
        buffer_key(vk::Format::R32_SFLOAT, 256, 4096),
        buffer_key(vk::Format::R32_UINT, 512, 4096),
        buffer_key(vk::Format::R32_UINT, 256, 8192),
        buffer_key(vk::Format::R32_UINT, 256, vk::WHOLE_SIZE),
    ];
    let cache = ViewCache::<BufferViewKey, u64>::new();
    cache
        .get_or_create(base, "buffer", || Ok(1), |_| panic!("no duplicate"))
        .expect("insert base");
    for (i, key) in variants.iter().enumerate() {
        assert!(*key != base, "variant {i} must differ from base");
        assert_eq!(cache.get_cached(key), None, "variant {i} must miss");
        let value = cache
            .get_or_create(
                *key,
                "buffer",
                || Ok(i as u64 + 2),
                |_| panic!("no duplicate"),
            )
            .expect("insert variant");
        assert_eq!(value, i as u64 + 2);
    }
    assert_eq!(cache.get_cached(&base), Some(1));
    for (i, key) in variants.iter().enumerate() {
        assert_eq!(cache.get_cached(key), Some(i as u64 + 2));
    }

    let image = image_key(3, 7);
    assert!(image == image_key(3, 7));
    assert!(image != image_key(3, 8));
    assert!(
        image
            != ImageViewKey {
                swizzle: [1, 0, 0, 0],
                ..image
            }
    );
    assert!(
        image
            != ImageViewKey {
                usage: vk::ImageUsageFlags::STORAGE,
                ..image
            }
    );
}

#[test]
fn view_cache_grows_and_keeps_every_entry() {
    const N: u64 = 10_000;
    let cache = ViewCache::<BufferViewKey, u64>::new();
    assert_eq!(cache.capacity(), 0);
    assert_eq!(
        cache.get_cached(&buffer_key(vk::Format::R32_UINT, 0, 4)),
        None
    );
    for i in 0..N {
        let key = buffer_key(vk::Format::R32_UINT, i * 256, 4096);
        let v = cache
            .get_or_create(key, "buffer", || Ok(i + 1), |_| panic!("no duplicate"))
            .expect("insert");
        assert_eq!(v, i + 1);
        let cap = cache.capacity();
        assert!(
            cap.is_power_of_two() && cap as u64 >= 2 * (i + 1),
            "cap {cap} at {i}"
        );
    }
    for i in 0..N {
        let key = buffer_key(vk::Format::R32_UINT, i * 256, 4096);
        assert_eq!(cache.get_cached(&key), Some(i + 1));
        let again = cache.get_or_create(key, "buffer", || panic!("cached"), |_| panic!("cached"));
        assert_eq!(again.expect("hit"), i + 1);
    }
    assert_eq!(
        cache.get_cached(&buffer_key(vk::Format::R32_UINT, N * 256, 4096)),
        None
    );

    let mut destroyed = Vec::new();
    cache.destroy_all(|v| destroyed.push(v));
    destroyed.sort_unstable();
    assert_eq!(destroyed, (1..=N).collect::<Vec<_>>());
    assert_eq!(
        cache.get_cached(&buffer_key(vk::Format::R32_UINT, 0, 4096)),
        None
    );
    let post = cache.get_or_create(
        buffer_key(vk::Format::R32_UINT, 0, 4096),
        "buffer",
        || Ok(0),
        |_| {},
    );
    assert!(matches!(post, Err(BackendError::InvalidHandle("buffer"))));
}

#[test]
fn view_cache_concurrent_create_and_lookup_agree() {
    const THREADS: usize = 8;
    const KEYS: usize = 4096;
    for round in 0..4u64 {
        let cache = ViewCache::<BufferViewKey, u64>::new();
        let keys: Vec<BufferViewKey> = (0..KEYS as u64)
            .map(|i| buffer_key(vk::Format::R32_UINT, i * 256, 4096 << (i % 3)))
            .collect();
        let canonical: Vec<AtomicU64> = (0..KEYS).map(|_| AtomicU64::new(0)).collect();
        let next_id = AtomicU64::new(1);
        let duplicates = Mutex::new(Vec::new());
        let barrier = Barrier::new(THREADS);
        let observe = |k: usize, v: u64| {
            if let Err(prev) =
                canonical[k].compare_exchange(0, v, Ordering::AcqRel, Ordering::Acquire)
            {
                assert_eq!(prev, v, "round {round}: key {k} observed two values");
            }
        };
        thread::scope(|s| {
            for tid in 0..THREADS {
                let (cache, keys, next_id, duplicates, barrier, observe) =
                    (&cache, &keys, &next_id, &duplicates, &barrier, &observe);
                s.spawn(move || {
                    barrier.wait();
                    for step in 0..KEYS {
                        let k = (step * 7 + tid * 509 + round as usize * 13) % KEYS;
                        let v = cache
                            .get_or_create(
                                keys[k],
                                "buffer",
                                || Ok(next_id.fetch_add(1, Ordering::Relaxed)),
                                |dup| duplicates.lock().unwrap().push(dup),
                            )
                            .expect("alive cache");
                        observe(k, v);
                        let probe = (k * 31 + 17) % KEYS;
                        if let Some(seen) = cache.get_cached(&keys[probe]) {
                            observe(probe, seen);
                        }
                    }
                });
            }
        });
        let created = next_id.load(Ordering::Relaxed) - 1;
        let duplicates = duplicates.into_inner().unwrap();
        assert_eq!(created as usize, KEYS + duplicates.len(), "round {round}");
        let winners: HashSet<u64> = canonical
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        assert_eq!(winners.len(), KEYS);
        assert!(duplicates.iter().all(|d| !winners.contains(d)));
        for (k, key) in keys.iter().enumerate() {
            assert_eq!(
                cache.get_cached(key),
                Some(canonical[k].load(Ordering::Relaxed))
            );
        }
        let mut destroyed = HashSet::new();
        cache.destroy_all(|v| assert!(destroyed.insert(v), "destroyed twice"));
        assert_eq!(destroyed, winners);
    }
}
