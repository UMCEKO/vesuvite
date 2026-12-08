use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use ash::vk::Handle;

use super::*;

const FORMATS: [vk::Format; 4] = [
    vk::Format::R32_UINT,
    vk::Format::R32G32B32A32_SFLOAT,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R8G8B8A8_UNORM,
];
const RANGES: [u64; 3] = [4096, 64 << 10, vk::WHOLE_SIZE];

fn aligned_buffer_keys(n: usize) -> Vec<BufferViewKey> {
    (0..n)
        .map(|i| BufferViewKey {
            format: FORMATS[i % FORMATS.len()].as_raw(),
            offset: (i as u64) * 256,
            range: RANGES[(i / FORMATS.len()) % RANGES.len()],
        })
        .collect()
}

fn image_keys(n: usize) -> Vec<ImageViewKey> {
    (0..n)
        .map(|i| ImageViewKey {
            view_type: vk::ImageViewType::TYPE_2D.as_raw(),
            format: FORMATS[i % FORMATS.len()].as_raw(),
            aspect: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip: (i / 4 % 12) as u32,
            mip_count: 1,
            base_layer: (i / 48) as u32,
            layer_count: 1,
            slice_offset: 0,
            slice_count: 0,
            swizzle: [0; 4],
            usage: vk::ImageUsageFlags::SAMPLED,
        })
        .collect()
}

const OPS_PER_THREAD: usize = 2_000_000;

fn bench_cache<K, V>(label: &str, threads: usize, keys: Vec<K>, value: impl Fn(usize) -> V)
where
    K: Copy + Eq + std::hash::Hash + Send + Sync,
    V: Copy + Send + Sync,
{
    let cache = ViewCache::<K, V>::new();
    for (i, key) in keys.iter().enumerate() {
        cache
            .get_or_create(*key, "bench", || Ok(value(i)), |_| {})
            .expect("populate");
    }
    let n = keys.len();
    let barrier = Barrier::new(threads);
    let worst = thread::scope(|s| {
        let joins: Vec<_> = (0..threads)
            .map(|tid| {
                let (cache, keys, barrier) = (&cache, &keys, &barrier);
                s.spawn(move || {
                    barrier.wait();
                    let start = Instant::now();
                    for i in 0..OPS_PER_THREAD {
                        let key = &keys[(i.wrapping_mul(7919) + tid * 31) % n];
                        black_box(cache.get_cached(black_box(key)));
                    }
                    start.elapsed().as_secs_f64()
                })
            })
            .collect();
        joins
            .into_iter()
            .map(|j| j.join().expect("bench thread"))
            .fold(0.0f64, f64::max)
    });
    let ns = worst * 1e9 / OPS_PER_THREAD as f64;
    println!("view_cache {label:<6} threads={threads} entries={n:<6} {ns:>8.2} ns/op");
}

#[test]
#[ignore = "microbench: cargo test --release -p larp-gpu-vk --lib -- --ignored --nocapture view_cache_microbench"]
fn view_cache_microbench() {
    for &threads in &[1usize, 8] {
        for &n in &[16usize, 1024, 65536] {
            bench_cache("buffer", threads, aligned_buffer_keys(n), |i| {
                vk::BufferView::from_raw(i as u64 + 1)
            });
        }
        bench_cache("image", threads, image_keys(1024), |i| {
            vk::ImageView::from_raw(i as u64 + 1)
        });
    }
}
