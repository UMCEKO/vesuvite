#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(crate) static LINUX_DRIVER_NS: AtomicU64 = AtomicU64::new(0);

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
#[cfg(windows)]
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(store(), name, kind, create, cached_blob)
}

#[cfg(windows)]
pub(super) fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    if WARMING.get().0 && kind != "compute" && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    let driver = created.elapsed();
                    COUNTS.with_blob[kind].add(driver);
                    note_in_play(true, driver);
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    let driver = created.elapsed();
    COUNTS.without[kind].add(driver);
    note_in_play(false, driver);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let Some(store) = store else { return Ok(pso) };
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(&pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => keep(store, name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

#[cfg(target_os = "linux")]
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> larp_gpu_abi::BackendResult<larp_gpu_abi::PipelineId>,
) -> larp_gpu_abi::BackendResult<larp_gpu_abi::PipelineId> {
    if WARMING.get().0 && linux_on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(larp_gpu_abi::BackendError::Other("passed over".into()));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let t0 = Instant::now();
    let (pso, driver_ns) = {
        let _call = call("make", name);
        let created = create();
        let driver_ns = t0.elapsed().as_nanos() as u64;
        match created {
            Ok(pso) => (pso, driver_ns),
            Err(e) => {
                if super::vk_cache::linux_probing() && e.is_compile_required() {
                    WARMING.set((WARMING.get().0, true));
                }
                return Err(e);
            }
        }
    };
    if super::vk_cache::linux_probing() {
        return Ok(pso);
    }
    LINUX_DRIVER_NS.fetch_add(driver_ns, Relaxed);
    let elapsed = began.elapsed();
    if elapsed.as_secs() >= 5 {
        tracing::info!(ms = elapsed.as_millis() as u64, shader = %label_now(), "pipeline blobs: slow compile");
    }
    COUNTS.without[kind].add(elapsed);
    note_in_play(false, elapsed);
    MADE.fetch_add(1, Relaxed);
    save_soon();
    crate::host::trail(|| {
        format!("pipeline blobs: made {} in {:.1} ms", label_now(), elapsed.as_secs_f64() * 1e3)
    });
    Ok(pso)
}

#[cfg(windows)]
pub(super) fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    let size = unsafe { blob.GetBufferSize() };
    if size == 0 {
        return Ok(Arc::from([]));
    }
    // SAFETY: the nonempty blob owns these bytes until it is released.
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), size) };
    Ok(Arc::from(bytes))
}
