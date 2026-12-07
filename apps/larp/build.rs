//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        replacements_spirv();
    } else {
        replacements();
    }
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect"])
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = modified(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"));
    newest_include(&shaders, &mut include);
    let mut compiler: Option<PathBuf> = None;
    let mut failed: Vec<String> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let to = out.join(format!("{name}.dxil"));
        if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
            continue;
        }
        if let Err(e) = compile(compiler.get_or_insert_with(dxc), path, &to, profile) {
            failed.push(e);
        }
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}

fn find_linux_dxc() -> Option<PathBuf> {
    let candidate = if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        PathBuf::from(named)
    } else if Path::new("/usr/bin/dxc").is_file() {
        PathBuf::from("/usr/bin/dxc")
    } else {
        PathBuf::from("dxc")
    };
    Command::new(&candidate)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|_| candidate)
}

fn compile_spirv(dxc: &Path, from: &Path, to: &Path, profile: &str, include_dir: &Path) -> Result<(), String> {
    let part = to.with_extension("spv.part");
    let mut temp_src: Option<PathBuf> = None;
    let src_path = if let Ok(text) = std::fs::read_to_string(from)
        && text.contains("Tex.GetDimensions(Level, ret.x, Param);")
    {
        // Work around DXC SPIR-V crash on scalar `.x` out-param in Texture1D::GetDimensions.
        let fixed = text.replace("Tex.GetDimensions(Level, ret.x, Param);", "Tex.GetDimensions(Level, ret, Param);");
        let tmp = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"))
            .join(from.file_name().expect("shader filename"));
        std::fs::write(&tmp, fixed).map_err(|e| format!("{}: {e}", tmp.display()))?;
        temp_src = Some(tmp.clone());
        tmp
    } else {
        from.to_path_buf()
    };
    let run_dxc = |unknown_fmt: bool| {
        let mut cmd = Command::new(dxc);
        cmd.args([
            "-nologo",
            "-T",
            profile,
            "-E",
            "main",
            "-HV",
            "2021",
            "-O3",
            "-spirv",
            "-fspv-target-env=vulkan1.3",
            "-fvk-use-dx-layout",
            "-fvk-bind-resource-heap",
            "0",
            "0",
            "-fvk-bind-sampler-heap",
            "4",
            "0",
            "-fvk-b-shift",
            "100",
            "0",
            "-fvk-s-shift",
            "200",
            "0",
            "-fvk-t-shift",
            "0",
            "1",
            "-fvk-u-shift",
            "300",
            "1",
        ]);
        if unknown_fmt {
            cmd.arg("-fspv-use-unknown-image-format");
        }
        if profile.starts_with("ps_") {
            cmd.arg("-fvk-use-dx-position-w");
        } else if profile.starts_with("vs_") {
            cmd.args(["-fvk-support-nonzero-base-vertex", "-fvk-support-nonzero-base-instance"]);
        }
        cmd.arg("-I")
            .arg(include_dir)
            .arg(&src_path)
            .arg("-Fo")
            .arg(&part)
            .output()
            .map_err(|e| format!("dxc ({}) did not start: {e}", dxc.display()))
    };
    let mut run = run_dxc(true);
    // Vulkan forbids Unknown image format on OpImageTexelPointer (image atomics); retry with explicit format.
    if let Ok(ref out) = run
        && !out.status.success()
        && String::from_utf8_lossy(&out.stderr).contains("OpImageTexelPointer-04658")
    {
        run = run_dxc(false);
    }
    if let Some(tmp) = temp_src {
        let _ = std::fs::remove_file(tmp);
    }
    let run = run?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn replacements_spirv() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace-spv");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let Some(compiler) = find_linux_dxc() else {
        println!("cargo:warning=dxc not found; skipping Linux SPIR-V replacement shader build");
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = modified(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"));
    newest_include(&shaders, &mut include);
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<(PathBuf, PathBuf, &'static str)> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let to = out.join(format!("{name}.spv"));
        if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
            continue;
        }
        jobs.push((path.clone(), to, profile));
    }
    if !jobs.is_empty() {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let errs = std::sync::Mutex::new(Vec::<String>::new());
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((from, to, prof)) = jobs.get(i) else { break };
                    if let Err(e) = compile_spirv(&compiler, from, to, prof, &sources) {
                        errs.lock().unwrap().push(e);
                    }
                });
            }
        });
        failed.extend(errs.into_inner().unwrap());
    }
    assert!(failed.is_empty(), "SPIR-V replacement shaders:\n{}", failed.join("\n"));
}
