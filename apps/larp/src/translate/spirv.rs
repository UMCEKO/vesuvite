use super::*;

pub(super) fn translate_spirv_container(
    bytes: &[u8],
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &Checks,
) {
    t.programs += 1;
    let shader = match emit_spirv::translate_spirv(bytes) {
        Ok(s) => s,
        Err(ShaderError::Unsupported { offset, what }) => {
            t.fail(format!("spirv: {what}"), || format!("{} at {offset:#x}", example()));
            return;
        }
        Err(e) => {
            t.fail(format!("spirv: {e}"), example);
            return;
        }
    };
    let label = || format!("{} {:?}", example(), shader.stage);
    t.translated += 1;
    *counter(t, shader.stage, 0) += 1;
    *counter(t, shader.stage, 1) += 1;
    if let Err(e) = emit_spirv::validate_spirv(&shader.spirv) {
        t.fail(format!("spirv structural: {e}"), label);
        return;
    }
    if t.list
        && let Ok(dir) = std::env::var("LARP_EMIT_DUMP")
    {
        let name: String = label()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let _ = std::fs::write(
            format!("{dir}/{}.spv", &name[name.len().saturating_sub(100)..]),
            shader.spirv_bytes(),
        );
    }
    let Some(bin) = checks.spirv_val.as_deref() else {
        if t.list {
            t.lines.push(format!("{}  emitted ({} words)", label(), shader.spirv.len()));
        }
        return;
    };
    match run_spirv_val(bin, shader.spirv_bytes()) {
        Ok(()) => {
            *counter(t, shader.stage, 2) += 1;
            if t.list {
                t.lines.push(format!("{}  validated", label()));
            }
        }
        Err(text) => {
            let first = text
                .lines()
                .find(|l| l.contains("error"))
                .unwrap_or(text.lines().next().unwrap_or("spirv-val failed"))
                .trim()
                .to_owned();
            if let Ok(dir) = std::env::var("LARP_EMIT_DUMP") {
                let n = t
                    .failed
                    .get(&format!("spirv-val: {first}"))
                    .map_or(0, |f| f.0);
                if n < 3 {
                    let name = format!(
                        "{dir}/{}_{n}",
                        first
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .take(40)
                            .collect::<String>()
                    );
                    let _ = std::fs::write(format!("{name}.spv"), shader.spirv_bytes());
                    let _ = std::fs::write(format!("{name}.txt"), format!("{}\n{text}", label()));
                }
            }
            t.fail(format!("spirv-val: {first}"), label);
        }
    }
}

fn run_spirv_val(bin: &Path, spv_bytes: &[u8]) -> std::result::Result<(), String> {
    let mut child = Command::new(bin)
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(spv_bytes);
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("spirv-val wait failed: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.trim().is_empty() {
            Err(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(stderr.into_owned())
        }
    }
}
