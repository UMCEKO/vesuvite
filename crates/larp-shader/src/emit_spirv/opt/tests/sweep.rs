use super::*;

    #[test]
    #[ignore]
    fn sweep_wave17_all_cs_and_diverse() {
        use crate::dxbc::Container;
        use crate::emit::by_hash;
        use crate::emit_spirv::translate_spirv;
        use crate::native::HwStage;
        use std::io::Write;
        use std::process::{Command, Stdio};

        crate::emit::set_host_max_wave(32);
        let data = std::fs::read("/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin")
            .expect("read created-shaders.bin");
        let targets: [u64; 6] = [
            0x39f0e9aeb156a61c,
            0x12277d3fe5b09f57,
            0x01cceb8d45b52bf8,
            0x1c02f8131c508c75,
            0xd2c52fcd936985b4,
            0xc3cb00c582d26394,
        ];
        let val_14 = |bytes: &[u8]| -> Result<(), String> {
            let mut child = Command::new("/usr/bin/spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            if out.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&out.stderr).into_owned())
            }
        };

        let do_full = std::env::var_os("SWEEP_FULL").is_some_and(|v| v == "1");
        let dump_top = std::env::var_os("DUMP_TOP_DIR").map(std::path::PathBuf::from);
        let mut stage_counts = [0usize; 4];
        let mut diverse_ok = 0usize;
        let mut diverse_fail = 0usize;
        let mut cs_sizes: Vec<(usize, u64, Vec<u8>)> = Vec::new();
        let mut cs_over_1mb = 0usize;
        let mut cs_total_bytes = 0usize;
        let mut off = 8usize;

        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + len > data.len() {
                break;
            }
            let slice = &data[off..off + len];
            off += len;
            let Ok(c) = Container::parse(slice) else {
                continue;
            };
            let h = u64::from_le_bytes(slice[4..12].try_into().unwrap());
            let hash_alt = by_hash::hash(&c);
            if let Some(&m) = targets.iter().find(|&&t| t == h || t == hash_alt) {
                let t0 = std::time::Instant::now();
                let sh = translate_spirv(slice).expect("translate target cs");
                let dt = t0.elapsed();
                let labels = count_op(&sh.spirv, op::LABEL);
                let merges = count_op(&sh.spirv, op::SELECTION_MERGE);
                let b3 = blake3::hash(sh.spirv_bytes());
                val_14(sh.spirv_bytes()).unwrap_or_else(|e| panic!("spirv-val {m:016x}: {e}"));
                eprintln!(
                    "TARGET {m:016x}: words={} bytes={} labels={} merges={} dt={:?} blake3={}",
                    sh.spirv.len(),
                    sh.spirv_bytes().len(),
                    labels,
                    merges,
                    dt,
                    &b3.to_hex()[..16],
                );
            }
            if !do_full {
                continue;
            }
            let Ok(native) = crate::emit::translated_program(&c) else {
                continue;
            };
            if native.stage == HwStage::Cs {
                if let Ok(sh) = translate_spirv(slice) {
                    let sz = sh.spirv_bytes().len();
                    cs_total_bytes += sz;
                    if sz > 1024 * 1024 {
                        cs_over_1mb += 1;
                    }
                    if stage_counts[3] < 150 {
                        stage_counts[3] += 1;
                        match val_14(sh.spirv_bytes()) {
                            Ok(()) => diverse_ok += 1,
                            Err(e) => {
                                diverse_fail += 1;
                                if diverse_fail <= 5 {
                                    eprintln!("VAL FAIL CS {hash_alt:016x}: {e}");
                                }
                            }
                        }
                    }
                    if cs_sizes.len() < 20 || sz > cs_sizes.last().unwrap().0 {
                        cs_sizes.push((sz, hash_alt, sh.spirv_bytes().to_vec()));
                        cs_sizes.sort_by(|a, b| b.0.cmp(&a.0));
                        cs_sizes.truncate(20);
                    }
                }
            } else {
                let si = match native.stage {
                    HwStage::Vs => 0,
                    HwStage::Ps => 1,
                    HwStage::Ms => 2,
                    _ => continue,
                };
                if stage_counts[si] < 150 {
                    if let Ok(sh) = translate_spirv(slice) {
                        stage_counts[si] += 1;
                        match val_14(sh.spirv_bytes()) {
                            Ok(()) => diverse_ok += 1,
                            Err(e) => {
                                diverse_fail += 1;
                                if diverse_fail <= 5 {
                                    eprintln!("VAL FAIL {:?} {hash_alt:016x}: {e}", native.stage);
                                }
                            }
                        }
                    }
                }
            }
        }
        if do_full {
            let mut top_val_fail = 0usize;
            if let Some(dir) = &dump_top {
                let _ = std::fs::create_dir_all(dir);
            }
            for (idx, (sz, h, bytes)) in cs_sizes.iter().enumerate() {
                if let Err(e) = val_14(bytes) {
                    top_val_fail += 1;
                    eprintln!("TOP20 VAL FAIL #{idx} {h:016x} ({sz} B): {e}");
                }
                if let Some(dir) = &dump_top
                    && idx < 10
                {
                    let _ = std::fs::write(dir.join(format!("top{idx}_{h:016x}.spv")), bytes);
                }
                if idx < 10 {
                    eprintln!("TOP{idx}: {h:016x} bytes={sz} ({:.2} MB)", *sz as f64 / 1048576.0);
                }
            }
            eprintln!(
                "WAVE17 FULL: cs_over_1mb={cs_over_1mb} cs_total_mb={:.1} diverse_ok={diverse_ok} diverse_fail={diverse_fail} top20_fail={top_val_fail}",
                cs_total_bytes as f64 / 1048576.0,
            );
            assert_eq!(diverse_fail, 0);
            assert_eq!(top_val_fail, 0);
        }
    }
