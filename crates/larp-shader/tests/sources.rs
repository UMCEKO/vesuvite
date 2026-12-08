//! `larp_shader::sources` and `larp_shader::SWITCHES` key every kept translation; kept here, not in `src/`, so this test is not part of that key.

use std::path::{Path, PathBuf};

// What a file of data entries begins with (`emit/by_hash/`, `emit/sites/table.rs`).
const DATA_ENTRIES: &str = "// The entries of ";

// Switches read in `src/` that only reach host checks and tests, never a translation.
const NOT_TRANSLATION_SWITCHES: &[&str] = &[
    "LARP_D3D12_DEBUG",
    "LARP_DXIL",
    "LARP_TEST_GBV",
    "LARP_WARP",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn sources_by_name() -> Vec<(String, String)> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    files
        .iter()
        .map(|path| {
            let name = path
                .strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            (name, std::fs::read_to_string(path).unwrap())
        })
        .collect()
}

fn is_data(name: &str, text: &str) -> bool {
    text.starts_with(DATA_ENTRIES) || name.starts_with("emit/sites/table/")
}

#[test]
fn sources_holds_every_source_but_the_data_entries_once() {
    let sources = larp_shader::sources();
    let mut code = 0;
    let mut missing = Vec::new();
    for (name, text) in sources_by_name() {
        let listed = sources.iter().any(|s| *s == text);
        if is_data(&name, &text) {
            assert!(
                name.starts_with("emit/by_hash/")
                    || name == "emit/sites/table.rs"
                    || name.starts_with("emit/sites/table/"),
                "{name}: data entries outside `emit/by_hash/` and `emit/sites/table`"
            );
            assert!(
                !listed,
                "{name}: data entries are not the translator's sources"
            );
        } else {
            code += 1;
            if !listed {
                missing.push(name);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "sources not in `larp_shader::sources`: {missing:?}"
    );
    assert_eq!(
        code,
        sources.len(),
        "`larp_shader::sources` holds an entry twice"
    );
}

#[test]
fn every_switch_read_is_a_known_switch() {
    let mut read = Vec::new();
    let mut unknown = Vec::new();
    for (name, text) in sources_by_name() {
        for call in ["env::var(\"", "env::var_os(\""] {
            for (at, _) in text.match_indices(call) {
                let rest = &text[at + call.len()..];
                let switch = &rest[..rest.find('"').unwrap()];
                if !switch.starts_with("LARP_") {
                    continue;
                }
                read.push(switch.to_string());
                if !larp_shader::SWITCHES.contains(&switch)
                    && !NOT_TRANSLATION_SWITCHES.contains(&switch)
                {
                    unknown.push(format!("{name}: {switch}"));
                }
            }
        }
    }
    assert!(
        larp_shader::SWITCHES
            .iter()
            .all(|s| read.iter().any(|r| r == s)),
        "a switch in `larp_shader::SWITCHES` is never read: read {read:?}"
    );
    assert!(
        unknown.is_empty(),
        "switches read but not in `larp_shader::SWITCHES` (or the allowlist): {unknown:?}"
    );
}
