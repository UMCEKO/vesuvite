use std::sync::{Arc, OnceLock};

use super::{
    GraphicsState, RECTANGLES, Shader, parse_spirv_local_size, record_warmed_stages,
    stages_already_warmed, warm_stage_keys,
};

fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Vec::new(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
    })
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn parse_spirv_local_size_finds_execution_mode() {
    let words = [
        0x0723_0203,
        0x0001_0500,
        0,
        10,
        0,
        (2u32 << 16) | 17,
        1,
        (6u32 << 16) | 16,
        4,
        17,
        8,
        8,
        1,
    ];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&words)), Some([8, 8, 1]));
}

#[test]
fn parse_spirv_local_size_rejects_invalid_or_missing() {
    assert_eq!(parse_spirv_local_size(&[]), None);
    let bad_magic = [0x1234_5678u32, 0, 0, 0, 0, (6u32 << 16) | 16, 4, 17, 8, 8, 1];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&bad_magic)), None);
    let no_local_size = [0x0723_0203u32, 0x0001_0500, 0, 10, 0, (2u32 << 16) | 17, 1];
    assert_eq!(parse_spirv_local_size(&words_to_bytes(&no_local_size)), None);
}

#[test]
fn warm_stage_keys_distinguish_rect_and_quad_depth_only_variants() {
    let vs1 = test_shader("vertex", "warm_key_vs_1");
    let vs2 = test_shader("vertex", "warm_key_vs_2");
    let ps1 = test_shader("pixel", "warm_key_ps_1");
    let ps2 = test_shader("pixel", "warm_key_ps_2");

    let mut rect_g = GraphicsState::default();
    rect_g.topology = RECTANGLES as u32;
    let (pre1, _) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &rect_g, false).unwrap();
    let (pre2, _) = warm_stage_keys(&[vs1.clone(), ps2.clone()], &rect_g, false).unwrap();
    assert_ne!(pre1, pre2);

    let g = GraphicsState::default();
    let (_, frag_q1) = warm_stage_keys(&[vs1.clone()], &g, true).unwrap();
    let (_, frag_q2) = warm_stage_keys(&[vs2.clone()], &g, true).unwrap();
    assert_ne!(frag_q1, frag_q2);

    let mut g_mask = GraphicsState::default();
    g_mask.sample_mask = 1;
    let (p_a, f_a) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &g, false).unwrap();
    let (p_b, f_b) = warm_stage_keys(&[vs1.clone(), ps1.clone()], &g_mask, false).unwrap();
    assert_eq!(p_a, p_b);
    assert_eq!(f_a, f_b);

    assert!(!stages_already_warmed(&p_a, &f_a));
    record_warmed_stages(Some(p_a.clone()), f_a.clone());
    assert!(stages_already_warmed(&p_b, &f_b));

    assert!(!stages_already_warmed(&pre1, &f_a));
    record_warmed_stages(None, f_a.clone());
    assert!(!stages_already_warmed(&pre1, &f_a));
}
