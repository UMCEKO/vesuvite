use super::{LAYER_KEYS, SETTINGS, file, layer_value_in};

#[test]
fn a_layer_key_is_read_as_written_whatever_its_section() {
    let text = "[picture]\nresolution = default\n\n[layer]\npipeline_cache_dir = D:\\larp cache\\pipelines ; mine\n";
    assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some(r"D:\larp cache\pipelines"));
}

#[test]
fn the_last_line_of_a_layer_key_counts_and_a_missing_key_is_none() {
    let text = "pipeline_cache_dir = D:\\a\npipeline_cache_dir = default\n";
    assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some("default"));
    assert_eq!(layer_value_in("[picture]\n", "pipeline_cache_dir"), None);
}

#[test]
fn layer_keys_are_no_menu_options_and_the_default_file_has_each() {
    let text = file::default_text();
    for key in LAYER_KEYS {
        assert!(SETTINGS.iter().all(|s| s.key != *key), "{key} is also an option");
        assert_eq!(layer_value_in(&text, key).as_deref(), Some("default"), "{key}");
    }
}
