use super::map_upscaler_mode;

#[test]
fn map_upscaler_mode_handles_series_s_fallback_and_pc_upscaler() {
    // Without a PC upscaler answering, Series S native mode 7 falls back to TAA2 (6).
    assert_eq!(map_upscaler_mode(7, 0x40, false), 6);
    assert_eq!(map_upscaler_mode(7, 0x00, false), 6);
    assert_eq!(map_upscaler_mode(6, 0x40, false), 6);

    // With a ready PC upscaler answering, mode 6 with cap bit 0x40 maps to 7,
    // mode 6 without cap bit stays 6, and native mode 7 stays 7.
    assert_eq!(map_upscaler_mode(6, 0x40, true), 7);
    assert_eq!(map_upscaler_mode(6, 0x00, true), 6);
    assert_eq!(map_upscaler_mode(7, 0x40, true), 7);

    // Unrelated modes remain unchanged in both directions.
    for mode in [0, 1, 5, 8] {
        assert_eq!(map_upscaler_mode(mode, 0x40, false), mode);
        assert_eq!(map_upscaler_mode(mode, 0x40, true), mode);
    }
}
