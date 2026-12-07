pub const DEFAULT_FRAME_LATENCY: u32 = 0;

const MAX_FRAME_LATENCY: u32 = 2;

fn legacy_sync_mode_latency(sync_mode: Option<&str>) -> Option<u32> {
    let mut legacy = None;
    for tok in sync_mode?.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if tok.eq_ignore_ascii_case("present0") {
            legacy = Some(0);
        } else if tok.eq_ignore_ascii_case("present1") {
            legacy = Some(1);
        } else if tok.eq_ignore_ascii_case("ring") {
            legacy = Some(2);
        }
    }
    legacy
}

pub fn requested_frame_latency(lat_env: Option<&str>, sync_mode: Option<&str>) -> u32 {
    lat_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u32>().ok())
        .map(|v| v.min(MAX_FRAME_LATENCY))
        .or(legacy_sync_mode_latency(sync_mode))
        .unwrap_or(DEFAULT_FRAME_LATENCY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_none_is_default() {
        assert_eq!(requested_frame_latency(None, None), DEFAULT_FRAME_LATENCY);
        assert_eq!(DEFAULT_FRAME_LATENCY, 0);
    }

    #[test]
    fn lat_env_values() {
        assert_eq!(requested_frame_latency(Some("0"), None), 0);
        assert_eq!(requested_frame_latency(Some("1"), None), 1);
        assert_eq!(requested_frame_latency(Some("2"), None), 2);
        assert_eq!(requested_frame_latency(Some("5"), None), 2);
        assert_eq!(requested_frame_latency(Some(" 1 "), None), 1);
    }

    #[test]
    fn lat_env_empty_or_invalid_is_default() {
        assert_eq!(requested_frame_latency(Some(""), None), DEFAULT_FRAME_LATENCY);
        assert_eq!(requested_frame_latency(Some("  "), None), DEFAULT_FRAME_LATENCY);
        assert_eq!(requested_frame_latency(Some("bogus"), None), DEFAULT_FRAME_LATENCY);
        assert_eq!(requested_frame_latency(Some("-1"), None), DEFAULT_FRAME_LATENCY);
    }

    #[test]
    fn sync_mode_aliases() {
        assert_eq!(requested_frame_latency(None, Some("present0")), 0);
        assert_eq!(requested_frame_latency(None, Some("present1")), 1);
        assert_eq!(requested_frame_latency(None, Some("ring")), 2);
    }

    #[test]
    fn sync_mode_case_insensitive() {
        assert_eq!(requested_frame_latency(None, Some("RING")), 2);
        assert_eq!(requested_frame_latency(None, Some("Present1")), 1);
        assert_eq!(requested_frame_latency(None, Some("PRESENT0")), 0);
    }

    #[test]
    fn sync_mode_comma_separated_mixes() {
        assert_eq!(requested_frame_latency(None, Some("backs,present1")), 1);
        assert_eq!(requested_frame_latency(None, Some("nolatesig,ring")), 2);
        assert_eq!(requested_frame_latency(None, Some(" backs , ring ,, ")), 2);
    }

    #[test]
    fn sync_mode_last_alias_wins() {
        assert_eq!(requested_frame_latency(None, Some("present0,present1")), 1);
        assert_eq!(requested_frame_latency(None, Some("ring,present0")), 0);
    }

    #[test]
    fn sync_mode_without_latency_alias_is_default() {
        assert_eq!(requested_frame_latency(None, Some("")), DEFAULT_FRAME_LATENCY);
        assert_eq!(requested_frame_latency(None, Some("backs,mapped,both")), DEFAULT_FRAME_LATENCY);
        assert_eq!(requested_frame_latency(None, Some("nolatesig")), DEFAULT_FRAME_LATENCY);
    }

    #[test]
    fn valid_lat_env_overrides_sync_mode() {
        assert_eq!(requested_frame_latency(Some("0"), Some("ring")), 0);
        assert_eq!(requested_frame_latency(Some("2"), Some("present0")), 2);
        assert_eq!(requested_frame_latency(Some("9"), Some("present1")), 2);
    }

    #[test]
    fn empty_or_invalid_lat_env_falls_back_to_sync_mode() {
        assert_eq!(requested_frame_latency(Some(""), Some("present1")), 1);
        assert_eq!(requested_frame_latency(Some("bad"), Some("ring")), 2);
        assert_eq!(requested_frame_latency(Some("  "), Some("present1")), 1);
    }
}
