//! A multi-CCD host split between the title and the layer's background
//! workers (native Linux; the placement module's text).
//!
//! A CCD here is one L3 cache domain, taken within the process's
//! processors. The host is split where one of them holds at least
//! [`MIN_TITLE_PROCESSORS`] processors of the fastest class, for the title,
//! and another at least [`MIN_BACKGROUND_PROCESSORS`]: two CCDs of six cores
//! (twelve processors) on a 5900X, 7900X or 9900X, two of eight (sixteen) on
//! a 5950X, 7950X or 9950X and their X3D parts. A host of one L3 domain is
//! not split, and neither is one of four-core CCXs (eight processors each:
//! a 3700X or 3950X), whose title would get four cores. Linux numbers each
//! core's second hardware thread after every core's first, so a domain's
//! processors need not be one run: a 7900X's first CCD is processors 0-5
//! and 12-17, as its `cpu*/cache/index3/shared_cpu_list` says (the host's
//! description of its caches reads that file).
//!
//! The title keeps one domain ([`split`]): the one with the largest cache
//! (an X3D part's cache CCD), then the most processors of the fastest
//! class, then the lowest-numbered (CCD0). The layer's background workers
//! take every other processor of the process. A host of more than 64
//! processors is not split: its description names processors 0 to 63 only.
//! `LARP_CCD_SPLIT=0` keeps the host unsplit.

use std::cmp::Reverse;

use super::listed;

/// Processors of the fastest class the title's L3 domain must hold, within
/// the process's.
pub(super) const MIN_TITLE_PROCESSORS: u32 = 12;

/// Processors another L3 domain must hold, within the process's, for the
/// background workers.
pub(super) const MIN_BACKGROUND_PROCESSORS: u32 = 8;

/// Where a split host's threads go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Split {
    /// The title's threads and the layer's frame threads: the title's
    /// domain's processors of the fastest class.
    pub(super) title: u64,
    /// The layer's background workers: the process's processors outside the
    /// title's domain.
    pub(super) background: u64,
}

/// The split of `allowed`, the process's processors, under `caches`
/// (each L3 cache's size and processors) given `fast`, the processors of
/// the host's fastest class. `None` where no L3 domain holds
/// [`MIN_TITLE_PROCESSORS`] of `allowed` and `fast`, or no other holds
/// [`MIN_BACKGROUND_PROCESSORS`] of `allowed`.
pub(super) fn split(caches: &[(u64, u64)], fast: u64, allowed: u64) -> Option<Split> {
    // (size, processors) of each distinct domain within `allowed`.
    let mut domains: Vec<(u64, u64)> = Vec::new();
    for &(size, mask) in caches {
        let mask = mask & allowed;
        if mask == 0 {
            continue;
        }
        match domains.iter_mut().find(|domain| domain.1 == mask) {
            Some(domain) => domain.0 = domain.0.max(size),
            None => domains.push((size, mask)),
        }
    }
    let &(_, title) = domains
        .iter()
        .filter(|domain| (domain.1 & fast).count_ones() >= MIN_TITLE_PROCESSORS)
        .max_by_key(|domain| {
            (
                domain.0,
                (domain.1 & fast).count_ones(),
                Reverse(domain.1.trailing_zeros()),
            )
        })?;
    if !domains
        .iter()
        .any(|domain| domain.1 != title && domain.1.count_ones() >= MIN_BACKGROUND_PROCESSORS)
    {
        return None;
    }
    Some(Split {
        title: title & fast,
        background: allowed & !title,
    })
}

/// Whether a host of `online` processors (`sysconf`'s count, -1 where it
/// would not say) is described whole by masks of processors 0 to 63.
pub(super) fn described_whole(online: i64) -> bool {
    (1..=64).contains(&online)
}

/// Whether `LARP_CCD_SPLIT`, given its value where set, leaves the split
/// on: `0`, `off`, `false` and `no` turn it off.
pub(super) fn wanted(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// The title's processors on a split host, having given the rest to the
/// layer's background workers (`larp_gpu::ccd`); `None` where the host is
/// not split.
pub(super) fn chosen(caches: &[(u64, u64)], fast: u64, allowed: u64) -> Option<u64> {
    // SAFETY: a plain query.
    let online = i64::from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) });
    if !described_whole(online) {
        tracing::info!(
            online,
            "thread placement: the host has more processors than its description names; not split between CCDs"
        );
        return None;
    }
    let split = split(caches, fast, allowed)?;
    if !wanted(std::env::var("LARP_CCD_SPLIT").ok().as_deref()) {
        tracing::info!(
            title = listed(split.title),
            background = listed(split.background),
            "thread placement: LARP_CCD_SPLIT=0; the process spans several CCDs but is not split between them"
        );
        return None;
    }
    larp_gpu::ccd::set_split(split.background, allowed);
    tracing::info!(
        title = listed(split.title),
        background = listed(split.background),
        "thread placement: the process spans several CCDs; the title's threads and the layer's frame threads are \
         bound to one CCD as each starts, and the layer's background workers (pipeline compiles, refreshes, \
         storage) to the rest; pipeline compiles take every processor while the title is held at its menu; \
         LARP_CCD_SPLIT=0 turns this off"
    );
    Some(split.title)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// A Linux processor list ("0-5,12-17") as a mask.
    fn cpus(list: &str) -> u64 {
        list.split(',')
            .map(|part| match part.split_once('-') {
                Some((first, last)) => {
                    (first.parse::<u32>().unwrap(), last.parse::<u32>().unwrap())
                }
                None => (part.parse().unwrap(), part.parse().unwrap()),
            })
            .fold(0, |all, (first, last)| {
                (first..=last).fold(all, |all, cpu| all | 1 << cpu)
            })
    }

    fn split_into(title: u64, background: u64) -> Option<Split> {
        Some(Split { title, background })
    }

    #[test]
    fn the_processor_lists_parse_as_masks() {
        assert_eq!(cpus("0-5,12-17"), 0x3_f03f);
        assert_eq!(cpus("7"), 0x80);
        assert_eq!(cpus("0-63"), u64::MAX);
    }

    #[test]
    fn a_7900x_splits_its_two_twelve_processor_ccds() {
        let (ccd0, ccd1) = (cpus("0-5,12-17"), cpus("6-11,18-23"));
        let all = cpus("0-23");
        let caches = [(32 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(split(&caches, all, all), split_into(ccd0, ccd1));
    }

    #[test]
    fn a_ccd_listed_once_per_processor_is_one_domain() {
        let (ccd0, ccd1) = (cpus("0-5,12-17"), cpus("6-11,18-23"));
        let all = cpus("0-23");
        let caches: Vec<(u64, u64)> = (0..24)
            .map(|cpu| (32 * MIB, if ccd0 >> cpu & 1 == 1 { ccd0 } else { ccd1 }))
            .collect();
        assert_eq!(split(&caches, all, all), split_into(ccd0, ccd1));
    }

    #[test]
    fn a_7950x_splits_its_two_sixteen_processor_ccds() {
        let (ccd0, ccd1) = (cpus("0-7,16-23"), cpus("8-15,24-31"));
        let all = cpus("0-31");
        let caches = [(32 * MIB, ccd1), (32 * MIB, ccd0)];
        assert_eq!(split(&caches, all, all), split_into(ccd0, ccd1));
    }

    #[test]
    fn contiguous_numbering_splits_the_same_way() {
        let (ccd0, ccd1) = (cpus("0-11"), cpus("12-23"));
        let all = ccd0 | ccd1;
        let caches = [(32 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(split(&caches, all, all), split_into(ccd0, ccd1));
    }

    #[test]
    fn an_x3d_part_keeps_its_cache_ccd_for_the_title_wherever_it_is() {
        let (ccd0, ccd1) = (cpus("0-7,16-23"), cpus("8-15,24-31"));
        let all = ccd0 | ccd1;
        let cache_second = [(32 * MIB, ccd0), (96 * MIB, ccd1)];
        assert_eq!(split(&cache_second, all, all), split_into(ccd1, ccd0));
        let cache_first = [(96 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(split(&cache_first, all, all), split_into(ccd0, ccd1));
    }

    #[test]
    fn a_single_ccd_is_not_split() {
        // Eight cores, two processors each: a 7700X or 9800X3D.
        let all = cpus("0-15");
        assert_eq!(split(&[(32 * MIB, all)], all, all), None);
        assert_eq!(split(&[(96 * MIB, all)], all, all), None);
    }

    #[test]
    fn four_core_ccxs_are_not_split() {
        // A 3700X: two CCXs of four cores.
        let (ccx0, ccx1) = (cpus("0-3,8-11"), cpus("4-7,12-15"));
        let all = ccx0 | ccx1;
        assert_eq!(split(&[(16 * MIB, ccx0), (16 * MIB, ccx1)], all, all), None);
        // A 3950X: four of them.
        let ccxs = [
            cpus("0-3,16-19"),
            cpus("4-7,20-23"),
            cpus("8-11,24-27"),
            cpus("12-15,28-31"),
        ];
        let all = cpus("0-31");
        let caches = ccxs.map(|ccx| (16 * MIB, ccx));
        assert_eq!(split(&caches, all, all), None);
    }

    #[test]
    fn ccds_of_six_processors_are_not_split() {
        let (ccd0, ccd1) = (cpus("0-2,6-8"), cpus("3-5,9-11"));
        let all = ccd0 | ccd1;
        assert_eq!(split(&[(16 * MIB, ccd0), (16 * MIB, ccd1)], all, all), None);
    }

    #[test]
    fn a_title_ccd_needs_another_of_eight_for_the_workers() {
        let (ccd0, ccd1) = (cpus("0-15"), cpus("16-19"));
        let all = ccd0 | ccd1;
        assert_eq!(split(&[(32 * MIB, ccd0), (32 * MIB, ccd1)], all, all), None);
        let ccd1 = cpus("16-23");
        let all = ccd0 | ccd1;
        assert_eq!(
            split(&[(32 * MIB, ccd0), (32 * MIB, ccd1)], all, all),
            split_into(ccd0, ccd1)
        );
    }

    #[test]
    fn a_hybrid_part_under_one_l3_is_not_split() {
        // Eight performance cores (two processors each), sixteen efficiency cores.
        let performance = cpus("0-15");
        let all = cpus("0-31");
        assert_eq!(split(&[(36 * MIB, all)], performance, all), None);
    }

    #[test]
    fn a_hybrid_part_with_a_fast_domain_gives_the_title_its_fast_processors() {
        let (fast, slow) = (cpus("0-11"), cpus("12-27"));
        let all = fast | slow;
        let caches = [(16 * MIB, fast), (8 * MIB, slow)];
        assert_eq!(split(&caches, fast, all), split_into(fast, slow));
        // Eight fast processors are too few for the title.
        let (fast, slow) = (cpus("0-7"), cpus("8-23"));
        let all = fast | slow;
        assert_eq!(split(&[(16 * MIB, fast), (8 * MIB, slow)], fast, all), None);
    }

    #[test]
    fn no_domain_with_enough_fast_processors_is_not_split() {
        let (ccd0, ccd1) = (cpus("0-15"), cpus("16-31"));
        let all = ccd0 | ccd1;
        let caches = [(32 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(split(&caches, cpus("0-7"), all), None);
    }

    #[test]
    fn a_process_confined_to_one_ccd_is_not_split() {
        let (ccd0, ccd1) = (cpus("0-5,12-17"), cpus("6-11,18-23"));
        let caches = [(32 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(split(&caches, ccd0 | ccd1, ccd0), None);
        assert_eq!(split(&caches, ccd0 | ccd1, cpus("0-3,6-9")), None);
    }

    #[test]
    fn the_split_stays_within_the_process() {
        let (ccd0, ccd1) = (cpus("0-7,16-23"), cpus("8-15,24-31"));
        let allowed = cpus("0-7,16-23,8-15");
        let caches = [(32 * MIB, ccd0), (32 * MIB, ccd1)];
        assert_eq!(
            split(&caches, ccd0 | ccd1, allowed),
            split_into(ccd0, cpus("8-15"))
        );
    }

    #[test]
    fn several_ccds_give_the_title_the_largest_and_the_rest_to_the_workers() {
        let ccds = [cpus("0-15"), cpus("16-31"), cpus("32-47"), cpus("48-63")];
        let all = u64::MAX;
        let caches = [
            (32 * MIB, ccds[0]),
            (32 * MIB, ccds[1]),
            (96 * MIB, ccds[2]),
            (32 * MIB, ccds[3]),
        ];
        assert_eq!(
            split(&caches, all, all),
            split_into(ccds[2], ccds[0] | ccds[1] | ccds[3])
        );
    }

    #[test]
    fn no_cache_description_is_not_split() {
        assert_eq!(split(&[], u64::MAX, cpus("0-23")), None);
    }

    #[test]
    fn hosts_past_64_processors_are_not_split() {
        assert!(described_whole(24));
        assert!(described_whole(64));
        assert!(!described_whole(65));
        assert!(!described_whole(128));
        assert!(!described_whole(-1));
        assert!(!described_whole(0));
    }

    #[test]
    fn this_hosts_own_description_splits_within_its_processors() {
        use crate::modules::files::host;
        use std::ffi::c_void;
        let process =
            host!("kernel32.dll", "GetCurrentProcess": extern "win64" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "win64" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        assert_ne!(get(process, &mut allowed, &mut system), 0);
        let allowed = allowed as u64;
        let (fast, caches) = super::super::fast_and_caches().expect("the host describes its cores");
        let split = split(&caches, fast, allowed);
        eprintln!(
            "host: processors {}, fast {}, L3 {:?}; split {:?}",
            listed(allowed),
            listed(fast),
            caches
                .iter()
                .map(|&(size, mask)| (size / MIB, listed(mask)))
                .collect::<Vec<_>>(),
            split.map(|split| (listed(split.title), listed(split.background)))
        );
        if let Some(split) = split {
            assert_eq!(split.title & split.background, 0);
            assert_eq!((split.title | split.background) & !allowed, 0);
            assert!(split.title.count_ones() >= MIN_TITLE_PROCESSORS);
            assert!(split.background.count_ones() >= MIN_BACKGROUND_PROCESSORS);
        }
    }

    #[test]
    fn larp_ccd_split_turns_off_with_0_off_false_or_no() {
        assert!(wanted(None));
        assert!(wanted(Some("1")));
        assert!(wanted(Some("on")));
        for off in ["0", " off ", "FALSE", "no"] {
            assert!(!wanted(Some(off)), "{off:?}");
        }
    }
}
