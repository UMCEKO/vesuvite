use super::*;

/// Of the site with ordinal `n` (its counters' place), for the host's report: the program's
/// hash, the site's place among the program's sites, the program's number of sites, and the
/// site's entry offset.
pub fn counter_site(n: usize) -> Option<(u64, usize, usize, usize)> {
    TABLE
        .iter()
        .flat_map(|e| e.sites.iter().enumerate().map(move |(k, s)| (e.hash, k, e.sites.len(), s.entry)))
        .nth(n)
}

/// Whether the site with ordinal `n` has a candidate body: only such a site has counters and
/// samples in [`SLOT_RT_COUNTS`].
pub fn has_body(n: usize) -> bool {
    site(n as u32).is_some_and(|s| s.body.is_some())
}

/// Sites in the table, all programs.
pub fn sites_listed() -> usize {
    TABLE.iter().map(|e| e.sites.len()).sum()
}

/// Whether the program with this hash (as logs name it) has sites in the table.
pub fn listed(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash)
}

/// Whether the program with this hash has a site with a candidate body: its translation
/// counts in diagnostics builds ([`counted`]).
pub fn has_bodies(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash && e.sites.iter().any(|s| s.body.is_some()))
}

/// The place in the table (below [`PROGRAMS`]) of the program with this hash.
pub fn program(hash: u64) -> Option<usize> {
    TABLE.iter().position(|e| e.hash == hash)
}

/// The hash of the program at place `k` in the table.
pub fn program_hash(k: usize) -> Option<u64> {
    TABLE.get(k).map(|e| e.hash)
}

/// The site with ordinal `n`.
pub(crate) fn site(n: u32) -> Option<&'static Site> {
    TABLE.iter().flat_map(|e| e.sites.iter()).nth(n as usize)
}

/// The structure view of the site with ordinal `n`: the place of its view load among the
/// distinct view loads of its program's sites, in table order ([`SLOT_RTAS`]).
pub fn view_slot(n: u32) -> Option<u32> {
    let mut first = 0;
    for e in TABLE {
        let len = e.sites.len() as u32;
        if n < first + len {
            let views = program_views(e.sites);
            return views.iter().position(|&v| v == e.sites[(n - first) as usize].view).map(|k| k as u32);
        }
        first += len;
    }
    None
}

/// The distinct view loads of a program's sites, in table order.
pub(super) fn program_views(sites: &[Site]) -> Vec<usize> {
    let mut views: Vec<usize> = Vec::new();
    for s in sites {
        if !views.contains(&s.view) {
            views.push(s.view);
        }
    }
    views
}

/// Whether root SRV `slot` is one of the host structures ([`SLOT_RTAS`]).
pub fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

/// The ordinal of the first site of the program with this hash.
pub(super) fn first_ordinal(hash: u64) -> u32 {
    TABLE.iter().take_while(|e| e.hash != hash).map(|e| e.sites.len() as u32).sum()
}
