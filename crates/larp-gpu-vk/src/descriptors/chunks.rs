use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const CHUNK_SHIFT: usize = 10;
pub(crate) const CHUNK_BYTES: usize = 1 << CHUNK_SHIFT;
pub(crate) const DEFAULT_GAP_CHUNKS: usize = 2;

pub(crate) struct ChunkBits {
    words: Box<[AtomicU64]>,
    summary: Box<[AtomicU64]>,
    chunk_count: usize,
    byte_len: usize,
}

fn bit_mask(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    if width >= 64 {
        !0u64
    } else {
        ((1u64 << width) - 1) << lo
    }
}

fn set_bits(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let bit = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(bit)
    })
}

impl ChunkBits {
    pub(crate) fn new(byte_len: usize) -> Self {
        let chunk_count = byte_len.div_ceil(CHUNK_BYTES);
        let word_count = chunk_count.div_ceil(64);
        let summary_count = word_count.div_ceil(64);
        Self {
            words: (0..word_count).map(|_| AtomicU64::new(0)).collect(),
            summary: (0..summary_count).map(|_| AtomicU64::new(0)).collect(),
            chunk_count,
            byte_len,
        }
    }

    #[cfg(test)]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[cfg(test)]
    pub(crate) fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    pub(crate) fn mark_bytes(&self, range: Range<usize>) {
        let start = range.start;
        let end = range.end.min(self.byte_len);
        if start >= end {
            return;
        }
        let first = start >> CHUNK_SHIFT;
        let last = (end - 1) >> CHUNK_SHIFT;
        for w in (first >> 6)..=(last >> 6) {
            let lo = if w == first >> 6 { first & 63 } else { 0 };
            let hi = if w == last >> 6 { (last & 63) + 1 } else { 64 };
            self.words[w].fetch_or(bit_mask(lo, hi), Ordering::Release);
            self.summary[w >> 6].fetch_or(1u64 << (w & 63), Ordering::Release);
        }
    }

    pub(crate) fn mark_all(&self) {
        self.mark_bytes(0..self.byte_len);
    }

    pub(crate) fn any(&self) -> bool {
        self.summary.iter().any(|s| s.load(Ordering::Acquire) != 0)
    }

    pub(crate) fn approx_dirty_bytes(&self) -> usize {
        let mut chunks = 0usize;
        for (s, summary) in self.summary.iter().enumerate() {
            for b in set_bits(summary.load(Ordering::Acquire)) {
                let word = self.words[(s << 6) | b].load(Ordering::Acquire);
                chunks += word.count_ones() as usize;
            }
        }
        (chunks * CHUNK_BYTES).min(self.byte_len)
    }

    pub(crate) fn peek_runs(&self, gap_chunks: usize, out: &mut Vec<Range<usize>>) -> usize {
        self.scan_runs(gap_chunks, out, false)
    }

    #[cfg(test)]
    pub(crate) fn drain_runs(&self, gap_chunks: usize, out: &mut Vec<Range<usize>>) -> usize {
        self.scan_runs(gap_chunks, out, true)
    }

    pub(crate) fn clear_all(&self) {
        for (s, summary) in self.summary.iter().enumerate() {
            if summary.load(Ordering::Acquire) == 0 {
                continue;
            }
            for b in set_bits(summary.swap(0, Ordering::Acquire)) {
                self.words[(s << 6) | b].swap(0, Ordering::Acquire);
            }
        }
    }

    pub(crate) fn remark(&self, runs: &[Range<usize>]) {
        for run in runs {
            self.mark_bytes(run.clone());
        }
    }

    fn scan_runs(&self, gap_chunks: usize, out: &mut Vec<Range<usize>>, drain: bool) -> usize {
        out.clear();
        let mut cur: Option<(usize, usize)> = None;
        let mut total = 0usize;
        let mut flush = |run: (usize, usize), out: &mut Vec<Range<usize>>| {
            let start = run.0 << CHUNK_SHIFT;
            let end = (run.1 << CHUNK_SHIFT).min(self.byte_len);
            if start < end {
                total += end - start;
                out.push(start..end);
            }
        };
        for (s, summary) in self.summary.iter().enumerate() {
            let summary_bits = if drain {
                summary.swap(0, Ordering::Acquire)
            } else {
                summary.load(Ordering::Acquire)
            };
            for b in set_bits(summary_bits) {
                let w = (s << 6) | b;
                let word = if drain {
                    self.words[w].swap(0, Ordering::Acquire)
                } else {
                    self.words[w].load(Ordering::Acquire)
                };
                for bit in set_bits(word) {
                    let chunk = (w << 6) | bit;
                    if chunk >= self.chunk_count {
                        continue;
                    }
                    cur = match cur {
                        Some((start, end)) if chunk - end <= gap_chunks => Some((start, chunk + 1)),
                        Some(run) => {
                            flush(run, out);
                            Some((chunk, chunk + 1))
                        }
                        None => Some((chunk, chunk + 1)),
                    };
                }
            }
        }
        if let Some(run) = cur {
            flush(run, out);
        }
        total
    }
}
