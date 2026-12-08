use std::ops::Range;

use super::chunks::{ChunkBits, CHUNK_BYTES, DEFAULT_GAP_CHUNKS};

const C: usize = CHUNK_BYTES;
const FULL_BUFFER_BYTES: usize = 33_554_432;

fn drain(bits: &ChunkBits, gap: usize) -> (usize, Vec<Range<usize>>) {
    let mut out = Vec::new();
    let total = bits.drain_runs(gap, &mut out);
    (total, out)
}

fn peek(bits: &ChunkBits, gap: usize) -> (usize, Vec<Range<usize>>) {
    let mut out = Vec::new();
    let total = bits.peek_runs(gap, &mut out);
    (total, out)
}

fn mark_chunks(bits: &ChunkBits, chunks: &[usize]) {
    for &c in chunks {
        bits.mark_bytes(c * C..(c + 1) * C);
    }
}

fn run_total(runs: &[Range<usize>]) -> usize {
    runs.iter().map(|r| r.end - r.start).sum()
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn write_and_mark(shadow: &mut [u8], bits: &ChunkBits, rng: &mut Rng, start: usize, len: usize) {
    let end = (start + len).min(shadow.len());
    for b in &mut shadow[start..end] {
        *b = b.wrapping_add(1 + (rng.next_u64() % 200) as u8);
    }
    bits.mark_bytes(start..end);
}

fn copy_runs(dst: &mut [u8], shadow: &[u8], runs: &[Range<usize>]) {
    for run in runs {
        dst[run.clone()].copy_from_slice(&shadow[run.clone()]);
    }
}

#[test]
fn constants_match_expected_geometry() {
    assert_eq!(C, 1024);
    assert_eq!(DEFAULT_GAP_CHUNKS, 2);
}

#[test]
fn new_reports_chunk_count_and_byte_len() {
    let bits = ChunkBits::new(2500);
    assert_eq!(bits.byte_len(), 2500);
    assert_eq!(bits.chunk_count(), 3);
    assert_eq!(ChunkBits::new(2048).chunk_count(), 2);
    assert_eq!(ChunkBits::new(2049).chunk_count(), 3);
    assert_eq!(ChunkBits::new(1).chunk_count(), 1);
    assert_eq!(ChunkBits::new(FULL_BUFFER_BYTES).chunk_count(), 32768);
}

#[test]
fn empty_bits_report_nothing() {
    let bits = ChunkBits::new(10 * C);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
}

#[test]
fn empty_peek_and_drain_return_zero_and_clear_out() {
    let bits = ChunkBits::new(10 * C);
    let mut out = vec![5..9, 100..200];
    assert_eq!(bits.peek_runs(DEFAULT_GAP_CHUNKS, &mut out), 0);
    assert!(out.is_empty());
    let mut out = vec![5..9, 100..200];
    assert_eq!(bits.drain_runs(DEFAULT_GAP_CHUNKS, &mut out), 0);
    assert!(out.is_empty());
}

#[test]
fn empty_bits_clear_all_is_a_noop() {
    let bits = ChunkBits::new(10 * C);
    bits.clear_all();
    assert!(!bits.any());
    assert_eq!(drain(&bits, 0), (0, vec![]));
}

#[test]
fn zero_length_bits_ignore_everything() {
    let bits = ChunkBits::new(0);
    assert_eq!(bits.byte_len(), 0);
    assert_eq!(bits.chunk_count(), 0);
    assert!(!bits.any());
    bits.mark_bytes(0..10);
    bits.mark_bytes(0..0);
    bits.mark_all();
    bits.remark(&[0..100]);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
    let mut out = vec![1..2];
    assert_eq!(bits.peek_runs(2, &mut out), 0);
    assert!(out.is_empty());
    let mut out = vec![1..2];
    assert_eq!(bits.drain_runs(2, &mut out), 0);
    assert!(out.is_empty());
    bits.clear_all();
    assert!(!bits.any());
}

#[test]
fn empty_mark_range_marks_nothing() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(100..100);
    bits.mark_bytes(0..0);
    bits.mark_bytes(4 * C..4 * C);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
}

#[test]
fn inverted_mark_range_marks_nothing() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(Range { start: 200, end: 100 });
    bits.mark_bytes(Range { start: 3 * C, end: 0 });
    assert!(!bits.any());
    assert_eq!(drain(&bits, 0), (0, vec![]));
}

#[test]
fn out_of_bounds_mark_range_marks_nothing() {
    let byte_len = 4 * C;
    let bits = ChunkBits::new(byte_len);
    bits.mark_bytes(byte_len + 10..byte_len + 100);
    bits.mark_bytes(byte_len..byte_len + 1);
    bits.mark_bytes(byte_len..byte_len + 5 * C);
    bits.mark_bytes(usize::MAX - 5..usize::MAX);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
    assert_eq!(drain(&bits, DEFAULT_GAP_CHUNKS), (0, vec![]));
}

#[test]
fn partial_clamp_at_byte_len_marks_inside_portion() {
    let byte_len = 4 * C;
    let bits = ChunkBits::new(byte_len);
    bits.mark_bytes(byte_len - 10..byte_len + 5000);
    assert_eq!(peek(&bits, 0), (C, vec![3 * C..byte_len]));
    assert_eq!(bits.approx_dirty_bytes(), C);
}

#[test]
fn clamp_to_huge_end_marks_to_byte_len() {
    let bits = ChunkBits::new(3 * C);
    bits.mark_bytes(C..usize::MAX);
    assert_eq!(drain(&bits, 0), (2 * C, vec![C..3 * C]));
}

#[test]
fn sub_chunk_write_marks_whole_chunk() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(5..37);
    assert!(bits.any());
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(drain(&bits, DEFAULT_GAP_CHUNKS), (C, vec![0..C]));
}

#[test]
fn single_byte_write_marks_its_chunk() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(2 * C + 700..2 * C + 701);
    assert_eq!(drain(&bits, 0), (C, vec![2 * C..3 * C]));
}

#[test]
fn write_spanning_chunk_boundary_marks_both_chunks() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(1020..1030);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
    assert_eq!(drain(&bits, 0), (2 * C, vec![0..2 * C]));
}

#[test]
fn write_straddling_boundary_by_one_byte_each_side() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(C - 1..C + 1);
    assert_eq!(drain(&bits, 0), (2 * C, vec![0..2 * C]));
}

#[test]
fn exact_chunk_aligned_write_marks_only_that_chunk() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(C..2 * C);
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(peek(&bits, 0), (C, vec![C..2 * C]));
    assert_eq!(peek(&bits, DEFAULT_GAP_CHUNKS), (C, vec![C..2 * C]));
}

#[test]
fn write_ending_one_byte_before_boundary_stays_in_chunk() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(0..C - 1);
    assert_eq!(drain(&bits, 0), (C, vec![0..C]));
}

#[test]
fn write_ending_exactly_on_boundary_does_not_touch_next_chunk() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(0..C);
    assert_eq!(drain(&bits, 0), (C, vec![0..C]));
}

#[test]
fn write_starting_one_past_boundary_marks_next_chunk_only() {
    let bits = ChunkBits::new(4 * C);
    bits.mark_bytes(C + 1..C + 2);
    assert_eq!(drain(&bits, 0), (C, vec![C..2 * C]));
}

#[test]
fn adjacent_chunk_writes_merge_into_one_run_even_with_zero_gap() {
    let bits = ChunkBits::new(6 * C);
    mark_chunks(&bits, &[1, 2, 3]);
    assert_eq!(peek(&bits, 0), (3 * C, vec![C..4 * C]));
}

#[test]
fn overlapping_marks_are_idempotent() {
    let bits = ChunkBits::new(6 * C);
    bits.mark_bytes(0..3 * C);
    bits.mark_bytes(C..4 * C);
    bits.mark_bytes(0..3 * C);
    assert_eq!(bits.approx_dirty_bytes(), 4 * C);
    assert_eq!(drain(&bits, 0), (4 * C, vec![0..4 * C]));
}

#[test]
fn word_boundary_chunk_63_alone() {
    let bits = ChunkBits::new(130 * C);
    mark_chunks(&bits, &[63]);
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(drain(&bits, 0), (C, vec![63 * C..64 * C]));
}

#[test]
fn word_boundary_chunk_64_alone() {
    let bits = ChunkBits::new(130 * C);
    mark_chunks(&bits, &[64]);
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(drain(&bits, 0), (C, vec![64 * C..65 * C]));
}

#[test]
fn word_boundary_chunks_63_and_64_form_one_run() {
    let bits = ChunkBits::new(130 * C);
    mark_chunks(&bits, &[63, 64]);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
    assert_eq!(drain(&bits, 0), (2 * C, vec![63 * C..65 * C]));
}

#[test]
fn word_boundary_write_straddling_63_to_64() {
    let bits = ChunkBits::new(130 * C);
    bits.mark_bytes(64 * C - 1..64 * C + 1);
    assert_eq!(drain(&bits, 0), (2 * C, vec![63 * C..65 * C]));
}

#[test]
fn word_boundary_write_ending_exactly_at_chunk_64_start_excludes_it() {
    let bits = ChunkBits::new(130 * C);
    bits.mark_bytes(63 * C..64 * C);
    assert_eq!(drain(&bits, 0), (C, vec![63 * C..64 * C]));
}

#[test]
fn full_first_word_marks_all_64_chunks() {
    let bits = ChunkBits::new(64 * C);
    bits.mark_bytes(0..64 * C);
    assert_eq!(bits.approx_dirty_bytes(), 64 * C);
    assert_eq!(drain(&bits, 0), (64 * C, vec![0..64 * C]));
}

#[test]
fn two_full_words_merge_into_one_run() {
    let bits = ChunkBits::new(130 * C);
    bits.mark_bytes(0..64 * C);
    bits.mark_bytes(64 * C..128 * C);
    assert_eq!(bits.approx_dirty_bytes(), 128 * C);
    assert_eq!(drain(&bits, 0), (128 * C, vec![0..128 * C]));
}

#[test]
fn range_spanning_many_words_marks_every_chunk() {
    let bits = ChunkBits::new(130 * C);
    bits.mark_bytes(10 * C..130 * C);
    assert_eq!(bits.approx_dirty_bytes(), 120 * C);
    assert_eq!(drain(&bits, 0), (120 * C, vec![10 * C..130 * C]));
}

#[test]
fn range_inside_middle_word_does_not_leak_into_neighbors() {
    let bits = ChunkBits::new(256 * C);
    bits.mark_bytes(70 * C..75 * C);
    assert_eq!(drain(&bits, 0), (5 * C, vec![70 * C..75 * C]));
}

#[test]
fn summary_boundary_chunk_4095_alone() {
    let bits = ChunkBits::new(4099 * C);
    mark_chunks(&bits, &[4095]);
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(drain(&bits, 0), (C, vec![4095 * C..4096 * C]));
}

#[test]
fn summary_boundary_chunk_4096_alone() {
    let bits = ChunkBits::new(4099 * C);
    mark_chunks(&bits, &[4096]);
    assert_eq!(bits.approx_dirty_bytes(), C);
    assert_eq!(drain(&bits, 0), (C, vec![4096 * C..4097 * C]));
}

#[test]
fn summary_boundary_chunks_4095_and_4096_form_one_run() {
    let bits = ChunkBits::new(4099 * C);
    mark_chunks(&bits, &[4095, 4096]);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
    assert_eq!(peek(&bits, 0), (2 * C, vec![4095 * C..4097 * C]));
    assert_eq!(drain(&bits, 0), (2 * C, vec![4095 * C..4097 * C]));
    assert!(!bits.any());
}

#[test]
fn summary_boundary_write_straddling_4095_to_4096() {
    let bits = ChunkBits::new(4099 * C);
    bits.mark_bytes(4096 * C - 3..4096 * C + 3);
    assert_eq!(drain(&bits, 0), (2 * C, vec![4095 * C..4097 * C]));
}

#[test]
fn summary_boundary_exactly_4096_chunks_buffer() {
    let byte_len = 4096 * C;
    let bits = ChunkBits::new(byte_len);
    assert_eq!(bits.chunk_count(), 4096);
    mark_chunks(&bits, &[4095]);
    assert_eq!(drain(&bits, 0), (C, vec![4095 * C..byte_len]));
    bits.mark_all();
    assert_eq!(bits.approx_dirty_bytes(), byte_len);
    assert_eq!(drain(&bits, 0), (byte_len, vec![0..byte_len]));
}

#[test]
fn summary_boundary_range_spanning_two_summary_words() {
    let bits = ChunkBits::new(9000 * C);
    bits.mark_bytes(4000 * C..8500 * C);
    assert_eq!(bits.approx_dirty_bytes(), 4500 * C);
    assert_eq!(drain(&bits, 0), (4500 * C, vec![4000 * C..8500 * C]));
    assert!(!bits.any());
}

#[test]
fn full_buffer_mark_all_is_single_run() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    bits.mark_all();
    assert!(bits.any());
    assert_eq!(bits.approx_dirty_bytes(), FULL_BUFFER_BYTES);
    assert_eq!(peek(&bits, 0), (FULL_BUFFER_BYTES, vec![0..FULL_BUFFER_BYTES]));
    assert_eq!(drain(&bits, 0), (FULL_BUFFER_BYTES, vec![0..FULL_BUFFER_BYTES]));
    assert!(!bits.any());
    assert_eq!(drain(&bits, 0), (0, vec![]));
}

#[test]
fn full_buffer_sparse_chunks_across_all_summary_words() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    let marked = [0, 63, 64, 4095, 4096, 8191, 8192, 20_000, 32_766, 32_767];
    mark_chunks(&bits, &marked);
    assert_eq!(bits.approx_dirty_bytes(), marked.len() * C);
    let expected = vec![
        0..C,
        63 * C..65 * C,
        4095 * C..4097 * C,
        8191 * C..8193 * C,
        20_000 * C..20_001 * C,
        32_766 * C..FULL_BUFFER_BYTES,
    ];
    let total = run_total(&expected);
    assert_eq!(peek(&bits, 0), (total, expected.clone()));
    assert_eq!(drain(&bits, 0), (total, expected));
    assert!(!bits.any());
}

#[test]
fn full_buffer_last_byte_marks_last_chunk() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    bits.mark_bytes(FULL_BUFFER_BYTES - 1..FULL_BUFFER_BYTES);
    assert_eq!(
        drain(&bits, 0),
        (C, vec![FULL_BUFFER_BYTES - C..FULL_BUFFER_BYTES])
    );
}

#[test]
fn full_buffer_range_across_summary_boundaries() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    bits.mark_bytes(4090 * C..12_300 * C + 5);
    let expected = vec![4090 * C..12_301 * C];
    assert_eq!(bits.approx_dirty_bytes(), 8211 * C);
    assert_eq!(drain(&bits, 0), (8211 * C, expected));
}

#[test]
fn gap_zero_keeps_one_clean_chunk_separate() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 2]);
    assert_eq!(peek(&bits, 0), (2 * C, vec![0..C, 2 * C..3 * C]));
}

#[test]
fn gap_zero_keeps_two_clean_chunks_separate() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(peek(&bits, 0), (2 * C, vec![0..C, 3 * C..4 * C]));
}

#[test]
fn gap_two_coalesces_one_clean_chunk() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 2]);
    assert_eq!(peek(&bits, 2), (3 * C, vec![0..3 * C]));
}

#[test]
fn gap_two_coalesces_two_clean_chunks() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(peek(&bits, 2), (4 * C, vec![0..4 * C]));
}

#[test]
fn gap_two_keeps_three_clean_chunks_separate() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 4]);
    assert_eq!(peek(&bits, 2), (2 * C, vec![0..C, 4 * C..5 * C]));
}

#[test]
fn gap_one_boundaries() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 2]);
    assert_eq!(peek(&bits, 1), (3 * C, vec![0..3 * C]));
    bits.clear_all();
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(peek(&bits, 1), (2 * C, vec![0..C, 3 * C..4 * C]));
}

#[test]
fn gap_two_chains_multiple_runs_into_one() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3, 6]);
    assert_eq!(peek(&bits, 2), (7 * C, vec![0..7 * C]));
    assert_eq!(peek(&bits, 0), (3 * C, vec![0..C, 3 * C..4 * C, 6 * C..7 * C]));
}

#[test]
fn gap_two_splits_chain_at_three_clean_chunks() {
    let bits = ChunkBits::new(32 * C);
    mark_chunks(&bits, &[0, 2, 3, 7, 9]);
    assert_eq!(
        peek(&bits, 2),
        (7 * C, vec![0..4 * C, 7 * C..10 * C])
    );
}

#[test]
fn gap_coalescing_does_not_change_approx_dirty_bytes() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
    let (total, runs) = peek(&bits, 2);
    assert_eq!(total, 4 * C);
    assert_eq!(runs, vec![0..4 * C]);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
}

#[test]
fn gap_coalescing_across_word_boundary() {
    let bits = ChunkBits::new(130 * C);
    mark_chunks(&bits, &[62, 65]);
    assert_eq!(peek(&bits, 2), (4 * C, vec![62 * C..66 * C]));
    assert_eq!(peek(&bits, 1), (2 * C, vec![62 * C..63 * C, 65 * C..66 * C]));
}

#[test]
fn gap_coalescing_across_summary_boundary() {
    let bits = ChunkBits::new(4200 * C);
    mark_chunks(&bits, &[4094, 4097]);
    assert_eq!(peek(&bits, 2), (4 * C, vec![4094 * C..4098 * C]));
    assert_eq!(peek(&bits, 1), (2 * C, vec![4094 * C..4095 * C, 4097 * C..4098 * C]));
}

#[test]
fn gap_larger_than_buffer_coalesces_everything() {
    let bits = ChunkBits::new(100 * C);
    mark_chunks(&bits, &[1, 50, 98]);
    assert_eq!(peek(&bits, 1000), (98 * C, vec![C..99 * C]));
}

#[test]
fn gap_coalesced_run_is_clamped_to_byte_len() {
    let bits = ChunkBits::new(2500);
    mark_chunks(&bits, &[0, 2]);
    assert_eq!(peek(&bits, 2), (2500, vec![0..2500]));
}

#[test]
fn tail_chunk_run_is_clamped_to_byte_len() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(2048..2500);
    assert_eq!(peek(&bits, 0), (452, vec![2048..2500]));
    assert_eq!(drain(&bits, 0), (452, vec![2048..2500]));
}

#[test]
fn tail_write_past_byte_len_is_clamped() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(2400..9999);
    assert_eq!(drain(&bits, 0), (452, vec![2048..2500]));
}

#[test]
fn tail_single_byte_marks_clamped_tail_run() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(2499..2500);
    assert_eq!(drain(&bits, 0), (452, vec![2048..2500]));
}

#[test]
fn tail_approx_dirty_bytes_is_clamped() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(2048..2500);
    assert_eq!(bits.approx_dirty_bytes(), 1024);
    bits.mark_all();
    assert_eq!(bits.approx_dirty_bytes(), 2500);
}

#[test]
fn tail_mark_all_is_clamped() {
    let bits = ChunkBits::new(2500);
    bits.mark_all();
    assert_eq!(drain(&bits, 0), (2500, vec![0..2500]));
}

#[test]
fn tail_run_with_leading_chunks_is_clamped() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(1500..2300);
    assert_eq!(drain(&bits, 0), (1476, vec![C..2500]));
}

#[test]
fn byte_len_of_one_has_single_chunk() {
    let bits = ChunkBits::new(1);
    bits.mark_bytes(0..1);
    assert_eq!(bits.approx_dirty_bytes(), 1);
    assert_eq!(drain(&bits, 0), (1, vec![0..1]));
}

#[test]
fn aligned_byte_len_has_no_extra_chunk() {
    let bits = ChunkBits::new(2048);
    bits.mark_all();
    assert_eq!(drain(&bits, 0), (2048, vec![0..2048]));
}

#[test]
fn tail_clamp_beyond_word_boundary() {
    let byte_len = 64 * C + 10;
    let bits = ChunkBits::new(byte_len);
    assert_eq!(bits.chunk_count(), 65);
    bits.mark_bytes(byte_len - 1..byte_len);
    assert_eq!(drain(&bits, 0), (10, vec![64 * C..byte_len]));
}

#[test]
fn peek_does_not_clear_dirty_bits() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[1, 5]);
    let first = peek(&bits, 0);
    let second = peek(&bits, 0);
    assert_eq!(first, second);
    assert_eq!(first, (2 * C, vec![C..2 * C, 5 * C..6 * C]));
    assert!(bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
}

#[test]
fn peek_then_drain_returns_same_runs() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[1, 5]);
    let peeked = peek(&bits, 0);
    let drained = drain(&bits, 0);
    assert_eq!(peeked, drained);
}

#[test]
fn peek_overwrites_prepopulated_out() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[2]);
    let mut out = vec![9..10, 11..12, 13..14];
    assert_eq!(bits.peek_runs(0, &mut out), C);
    assert_eq!(out, vec![2 * C..3 * C]);
}

#[test]
fn drain_overwrites_prepopulated_out() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[2]);
    let mut out = vec![9..10, 11..12, 13..14];
    assert_eq!(bits.drain_runs(0, &mut out), C);
    assert_eq!(out, vec![2 * C..3 * C]);
}

#[test]
fn peek_with_different_gaps_does_not_alter_state() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(peek(&bits, 0).1.len(), 2);
    assert_eq!(peek(&bits, 2).1.len(), 1);
    assert_eq!(peek(&bits, 0).1.len(), 2);
    assert_eq!(bits.approx_dirty_bytes(), 2 * C);
}

#[test]
fn clear_all_clears_dirty_bits() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    mark_chunks(&bits, &[0, 63, 64, 4095, 4096, 32_767]);
    assert!(bits.any());
    bits.clear_all();
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
    assert_eq!(peek(&bits, DEFAULT_GAP_CHUNKS), (0, vec![]));
}

#[test]
fn clear_all_after_mark_all_clears_everything() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    bits.mark_all();
    bits.clear_all();
    assert!(!bits.any());
    assert_eq!(drain(&bits, 0), (0, vec![]));
}

#[test]
fn marking_works_after_clear_all() {
    let bits = ChunkBits::new(8 * C);
    bits.mark_all();
    bits.clear_all();
    mark_chunks(&bits, &[3]);
    assert_eq!(drain(&bits, 0), (C, vec![3 * C..4 * C]));
}

#[test]
fn drain_clears_dirty_bits() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[1, 5]);
    let (total, runs) = drain(&bits, 0);
    assert_eq!(total, 2 * C);
    assert_eq!(runs, vec![C..2 * C, 5 * C..6 * C]);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
}

#[test]
fn second_drain_returns_zero() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[1, 5]);
    drain(&bits, 0);
    let mut out = vec![1..2];
    assert_eq!(bits.drain_runs(0, &mut out), 0);
    assert!(out.is_empty());
    assert_eq!(bits.peek_runs(0, &mut out), 0);
    assert!(out.is_empty());
}

#[test]
fn drain_clears_across_word_and_summary_boundaries() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    mark_chunks(&bits, &[0, 63, 64, 4095, 4096, 8191, 8192, 32_767]);
    let (total, _) = drain(&bits, 0);
    assert!(total > 0);
    assert!(!bits.any());
    assert_eq!(bits.approx_dirty_bytes(), 0);
    assert_eq!(drain(&bits, 0), (0, vec![]));
}

#[test]
fn drain_with_coalescing_clears_gap_chunks_state_too() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    assert_eq!(drain(&bits, 2), (4 * C, vec![0..4 * C]));
    assert!(!bits.any());
}

#[test]
fn marks_after_drain_are_seen_by_next_drain() {
    let bits = ChunkBits::new(8 * C);
    mark_chunks(&bits, &[1]);
    drain(&bits, 0);
    mark_chunks(&bits, &[6]);
    assert_eq!(drain(&bits, 0), (C, vec![6 * C..7 * C]));
}

#[test]
fn remark_restores_exact_dirty_chunks() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    mark_chunks(&bits, &[0, 63, 64, 4095, 4096, 10_000, 32_767]);
    let (total1, runs1) = drain(&bits, 0);
    assert!(!bits.any());
    bits.remark(&runs1);
    assert!(bits.any());
    assert_eq!(bits.approx_dirty_bytes(), total1);
    let (total2, runs2) = drain(&bits, 0);
    assert_eq!(total2, total1);
    assert_eq!(runs2, runs1);
}

#[test]
fn remark_restores_coalesced_runs_with_default_gap() {
    let bits = ChunkBits::new(64 * C);
    mark_chunks(&bits, &[0, 2, 3, 10, 12, 40]);
    let (total1, runs1) = drain(&bits, DEFAULT_GAP_CHUNKS);
    assert_eq!(runs1, vec![0..4 * C, 10 * C..13 * C, 40 * C..41 * C]);
    bits.remark(&runs1);
    let (total2, runs2) = drain(&bits, DEFAULT_GAP_CHUNKS);
    assert_eq!(total2, total1);
    assert_eq!(runs2, runs1);
}

#[test]
fn remark_with_gap_zero_marks_the_whole_coalesced_run() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[0, 3]);
    let (_, runs) = drain(&bits, 2);
    bits.remark(&runs);
    assert_eq!(bits.approx_dirty_bytes(), 4 * C);
    assert_eq!(drain(&bits, 0), (4 * C, vec![0..4 * C]));
}

#[test]
fn remark_preserves_clamped_tail_run() {
    let bits = ChunkBits::new(2500);
    bits.mark_bytes(2048..2500);
    let (total, runs) = drain(&bits, 0);
    assert_eq!(runs, vec![2048..2500]);
    bits.remark(&runs);
    assert_eq!(drain(&bits, 0), (total, runs));
}

#[test]
fn remark_empty_slice_is_a_noop() {
    let bits = ChunkBits::new(8 * C);
    bits.remark(&[]);
    assert!(!bits.any());
    bits.remark(&[3..3, 7 * C..7 * C]);
    assert!(!bits.any());
}

#[test]
fn remark_merges_with_newer_marks() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[1, 2]);
    let (_, runs) = drain(&bits, 0);
    mark_chunks(&bits, &[2, 8]);
    bits.remark(&runs);
    assert_eq!(
        drain(&bits, 0),
        (3 * C, vec![C..3 * C, 8 * C..9 * C])
    );
}

#[test]
fn remark_twice_is_idempotent() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[1, 9]);
    let (total, runs) = drain(&bits, 0);
    bits.remark(&runs);
    bits.remark(&runs);
    assert_eq!(bits.approx_dirty_bytes(), total);
    assert_eq!(drain(&bits, 0), (total, runs));
}

#[test]
fn remark_after_peek_keeps_state_unchanged() {
    let bits = ChunkBits::new(16 * C);
    mark_chunks(&bits, &[1, 9]);
    let (total, runs) = peek(&bits, 0);
    bits.remark(&runs);
    assert_eq!(drain(&bits, 0), (total, runs));
}

#[test]
fn mark_all_marks_single_coalesced_run() {
    let byte_len = 5 * C + 7;
    let bits = ChunkBits::new(byte_len);
    bits.mark_all();
    assert!(bits.any());
    assert_eq!(bits.approx_dirty_bytes(), byte_len);
    assert_eq!(peek(&bits, 0), (byte_len, vec![0..byte_len]));
    assert_eq!(drain(&bits, 0), (byte_len, vec![0..byte_len]));
    assert!(!bits.any());
}

#[test]
fn mark_all_matches_run_length_for_various_sizes() {
    for byte_len in [1, C - 1, C, C + 1, 63 * C, 64 * C, 64 * C + 1, 4096 * C, 4097 * C + 3] {
        let bits = ChunkBits::new(byte_len);
        bits.mark_all();
        assert_eq!(drain(&bits, 0), (byte_len, vec![0..byte_len]), "byte_len {byte_len}");
        assert!(!bits.any(), "byte_len {byte_len}");
    }
}

#[test]
fn mark_all_with_every_gap_yields_the_same_run() {
    let byte_len = 200 * C + 11;
    for gap in [0, 1, 2, 64, 1000] {
        let bits = ChunkBits::new(byte_len);
        bits.mark_all();
        assert_eq!(peek(&bits, gap), (byte_len, vec![0..byte_len]), "gap {gap}");
    }
}

#[test]
fn mark_all_is_idempotent() {
    let bits = ChunkBits::new(3 * C);
    bits.mark_all();
    bits.mark_all();
    assert_eq!(drain(&bits, 0), (3 * C, vec![0..3 * C]));
}

#[test]
fn run_total_matches_returned_total() {
    let bits = ChunkBits::new(FULL_BUFFER_BYTES);
    mark_chunks(&bits, &[0, 1, 5, 64, 100, 4095, 4096, 4100, 30_000, 32_767]);
    for gap in [0, 1, 2, 5] {
        let (total, runs) = peek(&bits, gap);
        assert_eq!(total, run_total(&runs), "gap {gap}");
        for pair in runs.windows(2) {
            assert!(pair[0].end < pair[1].start, "gap {gap} runs must be disjoint and ordered");
        }
    }
}

fn simulate(byte_len: usize, seed: u64, gap: usize) {
    let mut rng = Rng(seed);
    let mut shadow = vec![0u8; byte_len];
    let mut dst = vec![0u8; byte_len];
    let bits = ChunkBits::new(byte_len);

    for round in 0..8 {
        let writes = 1 + rng.below(3);
        for _ in 0..writes {
            let start = rng.below(byte_len);
            let len = 1 + rng.below(8);
            write_and_mark(&mut shadow, &bits, &mut rng, start, len);
        }
        let (total, runs) = drain(&bits, gap);
        assert!(!runs.is_empty(), "sparse round {round} must produce runs");
        assert_eq!(total, run_total(&runs));
        copy_runs(&mut dst, &shadow, &runs);
        assert_eq!(dst, shadow, "sparse round {round} gap {gap}");
        assert!(!bits.any());
    }

    for round in 0..5 {
        let writes = 10 + rng.below(30);
        for _ in 0..writes {
            let start = rng.below(byte_len);
            let len = 1 + rng.below(3 * C);
            write_and_mark(&mut shadow, &bits, &mut rng, start, len);
        }
        let (total, runs) = drain(&bits, gap);
        assert_eq!(total, run_total(&runs));
        copy_runs(&mut dst, &shadow, &runs);
        assert_eq!(dst, shadow, "dense round {round} gap {gap}");
    }

    for round in 0..5 {
        let writes = 1 + rng.below(6);
        for _ in 0..writes {
            let start = rng.below(byte_len);
            let len = 1 + rng.below(2 * C);
            write_and_mark(&mut shadow, &bits, &mut rng, start, len);
        }
        let (total1, runs1) = drain(&bits, gap);
        assert!(!runs1.is_empty(), "failed-submit round {round} must produce runs");
        bits.remark(&runs1);
        let (total2, runs2) = drain(&bits, gap);
        assert_eq!(runs2, runs1, "failed-submit round {round} gap {gap}");
        assert_eq!(total2, total1);
        copy_runs(&mut dst, &shadow, &runs2);
        assert_eq!(dst, shadow, "failed-submit retry round {round} gap {gap}");
    }

    for round in 0..4 {
        let start = rng.below(byte_len);
        let len = 1 + rng.below(C);
        write_and_mark(&mut shadow, &bits, &mut rng, start, len);
        let (_, runs1) = drain(&bits, gap);
        let start = rng.below(byte_len);
        let len = 1 + rng.below(C);
        write_and_mark(&mut shadow, &bits, &mut rng, start, len);
        bits.remark(&runs1);
        let (_, runs2) = drain(&bits, gap);
        copy_runs(&mut dst, &shadow, &runs2);
        assert_eq!(dst, shadow, "write-during-submit round {round} gap {gap}");
    }

    let (total, runs) = drain(&bits, gap);
    assert_eq!(total, 0);
    assert!(runs.is_empty());
    assert_eq!(dst, shadow);
}

#[test]
fn fidelity_small_unaligned_buffer() {
    for gap in [0, 1, 2, 5] {
        simulate(2500, 0x1234_5678_9ABC_DEF1, gap);
    }
}

#[test]
fn fidelity_buffer_crossing_word_boundary() {
    for gap in [0, 1, DEFAULT_GAP_CHUNKS, 8] {
        simulate(70 * C + 333, 0xDEAD_BEEF_CAFE_F00D, gap);
    }
}

#[test]
fn fidelity_buffer_crossing_summary_boundary() {
    for gap in [0, DEFAULT_GAP_CHUNKS] {
        simulate(4100 * C + 17, 0x0BAD_C0DE_1357_9BDF, gap);
    }
}

#[test]
fn fidelity_many_seeds_default_gap() {
    for seed in 1..=16u64 {
        simulate(130 * C + 5, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, DEFAULT_GAP_CHUNKS);
    }
}

#[test]
fn fidelity_mark_all_then_full_copy() {
    let byte_len = 300 * C + 9;
    let mut rng = Rng(77);
    let mut shadow = vec![0u8; byte_len];
    let mut dst = vec![0u8; byte_len];
    let bits = ChunkBits::new(byte_len);
    write_and_mark(&mut shadow, &bits, &mut rng, 0, byte_len);
    bits.clear_all();
    bits.mark_all();
    let (total, runs) = drain(&bits, DEFAULT_GAP_CHUNKS);
    assert_eq!(total, byte_len);
    assert_eq!(runs, vec![0..byte_len]);
    copy_runs(&mut dst, &shadow, &runs);
    assert_eq!(dst, shadow);
}

#[test]
fn fidelity_unmarked_writes_are_not_copied() {
    let byte_len = 8 * C;
    let mut shadow = vec![0u8; byte_len];
    let mut dst = vec![0u8; byte_len];
    let bits = ChunkBits::new(byte_len);
    shadow[C + 3] = 9;
    shadow[6 * C] = 7;
    bits.mark_bytes(C + 3..C + 4);
    let (_, runs) = drain(&bits, 0);
    copy_runs(&mut dst, &shadow, &runs);
    assert_eq!(dst[C + 3], 9);
    assert_eq!(dst[6 * C], 0);
    assert_ne!(dst, shadow);
}
