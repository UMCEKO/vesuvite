use std::ops::Range;

use ash::vk;
use ash::vk::Handle;

use super::chunks::{CHUNK_BYTES, ChunkBits, DEFAULT_GAP_CHUNKS};
use super::staging::StagingAlloc;
use super::upload::{
    CbRing, StagingLedger, UploadTicket, build_buffer_copies, set0_upload_barriers, settle_upload,
};

#[derive(Default)]
struct FakeLedger {
    cursor: u64,
    busy_until_seq: u64,
    commits: Vec<(StagingAlloc, u64)>,
    rollbacks: Vec<StagingAlloc>,
}

impl FakeLedger {
    fn alloc(&mut self, len: u64) -> StagingAlloc {
        let alloc = StagingAlloc {
            block_idx: 0,
            offset: self.cursor,
            len,
            prev_cursor: self.cursor,
        };
        self.cursor += len;
        alloc
    }
}

impl StagingLedger for FakeLedger {
    fn commit(&mut self, alloc: StagingAlloc, seq: u64) {
        self.busy_until_seq = seq;
        self.commits.push((alloc, seq));
    }

    fn rollback(&mut self, alloc: StagingAlloc) {
        self.cursor = alloc.prev_cursor;
        self.rollbacks.push(alloc);
    }
}

fn dirty_with(len: usize, marks: &[Range<usize>]) -> ChunkBits {
    let bits = ChunkBits::new(len);
    for m in marks {
        bits.mark_bytes(m.clone());
    }
    bits
}

fn staged(bits: &ChunkBits, runs: &mut Vec<Range<usize>>) -> u64 {
    let total = bits.peek_runs(DEFAULT_GAP_CHUNKS, runs) as u64;
    bits.clear_all();
    total
}

#[test]
fn barriers_pre_copy_war_and_post_copy_raw() {
    let buf = vk::Buffer::from_raw(0xB0F);
    let [pre, post] = set0_upload_barriers(buf);
    for b in [&pre, &post] {
        assert_eq!(b.buffer, buf);
        assert_eq!(b.offset, 0);
        assert_eq!(b.size, vk::WHOLE_SIZE);
        assert_eq!(b.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(b.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(b.s_type, vk::StructureType::BUFFER_MEMORY_BARRIER_2);
        assert!(b.p_next.is_null());
    }
    assert_eq!(pre.src_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(pre.src_access_mask, vk::AccessFlags2::NONE);
    assert_eq!(pre.dst_stage_mask, vk::PipelineStageFlags2::COPY);
    assert_eq!(pre.dst_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
    assert_eq!(post.src_stage_mask, vk::PipelineStageFlags2::COPY);
    assert_eq!(post.src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
    assert_eq!(post.dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(
        post.dst_access_mask,
        vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT
    );
}

#[test]
fn buffer_copies_pack_runs_contiguously() {
    let runs = vec![0..1024, 4096..6144, 10_240..10_300];
    let mut out = vec![vk::BufferCopy::default(); 7];
    let total = build_buffer_copies(512, &runs, &mut out);
    assert_eq!(total, 1024 + 2048 + 60);
    assert_eq!(out.len(), runs.len());
    let mut cursor = 512u64;
    for (copy, run) in out.iter().zip(&runs) {
        assert_eq!(copy.src_offset, cursor);
        assert_eq!(copy.dst_offset, run.start as u64);
        assert_eq!(copy.size, run.len() as u64);
        cursor += copy.size;
    }
    assert_eq!(cursor - 512, total);
    assert_eq!(out.iter().map(|c| c.size).sum::<u64>(), total);
}

#[test]
fn buffer_copies_empty_runs_clear_scratch() {
    let mut out = vec![vk::BufferCopy::default(); 3];
    assert_eq!(build_buffer_copies(0, &[], &mut out), 0);
    assert!(out.is_empty());
}

#[test]
fn finish_ok_commits_and_recycles_only_after_completion() {
    let bits = dirty_with(
        64 * CHUNK_BYTES,
        &[0..100, 20 * CHUNK_BYTES..21 * CHUNK_BYTES],
    );
    let mut runs = Vec::new();
    let total = staged(&bits, &mut runs);
    let mut ledger = FakeLedger::default();
    let mut cbs = CbRing::<u32>::new();
    let alloc = ledger.alloc(total);
    let seq = cbs.next_seq();
    assert_eq!(seq, 1);

    settle_upload(
        true,
        UploadTicket { seq, cb: 7, alloc },
        &runs,
        &bits,
        &mut ledger,
        &mut cbs,
    );

    assert_eq!(ledger.commits, vec![(alloc, seq)]);
    assert!(ledger.rollbacks.is_empty());
    assert_eq!(ledger.busy_until_seq, seq);
    assert_eq!(ledger.cursor, total);
    assert_eq!(cbs.next_seq(), seq + 1);
    assert_eq!(
        cbs.pending().iter().copied().collect::<Vec<_>>(),
        vec![(seq, 7)]
    );
    assert!(cbs.free().is_empty());
    assert!(!bits.any());

    cbs.recycle(seq - 1);
    assert_eq!(cbs.pending().len(), 1);
    assert!(cbs.free().is_empty());
    cbs.recycle(seq);
    assert!(cbs.pending().is_empty());
    assert_eq!(cbs.free(), &[7]);
    assert_eq!(cbs.pop_free(), Some(7));
    assert_eq!(cbs.pop_free(), None);
}

#[test]
fn recycle_frees_only_completed_prefix_in_order() {
    let mut ledger = FakeLedger::default();
    let mut cbs = CbRing::<u32>::new();
    let bits = ChunkBits::new(CHUNK_BYTES);
    for cb in [10, 11, 12] {
        let alloc = ledger.alloc(256);
        let seq = cbs.next_seq();
        settle_upload(
            true,
            UploadTicket { seq, cb, alloc },
            &[],
            &bits,
            &mut ledger,
            &mut cbs,
        );
    }
    assert_eq!(cbs.next_seq(), 4);
    cbs.recycle(0);
    assert_eq!(cbs.pending().len(), 3);
    cbs.recycle(2);
    assert_eq!(cbs.free(), &[10, 11]);
    assert_eq!(
        cbs.pending().iter().copied().collect::<Vec<_>>(),
        vec![(3, 12)]
    );
    cbs.recycle(u64::MAX);
    assert_eq!(cbs.free(), &[10, 11, 12]);
    assert!(cbs.pending().is_empty());
}

#[test]
fn finish_fail_remarks_rolls_back_and_reuses_seq() {
    let marks = [
        0..100,
        9 * CHUNK_BYTES..12 * CHUNK_BYTES,
        40 * CHUNK_BYTES..40 * CHUNK_BYTES + 1,
    ];
    let bits = dirty_with(64 * CHUNK_BYTES, &marks);
    let mut runs = Vec::new();
    let total = staged(&bits, &mut runs);
    let first_runs = runs.clone();
    assert!(!bits.any());

    let mut ledger = FakeLedger::default();
    ledger.cursor = 768;
    let mut cbs = CbRing::<u32>::new();
    let alloc = ledger.alloc(total);
    assert_eq!(alloc.prev_cursor, 768);
    let seq = cbs.next_seq();

    settle_upload(
        false,
        UploadTicket { seq, cb: 3, alloc },
        &runs,
        &bits,
        &mut ledger,
        &mut cbs,
    );

    assert!(ledger.commits.is_empty());
    assert_eq!(ledger.rollbacks, vec![alloc]);
    assert_eq!(ledger.cursor, 768);
    assert_eq!(cbs.free(), &[3]);
    assert!(cbs.pending().is_empty());
    assert_eq!(cbs.next_seq(), seq);

    let mut retry_runs = Vec::new();
    let retry_total = staged(&bits, &mut retry_runs);
    assert_eq!(retry_runs, first_runs);
    assert_eq!(retry_total, total);
    let retry_alloc = ledger.alloc(retry_total);
    assert_eq!(retry_alloc.offset, alloc.offset);
    let cb = cbs.pop_free().unwrap();
    assert_eq!(cb, 3);
    let retry_seq = cbs.next_seq();
    assert_eq!(retry_seq, seq);

    settle_upload(
        true,
        UploadTicket {
            seq: retry_seq,
            cb,
            alloc: retry_alloc,
        },
        &retry_runs,
        &bits,
        &mut ledger,
        &mut cbs,
    );
    assert_eq!(ledger.commits, vec![(retry_alloc, seq)]);
    assert_eq!(cbs.next_seq(), seq + 1);
    assert!(!bits.any());
}

#[test]
fn finish_fail_preserves_marks_made_after_staging() {
    let bits = dirty_with(64 * CHUNK_BYTES, &[0..CHUNK_BYTES]);
    let mut runs = Vec::new();
    let total = staged(&bits, &mut runs);
    bits.mark_bytes(50 * CHUNK_BYTES..50 * CHUNK_BYTES + 8);

    let mut ledger = FakeLedger::default();
    let mut cbs = CbRing::<u32>::new();
    let alloc = ledger.alloc(total);
    settle_upload(
        false,
        UploadTicket {
            seq: 1,
            cb: 0,
            alloc,
        },
        &runs,
        &bits,
        &mut ledger,
        &mut cbs,
    );

    let mut after = Vec::new();
    bits.peek_runs(DEFAULT_GAP_CHUNKS, &mut after);
    assert_eq!(
        after,
        vec![0..CHUNK_BYTES, 50 * CHUNK_BYTES..51 * CHUNK_BYTES]
    );
}
