use super::swizzle::{BlockCopy, StripKind, SwizzleTable, copy_block, copy_runs};
use super::*;

/// One subresource copy: the mip, its first array slice (3D: 0) and the linear pitches.
pub(super) struct Span<'a> {
    pub(super) mip: &'a Mip,
    pub(super) first: u32,
    pub(super) row_pitch: usize,
    pub(super) depth_pitch: usize,
}

impl Layout {
    /// Byte offset of the slice or thick slab that holds depth index `s` of mip `m`.
    fn base(&self, m: &Mip, s: u32) -> usize {
        let n = u64::from(self.desc.element_bytes);
        let slab = u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.block[2]) * n;
        (if self.thick {
            m.offset + u64::from(s) * slab
        } else {
            u64::from(s) * self.slice_size + m.offset
        }) as usize
    }

    /// Copies a mip-tail mip: it lies inside one block, and its column runs are the same on every row and slice, so they are found once.
    pub(super) fn copy_tail<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        span: &Span<'_>,
        table: &SwizzleTable,
        tail: Tail,
    ) {
        thread_local! {
            static TAIL_RUNS: std::cell::RefCell<Vec<(usize, usize, usize)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let m = span.mip;
        let n = self.desc.element_bytes as usize;
        let [tx, ty, tz] = [tail.x as usize, tail.y as usize, tail.z as usize];
        let w = m.width as usize;
        TAIL_RUNS.with(|runs| {
            let mut runs = runs.borrow_mut();
            runs.clear();
            let mut x = 0;
            while x < w {
                let o = table.axes[0][tx + x] as usize;
                let mut k = 1;
                while x + k < w && table.axes[0][tx + x + k] as usize == o + k * n {
                    k += 1;
                }
                runs.push((o, x * n, k * n));
                x += k;
            }
            // A mip can end partway through the last run, so only the other runs copy as equal chunks.
            let (body, last) = runs.split_at(runs.len().saturating_sub(1));
            let chunk_size = body.first().map(|run| run.2).filter(|&size| {
                body.iter()
                    .all(|&(offset, _, len)| len == size && offset.is_multiple_of(size))
            });
            for z in 0..m.depth {
                let (s, inner) = self.split(span.first + z);
                let base = self.base(m, s);
                let z_off = table.axes[2][tz + inner as usize] as usize;
                let linear_z = z as usize * span.depth_pitch;
                for y in 0..m.height as usize {
                    let tiled_row = base + ((table.axes[1][ty + y] as usize) | z_off);
                    let linear_row = linear_z + y * span.row_pitch;
                    copy_tail_row::<DETILE>(
                        src,
                        dst,
                        chunk_size,
                        (body, last),
                        tiled_row,
                        linear_row,
                    );
                }
            }
        });
    }

    /// Copies a standard mip one macro-tile at a time, so each block stays in cache and bounds are checked once per block.
    pub(super) fn copy_tiles<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        span: &Span<'_>,
        table: &SwizzleTable,
    ) {
        let m = span.mip;
        let block_log2 = self.alignment.trailing_zeros();
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let blocks_per_row = (m.pitch >> self.block_log2[0]) as usize;
        let tile_rows = (m.height as usize).div_ceil(bh);
        let tile_cols = (m.width as usize).div_ceil(bw);
        let n = self.desc.element_bytes as usize;
        for z in 0..m.depth {
            let (s, inner) = self.split(span.first + z);
            let base = self.base(m, s);
            let z_off = table.axes[2][inner as usize] as usize;
            let linear_z = z as usize * span.depth_pitch;
            for by in 0..tile_rows {
                let y0 = by * bh;
                let tile_h = (m.height as usize - y0).min(bh);
                let tile_row_base = base + ((by * blocks_per_row) << block_log2);
                for bx in 0..tile_cols {
                    let x0 = bx * bw;
                    let tile_w = (m.width as usize - x0).min(bw);
                    let block = BlockCopy {
                        block_start: tile_row_base + (bx << block_log2),
                        block_bytes: self.alignment as usize,
                        lin_base: linear_z + y0 * span.row_pitch + x0 * n,
                        row_pitch: span.row_pitch,
                        elem_bytes: n,
                        z_off,
                        table,
                    };
                    copy_block::<DETILE>(src, dst, &block, tile_w, tile_h, block_log2);
                }
            }
        }
    }
}

type Runs<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize, usize)]);

fn copy_tail_row<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    chunk_size: Option<usize>,
    (body, last): Runs<'_>,
    tiled_row: usize,
    linear_row: usize,
) {
    match chunk_size {
        Some(8) if tiled_row.is_multiple_of(8) => {
            copy_runs::<8, DETILE>(src, dst, body, tiled_row, linear_row)
        }
        Some(16) if tiled_row.is_multiple_of(16) => {
            copy_runs::<16, DETILE>(src, dst, body, tiled_row, linear_row)
        }
        Some(32) if tiled_row.is_multiple_of(32) => {
            copy_runs::<32, DETILE>(src, dst, body, tiled_row, linear_row)
        }
        Some(64) if tiled_row.is_multiple_of(64) => {
            copy_runs::<64, DETILE>(src, dst, body, tiled_row, linear_row)
        }
        Some(128) if tiled_row.is_multiple_of(128) => {
            copy_runs::<128, DETILE>(src, dst, body, tiled_row, linear_row)
        }
        _ => copy_runs::<0, DETILE>(src, dst, body, tiled_row, linear_row),
    }
    copy_runs::<0, DETILE>(src, dst, last, tiled_row, linear_row);
}

/// Copies the whole strips of a macro-tile and returns the rows done; `LINES64` and `CHUNKS32` are the block's 64-byte lines and 32-byte chunks.
pub(super) fn copy_strips<const LINES64: usize, const CHUNKS32: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_h: usize,
    col_strips: &[u16],
) -> usize {
    let table = block.table;
    let block_end = block.block_start + block.block_bytes;
    let mut ly = 0;
    match table.strip {
        StripKind::Rows4x16 => {
            let end = tile_h & !3;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    let out = &mut dst[block.lin_base + ly * block.row_pitch..];
                    detile_strip_4x16::<LINES64>(tile64, col_strips, y_line, out, block.row_pitch);
                    ly += 4;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    let input = &src[block.lin_base + ly * block.row_pitch..];
                    tile_strip_4x16::<LINES64>(tile64, col_strips, y_line, input, block.row_pitch);
                    ly += 4;
                }
            }
        }
        StripKind::Rows2x32 => {
            let end = tile_h & !1;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    let out = &mut dst[block.lin_base + ly * block.row_pitch..];
                    detile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        out,
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    let input = &src[block.lin_base + ly * block.row_pitch..];
                    tile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        input,
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::Rows2x16 => {
            let end = tile_h & !1;
            if DETILE {
                let tile32 = src[block.block_start..block_end].as_chunks::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    let out = &mut dst[block.lin_base + ly * block.row_pitch..];
                    detile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        out,
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile32 = dst[block.block_start..block_end].as_chunks_mut::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    let input = &src[block.lin_base + ly * block.row_pitch..];
                    tile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        input,
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::SingleRow => {}
    }
    ly
}

#[inline(always)]
fn detile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &[[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let (row0, rest) = dst.split_at_mut(row_pitch);
    let (row1, rest) = rest.split_at_mut(row_pitch);
    let (row2, row3) = rest.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<16>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<16>().0;
    let d2 = row2[..strip_bytes].as_chunks_mut::<16>().0;
    let d3 = row3[..strip_bytes].as_chunks_mut::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(d0.len() == n && d1.len() == n && d2.len() == n && d3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks::<16>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
        d2[i] = chunks[2];
        d3[i] = chunks[3];
    }
}

#[inline(always)]
fn tile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &mut [[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let s0 = src[..strip_bytes].as_chunks::<16>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s2 = src[2 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s3 = src[3 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(s0.len() == n && s1.len() == n && s2.len() == n && s3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks_mut::<16>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
        chunks[2] = s2[i];
        chunks[3] = s3[i];
    }
}

#[inline(always)]
fn detile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &[[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let (row0, row1) = dst.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<RUN>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && d0.len() == n && d1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks::<RUN>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
    }
}

#[inline(always)]
fn tile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &mut [[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let s0 = src[..strip_bytes].as_chunks::<RUN>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && s0.len() == n && s1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks_mut::<RUN>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
    }
}
