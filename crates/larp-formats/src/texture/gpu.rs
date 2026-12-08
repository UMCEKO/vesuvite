use super::*;

/// Everything a compute shader needs to tile or detile one subresource; [`RetileParams::offset`] is the shader's address formula.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RetileParams {
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Bytes between linear rows.
    pub row_pitch: u32,
    /// Bytes between linear depth slices.
    pub depth_pitch: u32,
    /// Byte offset of the subresource's first block in tiled memory.
    pub base: u64,
    /// Bytes between depth slabs (thick blocks, or linear 3D depth slices); 0 otherwise.
    pub slab_bytes: u32,
    /// Blocks per padded row (linear: pitch in 256-byte units over `align_log2`).
    pub pitch_blocks: u32,
    pub align_log2: u32,
    pub block_log2: [u32; 3],
    /// Element position the mip starts at inside its tail block.
    pub tail: [u32; 3],
    pub thick: bool,
    pub linear: bool,
    /// Bytes from `base` that the subresource's elements can touch.
    pub src_len: u64,
}

impl Layout {
    /// The shader parameters and block-local offset table (X, Y, then Z axis; empty for linear) for mip `mip` of array slice `slice` (3D: every depth slice, `slice` 0).
    pub fn retile_params(&self, mip: u32, slice: u32) -> Result<(RetileParams, Vec<u32>), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let d3 = self.desc.dimension == Dimension::Tex3d;
        if d3 {
            if slice != 0 {
                return Err(Error::Invalid);
            }
        } else if slice >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        if m.width == 0 || m.height == 0 || (d3 && m.depth == 0) {
            return Err(Error::Invalid);
        }
        let element_bytes = self.desc.element_bytes;
        let bpe = u64::from(element_bytes);
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        let align_log2 = self.alignment.trailing_zeros();
        let block_log2 = self.block_log2.map(u32::from);
        let pitch_blocks = m.pitch >> block_log2[0];
        if linear && u64::from(pitch_blocks) << align_log2 != u64::from(m.pitch) * bpe {
            return Err(Error::Unsupported);
        }
        let to_u32 = |v: u64| u32::try_from(v).map_err(|_| Error::Unsupported);
        let base = if self.thick || (linear && d3) {
            m.offset
        } else {
            u64::from(slice) * self.slice_size + m.offset
        };
        let slab_bytes = if self.thick {
            to_u32(u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.block[2]) * bpe)?
        } else if linear && d3 {
            to_u32(self.slice_size)?
        } else {
            0
        };
        let plane = u64::from(m.pitch) * u64::from(m.rows) * bpe;
        let src_len = if m.tail.is_some() {
            self.alignment
        } else if self.thick {
            plane * u64::from(m.depth_pitch)
        } else if linear && d3 {
            u64::from(m.depth - 1) * self.slice_size + plane
        } else {
            plane
        };
        let row_pitch = m.width.checked_mul(element_bytes).ok_or(Error::Unsupported)?;
        let depth_pitch = row_pitch.checked_mul(m.height).ok_or(Error::Unsupported)?;
        let lut = if linear {
            Vec::new()
        } else {
            let axes = &self.table.ok_or(Error::Unsupported)?.0.axes;
            let wide_enough = axes[0].len() == 1 << block_log2[0]
                && axes[1].len() == 1 << block_log2[1]
                && axes[2].len() >= if self.thick { 1 << block_log2[2] } else { 1 };
            if !wide_enough {
                return Err(Error::Unsupported);
            }
            axes.iter().flat_map(|a| a.iter().copied()).collect()
        };
        let params = RetileParams {
            element_bytes,
            width: m.width,
            height: m.height,
            depth: if d3 { m.depth } else { 1 },
            row_pitch,
            depth_pitch,
            base,
            slab_bytes,
            pitch_blocks,
            align_log2,
            block_log2,
            tail: m.tail.map_or([0; 3], |t| [t.x, t.y, t.z]),
            thick: self.thick,
            linear,
            src_len,
        };
        Ok((params, lut))
    }
}

impl RetileParams {
    /// Byte offset in tiled memory of element (`x`, `y`, `z`) of the subresource; `lut` is the table [`Layout::retile_params`] returned. The same arithmetic as `retile.comp`.
    pub fn offset(&self, lut: &[u32], x: u32, y: u32, z: u32) -> usize {
        let (slab, zi) = if self.thick {
            (z >> self.block_log2[2], z & ((1u32 << self.block_log2[2]) - 1))
        } else {
            (z, 0)
        };
        let sub = self.base + u64::from(slab) * u64::from(self.slab_bytes);
        if self.linear {
            let row = (u64::from(y) * u64::from(self.pitch_blocks)) << self.align_log2;
            return (sub + row + u64::from(x) * u64::from(self.element_bytes)) as usize;
        }
        let xp = x + self.tail[0];
        let yp = y + self.tail[1];
        let zp = zi + self.tail[2];
        let bw = 1usize << self.block_log2[0];
        let bh = 1usize << self.block_log2[1];
        let macro_row =
            (u64::from(yp >> self.block_log2[1]) * u64::from(self.pitch_blocks)) << self.align_log2;
        let macro_col = u64::from(xp >> self.block_log2[0]) << self.align_log2;
        let micro = u64::from(lut[xp as usize & (bw - 1)])
            + u64::from(lut[bw + (yp as usize & (bh - 1))] | lut[bw + bh + zp as usize]);
        (sub + macro_row + macro_col + micro) as usize
    }
}
