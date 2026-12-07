use super::*;

impl Writer {
    pub(super) fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    pub(super) fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    pub(super) fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    pub(super) fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    pub(super) fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    pub(super) fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    pub(super) fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    pub(super) fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    pub(super) fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    pub(super) fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}
