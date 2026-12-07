// FALSE and TRUE are not emitted: WARP removes its device on them (and
// DXC folds them away), so constant compares lower as constants.
#[allow(dead_code)]
pub const FALSE: u8 = 0;
pub const OEQ: u8 = 1;
pub const OGT: u8 = 2;
pub const OGE: u8 = 3;
pub const OLT: u8 = 4;
pub const OLE: u8 = 5;
// Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
// lowers as OLT | OGT instead.
#[allow(dead_code)]
pub const ONE: u8 = 6;
pub const ORD: u8 = 7;
pub const UNO: u8 = 8;
pub const UEQ: u8 = 9;
pub const UGT: u8 = 10;
pub const UGE: u8 = 11;
pub const ULT: u8 = 12;
pub const ULE: u8 = 13;
pub const UNE: u8 = 14;
#[allow(dead_code)]
pub const TRUE: u8 = 15;
pub const EQ: u8 = 32;
pub const NE: u8 = 33;
pub const IUGT: u8 = 34;
pub const IUGE: u8 = 35;
pub const IULT: u8 = 36;
pub const IULE: u8 = 37;
pub const SGT: u8 = 38;
pub const SGE: u8 = 39;
pub const SLT: u8 = 40;
pub const SLE: u8 = 41;
