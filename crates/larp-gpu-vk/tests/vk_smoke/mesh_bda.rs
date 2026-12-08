use super::*;
use larp_gpu_abi::{ImageId, PipelineId};

// glslc --target-env=vulkan1.3 -O -fshader-stage=mesh: 6 verts / 2 triangles at z=0.25 and z=0.75.
const MESH_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x000000be, 0x00000000, 0x00020011, 0x000014a3, 0x0006000a,
    0x5f565053, 0x5f545845, 0x6873656d, 0x6168735f, 0x00726564, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x000014f5,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000023, 0x0000005d, 0x0000006b, 0x0006014b, 0x00000004,
    0x00000026, 0x00000007, 0x00000007, 0x00000007, 0x00040010, 0x00000004, 0x0000001a, 0x00000006,
    0x00040010, 0x00000004, 0x00001496, 0x00000002, 0x00030010, 0x00000004, 0x000014b2, 0x00030047,
    0x00000020, 0x00000002, 0x00050048, 0x00000020, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000020, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000020, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000020, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x0000005d,
    0x0000000e, 0x00040047, 0x0000005d, 0x0000001e, 0x00000000, 0x00040047, 0x0000006b, 0x0000000b,
    0x000014b0, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
    0x00000020, 0x00000000, 0x0004002b, 0x00000006, 0x00000007, 0x00000001, 0x00030016, 0x00000008,
    0x00000020, 0x00040017, 0x0000000a, 0x00000008, 0x00000004, 0x0004002b, 0x00000008, 0x00000014,
    0x3f800000, 0x0004002b, 0x00000006, 0x0000001d, 0x00000006, 0x0004002b, 0x00000006, 0x0000001e,
    0x00000002, 0x0004001c, 0x0000001f, 0x00000008, 0x00000007, 0x0006001e, 0x00000020, 0x0000000a,
    0x00000008, 0x0000001f, 0x0000001f, 0x0004001c, 0x00000021, 0x00000020, 0x0000001d, 0x00040020,
    0x00000022, 0x00000003, 0x00000021, 0x0004003b, 0x00000022, 0x00000023, 0x00000003, 0x00040015,
    0x00000024, 0x00000020, 0x00000001, 0x0004002b, 0x00000024, 0x00000025, 0x00000000, 0x0004002b,
    0x00000008, 0x00000026, 0x3e800000, 0x00040020, 0x0000002b, 0x00000003, 0x0000000a, 0x0004002b,
    0x00000024, 0x0000002d, 0x00000001, 0x0004002b, 0x00000024, 0x00000034, 0x00000002, 0x0004002b,
    0x00000024, 0x0000003a, 0x00000003, 0x0004002b, 0x00000008, 0x0000003c, 0x3f400000, 0x0004002b,
    0x00000024, 0x00000042, 0x00000004, 0x0004002b, 0x00000024, 0x00000049, 0x00000005, 0x0004002b,
    0x00000006, 0x00000051, 0x00000000, 0x0004002b, 0x00000006, 0x00000058, 0x00000003, 0x00020014,
    0x00000059, 0x0004001c, 0x0000005b, 0x0000000a, 0x0000001d, 0x00040020, 0x0000005c, 0x00000003,
    0x0000005b, 0x0004003b, 0x0000005c, 0x0000005d, 0x00000003, 0x0004002b, 0x00000008, 0x0000005f,
    0x00000000, 0x0007002c, 0x0000000a, 0x00000060, 0x00000014, 0x0000005f, 0x0000005f, 0x00000014,
    0x0007002c, 0x0000000a, 0x00000064, 0x0000005f, 0x0000005f, 0x00000014, 0x00000014, 0x00040017,
    0x00000068, 0x00000006, 0x00000003, 0x0004001c, 0x00000069, 0x00000068, 0x0000001e, 0x00040020,
    0x0000006a, 0x00000003, 0x00000069, 0x0004003b, 0x0000006a, 0x0000006b, 0x00000003, 0x0006002c,
    0x00000068, 0x0000006c, 0x00000051, 0x00000007, 0x0000001e, 0x00040020, 0x0000006d, 0x00000003,
    0x00000068, 0x0004002b, 0x00000006, 0x0000006f, 0x00000004, 0x0004002b, 0x00000006, 0x00000070,
    0x00000005, 0x0006002c, 0x00000068, 0x00000071, 0x00000058, 0x0000006f, 0x00000070, 0x0004002b,
    0x00000008, 0x000000b2, 0x3e000000, 0x0004002b, 0x00000008, 0x000000b3, 0xbf600000, 0x0004002b,
    0x00000008, 0x000000b4, 0x3f600000, 0x0007002c, 0x0000000a, 0x000000b5, 0x000000b3, 0x000000b4,
    0x00000026, 0x00000014, 0x0004002b, 0x00000008, 0x000000b6, 0xbe000000, 0x0007002c, 0x0000000a,
    0x000000b7, 0x000000b6, 0x000000b4, 0x00000026, 0x00000014, 0x0007002c, 0x0000000a, 0x000000b8,
    0x000000b3, 0x000000b2, 0x00000026, 0x00000014, 0x0007002c, 0x0000000a, 0x000000ba, 0x000000b2,
    0x000000b6, 0x0000003c, 0x00000014, 0x0007002c, 0x0000000a, 0x000000bc, 0x000000b4, 0x000000b6,
    0x0000003c, 0x00000014, 0x0007002c, 0x0000000a, 0x000000bd, 0x000000b2, 0x000000b3, 0x0000003c,
    0x00000014, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x000314af, 0x0000001d, 0x0000001e, 0x00060041, 0x0000002b, 0x0000002c, 0x00000023, 0x00000025,
    0x00000025, 0x0003003e, 0x0000002c, 0x000000b5, 0x00060041, 0x0000002b, 0x00000033, 0x00000023,
    0x0000002d, 0x00000025, 0x0003003e, 0x00000033, 0x000000b7, 0x00060041, 0x0000002b, 0x00000039,
    0x00000023, 0x00000034, 0x00000025, 0x0003003e, 0x00000039, 0x000000b8, 0x00060041, 0x0000002b,
    0x00000041, 0x00000023, 0x0000003a, 0x00000025, 0x0003003e, 0x00000041, 0x000000ba, 0x00060041,
    0x0000002b, 0x00000048, 0x00000023, 0x00000042, 0x00000025, 0x0003003e, 0x00000048, 0x000000bc,
    0x00060041, 0x0000002b, 0x0000004e, 0x00000023, 0x00000049, 0x00000025, 0x0003003e, 0x0000004e,
    0x000000bd, 0x000200f9, 0x00000052, 0x000200f8, 0x00000052, 0x000700f5, 0x00000006, 0x000000b1,
    0x00000051, 0x00000005, 0x00000067, 0x00000053, 0x000500b0, 0x00000059, 0x0000005a, 0x000000b1,
    0x00000058, 0x000400f6, 0x00000054, 0x00000053, 0x00000000, 0x000400fa, 0x0000005a, 0x00000053,
    0x00000054, 0x000200f8, 0x00000053, 0x00050041, 0x0000002b, 0x00000061, 0x0000005d, 0x000000b1,
    0x0003003e, 0x00000061, 0x00000060, 0x00050080, 0x00000006, 0x00000063, 0x00000058, 0x000000b1,
    0x00050041, 0x0000002b, 0x00000065, 0x0000005d, 0x00000063, 0x0003003e, 0x00000065, 0x00000064,
    0x00050080, 0x00000006, 0x00000067, 0x000000b1, 0x0000002d, 0x000200f9, 0x00000052, 0x000200f8,
    0x00000054, 0x00050041, 0x0000006d, 0x0000006e, 0x0000006b, 0x00000025, 0x0003003e, 0x0000006e,
    0x0000006c, 0x00050041, 0x0000006d, 0x00000072, 0x0000006b, 0x0000002d, 0x0003003e, 0x00000072,
    0x00000071, 0x000100fd, 0x00010038,
];

// glslc --target-env=vulkan1.3 -O -fshader-stage=frag: flat color passthrough.
const FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000b,
    0x0000000e, 0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b,
    0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003d, 0x00000007, 0x0000000c, 0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd,
    0x00010038,
];

// glslc --target-env=vulkan1.3 -O: BDA load/store plus u32 and u64 atomics.
const BDA_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000051, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000b, 0x00020011, 0x0000000c, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0008000f, 0x00000005,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000019, 0x0000002f, 0x00060010, 0x00000004,
    0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c,
    0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x00000013, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000013, 0x00000002,
    0x00000023, 0x00000010, 0x00050048, 0x00000013, 0x00000003, 0x00000023, 0x00000018, 0x00040047,
    0x00000014, 0x00000006, 0x00000004, 0x00030047, 0x00000015, 0x00000002, 0x00050048, 0x00000015,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000017, 0x00000002, 0x00050048, 0x00000017,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000017, 0x00000001, 0x00000023, 0x00000004,
    0x00050048, 0x00000017, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000017, 0x00000003,
    0x00000023, 0x00000010, 0x00040047, 0x0000002f, 0x0000000b, 0x0000001a, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017,
    0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
    0x0000000d, 0x00000001, 0x00000006, 0x00030027, 0x00000011, 0x000014e5, 0x00030027, 0x00000012,
    0x000014e5, 0x0006001e, 0x00000013, 0x00000011, 0x00000011, 0x00000012, 0x00000006, 0x0003001d,
    0x00000014, 0x00000006, 0x0003001e, 0x00000015, 0x00000014, 0x00040020, 0x00000011, 0x000014e5,
    0x00000015, 0x00040015, 0x00000016, 0x00000040, 0x00000000, 0x0006001e, 0x00000017, 0x00000006,
    0x00000006, 0x00000016, 0x00000006, 0x00040020, 0x00000012, 0x000014e5, 0x00000017, 0x00040020,
    0x00000018, 0x00000009, 0x00000013, 0x0004003b, 0x00000018, 0x00000019, 0x00000009, 0x00040015,
    0x0000001a, 0x00000020, 0x00000001, 0x0004002b, 0x0000001a, 0x0000001b, 0x00000000, 0x00040020,
    0x0000001c, 0x00000009, 0x00000011, 0x00040020, 0x00000020, 0x000014e5, 0x00000006, 0x0004002b,
    0x0000001a, 0x00000023, 0x00000001, 0x0004002b, 0x00000006, 0x00000028, 0x00000003, 0x0004002b,
    0x0000001a, 0x0000002a, 0x00000003, 0x00040020, 0x0000002b, 0x00000009, 0x00000006, 0x0004003b,
    0x0000000a, 0x0000002f, 0x00000001, 0x0004002b, 0x0000001a, 0x00000034, 0x00000002, 0x00040020,
    0x00000035, 0x00000009, 0x00000012, 0x0004002b, 0x00000006, 0x0000003a, 0x00000001, 0x00040020,
    0x00000043, 0x000014e5, 0x00000016, 0x0004002b, 0x0000001a, 0x00000047, 0x00000020, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d,
    0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00050041,
    0x0000001c, 0x0000001d, 0x00000019, 0x0000001b, 0x0004003d, 0x00000011, 0x0000001e, 0x0000001d,
    0x00060041, 0x00000020, 0x00000021, 0x0000001e, 0x0000001b, 0x0000000f, 0x0006003d, 0x00000006,
    0x00000022, 0x00000021, 0x00000002, 0x00000004, 0x00050041, 0x0000001c, 0x00000024, 0x00000019,
    0x00000023, 0x0004003d, 0x00000011, 0x00000025, 0x00000024, 0x00050084, 0x00000006, 0x00000029,
    0x00000022, 0x00000028, 0x00050041, 0x0000002b, 0x0000002c, 0x00000019, 0x0000002a, 0x0004003d,
    0x00000006, 0x0000002d, 0x0000002c, 0x00050080, 0x00000006, 0x0000002e, 0x00000029, 0x0000002d,
    0x00050041, 0x0000000d, 0x00000030, 0x0000002f, 0x0000000c, 0x0004003d, 0x00000006, 0x00000031,
    0x00000030, 0x00050080, 0x00000006, 0x00000032, 0x0000002e, 0x00000031, 0x00060041, 0x00000020,
    0x00000033, 0x00000025, 0x0000001b, 0x0000000f, 0x0005003e, 0x00000033, 0x00000032, 0x00000002,
    0x00000004, 0x00050041, 0x00000035, 0x00000036, 0x00000019, 0x00000034, 0x0004003d, 0x00000012,
    0x00000037, 0x00000036, 0x00050041, 0x00000020, 0x00000038, 0x00000037, 0x0000001b, 0x000700ea,
    0x00000006, 0x0000003b, 0x00000038, 0x0000003a, 0x0000000c, 0x00000022, 0x00050041, 0x00000020,
    0x0000003e, 0x00000037, 0x00000023, 0x000700ef, 0x00000006, 0x00000040, 0x0000003e, 0x0000003a,
    0x0000000c, 0x00000022, 0x00050041, 0x00000043, 0x00000044, 0x00000037, 0x00000034, 0x00040071,
    0x00000016, 0x00000046, 0x00000022, 0x000500c4, 0x00000016, 0x00000048, 0x00000046, 0x00000047,
    0x00040071, 0x00000016, 0x0000004a, 0x0000000f, 0x000500c5, 0x00000016, 0x0000004b, 0x00000048,
    0x0000004a, 0x000700ef, 0x00000016, 0x0000004c, 0x00000044, 0x0000003a, 0x0000000c, 0x0000004b,
    0x00050041, 0x00000020, 0x0000004f, 0x00000037, 0x0000002a, 0x000700ea, 0x00000006, 0x00000050,
    0x0000004f, 0x0000003a, 0x0000000c, 0x0000003a, 0x000100fd, 0x00010038,
];

// glslc --target-env=vulkan1.3 -O: typed r32ui buffer slot 32 and 3D image slot 33.
const UAV_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000004c, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000002f, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b,
    0x00000022, 0x00000035, 0x00060010, 0x00000004, 0x00000011, 0x00000004, 0x00000004, 0x00000004,
    0x00040047, 0x0000000b, 0x0000000b, 0x0000001c, 0x00040047, 0x00000022, 0x00000021, 0x00000006,
    0x00040047, 0x00000022, 0x00000022, 0x00000000, 0x00040047, 0x00000035, 0x00000021, 0x00000001,
    0x00040047, 0x00000035, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000007, 0x00000006,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b,
    0x00000001, 0x0004002b, 0x00000006, 0x00000015, 0x00000008, 0x0004002b, 0x00000006, 0x0000001b,
    0x00000040, 0x00090019, 0x0000001e, 0x00000006, 0x00000005, 0x00000000, 0x00000000, 0x00000000,
    0x00000002, 0x00000021, 0x0004002b, 0x00000006, 0x0000001f, 0x00000021, 0x0004001c, 0x00000020,
    0x0000001e, 0x0000001f, 0x00040020, 0x00000021, 0x00000000, 0x00000020, 0x0004003b, 0x00000021,
    0x00000022, 0x00000000, 0x00040015, 0x00000023, 0x00000020, 0x00000001, 0x0004002b, 0x00000023,
    0x00000024, 0x00000020, 0x00040020, 0x00000025, 0x00000000, 0x0000001e, 0x0004002b, 0x00000006,
    0x0000002b, 0x9e3779b1, 0x0004002b, 0x00000006, 0x0000002d, 0xa5a50000, 0x00040017, 0x0000002f,
    0x00000006, 0x00000004, 0x00090019, 0x00000031, 0x00000006, 0x00000002, 0x00000000, 0x00000000,
    0x00000000, 0x00000002, 0x00000021, 0x0004002b, 0x00000006, 0x00000032, 0x00000022, 0x0004001c,
    0x00000033, 0x00000031, 0x00000032, 0x00040020, 0x00000034, 0x00000000, 0x00000033, 0x0004003b,
    0x00000034, 0x00000035, 0x00000000, 0x0004002b, 0x00000023, 0x00000036, 0x00000021, 0x00040020,
    0x00000037, 0x00000000, 0x00000031, 0x00040017, 0x0000003b, 0x00000023, 0x00000003, 0x0004002b,
    0x00000023, 0x00000041, 0x00000008, 0x0004002b, 0x00000023, 0x00000046, 0x00000010, 0x0004002b,
    0x00000006, 0x00000049, 0xc0de0000, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c, 0x0000000b, 0x00050051, 0x00000006,
    0x00000011, 0x0000000c, 0x00000000, 0x00050051, 0x00000006, 0x00000014, 0x0000000c, 0x00000001,
    0x00050084, 0x00000006, 0x00000016, 0x00000014, 0x00000015, 0x00050080, 0x00000006, 0x00000017,
    0x00000011, 0x00000016, 0x00050051, 0x00000006, 0x0000001a, 0x0000000c, 0x00000002, 0x00050084,
    0x00000006, 0x0000001c, 0x0000001a, 0x0000001b, 0x00050080, 0x00000006, 0x0000001d, 0x00000017,
    0x0000001c, 0x00050041, 0x00000025, 0x00000026, 0x00000022, 0x00000024, 0x0004003d, 0x0000001e,
    0x00000027, 0x00000026, 0x0004007c, 0x00000023, 0x00000029, 0x0000001d, 0x00050084, 0x00000006,
    0x0000002c, 0x0000001d, 0x0000002b, 0x000500c6, 0x00000006, 0x0000002e, 0x0000002c, 0x0000002d,
    0x00070050, 0x0000002f, 0x00000030, 0x0000002e, 0x0000002e, 0x0000002e, 0x0000002e, 0x00050063,
    0x00000027, 0x00000029, 0x00000030, 0x00002000, 0x00050041, 0x00000037, 0x00000038, 0x00000035,
    0x00000036, 0x0004003d, 0x00000031, 0x00000039, 0x00000038, 0x0004007c, 0x0000003b, 0x0000003c,
    0x0000000c, 0x000500c4, 0x00000006, 0x00000042, 0x00000014, 0x00000041, 0x000500c5, 0x00000006,
    0x00000043, 0x00000011, 0x00000042, 0x000500c4, 0x00000006, 0x00000047, 0x0000001a, 0x00000046,
    0x000500c5, 0x00000006, 0x00000048, 0x00000043, 0x00000047, 0x000500c6, 0x00000006, 0x0000004a,
    0x00000048, 0x00000049, 0x00070050, 0x0000002f, 0x0000004b, 0x0000004a, 0x0000004a, 0x0000004a,
    0x0000004a, 0x00050063, 0x00000039, 0x0000003c, 0x0000004b, 0x00002000, 0x000100fd, 0x00010038,
];

// glslc --target-env=vulkan1.3 -O: writes (5, 3, 2) indirect dispatch args via BDA.
const ARGS_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000001f, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x000014e4, 0x00000001, 0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
    0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030047, 0x00000007,
    0x00000002, 0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000009,
    0x00000006, 0x00000004, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a, 0x00000000,
    0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030027,
    0x00000006, 0x000014e5, 0x0003001e, 0x00000007, 0x00000006, 0x00040015, 0x00000008, 0x00000020,
    0x00000000, 0x0003001d, 0x00000009, 0x00000008, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020,
    0x00000006, 0x000014e5, 0x0000000a, 0x00040020, 0x0000000b, 0x00000009, 0x00000007, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x0004002b,
    0x00000008, 0x00000012, 0x00000005, 0x00040020, 0x00000013, 0x000014e5, 0x00000008, 0x0004002b,
    0x0000000d, 0x00000017, 0x00000001, 0x0004002b, 0x00000008, 0x00000018, 0x00000003, 0x0004002b,
    0x0000000d, 0x0000001c, 0x00000002, 0x0004002b, 0x00000008, 0x0000001d, 0x00000002, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f,
    0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000006, 0x00000011, 0x00000010, 0x00060041,
    0x00000013, 0x00000014, 0x00000011, 0x0000000e, 0x0000000e, 0x0005003e, 0x00000014, 0x00000012,
    0x00000002, 0x00000004, 0x00060041, 0x00000013, 0x00000019, 0x00000011, 0x0000000e, 0x00000017,
    0x0005003e, 0x00000019, 0x00000018, 0x00000002, 0x00000004, 0x00060041, 0x00000013, 0x0000001e,
    0x00000011, 0x0000000e, 0x0000001c, 0x0005003e, 0x0000001e, 0x0000001d, 0x00000002, 0x00000004,
    0x000100fd, 0x00010038,
];

// glslc --target-env=vulkan1.3 -O: counts and stamps each workgroup via BDA.
const STAMP_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000004b, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x000014e4, 0x00000001, 0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00000008,
    0x00000016, 0x00000024, 0x0000002a, 0x00060010, 0x00000004, 0x00000011, 0x00000020, 0x00000001,
    0x00000001, 0x00040047, 0x00000008, 0x0000000b, 0x0000001d, 0x00030047, 0x00000010, 0x00000002,
    0x00050048, 0x00000010, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000012, 0x00000006,
    0x00000004, 0x00040047, 0x00000013, 0x00000006, 0x00000004, 0x00030047, 0x00000014, 0x00000002,
    0x00050048, 0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000014, 0x00000001,
    0x00000023, 0x00000004, 0x00050048, 0x00000014, 0x00000002, 0x00000023, 0x00000010, 0x00040047,
    0x00000024, 0x0000000b, 0x0000001a, 0x00040047, 0x0000002a, 0x0000000b, 0x00000018, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040020, 0x00000007, 0x00000001, 0x00000006, 0x0004003b, 0x00000007, 0x00000008, 0x00000001,
    0x0004002b, 0x00000006, 0x0000000a, 0x00000000, 0x00020014, 0x0000000b, 0x00030027, 0x0000000f,
    0x000014e5, 0x0003001e, 0x00000010, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x00000003,
    0x0004001c, 0x00000012, 0x00000006, 0x00000011, 0x0003001d, 0x00000013, 0x00000006, 0x0005001e,
    0x00000014, 0x00000006, 0x00000012, 0x00000013, 0x00040020, 0x0000000f, 0x000014e5, 0x00000014,
    0x00040020, 0x00000015, 0x00000009, 0x00000010, 0x0004003b, 0x00000015, 0x00000016, 0x00000009,
    0x00040015, 0x00000017, 0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018, 0x00000000,
    0x00040020, 0x00000019, 0x00000009, 0x0000000f, 0x00040020, 0x0000001c, 0x000014e5, 0x00000006,
    0x0004002b, 0x00000006, 0x0000001e, 0x00000001, 0x00040017, 0x00000020, 0x00000006, 0x00000003,
    0x00040020, 0x00000023, 0x00000001, 0x00000020, 0x0004003b, 0x00000023, 0x00000024, 0x00000001,
    0x0004003b, 0x00000023, 0x0000002a, 0x00000001, 0x0004002b, 0x00000017, 0x0000003a, 0x00000002,
    0x0004002b, 0x00000006, 0x0000003c, 0xa5000000, 0x0004002b, 0x00000017, 0x0000003f, 0x00000010,
    0x0004002b, 0x00000017, 0x00000044, 0x00000008, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000006, 0x00000009, 0x00000008, 0x000500aa,
    0x0000000b, 0x0000000c, 0x00000009, 0x0000000a, 0x000300f7, 0x0000000e, 0x00000000, 0x000400fa,
    0x0000000c, 0x0000000d, 0x0000000e, 0x000200f8, 0x0000000d, 0x00050041, 0x00000019, 0x0000001a,
    0x00000016, 0x00000018, 0x0004003d, 0x0000000f, 0x0000001b, 0x0000001a, 0x00050041, 0x0000001c,
    0x0000001d, 0x0000001b, 0x00000018, 0x000700ea, 0x00000006, 0x0000001f, 0x0000001d, 0x0000001e,
    0x0000000a, 0x0000001e, 0x0004003d, 0x00000020, 0x00000025, 0x00000024, 0x00050051, 0x00000006,
    0x00000029, 0x00000025, 0x00000000, 0x00050041, 0x00000007, 0x0000002b, 0x0000002a, 0x0000000a,
    0x0004003d, 0x00000006, 0x0000002c, 0x0000002b, 0x00050051, 0x00000006, 0x0000002e, 0x00000025,
    0x00000001, 0x00050041, 0x00000007, 0x0000002f, 0x0000002a, 0x0000001e, 0x0004003d, 0x00000006,
    0x00000030, 0x0000002f, 0x00050051, 0x00000006, 0x00000033, 0x00000025, 0x00000002, 0x00050084,
    0x00000006, 0x00000034, 0x00000030, 0x00000033, 0x00050080, 0x00000006, 0x00000035, 0x0000002e,
    0x00000034, 0x00050084, 0x00000006, 0x00000036, 0x0000002c, 0x00000035, 0x00050080, 0x00000006,
    0x00000037, 0x00000029, 0x00000036, 0x000500c4, 0x00000006, 0x00000040, 0x00000033, 0x0000003f,
    0x000500c5, 0x00000006, 0x00000041, 0x0000003c, 0x00000040, 0x000500c4, 0x00000006, 0x00000045,
    0x0000002e, 0x00000044, 0x000500c5, 0x00000006, 0x00000046, 0x00000041, 0x00000045, 0x000500c5,
    0x00000006, 0x00000049, 0x00000046, 0x00000029, 0x00060041, 0x0000001c, 0x0000004a, 0x0000001b,
    0x0000003a, 0x00000037, 0x0005003e, 0x0000004a, 0x00000049, 0x00000002, 0x00000004, 0x000200f9,
    0x0000000e, 0x000200f8, 0x0000000e, 0x000100fd, 0x00010038,
];

const HASH_MESH: u64 = 0xA403_0001;
const HASH_FRAG: u64 = 0xA403_0002;
const HASH_BDA: u64 = 0xA403_0003;
const HASH_UAV: u64 = 0xA403_0004;
const HASH_ARGS: u64 = 0xA403_0005;
const HASH_STAMP: u64 = 0xA403_0006;
const HASH_MESH_PIPELINE: u64 = 0xA403_0010;

const SLOT_TYPED_BUFFER: u32 = 32;
const SLOT_VOLUME: u32 = 33;
const SENTINEL: u32 = 0xDEAD_BEEF;

fn spirv(words: &[u32], label: &str) -> Arc<[u8]> {
    let bytes = words_to_bytes(words);
    validate_spirv_bytes(&bytes, label);
    Arc::from(bytes)
}

fn shader(words: &[u32], stage: ShaderStage, hash: u64, label: &str) -> ShaderBytecode {
    ShaderBytecode {
        target: ShaderTarget::Spirv,
        stage,
        bytes: spirv(words, label),
        hash,
        required_subgroup_size: None,
    }
}

fn compute_pso(backend: &VulkanBackend, words: &[u32], hash: u64, label: &str) -> PipelineId {
    backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: shader(words, ShaderStage::Compute, hash, label),
            schema: StageBindingSchema::default(),
            cache_key: hash,
        })
        .unwrap_or_else(|e| panic!("create_compute_pipeline {label} failed: {e:?}"))
}

fn tex_barrier(
    image: ImageId,
    sync: [BarrierSync; 2],
    access: [BarrierAccess; 2],
    layout: [BarrierLayout; 2],
) -> TextureBarrier {
    TextureBarrier {
        sync: [sync[0].0, sync[1].0],
        access: [access[0].0, access[1].0],
        layout: [layout[0].0, layout[1].0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: false,
    }
}

struct Rig {
    backend: &'static VulkanBackend,
    cmd: CmdListHandle,
    bufs: Vec<BufferId>,
}

impl Rig {
    fn new(backend: &'static VulkanBackend) -> Self {
        let cmd = backend
            .create_cmd_list(QueueKind::Graphics, true)
            .expect("create_cmd_list failed");
        Self {
            backend,
            cmd,
            bufs: Vec::new(),
        }
    }

    fn track(&mut self, buf: BufferId) -> BufferId {
        self.bufs.push(buf);
        buf
    }

    fn readback_buffer(&mut self, bytes: u64) -> BufferId {
        let buf = self
            .backend
            .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false)
            .expect("create readback buffer failed");
        self.track(buf)
    }

    fn card(&mut self, words: &[u32]) -> BufferId {
        let bytes = (words.len() * 4) as u64;
        let upload = self
            .backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
            .expect("create upload buffer failed");
        self.track(upload);
        unsafe {
            let ptr = self.backend.buffer_mapped_ptr(upload).expect("upload mapped ptr");
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, bytes as usize);
        }
        let card = self
            .backend
            .create_buffer(MemoryKind::Card, MemoryPool::Bind, bytes, true, false)
            .expect("create card buffer failed");
        self.track(card);
        self.backend.cmd_copy_buffer_region(self.cmd, card, 0, upload, 0, bytes);
        self.barrier_buffer(
            card,
            bytes,
            [BarrierSync::COPY, BarrierSync::COMPUTE_SHADING],
            [BarrierAccess::COPY_DEST, BarrierAccess::UNORDERED_ACCESS],
        );
        card
    }

    fn barrier_buffer(
        &self,
        buffer: BufferId,
        size: u64,
        sync: [BarrierSync; 2],
        access: [BarrierAccess; 2],
    ) {
        self.backend.cmd_barrier(
            self.cmd,
            &[],
            &[],
            &[BufferBarrier {
                sync: [sync[0].0, sync[1].0],
                access: [access[0].0, access[1].0],
                buffer,
                offset: 0,
                size,
            }],
        );
    }

    fn readback_compute_buffer(&mut self, src: BufferId, bytes: u64) -> BufferId {
        self.barrier_buffer(
            src,
            bytes,
            [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
            [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::COPY_SOURCE],
        );
        let rb = self.readback_buffer(bytes);
        self.backend.cmd_copy_buffer_region(self.cmd, rb, 0, src, 0, bytes);
        rb
    }

    fn finish(&self) {
        submit_and_wait(self.backend, QueueKind::Graphics, self.cmd);
    }

    fn bytes(&self, rb: BufferId, len: usize) -> Vec<u8> {
        let ptr = self.backend.buffer_mapped_ptr(rb).expect("readback mapped ptr");
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    fn words(&self, rb: BufferId, count: usize) -> Vec<u32> {
        self.bytes(rb, count * 4)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.backend.destroy_cmd_list(self.cmd);
        for &buf in &self.bufs {
            self.backend.destroy_buffer(buf);
        }
    }
}

const MESH_DIM: u32 = 16;
const RT_BACKGROUND: [u8; 4] = [0, 255, 0, 255];
const RT_TRI_A: [u8; 4] = [255, 0, 0, 255];
const RT_TRI_B: [u8; 4] = [0, 0, 255, 255];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cover {
    TriA,
    TriB,
    Background,
    OnDiagonalEdge,
}

fn cover(x: u32, y: u32) -> Cover {
    let s = x + y;
    if x >= 1 && y >= 1 && s <= 7 {
        return if s == 7 { Cover::OnDiagonalEdge } else { Cover::TriA };
    }
    if x >= 9 && y >= 9 && s <= 23 {
        return if s == 23 { Cover::OnDiagonalEdge } else { Cover::TriB };
    }
    Cover::Background
}

fn target_desc(format: DxgiFormat, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(MESH_DIM),
        height: MESH_DIM,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags,
    }
}

fn mesh_pipeline(backend: &VulkanBackend) -> PipelineId {
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let keep = DepthStencilOpDesc {
        stencil_fail_op: 1,
        stencil_depth_fail_op: 1,
        stencil_pass_op: 1,
        stencil_func: 8,
    };
    backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: None,
            ms: Some(shader(MESH_SPV, ShaderStage::Mesh, HASH_MESH, "mesh")),
            ps: Some(shader(FRAG_SPV, ShaderStage::Pixel, HASH_FRAG, "frag")),
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                depth_clip_enable: 1,
                ..RasterizerDesc::default()
            },
            depth_stencil: DepthStencilDesc1 {
                base: DepthStencilDesc {
                    depth_enable: 1,
                    depth_write_mask: 1,
                    depth_func: 2,
                    stencil_enable: 0,
                    stencil_read_mask: 0xFF,
                    stencil_write_mask: 0xFF,
                    front_face: keep,
                    back_face: keep,
                },
                depth_bounds_test_enable: 0,
            },
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::D32_FLOAT,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: HASH_MESH_PIPELINE,
        })
        .expect("create mesh graphics pipeline failed")
}

#[test]
fn vk_mesh_shader_triangles_color_and_depth_readback() {
    let backend = shared_backend();
    if !backend.capabilities().mesh_shaders {
        return;
    }

    let rt_desc = target_desc(DxgiFormat::R8G8B8A8_UNORM, FLAG_ALLOW_RENDER_TARGET);
    let depth_desc = target_desc(DxgiFormat::D32_FLOAT, FLAG_ALLOW_DEPTH_STENCIL);
    let rt = backend
        .create_image(MemoryPool::Textures, &rt_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create RT failed");
    let depth = backend
        .create_image(MemoryPool::Textures, &depth_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create depth failed");
    let mut rt_fp = [PlacedSubresourceFootprint::default(); 1];
    let rt_bytes = backend.copyable_footprints(&rt_desc, 0, 1, 0, &mut rt_fp);
    let mut depth_fp = [PlacedSubresourceFootprint::default(); 1];
    let depth_bytes = backend.copyable_footprints(&depth_desc, 0, 1, 0, &mut depth_fp);

    let pso = mesh_pipeline(backend);
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let dsv = DsvDesc {
        format: DxgiFormat::D32_FLOAT,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let mut rig = Rig::new(backend);
    let rt_rb = rig.readback_buffer(rt_bytes);
    let depth_rb = rig.readback_buffer(depth_bytes);
    let cmd = rig.cmd;
    backend.cmd_barrier(
        cmd,
        &[],
        &[
            TextureBarrier {
                discard: true,
                ..tex_barrier(
                    rt,
                    [BarrierSync::NONE, BarrierSync::RENDER_TARGET],
                    [BarrierAccess::NO_ACCESS, BarrierAccess::RENDER_TARGET],
                    [BarrierLayout::UNDEFINED, BarrierLayout::RENDER_TARGET],
                )
            },
            TextureBarrier {
                discard: true,
                ..tex_barrier(
                    depth,
                    [BarrierSync::NONE, BarrierSync::DEPTH_STENCIL],
                    [BarrierAccess::NO_ACCESS, BarrierAccess::DEPTH_STENCIL_WRITE],
                    [BarrierLayout::UNDEFINED, BarrierLayout::DEPTH_STENCIL_WRITE],
                )
            },
        ],
        &[],
    );
    backend.cmd_clear_rtv(cmd, rt, &rtv, [0.0, 1.0, 0.0, 1.0], &[]);
    backend.cmd_clear_dsv(cmd, depth, &dsv, 1, 1.0, 0, &[]);
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], Some((depth, dsv)));
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: MESH_DIM as f32,
            height: MESH_DIM as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    backend.cmd_set_scissors(
        cmd,
        &[Rect { left: 0, top: 0, right: MESH_DIM as i32, bottom: MESH_DIM as i32 }],
    );
    backend.cmd_dispatch_mesh(cmd, 1, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[
            tex_barrier(
                rt,
                [BarrierSync::RENDER_TARGET, BarrierSync::COPY],
                [BarrierAccess::RENDER_TARGET, BarrierAccess::COPY_SOURCE],
                [BarrierLayout::RENDER_TARGET, BarrierLayout::COPY_SOURCE],
            ),
            tex_barrier(
                depth,
                [BarrierSync::DEPTH_STENCIL, BarrierSync::COPY],
                [BarrierAccess::DEPTH_STENCIL_WRITE, BarrierAccess::COPY_SOURCE],
                [BarrierLayout::DEPTH_STENCIL_WRITE, BarrierLayout::COPY_SOURCE],
            ),
        ],
        &[],
    );
    for (image, buffer, footprint) in [(rt, rt_rb, rt_fp[0]), (depth, depth_rb, depth_fp[0])] {
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::PlacedFootprint { buffer, footprint },
            [0, 0, 0],
            &TextureCopyLocation::SubresourceIndex { image, subresource: 0 },
            None,
        );
    }
    rig.finish();

    let color = rig.bytes(rt_rb, rt_bytes as usize);
    let depth_raw = rig.bytes(depth_rb, depth_bytes as usize);
    backend.destroy_pipeline(pso);
    backend.destroy_image(depth);
    backend.destroy_image(rt);

    let (color_pitch, depth_pitch) = (
        rt_fp[0].footprint.row_pitch as usize,
        depth_fp[0].footprint.row_pitch as usize,
    );
    let (mut tri_a, mut tri_b, mut background) = (0, 0, 0);
    for y in 0..MESH_DIM {
        for x in 0..MESH_DIM {
            let kind = cover(x, y);
            let (want_color, want_depth) = match kind {
                Cover::TriA => (RT_TRI_A, 0.25f32),
                Cover::TriB => (RT_TRI_B, 0.75f32),
                Cover::Background => (RT_BACKGROUND, 1.0f32),
                Cover::OnDiagonalEdge => continue,
            };
            match kind {
                Cover::TriA => tri_a += 1,
                Cover::TriB => tri_b += 1,
                _ => background += 1,
            }
            let c = y as usize * color_pitch + x as usize * 4;
            assert_eq!(color[c..c + 4], want_color, "color at ({x}, {y}) {kind:?}");
            let d = y as usize * depth_pitch + x as usize * 4;
            let got_depth = f32::from_bits(u32::from_le_bytes([
                depth_raw[d],
                depth_raw[d + 1],
                depth_raw[d + 2],
                depth_raw[d + 3],
            ]));
            assert_eq!(
                got_depth.to_bits(),
                want_depth.to_bits(),
                "depth at ({x}, {y}) {kind:?}: got {got_depth}"
            );
        }
    }
    assert_eq!((tri_a, tri_b), (15, 15), "interior pixel counts per triangle");
    assert!(background > 150, "background pixel count {background}");
}

fn bda_atomics(backend: &'static VulkanBackend) {
    const GROUPS: usize = 8;
    const COUNT: usize = GROUPS * 64;
    const SEED: u32 = 0x1000;
    let src: Vec<u32> = (0..COUNT as u32)
        .map(|i| i.wrapping_mul(0x9E37_79B1) ^ 0x1234_5678)
        .collect();

    let pso = compute_pso(backend, BDA_SPV, HASH_BDA, "bda");
    let mut rig = Rig::new(backend);
    let src_buf = rig.card(&src);
    let dst_buf = rig.card(&[SENTINEL; COUNT]);
    let slots_buf = rig.card(&[0u32; 8]);
    let cmd = rig.cmd;
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_root_cbv(cmd, true, 0, backend.buffer_gpu_address(src_buf));
    backend.cmd_set_root_cbv(cmd, true, 1, backend.buffer_gpu_address(dst_buf));
    let slots_va = backend.buffer_gpu_address(slots_buf);
    backend.cmd_set_root_constants(
        cmd,
        true,
        0,
        &[slots_va as u32, (slots_va >> 32) as u32, SEED],
        0,
    );
    backend.cmd_dispatch(cmd, GROUPS as u32, 1, 1);
    let dst_rb = rig.readback_compute_buffer(dst_buf, (COUNT * 4) as u64);
    let slots_rb = rig.readback_compute_buffer(slots_buf, 32);
    rig.finish();
    let dst = rig.words(dst_rb, COUNT);
    let slots = rig.words(slots_rb, 8);
    backend.destroy_pipeline(pso);

    for (i, &v) in src.iter().enumerate() {
        let want = v.wrapping_mul(3).wrapping_add(SEED).wrapping_add((i / 64) as u32);
        assert_eq!(dst[i], want, "BDA store at element {i}");
    }
    let want_sum = src.iter().fold(0u32, |a, &v| a.wrapping_add(v));
    let want_max = *src.iter().max().expect("src not empty");
    let want_packed = src
        .iter()
        .enumerate()
        .map(|(i, &v)| (u64::from(v) << 32) | i as u64)
        .max()
        .expect("src not empty");
    let packed = u64::from(slots[2]) | (u64::from(slots[3]) << 32);
    assert_eq!(slots[0], want_sum, "cross-workgroup atomicAdd sum");
    assert_eq!(slots[1], want_max, "cross-workgroup atomicMax u32");
    assert_eq!(packed, want_packed, "cross-workgroup atomicMax u64");
    assert_eq!(slots[4], COUNT as u32, "atomicAdd invocation count");
    assert!(slots[5..].iter().all(|&w| w == 0), "stray slot writes: {slots:x?}");
}

fn typed_uav_and_volume(backend: &'static VulkanBackend) {
    const BUF_WORDS: usize = 8 * 8 * 4;
    let vol_desc = ResourceDesc {
        dimension: DIM_TEXTURE3D,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 4,
        mip_levels: 1,
        format: DxgiFormat::R32_UINT,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let volume = backend
        .create_image(MemoryPool::Textures, &vol_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create 3D volume failed");
    let mut fp = [PlacedSubresourceFootprint::default(); 1];
    let vol_bytes = backend.copyable_footprints(&vol_desc, 0, 1, 0, &mut fp);
    let (heap, _) = backend
        .create_descriptor_heap(DescHeapKind::View, 64)
        .expect("create_descriptor_heap failed");
    let pso = compute_pso(backend, UAV_SPV, HASH_UAV, "uav");

    let mut rig = Rig::new(backend);
    let typed = rig.card(&[SENTINEL; BUF_WORDS]);
    backend.write_uav_buffer(
        heap,
        SLOT_TYPED_BUFFER,
        typed,
        &BufferUavDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 0,
            num_elements: BUF_WORDS as u32,
            structure_byte_stride: 0,
            flags: 0,
            ..BufferUavDesc::default()
        },
    );
    backend.write_uav_image(
        heap,
        SLOT_VOLUME,
        volume,
        &ImageUavDesc {
            format: DxgiFormat::R32_UINT,
            dimension: 8,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            plane_slice: 0,
        },
    );
    let cmd = rig.cmd;
    backend.cmd_barrier(
        cmd,
        &[],
        &[tex_barrier(
            volume,
            [BarrierSync::NONE, BarrierSync::COMPUTE_SHADING],
            [BarrierAccess::NO_ACCESS, BarrierAccess::UNORDERED_ACCESS],
            [BarrierLayout::UNDEFINED, BarrierLayout::UNORDERED_ACCESS],
        )],
        &[],
    );
    backend.cmd_set_descriptor_heaps(cmd, Some(heap), None);
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_dispatch(cmd, 2, 2, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[tex_barrier(
            volume,
            [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
            [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::COPY_SOURCE],
            [BarrierLayout::UNORDERED_ACCESS, BarrierLayout::COPY_SOURCE],
        )],
        &[],
    );
    let typed_rb = rig.readback_compute_buffer(typed, (BUF_WORDS * 4) as u64);
    let full_rb = rig.readback_buffer(vol_bytes);
    let slice_rb = rig.readback_buffer(vol_bytes);
    let src = TextureCopyLocation::SubresourceIndex { image: volume, subresource: 0 };
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: full_rb, footprint: fp[0] },
        [0, 0, 0],
        &src,
        None,
    );
    let slice_z = 2u32;
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: slice_rb, footprint: fp[0] },
        [0, 0, 0],
        &src,
        Some(Box3d { left: 0, top: 0, front: slice_z, right: 8, bottom: 8, back: slice_z + 1 }),
    );
    rig.finish();
    let typed_words = rig.words(typed_rb, BUF_WORDS);
    let full = rig.bytes(full_rb, vol_bytes as usize);
    let slice = rig.bytes(slice_rb, vol_bytes as usize);
    backend.destroy_pipeline(pso);
    backend.destroy_descriptor_heap(heap);
    backend.destroy_image(volume);

    for (idx, &got) in typed_words.iter().enumerate() {
        let want = (idx as u32).wrapping_mul(0x9E37_79B1) ^ 0xA5A5_0000;
        assert_eq!(got, want, "typed UAV buffer element {idx}");
    }
    let (pitch, rows) = (fp[0].footprint.row_pitch as usize, fp[0].footprint.height as usize);
    let texel = |bytes: &[u8], x: usize, y: usize, z: usize| {
        let at = z * rows * pitch + y * pitch + x * 4;
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    let expected = |x: usize, y: usize, z: usize| ((x | (y << 8) | (z << 16)) as u32) ^ 0xC0DE_0000;
    for z in 0..4 {
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(texel(&full, x, y, z), expected(x, y, z), "3D texel ({x}, {y}, {z})");
            }
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let want = expected(x, y, slice_z as usize);
            assert_eq!(texel(&slice, x, y, 0), want, "slice z={slice_z} texel ({x}, {y})");
        }
    }
}

fn indirect_dispatch(backend: &'static VulkanBackend) {
    const GRID: [u32; 3] = [5, 3, 2];
    const TOTAL: usize = 30;
    const OUT_WORDS: usize = 4 + 36;
    let args_pso = compute_pso(backend, ARGS_SPV, HASH_ARGS, "args");
    let stamp_pso = compute_pso(backend, STAMP_SPV, HASH_STAMP, "stamp");
    let sig = backend
        .create_command_signature(IndirectKind::Dispatch, 12)
        .expect("create_command_signature failed");

    let mut rig = Rig::new(backend);
    let args = rig.card(&[0u32; 4]);
    let out = rig.card(&{
        let mut init = [SENTINEL; OUT_WORDS];
        init[0] = 0;
        init
    });
    let cmd = rig.cmd;
    backend.cmd_set_pipeline(cmd, args_pso);
    backend.cmd_set_root_cbv(cmd, true, 0, backend.buffer_gpu_address(args));
    backend.cmd_dispatch(cmd, 1, 1, 1);
    rig.barrier_buffer(
        args,
        16,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::EXECUTE_INDIRECT],
        [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::INDIRECT_ARGUMENT],
    );
    backend.cmd_set_pipeline(cmd, stamp_pso);
    backend.cmd_set_root_cbv(cmd, true, 0, backend.buffer_gpu_address(out));
    backend.cmd_execute_indirect(cmd, sig, 1, args, 0, None);
    let out_rb = rig.readback_compute_buffer(out, (OUT_WORDS * 4) as u64);
    rig.barrier_buffer(
        args,
        16,
        [BarrierSync::EXECUTE_INDIRECT, BarrierSync::COPY],
        [BarrierAccess::INDIRECT_ARGUMENT, BarrierAccess::COPY_SOURCE],
    );
    let args_rb = rig.readback_buffer(16);
    backend.cmd_copy_buffer_region(cmd, args_rb, 0, args, 0, 16);
    rig.finish();
    let got = rig.words(out_rb, OUT_WORDS);
    let got_args = rig.words(args_rb, 4);
    backend.destroy_command_signature(sig);
    backend.destroy_pipeline(stamp_pso);
    backend.destroy_pipeline(args_pso);

    assert_eq!(got_args[..3], GRID, "GPU-written indirect args");
    assert_eq!(got[0], TOTAL as u32, "workgroups executed by indirect dispatch");
    assert!(got[1..4].iter().all(|&w| w == SENTINEL), "pad words touched: {got:x?}");
    for z in 0..GRID[2] {
        for y in 0..GRID[1] {
            for x in 0..GRID[0] {
                let slot = (x + GRID[0] * (y + GRID[1] * z)) as usize;
                let want = 0xA500_0000 | (z << 16) | (y << 8) | x;
                assert_eq!(got[4 + slot], want, "stamp for workgroup ({x}, {y}, {z})");
            }
        }
    }
    assert!(
        got[4 + TOTAL..].iter().all(|&w| w == SENTINEL),
        "guard slots written past the dispatch grid: {:x?}",
        &got[4 + TOTAL..]
    );
}

#[test]
fn vk_bda_atomics_typed_uav_volume_and_indirect_dispatch() {
    let backend = shared_backend();
    bda_atomics(backend);
    typed_uav_and_volume(backend);
    indirect_dispatch(backend);
}
