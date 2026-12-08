use std::io::Write as _;
use std::process::{Command, Stdio};

use super::*;

const SHADER_HASH: u64 = 0xA402_0001;
const TLAS_SLOT: u32 = 16;
const RAY_COUNT: usize = 16;
const TOL: f64 = 1e-4;

const RAY_QUERY_GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = 16) in;
layout(set = 0, binding = 5) uniform accelerationStructureEXT tlas[];
struct RayIn { vec3 o; float tmin; vec3 d; float tmax; uint mask; uint p0; uint p1; uint p2; };
struct HitOut { uint hit; uint custom_id; uint prim; float t; float u; float v; uint inst; uint pad; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RayBuf { RayIn r[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer HitBuf { HitOut h[]; };
layout(push_constant, scalar) uniform Push { RayBuf rays; HitBuf hits; uint count; uint slot; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    RayIn r = pc.rays.r[i];
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas[nonuniformEXT(pc.slot)], gl_RayFlagsNoneEXT, r.mask, r.o, r.tmin, r.d, r.tmax);
    while (rayQueryProceedEXT(rq)) {}
    HitOut o = HitOut(0u, 0u, 0u, 0.0, 0.0, 0.0, 0u, 0u);
    if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        o = HitOut(1u, uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true)),
                   uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true)),
                   rayQueryGetIntersectionTEXT(rq, true), b.x, b.y,
                   uint(rayQueryGetIntersectionInstanceIdEXT(rq, true)), 0u);
    }
    pc.hits.h[i] = o;
}
"#;

const REQUIRED_OPS: [(u32, &str); 5] = [
    (4473, "OpRayQueryInitializeKHR"),
    (4477, "OpRayQueryProceedKHR"),
    (4479, "OpRayQueryGetIntersectionTypeKHR"),
    (6018, "OpRayQueryGetIntersectionTKHR"),
    (6024, "OpRayQueryGetIntersectionBarycentricsKHR"),
];

// glslc --target-env=vulkan1.3 -fshader-stage=comp RAY_QUERY_GLSL
const RAY_QUERY_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000007b, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x00001178, 0x00020011, 0x000014b5, 0x00020011, 0x000014b6, 0x00020011, 0x000014e3, 0x0006000a,
    0x5f565053, 0x5f52484b, 0x5f796172, 0x72657571, 0x00000079, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0009000f, 0x00000005,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001d, 0x00000036, 0x0000003a, 0x00060010,
    0x00000004, 0x00000011, 0x00000010, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001cc,
    0x00070004, 0x455f4c47, 0x625f5458, 0x65666675, 0x65725f72, 0x65726566, 0x0065636e, 0x00080004,
    0x455f4c47, 0x6e5f5458, 0x6e756e6f, 0x726f6669, 0x75715f6d, 0x66696c61, 0x00726569, 0x00060004,
    0x455f4c47, 0x725f5458, 0x715f7961, 0x79726575, 0x00000000, 0x00080004, 0x455f4c47, 0x735f5458,
    0x616c6163, 0x6c625f72, 0x5f6b636f, 0x6f79616c, 0x00007475, 0x000a0004, 0x475f4c47, 0x4c474f4f,
    0x70635f45, 0x74735f70, 0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365, 0x00006576, 0x00080004,
    0x475f4c47, 0x4c474f4f, 0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572, 0x00657669, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000069, 0x00080005, 0x0000000b,
    0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00040005, 0x00000013,
    0x68737550, 0x00000000, 0x00050006, 0x00000013, 0x00000000, 0x73796172, 0x00000000, 0x00050006,
    0x00000013, 0x00000001, 0x73746968, 0x00000000, 0x00050006, 0x00000013, 0x00000002, 0x6e756f63,
    0x00000074, 0x00050006, 0x00000013, 0x00000003, 0x746f6c73, 0x00000000, 0x00040005, 0x00000016,
    0x49796152, 0x0000006e, 0x00040006, 0x00000016, 0x00000000, 0x0000006f, 0x00050006, 0x00000016,
    0x00000001, 0x6e696d74, 0x00000000, 0x00040006, 0x00000016, 0x00000002, 0x00000064, 0x00050006,
    0x00000016, 0x00000003, 0x78616d74, 0x00000000, 0x00050006, 0x00000016, 0x00000004, 0x6b73616d,
    0x00000000, 0x00040006, 0x00000016, 0x00000005, 0x00003070, 0x00040006, 0x00000016, 0x00000006,
    0x00003170, 0x00040006, 0x00000016, 0x00000007, 0x00003270, 0x00040005, 0x00000018, 0x42796152,
    0x00006675, 0x00040006, 0x00000018, 0x00000000, 0x00000072, 0x00040005, 0x00000019, 0x4f746948,
    0x00007475, 0x00040006, 0x00000019, 0x00000000, 0x00746968, 0x00060006, 0x00000019, 0x00000001,
    0x74737563, 0x695f6d6f, 0x00000064, 0x00050006, 0x00000019, 0x00000002, 0x6d697270, 0x00000000,
    0x00040006, 0x00000019, 0x00000003, 0x00000074, 0x00040006, 0x00000019, 0x00000004, 0x00000075,
    0x00040006, 0x00000019, 0x00000005, 0x00000076, 0x00050006, 0x00000019, 0x00000006, 0x74736e69,
    0x00000000, 0x00040006, 0x00000019, 0x00000007, 0x00646170, 0x00040005, 0x0000001b, 0x42746948,
    0x00006675, 0x00040006, 0x0000001b, 0x00000000, 0x00000068, 0x00030005, 0x0000001d, 0x00006370,
    0x00040005, 0x00000028, 0x49796152, 0x0000006e, 0x00040006, 0x00000028, 0x00000000, 0x0000006f,
    0x00050006, 0x00000028, 0x00000001, 0x6e696d74, 0x00000000, 0x00040006, 0x00000028, 0x00000002,
    0x00000064, 0x00050006, 0x00000028, 0x00000003, 0x78616d74, 0x00000000, 0x00050006, 0x00000028,
    0x00000004, 0x6b73616d, 0x00000000, 0x00040006, 0x00000028, 0x00000005, 0x00003070, 0x00040006,
    0x00000028, 0x00000006, 0x00003170, 0x00040006, 0x00000028, 0x00000007, 0x00003270, 0x00030005,
    0x0000002a, 0x00000072, 0x00030005, 0x00000036, 0x00007172, 0x00040005, 0x0000003a, 0x73616c74,
    0x00000000, 0x00040005, 0x00000056, 0x4f746948, 0x00007475, 0x00040006, 0x00000056, 0x00000000,
    0x00746968, 0x00060006, 0x00000056, 0x00000001, 0x74737563, 0x695f6d6f, 0x00000064, 0x00050006,
    0x00000056, 0x00000002, 0x6d697270, 0x00000000, 0x00040006, 0x00000056, 0x00000003, 0x00000074,
    0x00040006, 0x00000056, 0x00000004, 0x00000075, 0x00040006, 0x00000056, 0x00000005, 0x00000076,
    0x00050006, 0x00000056, 0x00000006, 0x74736e69, 0x00000000, 0x00040006, 0x00000056, 0x00000007,
    0x00646170, 0x00030005, 0x00000058, 0x0000006f, 0x00030005, 0x00000062, 0x00000062, 0x00040047,
    0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000013, 0x00000001, 0x00000023, 0x00000008,
    0x00050048, 0x00000013, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000013, 0x00000003,
    0x00000023, 0x00000014, 0x00050048, 0x00000016, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x00000023, 0x0000000c, 0x00050048, 0x00000016, 0x00000002, 0x00000023,
    0x00000010, 0x00050048, 0x00000016, 0x00000003, 0x00000023, 0x0000001c, 0x00050048, 0x00000016,
    0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x00000016, 0x00000005, 0x00000023, 0x00000024,
    0x00050048, 0x00000016, 0x00000006, 0x00000023, 0x00000028, 0x00050048, 0x00000016, 0x00000007,
    0x00000023, 0x0000002c, 0x00040047, 0x00000017, 0x00000006, 0x00000030, 0x00030047, 0x00000018,
    0x00000002, 0x00040048, 0x00000018, 0x00000000, 0x00000018, 0x00050048, 0x00000018, 0x00000000,
    0x00000023, 0x00000000, 0x00050048, 0x00000019, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x00000019, 0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x00000019, 0x00000002, 0x00000023,
    0x00000008, 0x00050048, 0x00000019, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000019,
    0x00000004, 0x00000023, 0x00000010, 0x00050048, 0x00000019, 0x00000005, 0x00000023, 0x00000014,
    0x00050048, 0x00000019, 0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x00000019, 0x00000007,
    0x00000023, 0x0000001c, 0x00040047, 0x0000001a, 0x00000006, 0x00000020, 0x00030047, 0x0000001b,
    0x00000002, 0x00040048, 0x0000001b, 0x00000000, 0x00000019, 0x00050048, 0x0000001b, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x0000003a, 0x00000021, 0x00000005, 0x00040047, 0x0000003a,
    0x00000022, 0x00000000, 0x00030047, 0x0000003e, 0x000014b4, 0x00030047, 0x00000040, 0x000014b4,
    0x00030047, 0x00000041, 0x000014b4, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006,
    0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009,
    0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000,
    0x00040020, 0x0000000d, 0x00000001, 0x00000006, 0x00030027, 0x00000011, 0x000014e5, 0x00030027,
    0x00000012, 0x000014e5, 0x0006001e, 0x00000013, 0x00000011, 0x00000012, 0x00000006, 0x00000006,
    0x00030016, 0x00000014, 0x00000020, 0x00040017, 0x00000015, 0x00000014, 0x00000003, 0x000a001e,
    0x00000016, 0x00000015, 0x00000014, 0x00000015, 0x00000014, 0x00000006, 0x00000006, 0x00000006,
    0x00000006, 0x0003001d, 0x00000017, 0x00000016, 0x0003001e, 0x00000018, 0x00000017, 0x00040020,
    0x00000011, 0x000014e5, 0x00000018, 0x000a001e, 0x00000019, 0x00000006, 0x00000006, 0x00000006,
    0x00000014, 0x00000014, 0x00000014, 0x00000006, 0x00000006, 0x0003001d, 0x0000001a, 0x00000019,
    0x0003001e, 0x0000001b, 0x0000001a, 0x00040020, 0x00000012, 0x000014e5, 0x0000001b, 0x00040020,
    0x0000001c, 0x00000009, 0x00000013, 0x0004003b, 0x0000001c, 0x0000001d, 0x00000009, 0x00040015,
    0x0000001e, 0x00000020, 0x00000001, 0x0004002b, 0x0000001e, 0x0000001f, 0x00000002, 0x00040020,
    0x00000020, 0x00000009, 0x00000006, 0x00020014, 0x00000023, 0x000a001e, 0x00000028, 0x00000015,
    0x00000014, 0x00000015, 0x00000014, 0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x00040020,
    0x00000029, 0x00000007, 0x00000028, 0x0004002b, 0x0000001e, 0x0000002b, 0x00000000, 0x00040020,
    0x0000002c, 0x00000009, 0x00000011, 0x00040020, 0x00000030, 0x000014e5, 0x00000016, 0x00021178,
    0x00000034, 0x00040020, 0x00000035, 0x00000006, 0x00000034, 0x0004003b, 0x00000035, 0x00000036,
    0x00000006, 0x000214dd, 0x00000037, 0x0003001d, 0x00000038, 0x00000037, 0x00040020, 0x00000039,
    0x00000000, 0x00000038, 0x0004003b, 0x00000039, 0x0000003a, 0x00000000, 0x0004002b, 0x0000001e,
    0x0000003b, 0x00000003, 0x00040020, 0x0000003f, 0x00000000, 0x00000037, 0x0004002b, 0x0000001e,
    0x00000042, 0x00000004, 0x00040020, 0x00000045, 0x00000007, 0x00000015, 0x0004002b, 0x0000001e,
    0x00000048, 0x00000001, 0x00040020, 0x00000049, 0x00000007, 0x00000014, 0x000a001e, 0x00000056,
    0x00000006, 0x00000006, 0x00000006, 0x00000014, 0x00000014, 0x00000014, 0x00000006, 0x00000006,
    0x00040020, 0x00000057, 0x00000007, 0x00000056, 0x0004002b, 0x00000014, 0x00000059, 0x00000000,
    0x000b002c, 0x00000056, 0x0000005a, 0x0000000c, 0x0000000c, 0x0000000c, 0x00000059, 0x00000059,
    0x00000059, 0x0000000c, 0x0000000c, 0x00030029, 0x00000023, 0x0000005b, 0x00040017, 0x00000060,
    0x00000014, 0x00000002, 0x00040020, 0x00000061, 0x00000007, 0x00000060, 0x0004002b, 0x00000006,
    0x00000064, 0x00000001, 0x00040020, 0x00000071, 0x00000009, 0x00000012, 0x00040020, 0x00000076,
    0x000014e5, 0x00000019, 0x0004002b, 0x00000006, 0x00000079, 0x00000010, 0x0006002c, 0x00000009,
    0x0000007a, 0x00000079, 0x00000064, 0x00000064, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b,
    0x00000029, 0x0000002a, 0x00000007, 0x0004003b, 0x00000057, 0x00000058, 0x00000007, 0x0004003b,
    0x00000061, 0x00000062, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c,
    0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d,
    0x00000006, 0x00000010, 0x00000008, 0x00050041, 0x00000020, 0x00000021, 0x0000001d, 0x0000001f,
    0x0004003d, 0x00000006, 0x00000022, 0x00000021, 0x000500ae, 0x00000023, 0x00000024, 0x00000010,
    0x00000022, 0x000300f7, 0x00000026, 0x00000000, 0x000400fa, 0x00000024, 0x00000025, 0x00000026,
    0x000200f8, 0x00000025, 0x000100fd, 0x000200f8, 0x00000026, 0x00050041, 0x0000002c, 0x0000002d,
    0x0000001d, 0x0000002b, 0x0004003d, 0x00000011, 0x0000002e, 0x0000002d, 0x0004003d, 0x00000006,
    0x0000002f, 0x00000008, 0x00060041, 0x00000030, 0x00000031, 0x0000002e, 0x0000002b, 0x0000002f,
    0x0006003d, 0x00000016, 0x00000032, 0x00000031, 0x00000002, 0x00000004, 0x00040190, 0x00000028,
    0x00000033, 0x00000032, 0x0003003e, 0x0000002a, 0x00000033, 0x00050041, 0x00000020, 0x0000003c,
    0x0000001d, 0x0000003b, 0x0004003d, 0x00000006, 0x0000003d, 0x0000003c, 0x00040053, 0x00000006,
    0x0000003e, 0x0000003d, 0x00050041, 0x0000003f, 0x00000040, 0x0000003a, 0x0000003e, 0x0004003d,
    0x00000037, 0x00000041, 0x00000040, 0x00050041, 0x00000007, 0x00000043, 0x0000002a, 0x00000042,
    0x0004003d, 0x00000006, 0x00000044, 0x00000043, 0x00050041, 0x00000045, 0x00000046, 0x0000002a,
    0x0000002b, 0x0004003d, 0x00000015, 0x00000047, 0x00000046, 0x00050041, 0x00000049, 0x0000004a,
    0x0000002a, 0x00000048, 0x0004003d, 0x00000014, 0x0000004b, 0x0000004a, 0x00050041, 0x00000045,
    0x0000004c, 0x0000002a, 0x0000001f, 0x0004003d, 0x00000015, 0x0000004d, 0x0000004c, 0x00050041,
    0x00000049, 0x0000004e, 0x0000002a, 0x0000003b, 0x0004003d, 0x00000014, 0x0000004f, 0x0000004e,
    0x00091179, 0x00000036, 0x00000041, 0x0000000c, 0x00000044, 0x00000047, 0x0000004b, 0x0000004d,
    0x0000004f, 0x000200f9, 0x00000050, 0x000200f8, 0x00000050, 0x000400f6, 0x00000052, 0x00000053,
    0x00000000, 0x000200f9, 0x00000054, 0x000200f8, 0x00000054, 0x0004117d, 0x00000023, 0x00000055,
    0x00000036, 0x000400fa, 0x00000055, 0x00000051, 0x00000052, 0x000200f8, 0x00000051, 0x000200f9,
    0x00000053, 0x000200f8, 0x00000053, 0x000200f9, 0x00000050, 0x000200f8, 0x00000052, 0x0003003e,
    0x00000058, 0x0000005a, 0x0005117f, 0x00000006, 0x0000005c, 0x00000036, 0x00000048, 0x000500ab,
    0x00000023, 0x0000005d, 0x0000005c, 0x0000000c, 0x000300f7, 0x0000005f, 0x00000000, 0x000400fa,
    0x0000005d, 0x0000005e, 0x0000005f, 0x000200f8, 0x0000005e, 0x00051788, 0x00000060, 0x00000063,
    0x00000036, 0x00000048, 0x0003003e, 0x00000062, 0x00000063, 0x00051783, 0x0000001e, 0x00000065,
    0x00000036, 0x00000048, 0x0004007c, 0x00000006, 0x00000066, 0x00000065, 0x00051787, 0x0000001e,
    0x00000067, 0x00000036, 0x00000048, 0x0004007c, 0x00000006, 0x00000068, 0x00000067, 0x00051782,
    0x00000014, 0x00000069, 0x00000036, 0x00000048, 0x00050041, 0x00000049, 0x0000006a, 0x00000062,
    0x0000000c, 0x0004003d, 0x00000014, 0x0000006b, 0x0000006a, 0x00050041, 0x00000049, 0x0000006c,
    0x00000062, 0x00000064, 0x0004003d, 0x00000014, 0x0000006d, 0x0000006c, 0x00051784, 0x0000001e,
    0x0000006e, 0x00000036, 0x00000048, 0x0004007c, 0x00000006, 0x0000006f, 0x0000006e, 0x000b0050,
    0x00000056, 0x00000070, 0x00000064, 0x00000066, 0x00000068, 0x00000069, 0x0000006b, 0x0000006d,
    0x0000006f, 0x0000000c, 0x0003003e, 0x00000058, 0x00000070, 0x000200f9, 0x0000005f, 0x000200f8,
    0x0000005f, 0x00050041, 0x00000071, 0x00000072, 0x0000001d, 0x00000048, 0x0004003d, 0x00000012,
    0x00000073, 0x00000072, 0x0004003d, 0x00000006, 0x00000074, 0x00000008, 0x0004003d, 0x00000056,
    0x00000075, 0x00000058, 0x00060041, 0x00000076, 0x00000077, 0x00000073, 0x0000002b, 0x00000074,
    0x00040190, 0x00000019, 0x00000078, 0x00000075, 0x0005003e, 0x00000077, 0x00000078, 0x00000002,
    0x00000004, 0x000100fd, 0x00010038,
];

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuRay {
    origin: [f32; 3],
    t_min: f32,
    dir: [f32; 3],
    t_max: f32,
    mask: u32,
    pad: [u32; 3],
}
const _: () = assert!(size_of::<GpuRay>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GpuHit {
    hit: u32,
    custom_id: u32,
    prim: u32,
    t: f32,
    u: f32,
    v: f32,
    instance: u32,
    pad: u32,
}
const _: () = assert!(size_of::<GpuHit>() == 32);

struct Instance {
    transform: [[f32; 4]; 3],
    custom_id: u32,
    mask: u32,
}

#[derive(Debug)]
struct RefHit {
    instance: u32,
    custom_id: u32,
    prim: u32,
    t: f64,
    u: f64,
    v: f64,
}

const BLAS_VERTS: [[f32; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0],
    [6.0, 0.0, 1.0],
    [10.0, 0.0, 2.0],
    [6.0, 4.0, 3.0],
];

fn instances() -> [Instance; 3] {
    [
        Instance {
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            custom_id: 10,
            mask: 0x01,
        },
        Instance {
            transform: [[0.0, -0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 10.0], [0.0, 0.0, 0.5, 5.0]],
            custom_id: 20,
            mask: 0x02,
        },
        Instance {
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -3.0]],
            custom_id: 30,
            mask: 0x04,
        },
    ]
}

fn ray(origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32, mask: u32) -> GpuRay {
    GpuRay { origin, dir, t_min, t_max, mask, pad: [0; 3] }
}

const PLUS_Z: [f32; 3] = [0.0, 0.0, 1.0];

fn rays() -> [GpuRay; RAY_COUNT] {
    [
        ray([1.5, 0.5, -10.0], PLUS_Z, 0.0, 100.0, 0x01),
        ray([0.5, 2.5, -10.0], PLUS_Z, 0.0, 100.0, 0x01),
        ray([7.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0x01),
        ray([6.5, 2.5, -10.0], PLUS_Z, 0.0, 100.0, 0x01),
        ray([-0.5, 10.5, -10.0], PLUS_Z, 0.0, 100.0, 0xFF),
        ray([-0.5, 13.5, -10.0], PLUS_Z, 0.0, 100.0, 0x02),
        ray([1.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0x05),
        ray([1.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0x01),
        ray([0.5, 0.5, -10.0], [0.1, 0.05, 1.0], 0.0, 100.0, 0x01),
        ray([2.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0xFF),
        ray([20.0, 20.0, -10.0], PLUS_Z, 0.0, 100.0, 0xFF),
        ray([1.0, 1.0, 10.0], PLUS_Z, 0.0, 100.0, 0xFF),
        ray([1.0, 1.0, -10.0], PLUS_Z, 0.0, 9.5, 0x01),
        ray([1.0, 1.0, -10.0], PLUS_Z, 10.5, 100.0, 0x01),
        ray([1.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0x08),
        ray([1.0, 1.0, -10.0], PLUS_Z, 0.0, 100.0, 0x00),
    ]
}

// Hand-derived (custom_id, primitive) per ray, independent of the CPU reference.
const EXPECTED: [Option<(u32, u32)>; RAY_COUNT] = [
    Some((10, 0)),
    Some((10, 0)),
    Some((10, 1)),
    Some((10, 1)),
    Some((20, 0)),
    Some((20, 1)),
    Some((30, 0)),
    Some((10, 0)),
    Some((10, 0)),
    Some((30, 0)),
    None,
    None,
    None,
    None,
    None,
    None,
];

fn transform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f64; 3] {
    let p = p.map(f64::from);
    std::array::from_fn(|r| {
        f64::from(m[r][0]) * p[0] + f64::from(m[r][1]) * p[1] + f64::from(m[r][2]) * p[2] + f64::from(m[r][3])
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn moller_trumbore(o: [f64; 3], d: [f64; 3], v: [[f64; 3]; 3]) -> Option<(f64, f64, f64)> {
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let pvec = cross(d, e2);
    let det = dot(e1, pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = sub(o, v[0]);
    let u = dot(tvec, pvec) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, e1);
    let w = dot(d, qvec) * inv;
    if w < 0.0 || u + w > 1.0 {
        return None;
    }
    Some((dot(e2, qvec) * inv, u, w))
}

fn reference_hit(r: &GpuRay, insts: &[Instance]) -> Option<RefHit> {
    let (o, d) = (r.origin.map(f64::from), r.dir.map(f64::from));
    let (t_min, t_max) = (f64::from(r.t_min), f64::from(r.t_max));
    let mut best: Option<RefHit> = None;
    for (idx, inst) in insts.iter().enumerate() {
        if r.mask & inst.mask == 0 {
            continue;
        }
        for prim in 0..2usize {
            let tri: [[f64; 3]; 3] =
                std::array::from_fn(|k| transform_point(&inst.transform, BLAS_VERTS[prim * 3 + k]));
            let Some((t, u, v)) = moller_trumbore(o, d, tri) else {
                continue;
            };
            if t < t_min || t > t_max || best.as_ref().is_some_and(|b| b.t <= t) {
                continue;
            }
            best = Some(RefHit {
                instance: idx as u32,
                custom_id: inst.custom_id,
                prim: prim as u32,
                t,
                u,
                v,
            });
        }
    }
    best
}

fn assert_ray_query_ops(words: &[u32], label: &str) {
    let mut ops = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        assert!(len > 0, "{label}: zero-length SPIR-V instruction at word {i}");
        ops.push(words[i] & 0xFFFF);
        i += len;
    }
    for (op, name) in REQUIRED_OPS {
        assert!(ops.contains(&op), "{label}: missing {name} ({op})");
    }
}

fn glslc_words() -> Option<Vec<u32>> {
    const GLSLC: &str = "/usr/bin/glslc";
    if !std::path::Path::new(GLSLC).exists() {
        return None;
    }
    let mut child = Command::new(GLSLC)
        .args(["--target-env=vulkan1.3", "-fshader-stage=comp", "-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn glslc");
    child
        .stdin
        .take()
        .expect("glslc stdin")
        .write_all(RAY_QUERY_GLSL.as_bytes())
        .expect("write glsl to glslc");
    let out = child.wait_with_output().expect("wait for glslc");
    assert!(out.status.success(), "glslc failed: {}", String::from_utf8_lossy(&out.stderr));
    Some(
        out.stdout
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn host_buffer<T: Copy>(backend: &VulkanBackend, pool: MemoryPool, data: &[T], accel: bool) -> BufferId {
    let bytes = size_of_val(data) as u64;
    let buf = backend
        .create_buffer(MemoryKind::Upload, pool, bytes, false, accel)
        .expect("create host buffer failed");
    let ptr = backend.buffer_mapped_ptr(buf).expect("host buffer must be mapped");
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ptr, bytes as usize) };
    buf
}

struct AccelBuild {
    handle: larp_gpu_abi::AccelStructHandle,
    backing: BufferId,
    scratch: BufferId,
    scratch_va: u64,
    inputs: AccelStructInputs,
}

fn prepare_accel(backend: &VulkanBackend, level: AccelStructLevel, inputs: AccelStructInputs, flags: u32) -> AccelBuild {
    let info = backend.rt_prebuild_info(&inputs, flags).expect("rt_prebuild_info failed");
    let size = info.result_data_max_size.max(256);
    let backing = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, size, true, true)
        .expect("create AS backing buffer failed");
    let scratch = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, info.scratch_data_size + 256, true, true)
        .expect("create AS scratch buffer failed");
    let scratch_va = (backend.buffer_gpu_address(scratch) + 255) & !255;
    let handle = backend
        .create_accel_struct(level, backing, 0, size)
        .expect("create_accel_struct failed");
    AccelBuild { handle, backing, scratch, scratch_va, inputs }
}

fn run_ray_query(backend: &VulkanBackend, rays: &[GpuRay], insts: &[Instance]) -> Vec<GpuHit> {
    let flags = AccelStructBuildFlags::PREFER_FAST_TRACE.0;
    let vb = host_buffer(backend, MemoryPool::RayTracing, &BLAS_VERTS, true);
    let blas = prepare_accel(
        backend,
        AccelStructLevel::BottomLevel,
        AccelStructInputs::BottomLevel {
            geometries: vec![RtTriangleGeometry {
                transform_va: 0,
                index_format: DxgiFormat::UNKNOWN,
                vertex_format: DxgiFormat::R32G32B32_FLOAT,
                index_count: 0,
                vertex_count: BLAS_VERTS.len() as u32,
                index_buffer_va: 0,
                vertex_buffer_va: backend.buffer_gpu_address(vb),
                vertex_stride: size_of::<[f32; 3]>() as u64,
                flags: 1,
            }],
        },
        flags,
    );

    let blas_va = backend.accel_struct_gpu_address(blas.handle);
    assert_ne!(blas_va, 0, "BLAS device address must be non-zero");
    let descs: Vec<RtInstanceDesc> = insts
        .iter()
        .map(|i| RtInstanceDesc {
            transform: i.transform,
            instance_id_and_mask: i.custom_id | (i.mask << 24),
            sbt_offset_and_flags: 5 << 24,
            acceleration_structure: blas_va,
        })
        .collect();
    let inst_buf = host_buffer(backend, MemoryPool::RayTracing, &descs, true);
    let tlas = prepare_accel(
        backend,
        AccelStructLevel::TopLevel,
        AccelStructInputs::TopLevel {
            num_instances: descs.len() as u32,
            instance_descs_va: backend.buffer_gpu_address(inst_buf),
        },
        flags,
    );

    let ray_buf = host_buffer(backend, MemoryPool::Upload, rays, false);
    let hit_bytes = (rays.len() * size_of::<GpuHit>()) as u64;
    let hit_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, hit_bytes, true, false)
        .expect("create hit buffer failed");
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, hit_bytes, false, false)
        .expect("create readback buffer failed");
    let rb_ptr = backend.buffer_mapped_ptr(readback).expect("readback must be mapped");
    unsafe { std::ptr::write_bytes(rb_ptr, 0xAA, hit_bytes as usize) };

    let (heap, _) = backend
        .create_descriptor_heap(DescHeapKind::View, 64)
        .expect("create_descriptor_heap failed");
    backend.write_srv_accel_struct(heap, TLAS_SLOT, backend.accel_struct_gpu_address(tlas.handle));

    let words = words_to_bytes(RAY_QUERY_SPV);
    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(words),
                hash: SHADER_HASH,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: SHADER_HASH,
        })
        .expect("create_compute_pipeline failed");

    let build_to_build = GlobalBarrier {
        sync: [BarrierSync::BUILD_RTAS.0, BarrierSync::BUILD_RTAS.0],
        access: [BarrierAccess::RTAS_WRITE.0, BarrierAccess::RTAS_READ.0],
    };
    let build_to_compute = GlobalBarrier {
        sync: [BarrierSync::BUILD_RTAS.0, BarrierSync::COMPUTE_SHADING.0],
        access: [BarrierAccess::RTAS_WRITE.0, BarrierAccess::RTAS_READ.0],
    };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_build_accel_struct(cmd, blas.handle, None, &blas.inputs, flags, blas.scratch_va, None);
    backend.cmd_barrier(cmd, &[build_to_build], &[], &[]);
    backend.cmd_build_accel_struct(cmd, tlas.handle, None, &tlas.inputs, flags, tlas.scratch_va, None);
    backend.cmd_barrier(cmd, &[build_to_compute], &[], &[]);
    backend.cmd_set_descriptor_heaps(cmd, Some(heap), None);
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_root_cbv(cmd, true, 0, backend.buffer_gpu_address(ray_buf));
    backend.cmd_set_root_cbv(cmd, true, 1, backend.buffer_gpu_address(hit_buf));
    backend.cmd_set_root_constants(cmd, true, 0, &[rays.len() as u32, TLAS_SLOT], 0);
    backend.cmd_dispatch(cmd, (rays.len() as u32).div_ceil(16), 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            buffer: hit_buf,
            offset: 0,
            size: hit_bytes,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, hit_buf, 0, hit_bytes);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let hits = unsafe { std::slice::from_raw_parts(rb_ptr.cast::<GpuHit>(), rays.len()) }.to_vec();

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    backend.destroy_descriptor_heap(heap);
    backend.destroy_accel_struct(tlas.handle);
    backend.destroy_accel_struct(blas.handle);
    for b in [vb, inst_buf, ray_buf, hit_buf, readback, tlas.backing, tlas.scratch, blas.backing, blas.scratch] {
        backend.destroy_buffer(b);
    }
    hits
}

#[test]
fn vk_ray_query_blas_tlas_matches_cpu_reference() {
    validate_spirv_bytes(&words_to_bytes(RAY_QUERY_SPV), "ray_query");
    assert_ray_query_ops(RAY_QUERY_SPV, "embedded ray_query SPIR-V");
    if let Some(fresh) = glslc_words() {
        assert_ray_query_ops(&fresh, "glslc-compiled RAY_QUERY_GLSL");
    }

    let backend = shared_backend();
    if backend.capabilities().raytracing_tier == 0 {
        return;
    }

    let (rays, insts) = (rays(), instances());
    let hits = run_ray_query(backend, &rays, &insts);
    assert_eq!(hits.len(), RAY_COUNT);

    for (i, (ray, got)) in rays.iter().zip(&hits).enumerate() {
        let want = reference_hit(ray, &insts);
        assert_eq!(
            want.as_ref().map(|w| (w.custom_id, w.prim)),
            EXPECTED[i],
            "ray {i}: CPU reference disagrees with the hand-derived expectation"
        );
        assert_eq!(got.pad, 0, "ray {i}: shader never wrote its output slot: {got:?}");
        let Some(want) = want else {
            assert_eq!(got.hit, 0, "ray {i}: GPU hit but CPU reference misses: {got:?}");
            continue;
        };
        assert_eq!(got.hit, 1, "ray {i}: GPU miss but CPU reference hits {want:?}");
        assert_eq!(got.custom_id, want.custom_id, "ray {i}: instance custom id ({got:?} vs {want:?})");
        assert_eq!(got.instance, want.instance, "ray {i}: instance index ({got:?} vs {want:?})");
        assert_eq!(got.prim, want.prim, "ray {i}: primitive id ({got:?} vs {want:?})");
        for (name, g, w) in [("t", got.t, want.t), ("u", got.u, want.u), ("v", got.v, want.v)] {
            assert!(
                (f64::from(g) - w).abs() < TOL,
                "ray {i}: {name} {g} vs reference {w} ({got:?} vs {want:?})"
            );
        }
    }
}
