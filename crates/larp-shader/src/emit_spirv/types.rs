pub type SpvId = u32;
pub type BlockId = u32;

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
pub const SPIRV_GENERATOR_MAGIC: u32 = 0x4C52_0001;
pub const ADDR_MODEL_LOGICAL: u32 = 0;
pub const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub const MEM_MODEL_GLSL450: u32 = 1;
pub const MEM_MODEL_VULKAN: u32 = 3;

pub const PUSH_CONSTANTS_SIZE: u32 = 128;
pub const INLINE_USER_DATA_CS: u32 = 28;
pub const INLINE_USER_DATA_GFX: u32 = 12;
pub const PC_OFF_GLOBALS_BDA: u32 = 0;
pub const PC_OFF_STAGE0_ROOT_BDA: u32 = 8;
pub const PC_OFF_PS_ROOT_BDA: u32 = 16;
pub const PC_OFF_CS_UD: u32 = 16;
pub const PC_OFF_STAGE0_UD: u32 = 32;
pub const PC_OFF_PS_UD: u32 = 80;
pub const GLOBAL_OFF_TABLES: u32 = 0;
pub const GLOBAL_OFF_SHIFTS: u32 = 16;
pub const GLOBAL_OFF_MEMORY: u32 = 32;
pub const GLOBAL_OFF_STRIDES: u32 = 48;
pub const GLOBAL_OFF_RT_COUNTS: u32 = 64;
pub const GLOBAL_OFF_FAULTS: u32 = 80;
pub const GLOBAL_OFF_POOL: u32 = 96;
pub const GLOBAL_OFF_ZERO_VA: u32 = 112;
pub const GLOBAL_OFF_SINK_VA: u32 = 120;
pub const GLOBAL_BUFFERS_SIZE: u32 = 128;
pub const ROOT_OFF_RTAS_SLOTS: u32 = 0;
pub const ROOT_OFF_INSTANCES: u32 = 16;
pub const ROOT_OFF_USER_DATA: u32 = 80;
pub const ROOT_OFF_DESCS: u32 = 96;
pub const BDA_BUFFER_SIZE: u32 = 16;
pub const SET_BINDLESS: u32 = 0;
pub const SET_SAMPLERS_STAGE0: u32 = 1;
pub const SET_SAMPLERS_PS: u32 = 2;
pub const BIND_SAMPLED_IMAGE: u32 = 0;
pub const BIND_STORAGE_IMAGE: u32 = 1;
pub const BIND_STORAGE_BUFFER: u32 = 2;
pub const BIND_UNIFORM_TEXEL: u32 = 3;
pub const BIND_SAMPLER_HEAP: u32 = 4;
pub const BIND_TLAS: u32 = 5;
pub const BIND_STORAGE_TEXEL: u32 = 6;
pub const RAW_OFFSET_CLAMP: u32 = 0x7fff_ffc0;
pub const TYPED_ELEM_CLAMP: u32 = 0x07ff_ffff;
pub const SAMPLER_HEAP_CLAMP: u32 = 2_047;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PushConstantsCompute {
    pub globals_bda: u64,
    pub cs_root_bda: u64,
    pub cs_user_data: [u32; 28],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PushConstantsGraphics {
    pub globals_bda: u64,
    pub stage0_root_bda: u64,
    pub ps_root_bda: u64,
    pub reserved: u64,
    pub stage0_user_data: [u32; 12],
    pub ps_user_data: [u32; 12],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BdaBuffer {
    pub addr: u64,
    pub size_bytes: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobalBuffers {
    pub tables: BdaBuffer,
    pub shifts: BdaBuffer,
    pub memory: BdaBuffer,
    pub strides: BdaBuffer,
    pub rt_counts: BdaBuffer,
    pub faults: BdaBuffer,
    pub pool: BdaBuffer,
    pub zero_va: u64,
    pub sink_va: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StageRootTableHeader {
    pub rtas_slots: [u32; 4],
    pub instances: [BdaBuffer; 4],
    pub user_data: BdaBuffer,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpirvCapabilities(pub u64);

impl SpirvCapabilities {
    pub const FLOAT64: u64 = 1 << 0;
    pub const INT64: u64 = 1 << 1;
    pub const INT64_ATOMICS: u64 = 1 << 2;
    pub const INT64_IMAGE: u64 = 1 << 3;
    pub const FLOAT16: u64 = 1 << 4;
    pub const INT16: u64 = 1 << 5;
    pub const INT8: u64 = 1 << 6;
    pub const WAVE_OPS: u64 = 1 << 7;
    pub const RAY_QUERY: u64 = 1 << 8;
    pub const MESH_SHADING: u64 = 1 << 9;
    pub const BARYCENTRICS: u64 = 1 << 10;
    pub const PIXEL_INTERLOCK: u64 = 1 << 11;
    pub const STENCIL_EXPORT: u64 = 1 << 12;
    pub const SAMPLE_RATE: u64 = 1 << 13;
    pub const DRAW_PARAMETERS: u64 = 1 << 14;
    pub const CLIP_DISTANCE: u64 = 1 << 15;
    pub const CULL_DISTANCE: u64 = 1 << 16;
    pub const DEMOTE_HELPER: u64 = 1 << 17;
    pub const GEOMETRY: u64 = 1 << 18;
    pub const MIN_LOD: u64 = 1 << 19;
    pub const DERIVATIVE_CONTROL: u64 = 1 << 20;

    pub fn record_cap(&mut self, cap_id: u32) {
        let bit = match cap_id {
            cap::FLOAT64 => Self::FLOAT64,
            cap::INT64 => Self::INT64,
            cap::INT64_ATOMICS => Self::INT64_ATOMICS,
            cap::INT64_IMAGE_EXT => Self::INT64_IMAGE,
            cap::FLOAT16 => Self::FLOAT16,
            cap::INT16 => Self::INT16,
            cap::INT8 => Self::INT8,
            cap::GROUP_NON_UNIFORM
            | cap::GROUP_NON_UNIFORM_VOTE
            | cap::GROUP_NON_UNIFORM_ARITHMETIC
            | cap::GROUP_NON_UNIFORM_BALLOT
            | cap::GROUP_NON_UNIFORM_SHUFFLE
            | cap::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE
            | cap::GROUP_NON_UNIFORM_QUAD => Self::WAVE_OPS,
            cap::RAY_QUERY_KHR => Self::RAY_QUERY,
            cap::MESH_SHADING_EXT => Self::MESH_SHADING,
            cap::FRAGMENT_BARYCENTRIC_KHR => Self::BARYCENTRICS,
            cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT => Self::PIXEL_INTERLOCK,
            cap::STENCIL_EXPORT_EXT => Self::STENCIL_EXPORT,
            cap::SAMPLE_RATE_SHADING => Self::SAMPLE_RATE,
            cap::DRAW_PARAMETERS => Self::DRAW_PARAMETERS,
            cap::CLIP_DISTANCE => Self::CLIP_DISTANCE,
            cap::CULL_DISTANCE => Self::CULL_DISTANCE,
            cap::DEMOTE_TO_HELPER_INVOCATION => Self::DEMOTE_HELPER,
            cap::GEOMETRY => Self::GEOMETRY,
            cap::MIN_LOD => Self::MIN_LOD,
            cap::DERIVATIVE_CONTROL => Self::DERIVATIVE_CONTROL,
            _ => 0,
        };
        self.0 |= bit;
    }

    pub fn contains(self, flag: u64) -> bool {
        self.0 & flag != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarTy {
    Void,
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageKey {
    pub sampled_ty: ScalarTy,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub ms: bool,
    pub sampled: u32,
    pub format: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeKey {
    Scalar(ScalarTy),
    Vec(ScalarTy, u8),
    Array(SpvId, u32),
    ArrayStrided(SpvId, u32, u32),
    RuntimeArray {
        elem: SpvId,
        stride: Option<u32>,
    },
    Struct {
        fields: Vec<SpvId>,
        block: bool,
        offsets: Vec<u32>,
    },
    Pointer {
        storage: u32,
        pointee: SpvId,
        aliased: bool,
    },
    Function {
        ret: SpvId,
        params: Vec<SpvId>,
    },
    Image(ImageKey),
    Sampler,
    SampledImage(SpvId),
    AccelerationStructure,
    RayQuery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SVal {
    U32(SpvId),
    Bool(SpvId),
    Missing(&'static str),
}

pub mod op {
    pub const NOP: u16 = 0;
    pub const UNDEF: u16 = 1;
    pub const SOURCE_CONTINUED: u16 = 2;
    pub const SOURCE: u16 = 3;
    pub const SOURCE_EXTENSION: u16 = 4;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const STRING: u16 = 7;
    pub const LINE: u16 = 8;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_MATRIX: u16 = 24;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const COPY_MEMORY: u16 = 63;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const ARRAY_LENGTH: u16 = 68;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const DECORATION_GROUP: u16 = 73;
    pub const GROUP_DECORATE: u16 = 74;
    pub const GROUP_MEMBER_DECORATE: u16 = 75;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_INSERT_DYNAMIC: u16 = 78;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const TRANSPOSE: u16 = 84;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
    pub const IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
    pub const IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
    pub const IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 94;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_FORMAT: u16 = 101;
    pub const IMAGE_QUERY_ORDER: u16 = 102;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const IMAGE_QUERY_SAMPLES: u16 = 107;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const QUANTIZE_TO_F16: u16 = 116;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const S_MOD: u16 = 139;
    pub const F_REM: u16 = 140;
    pub const F_MOD: u16 = 141;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const DOT: u16 = 148;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ANY: u16 = 154;
    pub const ALL: u16 = 155;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    pub const FWIDTH: u16 = 209;
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const FWIDTH_FINE: u16 = 212;
    pub const DPDX_COARSE: u16 = 213;
    pub const DPDY_COARSE: u16 = 214;
    pub const FWIDTH_COARSE: u16 = 215;
    pub const EMIT_VERTEX: u16 = 218;
    pub const END_PRIMITIVE: u16 = 219;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_I_MUL: u16 = 351;
    pub const GROUP_NON_UNIFORM_F_MUL: u16 = 352;
    pub const GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
    pub const GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
    pub const GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const TYPE_RAY_QUERY_KHR: u16 = 4472;
    pub const RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
    pub const RAY_QUERY_TERMINATE_KHR: u16 = 4474;
    pub const RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
    pub const RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
    pub const RAY_QUERY_PROCEED_KHR: u16 = 4477;
    pub const RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
    pub const SET_MESH_OUTPUTS_EXT: u16 = 5295;
    pub const TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
    pub const BEGIN_INVOCATION_INTERLOCK_EXT: u16 = 5364;
    pub const END_INVOCATION_INTERLOCK_EXT: u16 = 5365;
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const IS_HELPER_INVOCATION_EXT: u16 = 5381;
    pub const RAY_QUERY_GET_RAY_T_MIN_KHR: u16 = 6016;
    pub const RAY_QUERY_GET_RAY_FLAGS_KHR: u16 = 6017;
    pub const RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
    pub const RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
    pub const RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR: u16 = 6020;
    pub const RAY_QUERY_GET_INTERSECTION_INSTANCE_SHADER_BINDING_TABLE_RECORD_OFFSET_KHR: u16 =
        6021;
    pub const RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
    pub const RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
    pub const RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
    pub const RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;
    pub const RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR: u16 = 6026;
    pub const RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR: u16 = 6027;
    pub const RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR: u16 = 6028;
    pub const RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR: u16 = 6029;
    pub const RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR: u16 = 6030;
    pub const RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
    pub const RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;
}

pub mod cap {
    pub const SHADER: u32 = 1;
    pub const GEOMETRY: u32 = 2;
    pub const FLOAT16: u32 = 9;
    pub const FLOAT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const INT64_ATOMICS: u32 = 12;
    pub const INT16: u32 = 22;
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
    pub const CLIP_DISTANCE: u32 = 32;
    pub const CULL_DISTANCE: u32 = 33;
    pub const IMAGE_CUBE_ARRAY: u32 = 34;
    pub const SAMPLE_RATE_SHADING: u32 = 35;
    pub const INT8: u32 = 39;
    pub const SAMPLED_1D: u32 = 43;
    pub const IMAGE_1D: u32 = 44;
    pub const SAMPLED_CUBE_ARRAY: u32 = 45;
    pub const SAMPLED_BUFFER: u32 = 46;
    pub const IMAGE_BUFFER: u32 = 47;
    pub const IMAGE_MS_ARRAY: u32 = 48;
    pub const STORAGE_IMAGE_EXTENDED_FORMATS: u32 = 49;
    pub const IMAGE_QUERY: u32 = 50;
    pub const DERIVATIVE_CONTROL: u32 = 51;
    pub const MIN_LOD: u32 = 42;
    pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_VOTE: u32 = 62;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
    pub const GROUP_NON_UNIFORM_QUAD: u32 = 68;
    pub const SHADER_LAYER: u32 = 69;
    pub const SHADER_VIEWPORT_INDEX: u32 = 70;
    pub const DRAW_PARAMETERS: u32 = 4427;
    pub const RAY_QUERY_KHR: u32 = 4472;
    pub const STENCIL_EXPORT_EXT: u32 = 5013;
    pub const INT64_IMAGE_EXT: u32 = 5016;
    pub const MESH_SHADING_EXT: u32 = 5283;
    pub const FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
    pub const STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
    pub const STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
    pub const UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5304;
    pub const STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5305;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
    pub const STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
    pub const UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
    pub const STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;
    pub const DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
}

pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const CULL_DISTANCE: u32 = 4;
    pub const PRIMITIVE_ID: u32 = 7;
    pub const LAYER: u32 = 9;
    pub const VIEWPORT_INDEX: u32 = 10;
    pub const FRAG_COORD: u32 = 15;
    pub const FRONT_FACING: u32 = 17;
    pub const SAMPLE_ID: u32 = 18;
    pub const SAMPLE_POSITION: u32 = 19;
    pub const SAMPLE_MASK: u32 = 20;
    pub const FRAG_DEPTH: u32 = 22;
    pub const HELPER_INVOCATION: u32 = 23;
    pub const NUM_WORKGROUPS: u32 = 24;
    pub const WORKGROUP_SIZE: u32 = 25;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_SIZE: u32 = 36;
    pub const NUM_SUBGROUPS: u32 = 38;
    pub const SUBGROUP_ID: u32 = 40;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
    pub const SUBGROUP_EQ_MASK: u32 = 4416;
    pub const SUBGROUP_GE_MASK: u32 = 4417;
    pub const SUBGROUP_GT_MASK: u32 = 4418;
    pub const SUBGROUP_LE_MASK: u32 = 4419;
    pub const SUBGROUP_LT_MASK: u32 = 4420;
    pub const BASE_VERTEX: u32 = 4424;
    pub const BASE_INSTANCE: u32 = 4425;
    pub const DRAW_INDEX: u32 = 4426;
    pub const FRAG_STENCIL_REF_EXT: u32 = 5014;
    pub const BARY_COORD_KHR: u32 = 5286;
    pub const BARY_COORD_NO_PERSP_KHR: u32 = 5287;
    pub const PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
    pub const PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
    pub const CULL_PRIMITIVE_EXT: u32 = 5299;
}

pub mod dec {
    pub const BLOCK: u32 = 2;
    pub const BUFFER_BLOCK: u32 = 3;
    pub const ROW_MAJOR: u32 = 4;
    pub const COL_MAJOR: u32 = 5;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const MATRIX_STRIDE: u32 = 7;
    pub const BUILTIN: u32 = 11;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const FLAT: u32 = 14;
    pub const PATCH: u32 = 15;
    pub const CENTROID: u32 = 16;
    pub const SAMPLE: u32 = 17;
    pub const INVARIANT: u32 = 18;
    pub const RESTRICT: u32 = 19;
    pub const ALIASED: u32 = 20;
    pub const VOLATILE: u32 = 21;
    pub const COHERENT: u32 = 23;
    pub const NON_WRITABLE: u32 = 24;
    pub const NON_READABLE: u32 = 25;
    pub const LOCATION: u32 = 30;
    pub const COMPONENT: u32 = 31;
    pub const INDEX: u32 = 32;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const PER_PRIMITIVE_EXT: u32 = 5271;
    pub const PER_VERTEX_KHR: u32 = 5285;
    pub const NON_UNIFORM: u32 = 5300;
    pub const RESTRICT_POINTER: u32 = 5355;
    pub const ALIASED_POINTER: u32 = 5356;
}

pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub mod exec_model {
    pub const VERTEX: u32 = 0;
    pub const GEOMETRY: u32 = 3;
    pub const FRAGMENT: u32 = 4;
    pub const GL_COMPUTE: u32 = 5;
    pub const MESH_EXT: u32 = 5365;
}

pub mod exec_mode {
    pub const INVOCATIONS: u32 = 0;
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const DEPTH_REPLACING: u32 = 12;
    pub const DEPTH_GREATER: u32 = 14;
    pub const DEPTH_LESS: u32 = 15;
    pub const LOCAL_SIZE: u32 = 17;
    pub const TRIANGLES: u32 = 22;
    pub const OUTPUT_VERTICES: u32 = 26;
    pub const OUTPUT_TRIANGLE_STRIP: u32 = 29;
    pub const SUBGROUP_UNIFORM_CONTROL_FLOW_KHR: u32 = 4421;
    pub const STENCIL_REF_REPLACING_EXT: u32 = 5027;
    pub const OUTPUT_LINES_EXT: u32 = 5269;
    pub const OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    pub const OUTPUT_TRIANGLES_EXT: u32 = 5298;
    pub const PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;
    pub const MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
}

pub mod glsl_op {
    pub const ROUND: u32 = 1;
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const F_SIGN: u32 = 6;
    pub const S_SIGN: u32 = 7;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const TAN: u32 = 15;
    pub const ASIN: u32 = 16;
    pub const ACOS: u32 = 17;
    pub const ATAN: u32 = 18;
    pub const SINH: u32 = 19;
    pub const COSH: u32 = 20;
    pub const TANH: u32 = 21;
    pub const ATAN2: u32 = 25;
    pub const POW: u32 = 26;
    pub const EXP: u32 = 27;
    pub const LOG: u32 = 28;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const U_CLAMP: u32 = 44;
    pub const S_CLAMP: u32 = 45;
    pub const F_MIX: u32 = 46;
    pub const STEP: u32 = 48;
    pub const SMOOTH_STEP: u32 = 49;
    pub const FMA: u32 = 50;
    pub const FREXP: u32 = 51;
    pub const FREXP_STRUCT: u32 = 52;
    pub const LDEXP: u32 = 53;
    pub const PACK_SNORM4X8: u32 = 54;
    pub const PACK_UNORM4X8: u32 = 55;
    pub const PACK_SNORM2X16: u32 = 56;
    pub const PACK_UNORM2X16: u32 = 57;
    pub const PACK_HALF2X16: u32 = 58;
    pub const PACK_DOUBLE2X32: u32 = 59;
    pub const UNPACK_SNORM2X16: u32 = 60;
    pub const UNPACK_UNORM2X16: u32 = 61;
    pub const UNPACK_HALF2X16: u32 = 62;
    pub const UNPACK_SNORM4X8: u32 = 63;
    pub const UNPACK_UNORM4X8: u32 = 64;
    pub const UNPACK_DOUBLE2X32: u32 = 65;
    pub const LENGTH: u32 = 66;
    pub const DISTANCE: u32 = 67;
    pub const CROSS: u32 = 68;
    pub const NORMALIZE: u32 = 69;
    pub const FACE_FORWARD: u32 = 70;
    pub const REFLECT: u32 = 71;
    pub const REFRACT: u32 = 72;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const INTERPOLATE_AT_CENTROID: u32 = 76;
    pub const INTERPOLATE_AT_SAMPLE: u32 = 77;
    pub const INTERPOLATE_AT_OFFSET: u32 = 78;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

pub mod mem_sem {
    pub const NONE: u32 = 0;
    pub const ACQUIRE: u32 = 2;
    pub const RELEASE: u32 = 4;
    pub const ACQUIRE_RELEASE: u32 = 8;
    pub const SEQUENTIALLY_CONSISTENT: u32 = 16;
    pub const UNIFORM_MEMORY: u32 = 64;
    pub const SUBGROUP_MEMORY: u32 = 128;
    pub const WORKGROUP_MEMORY: u32 = 256;
    pub const CROSS_WORKGROUP_MEMORY: u32 = 512;
    pub const IMAGE_MEMORY: u32 = 2048;
    pub const OUTPUT_MEMORY: u32 = 4096;
    pub const MAKE_AVAILABLE: u32 = 8192;
    pub const MAKE_VISIBLE: u32 = 16384;
    pub const VOLATILE: u32 = 32768;
}

pub mod scope {
    pub const CROSS_DEVICE: u32 = 0;
    pub const DEVICE: u32 = 1;
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
    pub const INVOCATION: u32 = 4;
    pub const QUEUE_FAMILY: u32 = 5;
}

pub mod dim {
    pub const DIM_1D: u32 = 0;
    pub const DIM_2D: u32 = 1;
    pub const DIM_3D: u32 = 2;
    pub const CUBE: u32 = 3;
    pub const RECT: u32 = 4;
    pub const BUFFER: u32 = 5;
    pub const SUBPASS_DATA: u32 = 6;
}

pub mod img_fmt {
    pub const UNKNOWN: u32 = 0;
    pub const RGBA32F: u32 = 1;
    pub const RGBA16F: u32 = 2;
    pub const R32F: u32 = 3;
    pub const RGBA8: u32 = 4;
    pub const RGBA8_SNORM: u32 = 5;
    pub const RG32F: u32 = 6;
    pub const RG16F: u32 = 7;
    pub const R11F_G11F_B10F: u32 = 8;
    pub const R16F: u32 = 9;
    pub const RGBA16: u32 = 10;
    pub const RGB10_A2: u32 = 11;
    pub const RG16: u32 = 12;
    pub const RG8: u32 = 13;
    pub const R16: u32 = 14;
    pub const R8: u32 = 15;
    pub const RGBA16_SNORM: u32 = 16;
    pub const RG16_SNORM: u32 = 17;
    pub const RG8_SNORM: u32 = 18;
    pub const R16_SNORM: u32 = 19;
    pub const R8_SNORM: u32 = 20;
    pub const RGBA32I: u32 = 21;
    pub const RGBA16I: u32 = 22;
    pub const RGBA8I: u32 = 23;
    pub const R32I: u32 = 24;
    pub const RG32I: u32 = 25;
    pub const RG16I: u32 = 26;
    pub const RG8I: u32 = 27;
    pub const R16I: u32 = 28;
    pub const R8I: u32 = 29;
    pub const RGBA32UI: u32 = 30;
    pub const RGBA16UI: u32 = 31;
    pub const RGBA8UI: u32 = 32;
    pub const R32UI: u32 = 33;
    pub const RGB10_A2UI: u32 = 34;
    pub const RG32UI: u32 = 35;
    pub const RG16UI: u32 = 36;
    pub const RG8UI: u32 = 37;
    pub const R16UI: u32 = 38;
    pub const R8UI: u32 = 39;
    pub const R64UI: u32 = 40;
    pub const R64I: u32 = 41;
}

pub mod img_op {
    pub const NONE: u32 = 0x0000;
    pub const BIAS: u32 = 0x0001;
    pub const LOD: u32 = 0x0002;
    pub const GRAD: u32 = 0x0004;
    pub const CONST_OFFSET: u32 = 0x0008;
    pub const OFFSET: u32 = 0x0010;
    pub const CONST_OFFSETS: u32 = 0x0020;
    pub const SAMPLE: u32 = 0x0040;
    pub const MIN_LOD: u32 = 0x0080;
    pub const MAKE_TEXEL_AVAILABLE: u32 = 0x0100;
    pub const MAKE_TEXEL_VISIBLE: u32 = 0x0200;
    pub const NON_PRIVATE_TEXEL: u32 = 0x0400;
    pub const VOLATILE_TEXEL: u32 = 0x0800;
    pub const SIGN_EXTEND: u32 = 0x1000;
    pub const ZERO_EXTEND: u32 = 0x2000;
}

pub mod mem_op {
    pub const NONE: u32 = 0x0000;
    pub const VOLATILE: u32 = 0x0001;
    pub const ALIGNED: u32 = 0x0002;
    pub const NONTEMPORAL: u32 = 0x0004;
    pub const MAKE_POINTER_AVAILABLE: u32 = 0x0008;
    pub const MAKE_POINTER_VISIBLE: u32 = 0x0010;
    pub const NON_PRIVATE_POINTER: u32 = 0x0020;
}

pub mod group_op {
    pub const REDUCE: u32 = 0;
    pub const INCLUSIVE_SCAN: u32 = 1;
    pub const EXCLUSIVE_SCAN: u32 = 2;
    pub const CLUSTERED_REDUCE: u32 = 3;
}

pub mod sel_ctrl {
    pub const NONE: u32 = 0;
    pub const FLATTEN: u32 = 1;
    pub const DONT_FLATTEN: u32 = 2;
}

pub mod loop_ctrl {
    pub const NONE: u32 = 0;
    pub const UNROLL: u32 = 1;
    pub const DONT_UNROLL: u32 = 2;
}
