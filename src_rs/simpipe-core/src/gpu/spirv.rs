//! SPIR-V to SIMT translator for OpenCL kernels.
//!
//! The translator reads a SPIR-V module (as produced by clang for OpenCL C),
//! lowers one kernel entry point to SIMT assembly text and returns it. The
//! text is then assembled by the normal [`super::asm`] assembler, so the
//! reconvergence analysis, listings and every timing feature apply exactly
//! as for hand-written `.simt` kernels.
//!
//! Pipeline:
//! 1. parse the module (types, constants, variables, functions);
//! 2. lower the kernel's basic blocks to an IR over virtual registers
//!    (SSA values; vectors are split into components; `OpPhi` becomes
//!    copies on the incoming edges);
//! 3. compute liveness and allocate physical registers with linear scan,
//!    so the register count (and therefore occupancy) stays realistic;
//! 4. print SIMT assembly with one label per basic block.
//!
//! Supported subset: see `examples/gpu/opencl/README.md`. Registers and
//! device addresses are 32-bit: a 64-bit integer is its low half plus, where
//! it can matter, a high half (see `K`). `double`, images, generic pointers,
//! private arrays and non-inlined function calls are rejected with a clear
//! message.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::types::{SimError, SimResult};

fn err(msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("SPIR-V: {}", msg.into()))
}

// ------------------------------------------------------------- opcodes
mod op {
    pub const UNDEF: u16 = 1;
    pub const NAME: u16 = 5;
    pub const LINE: u16 = 8;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const ENTRY_POINT: u16 = 15;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const SPEC_CONSTANT_COMPOSITE: u16 = 51;
    pub const SPEC_CONSTANT_OP: u16 = 52;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
    pub const DECORATE: u16 = 71;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const SAT_CONVERT_S_TO_U: u16 = 118;
    pub const SAT_CONVERT_U_TO_S: u16 = 119;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const PTR_CAST_TO_GENERIC: u16 = 121;
    pub const GENERIC_CAST_TO_PTR: u16 = 122;
    pub const GENERIC_CAST_TO_PTR_EXPLICIT: u16 = 123;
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
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const IS_FINITE: u16 = 158;
    pub const IS_NORMAL: u16 = 159;
    pub const SIGN_BIT_SET: u16 = 160;
    pub const ORDERED: u16 = 162;
    pub const UNORDERED: u16 = 163;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_COMPARE_EXCHANGE_WEAK: u16 = 231;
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
    pub const LIFETIME_START: u16 = 256;
    pub const LIFETIME_STOP: u16 = 257;
    pub const GROUP_ALL: u16 = 261;
    pub const GROUP_ANY: u16 = 262;
    pub const GROUP_BROADCAST: u16 = 263;
    pub const GROUP_I_ADD: u16 = 264;
    pub const GROUP_F_ADD: u16 = 265;
    pub const GROUP_F_MIN: u16 = 266;
    pub const GROUP_U_MIN: u16 = 267;
    pub const GROUP_S_MIN: u16 = 268;
    pub const GROUP_F_MAX: u16 = 269;
    pub const GROUP_U_MAX: u16 = 270;
    pub const GROUP_S_MAX: u16 = 271;
    pub const NO_LINE: u16 = 317;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const ATOMIC_F_ADD_EXT: u16 = 6035;
}

/// Opcodes in function bodies that have no result type / result id.
fn no_result(o: u16) -> bool {
    matches!(
        o,
        op::STORE
            | op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::KILL
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::LINE
            | op::NO_LINE
            | op::SELECTION_MERGE
            | op::LOOP_MERGE
            | op::ATOMIC_STORE
            | op::LIFETIME_START
            | op::LIFETIME_STOP
            | 63
            | 64
    )
}

/// Name of a SPIR-V opcode (`OpIAdd`), or `opcode N` for one this table lacks.
fn op_name(o: u16) -> String {
    let n = match o {
        0 => "OpNop",
        1 => "OpUndef",
        2 => "OpSourceContinued",
        3 => "OpSource",
        4 => "OpSourceExtension",
        5 => "OpName",
        6 => "OpMemberName",
        7 => "OpString",
        8 => "OpLine",
        10 => "OpExtension",
        11 => "OpExtInstImport",
        12 => "OpExtInst",
        14 => "OpMemoryModel",
        15 => "OpEntryPoint",
        16 => "OpExecutionMode",
        17 => "OpCapability",
        19 => "OpTypeVoid",
        20 => "OpTypeBool",
        21 => "OpTypeInt",
        22 => "OpTypeFloat",
        23 => "OpTypeVector",
        24 => "OpTypeMatrix",
        25 => "OpTypeImage",
        26 => "OpTypeSampler",
        27 => "OpTypeSampledImage",
        28 => "OpTypeArray",
        29 => "OpTypeRuntimeArray",
        30 => "OpTypeStruct",
        31 => "OpTypeOpaque",
        32 => "OpTypePointer",
        33 => "OpTypeFunction",
        34 => "OpTypeEvent",
        35 => "OpTypeDeviceEvent",
        36 => "OpTypeReserveId",
        37 => "OpTypeQueue",
        38 => "OpTypePipe",
        39 => "OpTypeForwardPointer",
        41 => "OpConstantTrue",
        42 => "OpConstantFalse",
        43 => "OpConstant",
        44 => "OpConstantComposite",
        45 => "OpConstantSampler",
        46 => "OpConstantNull",
        48 => "OpSpecConstantTrue",
        49 => "OpSpecConstantFalse",
        50 => "OpSpecConstant",
        51 => "OpSpecConstantComposite",
        52 => "OpSpecConstantOp",
        54 => "OpFunction",
        55 => "OpFunctionParameter",
        56 => "OpFunctionEnd",
        57 => "OpFunctionCall",
        59 => "OpVariable",
        60 => "OpImageTexelPointer",
        61 => "OpLoad",
        62 => "OpStore",
        63 => "OpCopyMemory",
        64 => "OpCopyMemorySized",
        65 => "OpAccessChain",
        66 => "OpInBoundsAccessChain",
        67 => "OpPtrAccessChain",
        68 => "OpArrayLength",
        69 => "OpGenericPtrMemSemantics",
        70 => "OpInBoundsPtrAccessChain",
        71 => "OpDecorate",
        72 => "OpMemberDecorate",
        73 => "OpDecorationGroup",
        74 => "OpGroupDecorate",
        75 => "OpGroupMemberDecorate",
        77 => "OpVectorExtractDynamic",
        78 => "OpVectorInsertDynamic",
        79 => "OpVectorShuffle",
        80 => "OpCompositeConstruct",
        81 => "OpCompositeExtract",
        82 => "OpCompositeInsert",
        83 => "OpCopyObject",
        84 => "OpTranspose",
        86 => "OpSampledImage",
        87 => "OpImageSampleImplicitLod",
        88 => "OpImageSampleExplicitLod",
        89 => "OpImageSampleDrefImplicitLod",
        90 => "OpImageSampleDrefExplicitLod",
        91 => "OpImageSampleProjImplicitLod",
        92 => "OpImageSampleProjExplicitLod",
        93 => "OpImageSampleProjDrefImplicitLod",
        94 => "OpImageSampleProjDrefExplicitLod",
        95 => "OpImageFetch",
        96 => "OpImageGather",
        97 => "OpImageDrefGather",
        98 => "OpImageRead",
        99 => "OpImageWrite",
        100 => "OpImage",
        101 => "OpImageQueryFormat",
        102 => "OpImageQueryOrder",
        103 => "OpImageQuerySizeLod",
        104 => "OpImageQuerySize",
        105 => "OpImageQueryLod",
        106 => "OpImageQueryLevels",
        107 => "OpImageQuerySamples",
        109 => "OpConvertFToU",
        110 => "OpConvertFToS",
        111 => "OpConvertSToF",
        112 => "OpConvertUToF",
        113 => "OpUConvert",
        114 => "OpSConvert",
        115 => "OpFConvert",
        116 => "OpQuantizeToF16",
        117 => "OpConvertPtrToU",
        118 => "OpSatConvertSToU",
        119 => "OpSatConvertUToS",
        120 => "OpConvertUToPtr",
        121 => "OpPtrCastToGeneric",
        122 => "OpGenericCastToPtr",
        123 => "OpGenericCastToPtrExplicit",
        124 => "OpBitcast",
        126 => "OpSNegate",
        127 => "OpFNegate",
        128 => "OpIAdd",
        129 => "OpFAdd",
        130 => "OpISub",
        131 => "OpFSub",
        132 => "OpIMul",
        133 => "OpFMul",
        134 => "OpUDiv",
        135 => "OpSDiv",
        136 => "OpFDiv",
        137 => "OpUMod",
        138 => "OpSRem",
        139 => "OpSMod",
        140 => "OpFRem",
        141 => "OpFMod",
        142 => "OpVectorTimesScalar",
        143 => "OpMatrixTimesScalar",
        144 => "OpVectorTimesMatrix",
        145 => "OpMatrixTimesVector",
        146 => "OpMatrixTimesMatrix",
        147 => "OpOuterProduct",
        148 => "OpDot",
        149 => "OpIAddCarry",
        150 => "OpISubBorrow",
        151 => "OpUMulExtended",
        152 => "OpSMulExtended",
        154 => "OpAny",
        155 => "OpAll",
        156 => "OpIsNan",
        157 => "OpIsInf",
        158 => "OpIsFinite",
        159 => "OpIsNormal",
        160 => "OpSignBitSet",
        161 => "OpLessOrGreater",
        162 => "OpOrdered",
        163 => "OpUnordered",
        164 => "OpLogicalEqual",
        165 => "OpLogicalNotEqual",
        166 => "OpLogicalOr",
        167 => "OpLogicalAnd",
        168 => "OpLogicalNot",
        169 => "OpSelect",
        170 => "OpIEqual",
        171 => "OpINotEqual",
        172 => "OpUGreaterThan",
        173 => "OpSGreaterThan",
        174 => "OpUGreaterThanEqual",
        175 => "OpSGreaterThanEqual",
        176 => "OpULessThan",
        177 => "OpSLessThan",
        178 => "OpULessThanEqual",
        179 => "OpSLessThanEqual",
        180 => "OpFOrdEqual",
        181 => "OpFUnordEqual",
        182 => "OpFOrdNotEqual",
        183 => "OpFUnordNotEqual",
        184 => "OpFOrdLessThan",
        185 => "OpFUnordLessThan",
        186 => "OpFOrdGreaterThan",
        187 => "OpFUnordGreaterThan",
        188 => "OpFOrdLessThanEqual",
        189 => "OpFUnordLessThanEqual",
        190 => "OpFOrdGreaterThanEqual",
        191 => "OpFUnordGreaterThanEqual",
        194 => "OpShiftRightLogical",
        195 => "OpShiftRightArithmetic",
        196 => "OpShiftLeftLogical",
        197 => "OpBitwiseOr",
        198 => "OpBitwiseXor",
        199 => "OpBitwiseAnd",
        200 => "OpNot",
        201 => "OpBitFieldInsert",
        202 => "OpBitFieldSExtract",
        203 => "OpBitFieldUExtract",
        204 => "OpBitReverse",
        205 => "OpBitCount",
        207 => "OpDPdx",
        208 => "OpDPdy",
        209 => "OpFwidth",
        210 => "OpDPdxFine",
        211 => "OpDPdyFine",
        212 => "OpFwidthFine",
        213 => "OpDPdxCoarse",
        214 => "OpDPdyCoarse",
        215 => "OpFwidthCoarse",
        218 => "OpEmitVertex",
        219 => "OpEndPrimitive",
        220 => "OpEmitStreamVertex",
        221 => "OpEndStreamPrimitive",
        224 => "OpControlBarrier",
        225 => "OpMemoryBarrier",
        227 => "OpAtomicLoad",
        228 => "OpAtomicStore",
        229 => "OpAtomicExchange",
        230 => "OpAtomicCompareExchange",
        231 => "OpAtomicCompareExchangeWeak",
        232 => "OpAtomicIIncrement",
        233 => "OpAtomicIDecrement",
        234 => "OpAtomicIAdd",
        235 => "OpAtomicISub",
        236 => "OpAtomicSMin",
        237 => "OpAtomicUMin",
        238 => "OpAtomicSMax",
        239 => "OpAtomicUMax",
        240 => "OpAtomicAnd",
        241 => "OpAtomicOr",
        242 => "OpAtomicXor",
        245 => "OpPhi",
        246 => "OpLoopMerge",
        247 => "OpSelectionMerge",
        248 => "OpLabel",
        249 => "OpBranch",
        250 => "OpBranchConditional",
        251 => "OpSwitch",
        252 => "OpKill",
        253 => "OpReturn",
        254 => "OpReturnValue",
        255 => "OpUnreachable",
        256 => "OpLifetimeStart",
        257 => "OpLifetimeStop",
        259 => "OpGroupAsyncCopy",
        260 => "OpGroupWaitEvents",
        261 => "OpGroupAll",
        262 => "OpGroupAny",
        263 => "OpGroupBroadcast",
        264 => "OpGroupIAdd",
        265 => "OpGroupFAdd",
        266 => "OpGroupFMin",
        267 => "OpGroupUMin",
        268 => "OpGroupSMin",
        269 => "OpGroupFMax",
        270 => "OpGroupUMax",
        271 => "OpGroupSMax",
        274 => "OpReadPipe",
        275 => "OpWritePipe",
        276 => "OpReservedReadPipe",
        277 => "OpReservedWritePipe",
        278 => "OpReserveReadPipePackets",
        279 => "OpReserveWritePipePackets",
        280 => "OpCommitReadPipe",
        281 => "OpCommitWritePipe",
        282 => "OpIsValidReserveId",
        283 => "OpGetNumPipePackets",
        284 => "OpGetMaxPipePackets",
        285 => "OpGroupReserveReadPipePackets",
        286 => "OpGroupReserveWritePipePackets",
        287 => "OpGroupCommitReadPipe",
        288 => "OpGroupCommitWritePipe",
        291 => "OpEnqueueMarker",
        292 => "OpEnqueueKernel",
        293 => "OpGetKernelNDrangeSubGroupCount",
        294 => "OpGetKernelNDrangeMaxSubGroupSize",
        295 => "OpGetKernelWorkGroupSize",
        296 => "OpGetKernelPreferredWorkGroupSizeMultiple",
        297 => "OpRetainEvent",
        298 => "OpReleaseEvent",
        299 => "OpCreateUserEvent",
        300 => "OpIsValidEvent",
        301 => "OpSetUserEventStatus",
        302 => "OpCaptureEventProfilingInfo",
        303 => "OpGetDefaultQueue",
        304 => "OpBuildNDRange",
        305 => "OpImageSparseSampleImplicitLod",
        306 => "OpImageSparseSampleExplicitLod",
        307 => "OpImageSparseSampleDrefImplicitLod",
        308 => "OpImageSparseSampleDrefExplicitLod",
        309 => "OpImageSparseSampleProjImplicitLod",
        310 => "OpImageSparseSampleProjExplicitLod",
        311 => "OpImageSparseSampleProjDrefImplicitLod",
        312 => "OpImageSparseSampleProjDrefExplicitLod",
        313 => "OpImageSparseFetch",
        314 => "OpImageSparseGather",
        315 => "OpImageSparseDrefGather",
        316 => "OpImageSparseTexelsResident",
        317 => "OpNoLine",
        318 => "OpAtomicFlagTestAndSet",
        319 => "OpAtomicFlagClear",
        320 => "OpImageSparseRead",
        321 => "OpSizeOf",
        322 => "OpTypePipeStorage",
        323 => "OpConstantPipeStorage",
        324 => "OpCreatePipeFromPipeStorage",
        325 => "OpGetKernelLocalSizeForSubgroupCount",
        326 => "OpGetKernelMaxNumSubgroups",
        327 => "OpTypeNamedBarrier",
        328 => "OpNamedBarrierInitialize",
        329 => "OpMemoryNamedBarrier",
        330 => "OpModuleProcessed",
        331 => "OpExecutionModeId",
        332 => "OpDecorateId",
        333 => "OpGroupNonUniformElect",
        334 => "OpGroupNonUniformAll",
        335 => "OpGroupNonUniformAny",
        336 => "OpGroupNonUniformAllEqual",
        337 => "OpGroupNonUniformBroadcast",
        338 => "OpGroupNonUniformBroadcastFirst",
        339 => "OpGroupNonUniformBallot",
        340 => "OpGroupNonUniformInverseBallot",
        341 => "OpGroupNonUniformBallotBitExtract",
        342 => "OpGroupNonUniformBallotBitCount",
        343 => "OpGroupNonUniformBallotFindLSB",
        344 => "OpGroupNonUniformBallotFindMSB",
        345 => "OpGroupNonUniformShuffle",
        346 => "OpGroupNonUniformShuffleXor",
        347 => "OpGroupNonUniformShuffleUp",
        348 => "OpGroupNonUniformShuffleDown",
        349 => "OpGroupNonUniformIAdd",
        350 => "OpGroupNonUniformFAdd",
        351 => "OpGroupNonUniformIMul",
        352 => "OpGroupNonUniformFMul",
        353 => "OpGroupNonUniformSMin",
        354 => "OpGroupNonUniformUMin",
        355 => "OpGroupNonUniformFMin",
        356 => "OpGroupNonUniformSMax",
        357 => "OpGroupNonUniformUMax",
        358 => "OpGroupNonUniformFMax",
        359 => "OpGroupNonUniformBitwiseAnd",
        360 => "OpGroupNonUniformBitwiseOr",
        361 => "OpGroupNonUniformBitwiseXor",
        362 => "OpGroupNonUniformLogicalAnd",
        363 => "OpGroupNonUniformLogicalOr",
        364 => "OpGroupNonUniformLogicalXor",
        365 => "OpGroupNonUniformQuadBroadcast",
        366 => "OpGroupNonUniformQuadSwap",
        400 => "OpCopyLogical",
        401 => "OpPtrEqual",
        402 => "OpPtrNotEqual",
        403 => "OpPtrDiff",
        4416 => "OpTerminateInvocation",
        4421 => "OpSubgroupBallotKHR",
        4422 => "OpSubgroupFirstInvocationKHR",
        4428 => "OpSubgroupAllKHR",
        4429 => "OpSubgroupAnyKHR",
        4430 => "OpSubgroupAllEqualKHR",
        4432 => "OpSubgroupReadInvocationKHR",
        6035 => "OpAtomicFAddEXT",
        _ => return format!("opcode {o}"),
    };
    n.to_string()
}

// --------------------------------------------------------------- module
#[derive(Clone, Debug)]
enum Type {
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    /// (storage class, pointee type)
    Pointer(u32, u32),
    Function,
    Other,
}

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_CROSS_WORKGROUP: u32 = 5;
const SC_FUNCTION: u32 = 7;
const SC_GENERIC: u32 = 8;
/// Elements of the largest program-scope constant array loads can read (a
/// load is a chain of one select per element).
const MAX_TABLE: u32 = 64;

const DEC_BUILTIN: u32 = 11;
const DEC_SATURATED_CONVERSION: u32 = 28;
const DEC_FP_ROUNDING_MODE: u32 = 39;

const BI_NUM_WORKGROUPS: u32 = 24;
const BI_WORKGROUP_SIZE: u32 = 25;
const BI_WORKGROUP_ID: u32 = 26;
const BI_LOCAL_INVOCATION_ID: u32 = 27;
const BI_GLOBAL_INVOCATION_ID: u32 = 28;
const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
const BI_WORK_DIM: u32 = 30;
const BI_GLOBAL_SIZE: u32 = 31;
const BI_ENQUEUED_WORKGROUP_SIZE: u32 = 32;
const BI_GLOBAL_OFFSET: u32 = 33;
const BI_SUBGROUP_SIZE: u32 = 36;
const BI_SUBGROUP_MAX_SIZE: u32 = 37;
const BI_NUM_SUBGROUPS: u32 = 38;
const BI_NUM_ENQUEUED_SUBGROUPS: u32 = 39;
const BI_SUBGROUP_ID: u32 = 40;
const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
/// Not a SPIR-V built-in: the work-group's linear size, cached with them.
const BI_LOCAL_LINEAR_SIZE: u32 = u32::MAX;

/// SPIR-V execution / memory scope of a sub-group.
const SCOPE_SUBGROUP: u64 = 3;
/// SPIR-V execution scope of a work-group.
const SCOPE_WORKGROUP: u64 = 2;
/// Memory semantics bit: order global (cross-work-group) memory.
const SEM_CROSS_WORKGROUP_MEMORY: u64 = 0x200;
/// Memory semantics bit: order local (work-group) memory.
const SEM_WORKGROUP_MEMORY: u64 = 0x100;
/// Memory semantics bits naming a storage class (uniform, sub-group,
/// work-group, cross-work-group, atomic-counter and image memory).
const SEM_STORAGE_CLASSES: u64 = 0xfc0;
/// OpenCL `CLK_GLOBAL_MEM_FENCE`.
const CLK_GLOBAL_MEM_FENCE: u64 = 0x02;

/// The ordering of SPIR-V memory semantics `sem` as an ISA modifier, or
/// `None` for relaxed. Unknown (non-constant) semantics count as
/// sequentially consistent, the strongest.
fn sem_order(sem: Option<u64>) -> Option<&'static str> {
    let s = sem.unwrap_or(0x10);
    if s & 0x10 != 0 {
        Some("sc")
    } else if s & 0x8 != 0 || s & 0x6 == 0x6 {
        Some("acq_rel")
    } else if s & 0x4 != 0 {
        Some("release")
    } else if s & 0x2 != 0 {
        Some("acquire")
    } else {
        None
    }
}

/// A SPIR-V memory scope as an ISA scope modifier. Unknown scopes count as
/// the device scope.
fn scope_name(scope: Option<u64>) -> &'static str {
    match scope {
        Some(0) => "sys",
        Some(2) => "wg",
        Some(3) | Some(4) => "sg",
        _ => "dev",
    }
}

/// An OpenCL `memory_scope` value (`memory_scope_work_item` = 0,
/// `work_group` = 1, `device` = 2, `all_svm_devices` = 3, `sub_group` = 4)
/// as an ISA scope modifier.
fn cl_scope_name(scope: Option<u64>) -> &'static str {
    match scope {
        Some(0) | Some(4) => "sg",
        Some(1) => "wg",
        Some(3) => "sys",
        _ => "dev",
    }
}

/// The ISA scope of a fence with SPIR-V memory scope `scope` and semantics
/// `sem`: global (cross-work-group) memory is ordered at `scope`; local
/// memory alone at the work-group (a CU's SGs see its accesses in order).
/// `None` when the semantics name no memory to order.
fn fence_scope(scope: Option<u64>, sem: Option<u64>) -> Option<&'static str> {
    match sem {
        None => Some(scope_name(scope)),
        Some(s) if s & SEM_CROSS_WORKGROUP_MEMORY != 0 => Some(scope_name(scope)),
        Some(s) if s & SEM_WORKGROUP_MEMORY != 0 => Some(if scope_name(scope) == "sg" { "sg" } else { "wg" }),
        Some(_) => None,
    }
}

#[derive(Clone, Debug)]
enum Const {
    Scalar(u64),
    Bool(bool),
    Composite(Vec<u32>),
    Null,
}

#[derive(Clone, Debug)]
struct Inst {
    op: u16,
    w: Vec<u32>,
    line: Option<u32>,
}

#[derive(Clone, Debug, Default)]
struct Func {
    params: Vec<(u32, u32)>,
    blocks: Vec<(u32, Vec<Inst>)>,
}

#[derive(Default)]
struct Module {
    names: HashMap<u32, String>,
    builtins: HashMap<u32, u32>,
    types: HashMap<u32, Type>,
    consts: HashMap<u32, Const>,
    /// Module-scope variables: id -> pointer type.
    gvars: HashMap<u32, u32>,
    /// Initializers of module-scope variables: id -> constant id.
    ginit: HashMap<u32, u32>,
    /// Result type of every result id.
    rtypes: HashMap<u32, u32>,
    funcs: HashMap<u32, Func>,
    entries: Vec<(u32, String)>,
    ext_ocl: HashSet<u32>,
    undefs: HashSet<u32>,
    /// Results decorated SaturatedConversion (`convert_T_sat`).
    sat: HashSet<u32>,
    /// FPRoundingMode decorations (`convert_T_rte` ...): id -> mode.
    fprm: HashMap<u32, u32>,
}

fn read_string(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (i, w) in words.iter().enumerate() {
        for k in 0..4 {
            let b = (w >> (8 * k)) as u8;
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), i + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

/// Evaluate an OpSpecConstantOp at load time. `None` means the result is
/// undefined (an operand is OpUndef, so any value is correct).
fn fold_spec_op(m: &Module, rty: u32, opc: u16, args: &[u32]) -> SimResult<Option<Const>> {
    const NOT: u16 = 200;
    let unsupported = || err(format!("OpSpecConstantOp {} is not supported", op_name(opc)));
    if args.is_empty() {
        return Err(unsupported());
    }
    if args.iter().any(|a| m.undefs.contains(a)) {
        return Ok(None);
    }
    if opc == op::BITCAST {
        // Same size, same bits.
        return m.consts.get(&args[0]).cloned().map(Some).ok_or_else(unsupported);
    }
    let width = |t: u32| match m.types.get(&t) {
        Some(Type::Int(w)) => Some(*w),
        _ => None,
    };
    let scalar = |id: u32| match m.consts.get(&id) {
        Some(Const::Scalar(v)) => Some(*v),
        Some(Const::Null) => Some(0),
        _ => None,
    };
    let sext = |v: u64, w: u32| if w >= 64 { v as i64 } else { ((v << (64 - w)) as i64) >> (64 - w) };
    let Some(rw) = width(rty) else { return Err(unsupported()) };
    let mask = if rw >= 64 { u64::MAX } else { (1u64 << rw) - 1 };
    let a = scalar(args[0]).ok_or_else(unsupported)?;
    let v = match opc {
        op::U_CONVERT => a,
        op::S_CONVERT => {
            let aw = m.rtypes.get(&args[0]).and_then(|t| width(*t)).ok_or_else(unsupported)?;
            sext(a, aw) as u64
        }
        op::S_NEGATE => a.wrapping_neg(),
        NOT => !a,
        _ => {
            let b = args.get(1).and_then(|&b| scalar(b)).ok_or_else(unsupported)?;
            let (sa, sb) = (sext(a & mask, rw), sext(b & mask, rw));
            let sh = (b & mask) as u32;
            match opc {
                op::I_ADD => a.wrapping_add(b),
                op::I_SUB => a.wrapping_sub(b),
                op::I_MUL => a.wrapping_mul(b),
                op::U_DIV | op::U_MOD | op::S_DIV | op::S_REM if b & mask == 0 => {
                    return Err(err("OpSpecConstantOp divides by zero"));
                }
                op::U_DIV => (a & mask) / (b & mask),
                op::U_MOD => (a & mask) % (b & mask),
                op::S_DIV => sa.wrapping_div(sb) as u64,
                op::S_REM => sa.wrapping_rem(sb) as u64,
                op::SHIFT_LEFT_LOGICAL if sh < rw => a << sh,
                op::SHIFT_RIGHT_LOGICAL if sh < rw => (a & mask) >> sh,
                op::SHIFT_RIGHT_ARITHMETIC if sh < rw => (sa >> sh) as u64,
                // Shifting by the width or more is undefined.
                op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => return Ok(None),
                op::BITWISE_OR => a | b,
                op::BITWISE_XOR => a ^ b,
                op::BITWISE_AND => a & b,
                _ => return Err(unsupported()),
            }
        }
    };
    Ok(Some(Const::Scalar(v & mask)))
}

fn parse(bytes: &[u8]) -> SimResult<Module> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(err("not a SPIR-V module (bad size)"));
    }
    let mut words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if words[0] == 0x0302_2307 {
        for w in words.iter_mut() {
            *w = w.swap_bytes();
        }
    }
    if words[0] != 0x0723_0203 {
        return Err(err("not a SPIR-V module (bad magic number)"));
    }
    let mut m = Module::default();
    let mut i = 5;
    let mut cur_fn: Option<(u32, Func)> = None;
    let mut line: Option<u32> = None;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let o = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(err("truncated instruction stream"));
        }
        let w = &words[i + 1..i + wc];
        i += wc;
        match o {
            op::NAME => {
                m.names.insert(w[0], read_string(&w[1..]).0);
            }
            op::LINE => line = Some(w[1]),
            op::NO_LINE => line = None,
            op::EXT_INST_IMPORT => {
                if read_string(&w[1..]).0 == "OpenCL.std" {
                    m.ext_ocl.insert(w[0]);
                }
            }
            op::ENTRY_POINT => {
                let (name, _) = read_string(&w[2..]);
                m.entries.push((w[1], name));
            }
            op::DECORATE => {
                if w.len() >= 3 && w[1] == DEC_BUILTIN {
                    m.builtins.insert(w[0], w[2]);
                }
                if w.len() >= 2 && w[1] == DEC_SATURATED_CONVERSION {
                    m.sat.insert(w[0]);
                }
                if w.len() >= 3 && w[1] == DEC_FP_ROUNDING_MODE {
                    m.fprm.insert(w[0], w[2]);
                }
            }
            op::TYPE_VOID => {
                m.types.insert(w[0], Type::Void);
            }
            op::TYPE_BOOL => {
                m.types.insert(w[0], Type::Bool);
            }
            op::TYPE_INT => {
                m.types.insert(w[0], Type::Int(w[1]));
            }
            op::TYPE_FLOAT => {
                m.types.insert(w[0], Type::Float(w[1]));
            }
            op::TYPE_VECTOR => {
                m.types.insert(w[0], Type::Vector(w[1], w[2]));
            }
            op::TYPE_ARRAY => {
                m.types.insert(w[0], Type::Array(w[1], w[2]));
            }
            op::TYPE_STRUCT => {
                m.types.insert(w[0], Type::Struct(w[1..].to_vec()));
            }
            op::TYPE_POINTER => {
                m.types.insert(w[0], Type::Pointer(w[1], w[2]));
            }
            op::TYPE_FUNCTION => {
                m.types.insert(w[0], Type::Function);
            }
            24..=27 | 29 | 31 | 34..=39 => {
                m.types.insert(w[0], Type::Other);
            }
            op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::SPEC_CONSTANT_TRUE | op::SPEC_CONSTANT_FALSE => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Bool(o == op::CONSTANT_TRUE || o == op::SPEC_CONSTANT_TRUE));
            }
            // OpenCL has no specialization, so spec constants take their
            // default values. Newer clangs emit OpSpecConstantOp for constant
            // expressions they leave unfolded (such as a bitcast of undef).
            op::SPEC_CONSTANT_OP => {
                m.rtypes.insert(w[1], w[0]);
                match fold_spec_op(&m, w[0], w[2] as u16, &w[3..])? {
                    Some(c) => {
                        m.consts.insert(w[1], c);
                    }
                    None => {
                        m.undefs.insert(w[1]);
                    }
                }
            }
            op::CONSTANT | op::SPEC_CONSTANT => {
                m.rtypes.insert(w[1], w[0]);
                let lo = w[2] as u64;
                let hi = w.get(3).copied().unwrap_or(0) as u64;
                m.consts.insert(w[1], Const::Scalar(lo | (hi << 32)));
            }
            op::CONSTANT_COMPOSITE | op::SPEC_CONSTANT_COMPOSITE => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Composite(w[2..].to_vec()));
            }
            op::CONSTANT_NULL => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Null);
            }
            op::FUNCTION => {
                m.rtypes.insert(w[1], w[0]);
                cur_fn = Some((w[1], Func::default()));
            }
            op::FUNCTION_PARAMETER => {
                m.rtypes.insert(w[1], w[0]);
                if let Some((_, f)) = cur_fn.as_mut() {
                    f.params.push((w[1], w[0]));
                }
            }
            op::FUNCTION_END => {
                if let Some((id, f)) = cur_fn.take() {
                    m.funcs.insert(id, f);
                }
            }
            op::LABEL => {
                if let Some((_, f)) = cur_fn.as_mut() {
                    f.blocks.push((w[0], Vec::new()));
                }
            }
            op::VARIABLE if cur_fn.is_none() => {
                m.rtypes.insert(w[1], w[0]);
                m.gvars.insert(w[1], w[0]);
                if let Some(&init) = w.get(3) {
                    m.ginit.insert(w[1], init);
                }
            }
            op::UNDEF if cur_fn.is_none() => {
                m.rtypes.insert(w[1], w[0]);
                m.undefs.insert(w[1]);
            }
            _ => {
                if let Some((_, f)) = cur_fn.as_mut() {
                    if !no_result(o) && w.len() >= 2 {
                        m.rtypes.insert(w[1], w[0]);
                    }
                    if let Some((_, b)) = f.blocks.last_mut() {
                        b.push(Inst { op: o, w: w.to_vec(), line });
                    }
                }
            }
        }
    }
    Ok(m)
}

/// Names of the kernel entry points of a SPIR-V module.
pub fn entry_points(bytes: &[u8]) -> SimResult<Vec<String>> {
    Ok(parse(bytes)?.entries.into_iter().map(|e| e.1).collect())
}

// ------------------------------------------------------------------- IR
#[derive(Clone, Debug, PartialEq)]
enum Opnd {
    V(u32),
    Imm(u32),
    S(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Space {
    Global,
    Shared,
}

#[derive(Clone, Debug)]
enum Val {
    /// Scalar (one component) or vector components.
    C(Vec<Opnd>),
    /// Pointer: base + byte offset in a state space.
    Addr(Opnd, i32, Space),
    /// 64-bit value equal to low32(v) << c, with c >= 32.
    Shl64(Opnd, u32),
    /// A loaded built-in vector (work-item id, sizes...).
    Builtin(u32),
    /// The exact 64-bit product of two 32-bit values `a * b` (sign- or
    /// zero-extended). A right shift by a constant reads the high half
    /// (`mul.hi`); every other use takes the low half (`mul.lo`).
    Wide { a: Opnd, b: Opnd, signed: bool },
    /// A comparison emitted at its single use (`cmp` into p7); the flag
    /// negates the result (ordered "not equal" is the negation of `equ`).
    Cmp(String, Opnd, Opnd, bool),
    /// A pointer into a program-scope constant array (such as the lookup
    /// table clang makes of a `switch`): the variable and a byte offset.
    /// Loads through it select among the array's values.
    Table(u32, Opnd),
}

#[derive(Clone, Debug)]
enum Arg {
    D(u32),
    U(Opnd),
    M(Opnd, i32),
    R(String),
}

#[derive(Clone, Debug)]
struct Ins {
    op: String,
    args: Vec<Arg>,
    guard: Option<String>,
    /// Dead-code group: the instructions of a group are removed together
    /// when none of the values they define is used (see `Tr::dce`).
    dce: Option<u32>,
}

#[derive(Clone, Debug)]
enum Term {
    None,
    Br(u32),
    /// `pre` computes p7; branch to `t` when p7 is true.
    Cond {
        pre: Vec<Ins>,
        t: u32,
        f: u32,
    },
    Switch {
        sel: Opnd,
        cases: Vec<(u32, u32)>,
        default: u32,
    },
    Exit,
}

#[derive(Clone, Debug)]
struct Bb {
    label: u32,
    insts: Vec<Ins>,
    term: Term,
    /// (destination vreg, incoming (pred label, source))
    phis: Vec<(u32, Vec<(u32, Opnd)>)>,
}

impl Term {
    fn succs(&self) -> Vec<u32> {
        match self {
            Term::Br(t) => vec![*t],
            Term::Cond { t, f, .. } => {
                if t == f {
                    vec![*t]
                } else {
                    vec![*t, *f]
                }
            }
            Term::Switch { cases, default, .. } => {
                let mut v = vec![*default];
                for (_, l) in cases {
                    if !v.contains(l) {
                        v.push(*l);
                    }
                }
                v
            }
            _ => vec![],
        }
    }
}

fn ins(op: impl Into<String>, args: Vec<Arg>) -> Ins {
    Ins { op: op.into(), args, guard: None, dce: None }
}

/// Signedness of a 64-bit value that is the extension of its low 32 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sg {
    /// Sign-extended.
    S,
    /// Zero-extended.
    U,
    /// Below 2^31: both.
    Any,
}

fn join_sg(a: Sg, b: Sg) -> Option<Sg> {
    match (a, b) {
        (x, y) if x == y => Some(x),
        (Sg::Any, x) | (x, Sg::Any) => Some(x),
        _ => None,
    }
}

/// What the translator knows of a 64-bit integer value. Registers are 32
/// bits wide, so a 64-bit value is its low half (`Val`) plus, when needed,
/// a high half: implied by the low half for an extension, computed into
/// registers for a full 64-bit value.
#[derive(Clone, Debug, PartialEq)]
enum K {
    /// The sign- or zero-extension of its low 32 bits: exactly (`true`:
    /// casts, work-item ids, constants, and sums whose range fits) or by
    /// assumption (`false`): a sum or difference with a sign-extended
    /// variable, and a loop counter stepped by a constant or a signed value,
    /// are assumed not to leave the 32-bit range, as `int` arithmetic (which
    /// clang widens to 64 bits for indices and loop bounds) may not.
    /// clang's widened `int` code and genuine `long` arithmetic on
    /// sign-extended `int` values are the same SPIR-V, so the latter shares
    /// the assumption.
    N(Sg, bool),
    /// A full 64-bit value (products, left shifts, 64-bit constants and
    /// whatever they reach): its high halves are in `Tr::hi64`.
    W,
    /// A value whose high half is not computed; the string names it.
    Unknown(String),
}

impl K {
    fn join(&self, o: &K) -> K {
        match (self, o) {
            (K::Unknown(s), _) | (_, K::Unknown(s)) => K::Unknown(s.clone()),
            (K::N(a, ea), K::N(b, eb)) => match join_sg(*a, *b) {
                Some(s) => K::N(s, *ea && *eb),
                None => K::W,
            },
            _ => K::W,
        }
    }

    fn inexact(self) -> K {
        match self {
            K::N(s, _) => K::N(s, false),
            k => k,
        }
    }
}

/// The extension that holds every value of `r`, if one does.
fn sg_of_range(r: (i128, i128)) -> Option<Sg> {
    if r.0 >= 0 && r.1 <= i32::MAX as i128 {
        Some(Sg::Any)
    } else if r.0 >= 0 && r.1 <= u32::MAX as i128 {
        Some(Sg::U)
    } else if r.0 >= i32::MIN as i128 && r.1 <= i32::MAX as i128 {
        Some(Sg::S)
    } else {
        None
    }
}

/// The class of a 64-bit constant.
fn const_class(c: u64) -> K {
    let s = c as i64;
    if (0..1 << 31).contains(&s) {
        K::N(Sg::Any, true)
    } else if (1 << 31..1 << 32).contains(&s) {
        K::N(Sg::U, true)
    } else if (-(1 << 31)..0).contains(&s) {
        K::N(Sg::S, true)
    } else {
        K::W
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sk {
    I(u32),
    F,
    B,
    P,
}

const P7: &str = "p7";

/// (block index, destination vregs per component, incoming (value id, pred label))
type PendingPhi = (usize, Vec<u32>, Vec<(u32, u32)>);

struct Tr<'m> {
    m: &'m Module,
    vals: HashMap<u32, Val>,
    nv: u32,
    blocks: Vec<Bb>,
    bidx: HashMap<u32, usize>,
    cur: usize,
    entry_extra: Vec<Ins>,
    builtin_cache: HashMap<(u32, u32), u32>,
    /// Ordering and scope modifiers of the next `atom` (see `atomic`).
    atomic_order: String,
    shared_off: HashMap<u32, u32>,
    shared_size: u32,
    /// 64-bit values known to be the extension of their low 32 bits:
    /// id -> sign-extended (true) or zero-extended (false).
    ext64: HashMap<u32, bool>,
    /// id -> uses (block label, opcode, word position)
    uses: HashMap<u32, Vec<(u32, u16, usize)>>,
    pending_phis: Vec<PendingPhi>,
    line: Option<u32>,
    params_desc: Vec<String>,
    /// The kind of every kernel parameter, for `.params`: a `__global`
    /// pointer is a buffer, anything else a scalar.
    param_kinds: Vec<&'static str>,
    /// Classes of the 64-bit integer values (see `K`).
    k64: HashMap<u32, K>,
    /// Work-item ids and sizes read as 64-bit values (size_t).
    wi64: std::collections::HashSet<u32>,
    /// 64-bit sums of a work-item id or size and a small constant: below
    /// 2^32 for every work-item a GPU can run.
    wi_bump: std::collections::HashSet<u32>,
    /// High halves (per component) of the 64-bit values of class `K::W`.
    hi64: HashMap<u32, Vec<Opnd>>,
    /// Ranges of exactly known extensions, when narrower than their class's.
    rng: HashMap<u32, (i128, i128)>,
    /// High halves derived from low halves, per (value, block).
    hi_cache: HashMap<(u32, usize), Vec<Opnd>>,
    /// Classes of the 64-bit phis from the previous attempt (a phi's class
    /// depends on values defined later; see `to_simt`).
    phi_guess: HashMap<u32, K>,
    /// 64-bit phis: (id, incoming values).
    phi64: Vec<(u32, Vec<u32>)>,
    /// High-half phis, resolved like `pending_phis`.
    pending_hi_phis: Vec<PendingPhi>,
    /// Phi destinations that `dce` may remove.
    dce_phis: HashSet<u32>,
    /// The dead-code group of the instructions being emitted, if any.
    dce_group: Option<u32>,
    ngroups: u32,
    /// The SPIR-V block being lowered.
    spv_block: u32,
    /// SPIR-V block -> label of its last part, for blocks split by a loop.
    alias: HashMap<u32, u32>,
    /// Blocks the translator added.
    nsynth: u32,
}

impl<'m> Tr<'m> {
    fn e(&self, msg: impl Into<String>) -> SimError {
        match self.line {
            Some(l) => err(format!("{} (source line {l})", msg.into())),
            None => err(msg),
        }
    }

    fn ty(&self, t: u32) -> SimResult<&Type> {
        self.m.types.get(&t).ok_or_else(|| err(format!("unknown type %{t}")))
    }

    fn rty(&self, id: u32) -> SimResult<u32> {
        self.m.rtypes.get(&id).copied().ok_or_else(|| err(format!("value %{id} has no type")))
    }

    /// Scalar kind of a scalar/vector type.
    fn sk(&self, t: u32) -> SimResult<Sk> {
        Ok(match self.ty(t)? {
            Type::Bool => Sk::B,
            Type::Int(w) => Sk::I(*w),
            Type::Float(32) => Sk::F,
            Type::Float(w) => {
                return Err(
                    self.e(format!("{w}-bit floating point is not supported (only float); double needs cl_khr_fp64"))
                )
            }
            Type::Vector(e, _) => return self.sk(*e),
            Type::Pointer(..) => Sk::P,
            other => return Err(self.e(format!("unsupported value type {other:?}"))),
        })
    }

    fn ncomp(&self, t: u32) -> SimResult<usize> {
        Ok(match self.ty(t)? {
            Type::Vector(_, n) => *n as usize,
            _ => 1,
        })
    }

    fn space_of_ptr_type(&self, t: u32) -> SimResult<Space> {
        match self.ty(t)? {
            Type::Pointer(SC_CROSS_WORKGROUP, _) => Ok(Space::Global),
            Type::Pointer(SC_WORKGROUP, _) => Ok(Space::Shared),
            Type::Pointer(SC_FUNCTION, _) => {
                Err(self.e("private (per-work-item) arrays are not supported; use __local memory or registers"))
            }
            Type::Pointer(SC_GENERIC, _) => {
                Err(self.e("generic address space pointers are not supported; use __global or __local"))
            }
            Type::Pointer(SC_UNIFORM_CONSTANT, _) => {
                Err(self.e("__constant program-scope data is not supported; pass it as a __global buffer"))
            }
            Type::Pointer(sc, _) => Err(self.e(format!("unsupported pointer storage class {sc}"))),
            _ => Err(self.e("expected a pointer type")),
        }
    }

    fn size_of(&self, t: u32) -> SimResult<u32> {
        Ok(match self.ty(t)? {
            Type::Bool => 1,
            Type::Int(w) | Type::Float(w) => (*w).div_ceil(8),
            Type::Vector(e, n) => self.size_of(*e)? * if *n == 3 { 4 } else { *n },
            Type::Array(e, len) => {
                let n = match self.m.consts.get(len) {
                    Some(Const::Scalar(v)) => *v as u32,
                    _ => return Err(err("array length is not a constant")),
                };
                self.size_of(*e)? * n
            }
            Type::Struct(ms) => {
                let mut off: u32 = 0;
                let mut al: u32 = 1;
                for mt in ms.clone() {
                    let a = self.align_of(mt)?;
                    al = al.max(a);
                    off = off.div_ceil(a) * a + self.size_of(mt)?;
                }
                off.div_ceil(al) * al
            }
            Type::Pointer(..) => 8,
            _ => return Err(err("type has no size")),
        })
    }

    fn align_of(&self, t: u32) -> SimResult<u32> {
        Ok(match self.ty(t)? {
            Type::Array(e, _) => self.align_of(*e)?,
            Type::Struct(ms) => {
                let mut a = 1;
                for mt in ms.clone() {
                    a = a.max(self.align_of(mt)?);
                }
                a
            }
            _ => self.size_of(t)?.max(1),
        })
    }

    fn struct_member_offset(&self, ms: &[u32], k: usize) -> SimResult<u32> {
        let mut off: u32 = 0;
        for (i, mt) in ms.iter().enumerate() {
            let a = self.align_of(*mt)?;
            off = off.div_ceil(a) * a;
            if i == k {
                return Ok(off);
            }
            off += self.size_of(*mt)?;
        }
        Err(err("struct member index out of range"))
    }

    fn nv(&mut self) -> u32 {
        self.nv += 1;
        self.nv - 1
    }

    fn emit(&mut self, mut i: Ins) {
        let c = self.cur;
        if i.dce.is_none() {
            i.dce = self.dce_group;
        }
        self.blocks[c].insts.push(i);
    }

    /// Start a dead-code group (instructions that only compute high halves
    /// of 64-bit values); returns the group to restore with `dce_end`.
    fn dce_begin(&mut self) -> Option<u32> {
        self.ngroups += 1;
        self.dce_group.replace(self.ngroups)
    }

    fn dce_end(&mut self, prev: Option<u32>) {
        self.dce_group = prev;
    }

    fn const_u64(&self, id: u32) -> Option<u64> {
        match self.m.consts.get(&id) {
            Some(Const::Scalar(v)) => Some(*v),
            Some(Const::Null) => Some(0),
            Some(Const::Bool(b)) => Some(*b as u64),
            _ => None,
        }
    }

    /// The value of an id (constants and module variables included).
    fn get(&mut self, id: u32) -> SimResult<Val> {
        if let Some(v) = self.vals.get(&id) {
            return Ok(v.clone());
        }
        if let Some(c) = self.m.consts.get(&id).cloned() {
            let t = self.rty(id)?;
            return Ok(match c {
                Const::Scalar(v) => Val::C(vec![Opnd::Imm(v as u32)]),
                Const::Bool(b) => Val::C(vec![Opnd::Imm(b as u32)]),
                Const::Null => {
                    if let Type::Pointer(..) = self.ty(t)? {
                        Val::Addr(Opnd::Imm(0), 0, Space::Global)
                    } else {
                        Val::C(vec![Opnd::Imm(0); self.ncomp(t)?])
                    }
                }
                Const::Composite(parts) => {
                    let mut out = Vec::new();
                    for p in parts {
                        out.extend(self.comps(p)?);
                    }
                    Val::C(out)
                }
            });
        }
        if self.m.undefs.contains(&id) {
            let t = self.rty(id)?;
            return Ok(Val::C(vec![Opnd::Imm(0); self.ncomp(t)?]));
        }
        if let Some(&off) = self.shared_off.get(&id) {
            return Ok(Val::Addr(Opnd::Imm(off), 0, Space::Shared));
        }
        if self.m.gvars.contains_key(&id) && self.table(id).is_some() {
            return Ok(Val::Table(id, Opnd::Imm(0)));
        }
        if self.m.gvars.contains_key(&id) {
            return Err(self.e(format!(
                "program-scope variable `{}` is not supported",
                self.m.names.get(&id).cloned().unwrap_or_else(|| format!("%{id}"))
            )));
        }
        Err(self.e(format!("value %{id} used before its definition")))
    }

    /// Materialize a scalar value as a simple operand.
    fn mat(&mut self, v: &Val) -> SimResult<Opnd> {
        Ok(match v {
            Val::C(c) => {
                if c.len() != 1 {
                    return Err(self.e("vector value used where a scalar is expected"));
                }
                c[0].clone()
            }
            Val::Addr(b, 0, _) => b.clone(),
            Val::Addr(Opnd::Imm(b), off, _) => Opnd::Imm(b.wrapping_add(*off as u32)),
            Val::Addr(b, off, _) => {
                let d = self.nv();
                self.emit(ins("add.u32", vec![Arg::D(d), Arg::U(b.clone()), Arg::U(Opnd::Imm(*off as u32))]));
                Opnd::V(d)
            }
            Val::Shl64(..) => Opnd::Imm(0),
            Val::Wide { a, b, .. } => self.bin("mul.u32", a.clone(), b.clone()),
            Val::Builtin(_) => return Err(self.e("a built-in vector cannot be used directly")),
            Val::Table(..) => {
                return Err(self.e("a pointer into a program-scope constant array can only be loaded from"))
            }
            Val::Cmp(setp, a, b, neg) => {
                let d = self.nv();
                self.emit(ins(setp.clone(), vec![Arg::R(P7.into()), Arg::U(a.clone()), Arg::U(b.clone())]));
                let (t, f) = if *neg { (0, 1) } else { (1, 0) };
                self.emit(ins(
                    "sel.u32",
                    vec![Arg::D(d), Arg::U(Opnd::Imm(t)), Arg::U(Opnd::Imm(f)), Arg::R(P7.into())],
                ));
                Opnd::V(d)
            }
        })
    }

    fn opnd(&mut self, id: u32) -> SimResult<Opnd> {
        let v = self.get(id)?;
        self.mat(&v)
    }

    /// Components of a scalar or vector value.
    fn comps(&mut self, id: u32) -> SimResult<Vec<Opnd>> {
        match self.get(id)? {
            Val::C(c) => Ok(c),
            v => Ok(vec![self.mat(&v)?]),
        }
    }

    /// An operand that may be used as an instruction source in a register
    /// position that does not accept special registers (memory bases).
    fn reg_or_imm(&mut self, o: Opnd) -> Opnd {
        match o {
            Opnd::S(_) => {
                let d = self.nv();
                self.emit(ins("mov.u32", vec![Arg::D(d), Arg::U(o)]));
                Opnd::V(d)
            }
            x => x,
        }
    }

    /// Zero/sign-extend a narrow integer to 32 bits.
    fn norm(&mut self, o: Opnd, w: u32, signed: bool) -> Opnd {
        if w >= 32 {
            return o;
        }
        if let Opnd::Imm(v) = o {
            let m = (1u64 << w) - 1;
            let x = v as u64 & m;
            let x = if signed && x >> (w - 1) == 1 { (x | !m) as u32 } else { x as u32 };
            return Opnd::Imm(x);
        }
        let d = self.nv();
        let st = format!("{}{w}", if signed { "s" } else { "u" });
        self.emit(ins(format!("cvt.{}.{st}", if signed { "s32" } else { "u32" }), vec![Arg::D(d), Arg::U(o)]));
        Opnd::V(d)
    }

    /// Saturating integer conversion of a `from`-bit value to `to` bits.
    fn saturate(&mut self, o: Opnd, from: u32, signed: bool, to: u32, dst_signed: bool) -> Opnd {
        // 64-bit sources are computed on their low 32 bits.
        let fw = from.min(32);
        let x = self.norm(o, fw, signed);
        let range = |w: u32, s: bool| -> (i128, i128) {
            if s {
                (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1)
            } else {
                (0, (1i128 << w) - 1)
            }
        };
        let (lo, hi) = range(to, dst_signed);
        let (smin, smax) = range(fw, signed);
        let mut x = x;
        if smin < lo {
            // Only a signed source goes below the range (lo is 0 or negative).
            x = self.bin("max.s32", x, Opnd::Imm(lo as i32 as u32));
        }
        if smax > hi {
            // After the max a signed source is >= lo; with lo == 0 an
            // unsigned min is right for both signednesses.
            let mn = if signed && lo < 0 { "min.s32" } else { "min.u32" };
            x = self.bin(mn, x, Opnd::Imm(hi as u32));
        }
        x
    }

    /// The bytes of program-scope constant array `g` (its initializer, of
    /// at most `MAX_TABLE` elements of up to 32 bits), if it is one.
    fn table(&self, g: u32) -> Option<(Vec<u8>, u32)> {
        let init = *self.m.ginit.get(&g)?;
        let Some(Type::Pointer(sc, pointee)) = self.m.types.get(self.m.gvars.get(&g)?) else { return None };
        if !matches!(*sc, SC_CROSS_WORKGROUP | SC_UNIFORM_CONSTANT) {
            return None;
        }
        let mut bytes = vec![];
        let mut es = 0;
        self.flatten(init, *pointee, &mut bytes, &mut es)?;
        (es > 0 && bytes.len() as u32 / es <= MAX_TABLE).then_some((bytes, es))
    }

    /// Append the little-endian bytes of constant `c` of type `t`; `es` is
    /// the element size (every scalar must have the same).
    fn flatten(&self, c: u32, t: u32, out: &mut Vec<u8>, es: &mut u32) -> Option<()> {
        match (self.m.types.get(&t)?, self.m.consts.get(&c)?) {
            (Type::Array(e, _) | Type::Vector(e, _), Const::Composite(parts)) => {
                let e = *e;
                for &p in parts {
                    self.flatten(p, e, out, es)?;
                }
                Some(())
            }
            (Type::Int(b @ (8 | 16 | 32)) | Type::Float(b @ 32), Const::Scalar(v)) => {
                let n = b / 8;
                if *es != 0 && *es != n {
                    return None;
                }
                *es = n;
                out.extend_from_slice(&(*v as u32).to_le_bytes()[..n as usize]);
                Some(())
            }
            (Type::Array(..), Const::Null) => {
                let size = self.size_of(t).ok()?;
                let mut e = t;
                while let Some(Type::Array(x, _) | Type::Vector(x, _)) = self.m.types.get(&e) {
                    e = *x;
                }
                let n = self.size_of(e).ok()?;
                if !matches!(n, 1 | 2 | 4) || (*es != 0 && *es != n) {
                    return None;
                }
                *es = n;
                out.extend(std::iter::repeat_n(0u8, size as usize));
                Some(())
            }
            _ => None,
        }
    }

    /// Load `n` elements of `es` bytes at byte offset `off` of constant
    /// array `g`: a constant for a constant offset, else a chain of selects
    /// over the array's values.
    fn load_table(&mut self, g: u32, off: Opnd, n: usize, es: u32) -> SimResult<Vec<Opnd>> {
        let Some((bytes, tes)) = self.table(g) else { return Err(self.e("not a constant array")) };
        if es != tes {
            return Err(self.e("a load from a constant array with another element size is not supported"));
        }
        let at = |i: usize| -> u32 {
            let mut v = [0u8; 4];
            let k = i * es as usize;
            if k + es as usize <= bytes.len() {
                v[..es as usize].copy_from_slice(&bytes[k..k + es as usize]);
            }
            u32::from_le_bytes(v)
        };
        let len = bytes.len() / es as usize;
        let mut out = vec![];
        for c in 0..n {
            let o = match &off {
                Opnd::Imm(x) => Opnd::Imm(x.wrapping_add(c as u32 * es)),
                o if c == 0 => o.clone(),
                o => self.bin("add.u32", o.clone(), Opnd::Imm(c as u32 * es)),
            };
            if let Opnd::Imm(x) = o {
                out.push(Opnd::Imm(at((x / es) as usize)));
                continue;
            }
            let mut r = Opnd::Imm(at(len.saturating_sub(1)));
            for i in (0..len.saturating_sub(1)).rev() {
                r = self.sel_eq(o.clone(), Opnd::Imm(i as u32 * es), Opnd::Imm(at(i)), r);
            }
            out.push(r);
        }
        Ok(out)
    }

    fn addr(&mut self, id: u32) -> SimResult<(Opnd, i32, Space)> {
        match self.get(id)? {
            Val::Table(g, _) => Err(self.e(format!(
                "program-scope constant array `{}` can only be read",
                self.m.names.get(&g).cloned().unwrap_or_else(|| format!("%{g}"))
            ))),
            Val::Addr(b, off, sp) => {
                let b = self.reg_or_imm(b);
                Ok((b, off, sp))
            }
            Val::C(c) if c.len() == 1 => {
                let sp = self.space_of_ptr_type(self.rty(id)?)?;
                let b = self.reg_or_imm(c[0].clone());
                Ok((b, 0, sp))
            }
            _ => Err(self.e("expected a pointer")),
        }
    }

    fn mem_arg(b: &Opnd, off: i32) -> Arg {
        match b {
            Opnd::Imm(x) => Arg::M(Opnd::Imm(x.wrapping_add(off as u32)), 0),
            other => Arg::M(other.clone(), off),
        }
    }

    fn ld_suffix(&self, t: u32) -> SimResult<&'static str> {
        Ok(match self.ty(t)? {
            Type::Bool | Type::Int(8) => "u8",
            Type::Int(16) => "u16",
            Type::Int(32) => "u32",
            Type::Float(32) => "f32",
            Type::Int(64) => {
                return Err(self.e("64-bit memory accesses (long, size_t, pointers in memory) are not supported"))
            }
            Type::Pointer(..) => return Err(self.e("loading or storing pointers is not supported")),
            other => return Err(self.e(format!("unsupported memory access type {other:?}"))),
        })
    }

    fn space_str(sp: Space) -> &'static str {
        match sp {
            Space::Global => "global",
            Space::Shared => "local",
        }
    }

    // ------------------------------------------------------- lowering
    fn lower_fn(&mut self, f: &Func) -> SimResult<()> {
        // Use counts for deciding which comparisons can be deferred.
        for (label, insts) in &f.blocks {
            for inst in insts {
                let start = if no_result(inst.op) { 0 } else { 2 };
                for (k, w) in inst.w.iter().enumerate().skip(start) {
                    self.uses.entry(*w).or_default().push((*label, inst.op, k));
                }
            }
        }
        for (i, (label, _)) in f.blocks.iter().enumerate() {
            self.bidx.insert(*label, i);
            self.blocks.push(Bb { label: *label, insts: vec![], term: Term::None, phis: vec![] });
        }
        // Kernel parameters.
        self.cur = 0;
        for (k, (pid, pty)) in f.params.iter().enumerate() {
            let used = self.uses.contains_key(pid);
            let ty = self.ty(*pty)?.clone();
            let desc = match &ty {
                Type::Pointer(SC_CROSS_WORKGROUP, _) => format!("[{k}] __global pointer (buffer address)"),
                Type::Pointer(SC_WORKGROUP, _) => {
                    return Err(err(format!(
                        "kernel argument {k}: __local pointer arguments are not supported; declare the __local array inside the kernel"
                    )))
                }
                Type::Pointer(..) => return Err(err(format!("kernel argument {k}: unsupported pointer type"))),
                Type::Int(64) => format!("[{k}] long (a 32-bit value, sign-extended)"),
                Type::Int(_) | Type::Float(32) | Type::Bool => format!("[{k}] {}", self.type_name(*pty)),
                _ => return Err(err(format!("kernel argument {k}: unsupported type (vectors/structs by value)"))),
            };
            self.params_desc.push(desc);
            self.param_kinds.push(if matches!(ty, Type::Pointer(..)) { "buffer" } else { "scalar" });
            if !used {
                continue;
            }
            let d = self.nv();
            self.entry_extra.push(ins("ld.arg", vec![Arg::D(d), Arg::R(format!("[{k}]"))]));
            let v = match ty {
                Type::Pointer(..) => Val::Addr(Opnd::V(d), 0, Space::Global),
                _ => Val::C(vec![Opnd::V(d)]),
            };
            self.vals.insert(*pid, v);
            // A long parameter carries a 32-bit value, sign-extended.
            if matches!(ty, Type::Int(64)) {
                self.k64.insert(*pid, K::N(Sg::S, true));
            }
        }
        for (i, (label, insts)) in f.blocks.iter().enumerate() {
            self.cur = i;
            self.spv_block = *label;
            for inst in insts {
                self.line = inst.line;
                self.lower(inst)?;
                // A 64-bit result no rule classified has no high half.
                if !no_result(inst.op)
                    && inst.w.len() >= 2
                    && self.vals.contains_key(&inst.w[1])
                    && !self.k64.contains_key(&inst.w[1])
                    && self.is_i64(inst.w[0])
                {
                    self.k64.insert(inst.w[1], K::Unknown(format!("{} result", op_name(inst.op))));
                }
            }
        }
        // Resolve phi sources (they may come from later blocks).
        for (b, dsts, incoming) in std::mem::take(&mut self.pending_phis) {
            let mut srcs: Vec<Vec<(u32, Opnd)>> = vec![vec![]; dsts.len()];
            for (src, pred) in incoming {
                let pred = self.end_of(pred);
                let pi = *self.bidx.get(&pred).ok_or_else(|| err("phi refers to an unknown block"))?;
                let saved = self.cur;
                self.cur = pi;
                let v = self.get(src)?;
                let cs = match v {
                    Val::C(c) => c,
                    other => vec![self.mat(&other)?],
                };
                self.cur = saved;
                for (k, c) in cs.into_iter().enumerate().take(dsts.len()) {
                    srcs[k].push((pred, c));
                }
            }
            for (k, d) in dsts.iter().enumerate() {
                self.blocks[b].phis.push((*d, srcs[k].clone()));
            }
        }
        // The high halves of 64-bit phis, computed at the end of each
        // predecessor (an unknown one leaves the phi to `phi_updates`).
        for (b, dsts, incoming) in std::mem::take(&mut self.pending_hi_phis) {
            let mut srcs: Vec<Vec<(u32, Opnd)>> = vec![vec![]; dsts.len()];
            for (src, pred) in incoming {
                let pred = self.end_of(pred);
                let pi = *self.bidx.get(&pred).ok_or_else(|| err("phi refers to an unknown block"))?;
                let hs = if matches!(self.k_of(src), K::Unknown(_)) {
                    vec![Opnd::Imm(0); dsts.len()]
                } else {
                    let saved = self.cur;
                    self.cur = pi;
                    let g = self.dce_begin();
                    let hs = self.his(src);
                    self.dce_end(g);
                    self.cur = saved;
                    hs?
                };
                for (k, h) in hs.into_iter().enumerate().take(dsts.len()) {
                    srcs[k].push((pred, h));
                }
            }
            for (k, d) in dsts.iter().enumerate() {
                self.blocks[b].phis.push((*d, srcs[k].clone()));
                self.dce_phis.insert(*d);
            }
        }
        let extra = std::mem::take(&mut self.entry_extra);
        let entry = &mut self.blocks[0].insts;
        let rest = std::mem::take(entry);
        *entry = extra;
        entry.extend(rest);
        Ok(())
    }

    fn type_name(&self, t: u32) -> String {
        match self.m.types.get(&t) {
            Some(Type::Int(8)) => "char".into(),
            Some(Type::Int(16)) => "short".into(),
            Some(Type::Int(32)) => "int".into(),
            Some(Type::Int(64)) => "long".into(),
            Some(Type::Float(32)) => "float".into(),
            Some(Type::Bool) => "bool".into(),
            Some(Type::Vector(e, n)) => format!("{}{n}", self.type_name(*e)),
            _ => "?".into(),
        }
    }

    fn set(&mut self, id: u32, v: Val) {
        self.vals.insert(id, v);
    }

    fn defer_ok(&self, id: u32, block: u32) -> bool {
        match self.uses.get(&id) {
            Some(u) if u.len() == 1 => {
                let (b, o, pos) = u[0];
                b == block && ((o == op::BRANCH_CONDITIONAL && pos == 0) || (o == op::SELECT && pos == 2))
            }
            _ => false,
        }
    }

    fn lower(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let block = self.spv_block;
        match i.op {
            op::LINE | op::NO_LINE | op::SELECTION_MERGE | op::LOOP_MERGE | op::LIFETIME_START | op::LIFETIME_STOP => {}
            op::UNDEF => {
                let n = self.ncomp(w[0])?;
                self.set(w[1], Val::C(vec![Opnd::Imm(0); n]));
                if self.is_i64(w[0]) {
                    self.k64.insert(w[1], K::N(Sg::Any, true));
                }
            }
            op::VARIABLE => {
                return Err(self.e("private (per-work-item) arrays or variables in memory are not supported; \
                     use registers (scalars), or __local memory"))
            }
            op::PHI => {
                let n = self.ncomp(w[0])?;
                let ptr = matches!(self.ty(w[0])?, Type::Pointer(..));
                let dsts: Vec<u32> = (0..n).map(|_| self.nv()).collect();
                let v = if ptr {
                    Val::Addr(Opnd::V(dsts[0]), 0, self.space_of_ptr_type(w[0])?)
                } else {
                    Val::C(dsts.iter().map(|d| Opnd::V(*d)).collect())
                };
                self.set(w[1], v);
                let incoming: Vec<(u32, u32)> = w[2..].chunks(2).map(|p| (p[0], p[1])).collect();
                if self.is_i64(w[0]) {
                    self.phi_i64(w[1], n, &incoming);
                }
                self.pending_phis.push((self.cur, dsts, incoming));
            }
            op::COPY_OBJECT => {
                let v = self.get(w[2])?;
                self.set(w[1], v);
                if self.is_i64(w[0]) {
                    self.copy64(w[1], w[2])?;
                }
            }
            op::LOAD => {
                if let Some(&b) = self.m.builtins.get(&w[2]) {
                    // Vector built-ins (ids, sizes) are read per component;
                    // scalar ones (sub-group values) at once.
                    let v = if matches!(self.ty(w[0])?, Type::Vector(..)) {
                        Val::Builtin(b)
                    } else {
                        Val::C(vec![self.builtin(b, 0)?])
                    };
                    self.set(w[1], v);
                    return Ok(());
                }
                if let Val::Table(g, o) = self.get(w[2])? {
                    let n = self.ncomp(w[0])?;
                    let et = match self.ty(w[0])? {
                        Type::Vector(e, _) => *e,
                        _ => w[0],
                    };
                    let es = match self.ty(et)? {
                        Type::Int(b @ (8 | 16 | 32)) | Type::Float(b @ 32) => b / 8,
                        _ => return Err(self.e("unsupported load type from a constant array")),
                    };
                    let v = self.load_table(g, o, n, es)?;
                    self.set(w[1], Val::C(v));
                    return Ok(());
                }
                let (b, off, sp) = self.addr(w[2])?;
                let n = self.ncomp(w[0])?;
                let et = match self.ty(w[0])? {
                    Type::Vector(e, _) => *e,
                    _ => w[0],
                };
                let suf = self.ld_suffix(et)?;
                let es = self.size_of(et)? as i32;
                let mut out = Vec::new();
                for k in 0..n {
                    let d = self.nv();
                    self.emit(ins(
                        format!("ld.{}.{suf}", Self::space_str(sp)),
                        vec![Arg::D(d), Self::mem_arg(&b, off + k as i32 * es)],
                    ));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::STORE => {
                let (b, off, sp) = self.addr(w[0])?;
                let vt = self.rty(w[1])?;
                let et = match self.ty(vt)? {
                    Type::Vector(e, _) => *e,
                    _ => vt,
                };
                let suf = self.ld_suffix(et)?;
                let es = self.size_of(et)? as i32;
                let cs = self.comps(w[1])?;
                for (k, c) in cs.into_iter().enumerate() {
                    self.emit(ins(
                        format!("st.{}.{suf}", Self::space_str(sp)),
                        vec![Self::mem_arg(&b, off + k as i32 * es), Arg::U(c)],
                    ));
                }
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN => {
                self.access_chain(i)?;
            }
            op::BITCAST | op::PTR_CAST_TO_GENERIC | op::GENERIC_CAST_TO_PTR | op::GENERIC_CAST_TO_PTR_EXPLICIT => {
                let src = self.get(w[2])?;
                let rt = self.ty(w[0])?.clone();
                let v = match (rt, src) {
                    (Type::Pointer(..), Val::Addr(b, o, sp)) => Val::Addr(b, o, sp),
                    (Type::Pointer(..), t @ Val::Table(..)) => t,
                    (Type::Pointer(..), v) => {
                        let o = self.mat(&v)?;
                        let sp = self.space_of_ptr_type(w[0])?;
                        Val::Addr(o, 0, sp)
                    }
                    (_, Val::Addr(..)) => {
                        return Err(self.e("bitcasting a pointer to a non-pointer type is not supported"));
                    }
                    (_, v @ Val::C(_)) => {
                        let n = self.ncomp(w[0])?;
                        let cs = match &v {
                            Val::C(c) => c.clone(),
                            _ => unreachable!(),
                        };
                        if cs.len() != n {
                            return Err(
                                self.e("bitcasts that change the number of vector components are not supported")
                            );
                        }
                        v
                    }
                    (_, v) => v,
                };
                self.set(w[1], v);
                if self.is_i64(w[0]) && self.is_i64(self.rty(w[2])?) {
                    self.copy64(w[1], w[2])?;
                }
            }
            op::CONVERT_PTR_TO_U => {
                let o = self.opnd(w[2])?;
                self.set(w[1], Val::C(vec![o]));
                // Device addresses are 32-bit.
                if self.is_i64(w[0]) {
                    self.k64.insert(w[1], K::N(Sg::U, true));
                }
            }
            op::CONVERT_U_TO_PTR => {
                let o = self.opnd(w[2])?;
                let sp = self.space_of_ptr_type(w[0])?;
                self.set(w[1], Val::Addr(o, 0, sp));
            }
            op::SAT_CONVERT_S_TO_U | op::SAT_CONVERT_U_TO_S => {
                // clang's SPIR-V backend emits these for `convert_T_sat`
                // between integer types by destination signedness alone
                // (convert_char_sat(int) becomes OpSatConvertUToS), so the
                // source signedness is lost. The prelude defines the plain
                // convert_T_sat forms with clamp; only the forms with a
                // rounding mode, meaningless on integers, arrive here.
                return Err(self.e(
                    "saturating integer-to-integer conversions with a rounding mode (convert_T_sat_rte and so on, \
                     on an integer) are not supported; use convert_T_sat",
                ));
            }
            op::U_CONVERT | op::S_CONVERT => {
                let st = self.rty(w[2])?;
                let from = match self.sk(st)? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                let to = match self.sk(w[0])? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                // A SaturatedConversion decoration (as other SPIR-V producers
                // write `convert_T_sat`) clamps to the destination range.
                let signed = i.op == op::S_CONVERT;
                let sat = self.m.sat.contains(&w[1]);
                if to == 64 && from <= 32 {
                    self.ext64.insert(w[1], signed);
                    self.k64.insert(w[1], K::N(if signed { Sg::S } else { Sg::U }, true));
                    if from < 32 {
                        let r = if signed {
                            (-(1i128 << (from - 1)), (1i128 << (from - 1)) - 1)
                        } else {
                            (0, (1i128 << from) - 1)
                        };
                        self.rng.insert(w[1], r);
                    }
                }
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let v = if sat {
                        self.saturate(c, from, signed, to, signed)
                    } else if to > from {
                        self.norm(c, from, signed)
                    } else {
                        c
                    };
                    out.push(v);
                }
                self.set(w[1], Val::C(out));
            }
            op::F_CONVERT => {
                let v = self.get(w[2])?;
                self.sk(w[0])?;
                self.set(w[1], v);
            }
            op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
                let u = if i.op == op::CONVERT_F_TO_U { "u" } else { "s" };
                let dw = match self.sk(w[0])? {
                    Sk::I(b) => b,
                    _ => 32,
                };
                // `convert_T_sat` clamps to the destination type (cvt saturates
                // to its own type); `convert_T_rte/rtz/rtp/rtn` round.
                let dt = if self.m.sat.contains(&w[1]) && dw < 32 { format!("{u}{dw}") } else { format!("{u}32") };
                let rnd = match self.m.fprm.get(&w[1]) {
                    None => "",
                    Some(0) => ".rni",
                    Some(1) => ".rzi",
                    Some(2) => ".rpi",
                    Some(3) => ".rmi",
                    Some(m) => return Err(self.e(format!("unknown FP rounding mode {m}"))),
                };
                if dw == 64 {
                    if self.m.sat.contains(&w[1]) {
                        return Err(self
                            .e("saturating conversions to 64-bit integers (convert_long_sat, convert_ulong_sat) \
                             are not supported"));
                    }
                    let (mut lo, mut hi) = (vec![], vec![]);
                    for c in self.comps(w[2])? {
                        let (l, h) = self.f32_to_i64(c, u == "s", rnd);
                        lo.push(l);
                        hi.push(h);
                    }
                    self.set64(w[1], Val::C(lo), K::W, Some(hi));
                    return Ok(());
                }
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins(format!("cvt{rnd}.{dt}.f32"), vec![Arg::D(d), Arg::U(c)]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::CONVERT_S_TO_F | op::CONVERT_U_TO_F => {
                if matches!(self.m.fprm.get(&w[1]), Some(m) if *m != 0) {
                    return Err(self.e(
                        "integer-to-float conversions only support round to nearest (convert_float or convert_float_rte)",
                    ));
                }
                if self.is_i64(self.rty(w[2])?) {
                    return self.i64_to_float(i);
                }
                let sw = match self.sk(self.rty(w[2])?)? {
                    Sk::I(w) => w.min(32),
                    _ => 32,
                };
                let s = if i.op == op::CONVERT_S_TO_F { "s" } else { "u" };
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins(format!("cvt.f32.{s}{sw}"), vec![Arg::D(d), Arg::U(c)]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::S_NEGATE | op::F_NEGATE | op::NOT => {
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    let (o, args) = match i.op {
                        op::S_NEGATE => ("sub.u32", vec![Arg::D(d), Arg::U(Opnd::Imm(0)), Arg::U(c)]),
                        op::F_NEGATE => ("neg.f32", vec![Arg::D(d), Arg::U(c)]),
                        _ => ("not.u32", vec![Arg::D(d), Arg::U(c)]),
                    };
                    self.emit(ins(o, args));
                    out.push(Opnd::V(d));
                }
                if self.is_i64(w[0]) {
                    return self.neg_not_i64(i, out);
                }
                self.set(w[1], Val::C(out));
            }
            op::I_ADD..=op::F_MOD | op::SHIFT_RIGHT_LOGICAL..=op::BITWISE_AND => self.binary(i)?,
            149..=152 => self.carry_op(i)?,
            op::VECTOR_TIMES_SCALAR => {
                let v = self.comps(w[2])?;
                let s = self.comps(w[3])?[0].clone();
                let mut out = vec![];
                for c in v {
                    let d = self.nv();
                    self.emit(ins("mul.f32", vec![Arg::D(d), Arg::U(c), Arg::U(s.clone())]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::IS_NAN => {
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins("cmp.ne.f32", vec![Arg::R(P7.into()), Arg::U(c.clone()), Arg::U(c)]));
                    self.emit(ins(
                        "sel.u32",
                        vec![Arg::D(d), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                    ));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::IS_INF | op::IS_FINITE | op::IS_NORMAL | op::SIGN_BIT_SET => {
                // On the bits: |x| (the exponent and fraction) against those
                // of infinity, or the sign bit.
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let (one, zero) = (Opnd::Imm(1), Opnd::Imm(0));
                    let r = if i.op == op::SIGN_BIT_SET {
                        self.bin("shr.u32", c, Opnd::Imm(31))
                    } else {
                        let m = self.bin("and.u32", c, Opnd::Imm(0x7fff_ffff));
                        match i.op {
                            op::IS_INF => self.pick("cmp.eq.u32", m, Opnd::Imm(0x7f80_0000), "u32", one, zero),
                            op::IS_FINITE => self.pick("cmp.lt.u32", m, Opnd::Imm(0x7f80_0000), "u32", one, zero),
                            // 2^-126 <= |x| < infinity
                            _ => {
                                let e = self.bin("sub.u32", m, Opnd::Imm(0x0080_0000));
                                self.pick("cmp.lt.u32", e, Opnd::Imm(0x7f00_0000), "u32", one, zero)
                            }
                        }
                    };
                    out.push(r);
                }
                self.set(w[1], Val::C(out));
            }
            op::LOGICAL_EQUAL..=op::LOGICAL_NOT => {
                let a = self.comps(w[2])?;
                let b = if i.op == op::LOGICAL_NOT { vec![Opnd::Imm(1); a.len()] } else { self.comps(w[3])? };
                let mut out = vec![];
                for (x, y) in a.into_iter().zip(b) {
                    let d = self.nv();
                    let o = match i.op {
                        op::LOGICAL_OR => "or.u32",
                        op::LOGICAL_AND => "and.u32",
                        _ => "xor.u32",
                    };
                    self.emit(ins(o, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
                    if i.op == op::LOGICAL_EQUAL {
                        let e = self.nv();
                        self.emit(ins("xor.u32", vec![Arg::D(e), Arg::U(Opnd::V(d)), Arg::U(Opnd::Imm(1))]));
                        out.push(Opnd::V(e));
                    } else {
                        out.push(Opnd::V(d));
                    }
                }
                self.set(w[1], Val::C(out));
            }
            op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL | op::ORDERED | op::UNORDERED => self.compare(i, block)?,
            op::SELECT => self.select(i)?,
            op::COMPOSITE_CONSTRUCT => {
                let mut out = vec![];
                for p in &w[2..] {
                    out.extend(self.comps(*p)?);
                }
                self.set(w[1], Val::C(out));
                if self.is_i64(w[0]) {
                    let k = w[2..].iter().fold(K::N(Sg::Any, true), |k, p| k.join(&self.k_of(*p)));
                    let hi = if k == K::W {
                        let g = self.dce_begin();
                        let mut h = vec![];
                        for p in &w[2..] {
                            match self.his(*p) {
                                Ok(x) => h.extend(x),
                                Err(e) => {
                                    self.dce_end(g);
                                    return Err(e);
                                }
                            }
                        }
                        self.dce_end(g);
                        Some(h)
                    } else {
                        None
                    };
                    let v = self.vals[&w[1]].clone();
                    self.set64(w[1], v, k, hi);
                }
            }
            op::COMPOSITE_EXTRACT => {
                let src = self.get(w[2])?;
                if w.len() != 4 {
                    return Err(self.e("nested composite extraction is not supported"));
                }
                let k = w[3];
                let v = match src {
                    Val::Builtin(b) => {
                        // Work-item ids and sizes are 32-bit values, zero-extended.
                        self.ext64.insert(w[1], false);
                        self.k64.insert(w[1], K::N(Sg::U, true));
                        self.wi64.insert(w[1]);
                        Val::C(vec![self.builtin(b, k)?])
                    }
                    Val::C(c) => {
                        Val::C(vec![c.get(k as usize).cloned().ok_or_else(|| self.e("component out of range"))?])
                    }
                    _ => return Err(self.e("composite extraction from a non-vector value")),
                };
                self.set(w[1], v);
                if self.is_i64(w[0]) && !self.k64.contains_key(&w[1]) {
                    self.extract64(w[1], w[2], k as usize)?;
                }
            }
            op::COMPOSITE_INSERT => {
                let obj = self.comps(w[2])?[0].clone();
                let mut c = self.comps(w[3])?;
                let k = *w.get(4).ok_or_else(|| self.e("bad OpCompositeInsert"))? as usize;
                if k >= c.len() {
                    return Err(self.e("component out of range"));
                }
                c[k] = obj;
                self.set(w[1], Val::C(c));
                if self.is_i64(w[0]) {
                    let kk = self.k_of(w[2]).join(&self.k_of(w[3]));
                    let hi = if kk == K::W {
                        let mut h = self.his(w[3])?;
                        h[k] = self.his(w[2])?[0].clone();
                        Some(h)
                    } else {
                        None
                    };
                    let v = self.vals[&w[1]].clone();
                    self.set64(w[1], v, kk, hi);
                }
            }
            op::VECTOR_SHUFFLE => {
                let mut all = self.comps(w[2])?;
                all.extend(self.comps(w[3])?);
                let out = w[4..]
                    .iter()
                    .map(|&k| if k == u32::MAX { Opnd::Imm(0) } else { all[k as usize].clone() })
                    .collect();
                self.set(w[1], Val::C(out));
                if self.is_i64(w[0]) {
                    let kk = self.k_of(w[2]).join(&self.k_of(w[3]));
                    let hi = if kk == K::W {
                        let mut h = self.his(w[2])?;
                        h.extend(self.his(w[3])?);
                        Some(
                            w[4..]
                                .iter()
                                .map(|&k| if k == u32::MAX { Opnd::Imm(0) } else { h[k as usize].clone() })
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let v = self.vals[&w[1]].clone();
                    self.set64(w[1], v, kk, hi);
                }
            }
            op::VECTOR_EXTRACT_DYNAMIC => match self.const_u64(w[3]) {
                Some(k) => {
                    let c = self.comps(w[2])?;
                    let v = c.get(k as usize).cloned().ok_or_else(|| self.e("component out of range"))?;
                    self.set(w[1], Val::C(vec![v]));
                    if self.is_i64(w[0]) {
                        self.extract64(w[1], w[2], k as usize)?;
                    }
                }
                None => return Err(self.e("dynamic vector component indexing is not supported")),
            },
            op::EXT_INST => self.ext_inst(i)?,
            op::CONTROL_BARRIER => {
                let (exec, mem, sem) = (self.const_u64(w[0]), self.const_u64(w[1]), self.const_u64(w[2]));
                if exec == Some(SCOPE_SUBGROUP) {
                    // sub_group_barrier as other SPIR-V producers write it.
                    let global = sem.is_none_or(|m| m & SEM_CROSS_WORKGROUP_MEMORY != 0);
                    self.subgroup_barrier(global.then(|| scope_name(mem)));
                } else {
                    // A work-group barrier (clang writes the memory scope as
                    // the execution scope of work_group_barrier(flags,
                    // memory_scope_device)). With global memory in its
                    // semantics it is also a fence at its memory scope, at
                    // least the work-group's; local memory needs none.
                    let global = sem.is_none_or(|m| m & SEM_CROSS_WORKGROUP_MEMORY != 0);
                    let mn = match scope_name(mem) {
                        _ if !global => "barrier.wait".to_string(),
                        "sg" | "wg" => "barrier.wait.wg".to_string(),
                        sc => format!("barrier.wait.{sc}"),
                    };
                    self.emit(ins(mn, vec![]));
                }
            }
            op::GROUP_ALL..=op::GROUP_S_MAX | op::GROUP_NON_UNIFORM_SHUFFLE..=op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                self.group(i)?
            }
            op::MEMORY_BARRIER => {
                let (scope, sem) = (self.const_u64(w[0]), self.const_u64(w[1]));
                self.fence(sem_order(sem).unwrap_or("acq_rel"), fence_scope(scope, sem));
            }
            op::ATOMIC_LOAD => {
                // An atomic load reads the coherent value: at the L2 when its
                // scope reaches beyond the CU (`.cg`, or `.acquire`, which
                // also invalidates the CU's L1 under the relaxed model).
                let (scope, sem_bits) = (scope_name(self.const_u64(w[3])), self.const_u64(w[4]));
                let sem = sem_order(sem_bits);
                let (b, off, sp) = self.addr(w[2])?;
                let suf = self.ld_suffix(w[0])?;
                let acquire = matches!(sem, Some("acquire" | "acq_rel" | "sc"));
                // An acquire whose semantics name no storage class is taken
                // at the device scope at least: clang 22 writes
                // atomic_load_explicit(p, order, scope) with the OpenCL order
                // in the scope operand and the scope in the semantics, so a
                // device-scope acquire arrives as a work-group one.
                let scope = match sem_bits {
                    Some(m) if acquire && m & SEM_STORAGE_CLASSES == 0 && matches!(scope, "sg" | "wg") => "dev",
                    _ => scope,
                };
                let beyond_cu = matches!(scope, "dev" | "sys");
                let mods = match sp {
                    Space::Global if acquire => format!(".acquire.{scope}"),
                    Space::Global if beyond_cu => ".cg".to_string(),
                    _ => String::new(),
                };
                let d = self.nv();
                self.emit(ins(
                    format!("ld.{}{mods}.{suf}", Self::space_str(sp)),
                    vec![Arg::D(d), Self::mem_arg(&b, off)],
                ));
                if sp != Space::Global && acquire && beyond_cu {
                    self.fence("acquire", Some(scope));
                }
                self.set(w[1], Val::C(vec![Opnd::V(d)]));
            }
            op::ATOMIC_STORE => {
                let (scope, sem) = (scope_name(self.const_u64(w[1])), sem_order(self.const_u64(w[2])));
                let (b, off, sp) = self.addr(w[0])?;
                let t = self.rty(w[3])?;
                let suf = self.ld_suffix(t)?;
                let v = self.opnd(w[3])?;
                let release = matches!(sem, Some("release" | "acq_rel" | "sc"));
                let mods = if sp == Space::Global && release { format!(".release.{scope}") } else { String::new() };
                if sp != Space::Global && release && matches!(scope, "dev" | "sys") {
                    self.fence("release", Some(scope));
                }
                self.emit(ins(
                    format!("st.{}{mods}.{suf}", Self::space_str(sp)),
                    vec![Self::mem_arg(&b, off), Arg::U(v)],
                ));
            }
            op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR | op::ATOMIC_F_ADD_EXT => self.atomic(i)?,
            op::FUNCTION_CALL => self.call(i)?,
            op::BRANCH => self.blocks[self.cur].term = Term::Br(w[0]),
            op::BRANCH_CONDITIONAL => {
                let c = self.get(w[0])?;
                let term = match c {
                    Val::C(ref cs) if matches!(cs.first(), Some(Opnd::Imm(_))) => {
                        let Opnd::Imm(b) = cs[0] else { unreachable!() };
                        Term::Br(if b != 0 { w[1] } else { w[2] })
                    }
                    Val::Cmp(setp, a, b, neg) => Term::Cond {
                        pre: vec![ins(setp, vec![Arg::R(P7.into()), Arg::U(a), Arg::U(b)])],
                        t: if neg { w[2] } else { w[1] },
                        f: if neg { w[1] } else { w[2] },
                    },
                    other => {
                        let o = self.mat(&other)?;
                        Term::Cond {
                            pre: vec![ins("cmp.ne.u32", vec![Arg::R(P7.into()), Arg::U(o), Arg::U(Opnd::Imm(0))])],
                            t: w[1],
                            f: w[2],
                        }
                    }
                };
                self.blocks[self.cur].term = term;
            }
            op::SWITCH => {
                let sel = self.opnd(w[0])?;
                let sw = match self.sk(self.rty(w[0])?)? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                let sel = self.norm(sel, sw, false);
                let step = if sw > 32 { 3 } else { 2 };
                let mut cases: Vec<(u32, u32)> = w[2..].chunks(step).map(|c| (c[0], c[step - 1])).collect();
                if sw > 32 {
                    // A 64-bit selector must be an extension; a case value it
                    // cannot equal (beyond its 32-bit range) never matches.
                    let s = match self.k_of(w[0]) {
                        K::N(s, _) => s,
                        _ => return Err(self.e("a switch on a 64-bit value that may exceed 32 bits is not supported")),
                    };
                    let lits: Vec<u64> = w[2..].chunks(3).map(|c| c[0] as u64 | (c[1] as u64) << 32).collect();
                    cases = cases
                        .into_iter()
                        .zip(lits)
                        .filter(|(_, v)| matches!(const_class(*v), K::N(t, _) if join_sg(s, t).is_some()))
                        .map(|(c, _)| c)
                        .collect();
                }
                self.blocks[self.cur].term = Term::Switch { sel, cases, default: w[1] };
            }
            op::RETURN | op::RETURN_VALUE | op::UNREACHABLE | op::KILL => self.blocks[self.cur].term = Term::Exit,
            o => return Err(self.e(format!("unsupported SPIR-V instruction {}", op_name(o)))),
        }
        Ok(())
    }

    fn builtin(&mut self, b: u32, dim: u32) -> SimResult<Opnd> {
        let d = ["x", "y", "z"].get(dim as usize).copied().ok_or_else(|| self.e("built-in dimension out of range"))?;
        let sreg = |p: &str| -> &'static str {
            match (p, d) {
                ("tid", "x") => "%lid.x",
                ("tid", "y") => "%lid.y",
                ("tid", "z") => "%lid.z",
                ("ntid", "x") => "%wgsize.x",
                ("ntid", "y") => "%wgsize.y",
                ("ntid", "z") => "%wgsize.z",
                ("ctaid", "x") => "%wgid.x",
                ("ctaid", "y") => "%wgid.y",
                ("ctaid", "z") => "%wgid.z",
                ("nctaid", "x") => "%nwg.x",
                ("nctaid", "y") => "%nwg.y",
                _ => "%nwg.z",
            }
        };
        Ok(match b {
            BI_LOCAL_INVOCATION_ID => Opnd::S(sreg("tid")),
            BI_WORKGROUP_ID => Opnd::S(sreg("ctaid")),
            BI_WORKGROUP_SIZE | BI_ENQUEUED_WORKGROUP_SIZE => Opnd::S(sreg("ntid")),
            BI_NUM_WORKGROUPS => Opnd::S(sreg("nctaid")),
            BI_GLOBAL_OFFSET => Opnd::Imm(0),
            BI_SUBGROUP_LOCAL_INVOCATION_ID => Opnd::S("%lane"),
            BI_SUBGROUP_SIZE
            | BI_SUBGROUP_MAX_SIZE
            | BI_NUM_SUBGROUPS
            | BI_NUM_ENQUEUED_SUBGROUPS
            | BI_SUBGROUP_ID
            | BI_LOCAL_INVOCATION_INDEX => self.subgroup_value(b),
            BI_GLOBAL_INVOCATION_ID | BI_GLOBAL_SIZE => {
                if let Some(v) = self.builtin_cache.get(&(b, dim)) {
                    return Ok(Opnd::V(*v));
                }
                let v = self.nv();
                let i = if b == BI_GLOBAL_INVOCATION_ID {
                    ins(
                        "mad.u32",
                        vec![
                            Arg::D(v),
                            Arg::U(Opnd::S(sreg("ctaid"))),
                            Arg::U(Opnd::S(sreg("ntid"))),
                            Arg::U(Opnd::S(sreg("tid"))),
                        ],
                    )
                } else {
                    ins("mul.u32", vec![Arg::D(v), Arg::U(Opnd::S(sreg("ntid"))), Arg::U(Opnd::S(sreg("nctaid")))])
                };
                // Computed once in the entry block (it dominates every use).
                self.entry_extra.push(i);
                self.builtin_cache.insert((b, dim), v);
                Opnd::V(v)
            }
            BI_WORK_DIM => {
                if let Some(v) = self.builtin_cache.get(&(b, 0)) {
                    return Ok(Opnd::V(*v));
                }
                // A launch has no explicit dimension count: the highest
                // dimension with more than one work-item (1 when the global
                // sizes in y and z are both 1).
                let gy = self.builtin(BI_GLOBAL_SIZE, 1)?;
                let gz = self.builtin(BI_GLOBAL_SIZE, 2)?;
                let p = Arg::R(P7.into());
                let (t, r) = (self.nv(), self.nv());
                let one = Opnd::Imm(1);
                self.entry_extra.push(ins("cmp.gt.u32", vec![p.clone(), Arg::U(gy), Arg::U(one.clone())]));
                let sel = |d, a, b| ins("sel.u32", vec![Arg::D(d), Arg::U(a), Arg::U(b), p.clone()]);
                self.entry_extra.push(sel(t, Opnd::Imm(2), one.clone()));
                self.entry_extra.push(ins("cmp.gt.u32", vec![p.clone(), Arg::U(gz), Arg::U(one)]));
                self.entry_extra.push(sel(r, Opnd::Imm(3), Opnd::V(t)));
                self.builtin_cache.insert((b, 0), r);
                Opnd::V(r)
            }
            other => {
                return Err(
                    self.e(format!("unsupported work-item built-in {} (SPIR-V BuiltIn {other})", builtin_name(other)))
                )
            }
        })
    }

    /// `op d, srcs...` appended to the entry block (it dominates every use).
    fn entry_op(&mut self, op: &str, srcs: Vec<Opnd>) -> Opnd {
        let d = self.nv();
        let mut args = vec![Arg::D(d)];
        args.extend(srcs.into_iter().map(Arg::U));
        self.entry_extra.push(ins(op, args));
        Opnd::V(d)
    }

    /// Work-group and sub-group values derived from the work-item id, each
    /// computed once in the entry block. Work-items are numbered linearly
    /// (x fastest) and sub-group `s` holds work-items `s * SG size` up to
    /// `(s + 1) * SG size - 1`, so the last sub-group of a work-group whose
    /// size is not a multiple of the SG size is partial.
    fn subgroup_value(&mut self, b: u32) -> Opnd {
        // Work-groups are uniform: as many enqueued sub-groups as sub-groups.
        let b = if b == BI_NUM_ENQUEUED_SUBGROUPS { BI_NUM_SUBGROUPS } else { b };
        if let Some(v) = self.builtin_cache.get(&(b, 0)) {
            return Opnd::V(*v);
        }
        let ws = Opnd::S("%sgsize");
        let r = match b {
            BI_LOCAL_INVOCATION_INDEX => {
                // lid.x + wgsize.x * (lid.y + wgsize.y * lid.z)
                let t = self.entry_op("mad.u32", vec![Opnd::S("%wgsize.y"), Opnd::S("%lid.z"), Opnd::S("%lid.y")]);
                self.entry_op("mad.u32", vec![Opnd::S("%wgsize.x"), t, Opnd::S("%lid.x")])
            }
            BI_LOCAL_LINEAR_SIZE => {
                let t = self.entry_op("mul.u32", vec![Opnd::S("%wgsize.x"), Opnd::S("%wgsize.y")]);
                self.entry_op("mul.u32", vec![t, Opnd::S("%wgsize.z")])
            }
            BI_SUBGROUP_ID => {
                let lin = self.subgroup_value(BI_LOCAL_INVOCATION_INDEX);
                self.entry_op("div.u32", vec![lin, ws])
            }
            BI_NUM_SUBGROUPS => {
                // ceil(work-group size / SG size)
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                let t = self.entry_op("add.u32", vec![n, ws.clone()]);
                let t = self.entry_op("sub.u32", vec![t, Opnd::Imm(1)]);
                self.entry_op("div.u32", vec![t, ws])
            }
            BI_SUBGROUP_SIZE => {
                // min(SG size, work-items from this sub-group's first one to
                // the end of the work-group); the first is linear id - lane.
                let lin = self.subgroup_value(BI_LOCAL_INVOCATION_INDEX);
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                let first = self.entry_op("sub.u32", vec![lin, Opnd::S("%lane")]);
                let left = self.entry_op("sub.u32", vec![n, first]);
                self.entry_op("min.u32", vec![left, ws])
            }
            _ => {
                // BI_SUBGROUP_MAX_SIZE: the size of sub-group 0.
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                self.entry_op("min.u32", vec![n, ws])
            }
        };
        if let Opnd::V(v) = r {
            self.builtin_cache.insert((b, 0), v);
        }
        r
    }

    fn access_chain(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let base_ty = self.rty(w[2])?;
        let pointee = match self.ty(base_ty)? {
            Type::Pointer(_, p) => *p,
            _ => return Err(self.e("access chain on a non-pointer")),
        };
        let ptr_form = matches!(i.op, op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN);
        if let Val::Table(g, o) = self.get(w[2])? {
            // A byte offset into a constant array.
            let mut o = o;
            let mut cur = pointee;
            for (k, &idx_id) in w[3..].iter().enumerate() {
                let (stride, next) = if ptr_form && k == 0 {
                    (self.size_of(pointee)?, pointee)
                } else {
                    match self.ty(cur)?.clone() {
                        Type::Array(e, _) | Type::Vector(e, _) => (self.size_of(e)?, e),
                        _ => return Err(self.e("cannot index into this type")),
                    }
                };
                o = match (self.const_u64(idx_id), &o) {
                    (Some(c), Opnd::Imm(x)) => Opnd::Imm(x.wrapping_add((c as u32).wrapping_mul(stride))),
                    (Some(c), _) => self.bin("add.u32", o, Opnd::Imm((c as u32).wrapping_mul(stride))),
                    (None, _) => {
                        let idx = self.get(idx_id)?;
                        let idx = self.mat(&idx)?;
                        self.tri("mad.u32", idx, Opnd::Imm(stride), o)
                    }
                };
                cur = next;
            }
            self.set(w[1], Val::Table(g, o));
            return Ok(());
        }
        let (mut b, mut off, sp) = self.addr(w[2])?;
        let mut cur_ty = pointee;
        for (k, &idx_id) in w[3..].iter().enumerate() {
            let (stride, next_ty, member) = if ptr_form && k == 0 {
                (self.size_of(pointee)?, pointee, None)
            } else {
                match self.ty(cur_ty)?.clone() {
                    Type::Array(e, _) | Type::Vector(e, _) => (self.size_of(e)?, e, None),
                    Type::Struct(ms) => {
                        let mi =
                            self.const_u64(idx_id).ok_or_else(|| self.e("struct index must be constant"))? as usize;
                        let mo = self.struct_member_offset(&ms, mi)?;
                        (0, ms[mi], Some(mo))
                    }
                    _ => return Err(self.e("cannot index into this type")),
                }
            };
            if let Some(mo) = member {
                off += mo as i32;
            } else if let Some(c) = self.const_u64(idx_id) {
                off = off.wrapping_add((c as i64 as i32).wrapping_mul(stride as i32));
            } else {
                let idx = self.get(idx_id)?;
                let idx = self.mat(&idx)?;
                if let Opnd::Imm(base) = b {
                    // Constant base (shared memory): fold it into the offset.
                    off = off.wrapping_add(base as i32);
                    b = if stride == 1 {
                        self.reg_or_imm(idx)
                    } else if stride.is_power_of_two() {
                        self.bin("shl.u32", idx, Opnd::Imm(stride.trailing_zeros()))
                    } else {
                        self.bin("mul.u32", idx, Opnd::Imm(stride))
                    };
                } else {
                    let nb = self.nv();
                    if stride == 1 {
                        self.emit(ins("add.u32", vec![Arg::D(nb), Arg::U(idx), Arg::U(b.clone())]));
                    } else {
                        self.emit(ins(
                            "mad.u32",
                            vec![Arg::D(nb), Arg::U(idx), Arg::U(Opnd::Imm(stride)), Arg::U(b.clone())],
                        ));
                    }
                    b = Opnd::V(nb);
                }
            }
            cur_ty = next_ty;
        }
        let rsp = self.space_of_ptr_type(w[0]).unwrap_or(sp);
        self.set(w[1], Val::Addr(b, off, rsp));
        Ok(())
    }

    fn binary(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let sk = self.sk(w[0])?;
        let o = i.op;
        if sk == Sk::I(64) {
            return self.binary_i64(i);
        }
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        if a.len() != b.len() {
            return Err(self.e("operand component counts differ"));
        }
        let iw = match sk {
            Sk::I(n) => n,
            _ => 32,
        };
        let mut out = vec![];
        for (x, y) in a.into_iter().zip(b) {
            let d = self.nv();
            let (mn, x, y) = match (o, sk) {
                (op::F_ADD, _) => ("add.f32", x, y),
                (op::F_SUB, _) => ("sub.f32", x, y),
                (op::F_MUL, _) => ("mul.f32", x, y),
                (op::F_DIV, _) => ("div.f32", x, y),
                (op::F_REM, _) => {
                    let r = self.frem(x, y);
                    out.push(r);
                    continue;
                }
                (op::F_MOD, _) => {
                    // The remainder takes the sign of y: add y when a nonzero
                    // remainder has the opposite sign.
                    let r = self.frem(x, y.clone());
                    let ry = self.bin("xor.u32", r.clone(), y.clone());
                    let differ = self.bin("shr.u32", ry, Opnd::Imm(31));
                    self.emit(ins("cmp.ne.f32", vec![Arg::R(P7.into()), Arg::U(r.clone()), Arg::U(Opnd::Imm(0))]));
                    let fix = self.nv();
                    self.emit(ins(
                        "sel.u32",
                        vec![Arg::D(fix), Arg::U(differ), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                    ));
                    let r1 = self.bin("add.f32", r.clone(), y);
                    self.emit(ins("cmp.ne.u32", vec![Arg::R(P7.into()), Arg::U(Opnd::V(fix)), Arg::U(Opnd::Imm(0))]));
                    self.emit(ins("sel.f32", vec![Arg::D(d), Arg::U(r1), Arg::U(r), Arg::R(P7.into())]));
                    out.push(Opnd::V(d));
                    continue;
                }
                (op::I_ADD, _) => ("add.u32", x, y),
                (op::I_SUB, _) => ("sub.u32", x, y),
                (op::I_MUL, _) => ("mul.u32", x, y),
                (op::BITWISE_AND, _) => ("and.u32", x, y),
                (op::BITWISE_OR, _) => ("or.u32", x, y),
                (op::BITWISE_XOR, _) => ("xor.u32", x, y),
                (op::SHIFT_LEFT_LOGICAL, _) => ("shl.u32", x, y),
                (op::SHIFT_RIGHT_LOGICAL, _) => ("shr.u32", self.norm(x, iw, false), y),
                (op::SHIFT_RIGHT_ARITHMETIC, _) => ("shr.s32", self.norm(x, iw, true), y),
                (op::U_DIV, _) => ("div.u32", self.norm(x, iw, false), self.norm(y, iw, false)),
                (op::S_DIV, _) => ("div.s32", self.norm(x, iw, true), self.norm(y, iw, true)),
                (op::U_MOD, _) => ("rem.u32", self.norm(x, iw, false), self.norm(y, iw, false)),
                (op::S_REM, _) => ("rem.s32", self.norm(x, iw, true), self.norm(y, iw, true)),
                (op::S_MOD, _) => return Err(self.e("OpSMod (floored modulo) is not supported; use %")),
                (o, _) => return Err(self.e(format!("unsupported arithmetic instruction {}", op_name(o)))),
            };
            self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
            out.push(Opnd::V(d));
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    // ------------------------------------------------- 64-bit integers
    //
    // Registers are 32 bits wide. A 64-bit value is its low half (the
    // `Val`) and, where it matters, a high half. The class `K` of a value
    // says how to get the high half: an extension of a 32-bit value needs
    // no register (the high half is 0 or the low half's sign), and a full
    // 64-bit value gets one, computed where the value is made in a
    // dead-code group, so the instructions disappear when nothing reads it
    // (index arithmetic, truncations). Comparisons, right shifts,
    // divisions and conversions to float read the high half; what cannot
    // be done exactly is rejected with an error.

    fn is_i64(&self, t: u32) -> bool {
        match self.m.types.get(&t) {
            Some(Type::Int(64)) => true,
            Some(Type::Vector(e, _)) => matches!(self.m.types.get(e), Some(Type::Int(64))),
            _ => false,
        }
    }

    /// The class of a 64-bit value.
    fn k_of(&self, id: u32) -> K {
        if let Some(k) = self.k64.get(&id) {
            return k.clone();
        }
        match self.m.consts.get(&id) {
            Some(Const::Scalar(c)) => const_class(*c),
            Some(Const::Null) | Some(Const::Bool(_)) => K::N(Sg::Any, true),
            Some(Const::Composite(parts)) => parts.iter().fold(K::N(Sg::Any, true), |k, p| k.join(&self.k_of(*p))),
            None if self.m.undefs.contains(&id) => K::N(Sg::Any, true),
            None => K::Unknown(format!("value %{id}")),
        }
    }

    /// The range of an exactly known extension (`K::N(_, true)`).
    fn range_of(&self, id: u32) -> Option<(i128, i128)> {
        if let Some(c) = self.const_u64(id) {
            let v = c as i64 as i128;
            return matches!(const_class(c), K::N(..)).then_some((v, v));
        }
        match self.k_of(id) {
            K::N(s, true) => Some(self.rng.get(&id).copied().unwrap_or(match s {
                Sg::U => (0, u32::MAX as i128),
                Sg::S => (i32::MIN as i128, i32::MAX as i128),
                Sg::Any => (0, i32::MAX as i128),
            })),
            _ => None,
        }
    }

    /// The high half of the extension of `lo`.
    fn hi_of_ext(&mut self, lo: Opnd, s: Sg) -> Opnd {
        match (s, lo) {
            (Sg::U, _) => Opnd::Imm(0),
            (_, Opnd::Imm(v)) => Opnd::Imm(((v as i32) >> 31) as u32),
            (_, lo) => self.bin("shr.s32", lo, Opnd::Imm(31)),
        }
    }

    /// The high halves of a 64-bit value, per component.
    fn his(&mut self, id: u32) -> SimResult<Vec<Opnd>> {
        if let Some(h) = self.hi64.get(&id) {
            return Ok(h.clone());
        }
        if let Some(c) = self.m.consts.get(&id).cloned() {
            return Ok(match c {
                Const::Scalar(v) => vec![Opnd::Imm((v >> 32) as u32)],
                Const::Composite(parts) => {
                    let mut out = vec![];
                    for p in parts {
                        out.extend(self.his(p)?);
                    }
                    out
                }
                _ => vec![Opnd::Imm(0); self.ncomp(self.rty(id)?)?],
            });
        }
        let key = (id, self.cur);
        if let Some(h) = self.hi_cache.get(&key) {
            return Ok(h.clone());
        }
        let h = match self.k_of(id) {
            K::N(s, _) => {
                let lo = self.comps(id)?;
                let mut h = vec![];
                for l in lo {
                    h.push(self.hi_of_ext(l, s));
                }
                h
            }
            K::W => return Err(self.e(format!("internal error: the 64-bit value %{id} has no high half"))),
            K::Unknown(what) => {
                return Err(self.e(format!(
                    "the upper 32 bits of a 64-bit (long/ulong) {what} are needed here (by a comparison, \
                     right shift, division or conversion) and they are not computed; compute this value in int or uint"
                )))
            }
        };
        self.hi_cache.insert(key, h.clone());
        Ok(h)
    }

    /// Set a 64-bit value: its low halves, class and (for `K::W`) high halves.
    fn set64(&mut self, id: u32, lo: Val, k: K, hi: Option<Vec<Opnd>>) {
        self.set(id, lo);
        if let Some(h) = hi {
            self.hi64.insert(id, h);
        }
        self.k64.insert(id, k);
    }

    /// The class and high halves of `src`, for a copy `dst`.
    fn copy64(&mut self, dst: u32, src: u32) -> SimResult<()> {
        let k = self.k_of(src);
        if k == K::W {
            let h = self.his(src)?;
            self.hi64.insert(dst, h);
        }
        self.k64.insert(dst, k);
        Ok(())
    }

    /// 0 or 1: `a CMP b` on 32-bit values, `CMP` one of lt gt eq ne.
    fn flag(&mut self, cmp: &str, ty: &str, a: Opnd, b: Opnd) -> Opnd {
        if let (Opnd::Imm(x), Opnd::Imm(y)) = (&a, &b) {
            let ord = if ty == "s32" { (*x as i32).cmp(&(*y as i32)) } else { x.cmp(y) };
            let r = match cmp {
                "lt" => ord.is_lt(),
                "gt" => ord.is_gt(),
                "eq" => ord.is_eq(),
                _ => ord.is_ne(),
            };
            return Opnd::Imm(r as u32);
        }
        // An immediate goes second.
        let (cmp, a, b) = match (&a, cmp) {
            (Opnd::Imm(_), "lt") => ("gt", b, a),
            (Opnd::Imm(_), "gt") => ("lt", b, a),
            (Opnd::Imm(_), c) => (c, b, a),
            _ => (cmp, a, b),
        };
        self.pick(&format!("cmp.{cmp}.{ty}"), a, b, "u32", Opnd::Imm(1), Opnd::Imm(0))
    }

    /// `x == y ? a : b` on 32-bit values.
    fn sel_eq(&mut self, x: Opnd, y: Opnd, a: Opnd, b: Opnd) -> Opnd {
        match (&x, &y) {
            (Opnd::Imm(p), Opnd::Imm(q)) => {
                if p == q {
                    a
                } else {
                    b
                }
            }
            (Opnd::Imm(_), _) => self.pick("cmp.eq.u32", y, x, "u32", a, b),
            _ => self.pick("cmp.eq.u32", x, y, "u32", a, b),
        }
    }

    /// Component `k` of the 64-bit vector `src`.
    fn extract64(&mut self, dst: u32, src: u32, k: usize) -> SimResult<()> {
        let kk = self.k_of(src);
        if kk == K::W {
            let h = self.his(src)?;
            self.hi64.insert(dst, vec![h.get(k).cloned().unwrap_or(Opnd::Imm(0))]);
        }
        self.k64.insert(dst, kk);
        Ok(())
    }

    /// A 64-bit phi. Its class joins those of its incoming values, some of
    /// which come from blocks not lowered yet: it is taken from the
    /// previous attempt (`phi_guess`), else from the values known now, and
    /// checked by `phi_updates` once the function is lowered.
    fn phi_i64(&mut self, id: u32, n: usize, incoming: &[(u32, u32)]) {
        let known = |t: &Self, v: u32| t.k64.contains_key(&v) || t.m.consts.contains_key(&v) || t.m.undefs.contains(&v);
        if incoming.iter().all(|&(v, _)| known(self, v)) {
            // No loop through this phi: the exact join of its values.
            let mut k = K::N(Sg::Any, true);
            let mut r: Option<(i128, i128)> = None;
            let mut ranged = true;
            for &(v, _) in incoming {
                k = k.join(&self.k_of(v));
                match self.range_of(v) {
                    Some(x) => r = Some(r.map_or(x, |y| (y.0.min(x.0), y.1.max(x.1)))),
                    None => ranged = false,
                }
            }
            if let (true, Some(r)) = (ranged, r) {
                self.rng.insert(id, r);
            }
            if k == K::W {
                let dsts: Vec<u32> = (0..n).map(|_| self.nv()).collect();
                self.hi64.insert(id, dsts.iter().map(|d| Opnd::V(*d)).collect());
                self.pending_hi_phis.push((self.cur, dsts, incoming.to_vec()));
            }
            self.k64.insert(id, k);
            return;
        }
        let k = match self.phi_guess.get(&id) {
            Some(k) => k.clone(),
            None => {
                let mut k = K::N(Sg::Any, false);
                for &(src, _) in incoming {
                    if self.k64.contains_key(&src) || self.m.consts.contains_key(&src) || self.m.undefs.contains(&src) {
                        k = k.join(&self.k_of(src));
                    }
                }
                k.inexact()
            }
        };
        if k == K::W {
            let dsts: Vec<u32> = (0..n).map(|_| self.nv()).collect();
            self.hi64.insert(id, dsts.iter().map(|d| Opnd::V(*d)).collect());
            self.pending_hi_phis.push((self.cur, dsts, incoming.to_vec()));
        }
        self.k64.insert(id, k);
        self.phi64.push((id, incoming.iter().map(|p| p.0).collect()));
    }

    /// The classes of the 64-bit phis, if the attempt guessed any too low.
    fn phi_updates(&self) -> Option<HashMap<u32, K>> {
        let mut g = self.phi_guess.clone();
        let mut changed = false;
        for (id, srcs) in &self.phi64 {
            let used = self.k64.get(id).cloned().unwrap_or(K::W);
            let mut j = used.clone();
            for s in srcs {
                j = j.join(&self.k_of(*s).inexact());
            }
            if j != used {
                g.insert(*id, j);
                changed = true;
            }
        }
        changed.then_some(g)
    }

    /// Remove the dead-code groups and high-half phis whose values nothing
    /// uses (the high halves of 64-bit values that only feed addresses and
    /// truncations).
    fn dce(&mut self) {
        let mut def_group: HashMap<u32, u32> = HashMap::new();
        let mut group_uses: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut phi_srcs: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut work: Vec<u32> = vec![];
        for bb in &self.blocks {
            for i in bb.insts.iter().chain(term_insts(&bb.term)) {
                match i.dce {
                    Some(g) => {
                        for d in inst_defs(i) {
                            def_group.insert(d, g);
                        }
                        group_uses.entry(g).or_default().extend(inst_uses(i));
                    }
                    None => work.extend(inst_uses(i)),
                }
            }
            work.extend(term_uses(&bb.term));
            for (d, srcs) in &bb.phis {
                let vs = srcs.iter().filter_map(|(_, o)| if let Opnd::V(v) = o { Some(*v) } else { None });
                if self.dce_phis.contains(d) {
                    phi_srcs.insert(*d, vs.collect());
                } else {
                    work.extend(vs);
                }
            }
        }
        let mut live: HashSet<u32> = HashSet::new();
        let mut live_groups: HashSet<u32> = HashSet::new();
        while let Some(v) = work.pop() {
            if !live.insert(v) {
                continue;
            }
            if let Some(&g) = def_group.get(&v) {
                if live_groups.insert(g) {
                    work.extend(group_uses[&g].iter().copied());
                }
            }
            if let Some(s) = phi_srcs.get(&v) {
                work.extend(s.iter().copied());
            }
        }
        let dce_phis = std::mem::take(&mut self.dce_phis);
        for bb in &mut self.blocks {
            bb.insts.retain(|i| i.dce.is_none_or(|g| live_groups.contains(&g)));
            bb.phis.retain(|(d, _)| !dce_phis.contains(d) || live.contains(d));
        }
    }

    /// A value `v << c` with c >= 32 (see `Val::Shl64`).
    fn put_shl64(&mut self, id: u32, v: Opnd, c: u32) {
        let g = self.dce_begin();
        let h = if c == 32 { v.clone() } else { self.bin("shl.u32", v.clone(), Opnd::Imm(c - 32)) };
        self.dce_end(g);
        self.set64(id, Val::Shl64(v, c), K::W, Some(vec![h]));
    }

    fn binary_i64(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let (o, id) = (i.op, w[1]);
        let ka = self.k_of(w[2]);
        let kb = self.k_of(w[3]);
        if self.ncomp(w[0])? == 1 && self.binary_i64_special(i, &ka)? {
            return Ok(());
        }
        let kc = self.const_u64(w[3]);
        match o {
            op::U_DIV | op::U_MOD | op::S_DIV | op::S_REM => return self.div_i64(i, &ka, &kb),
            op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => return self.shr_i64(i, &ka),
            op::SHIFT_LEFT_LOGICAL if kc.is_none() => return self.shl_i64_var(i, &ka),
            op::SHIFT_LEFT_LOGICAL if kc.is_some_and(|k| k >= 64) => {
                return Err(self.e("a 64-bit shift by 64 or more is undefined"))
            }
            op::S_MOD => return Err(self.e("OpSMod (floored modulo) is not supported; use %")),
            op::I_ADD
            | op::I_SUB
            | op::I_MUL
            | op::BITWISE_AND
            | op::BITWISE_OR
            | op::BITWISE_XOR
            | op::SHIFT_LEFT_LOGICAL => {}
            o => return Err(self.e(format!("unsupported 64-bit integer instruction {}", op_name(o)))),
        }
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        if a.len() != b.len() {
            return Err(self.e("operand component counts differ"));
        }
        let mn = match o {
            op::I_ADD => "add.u32",
            op::I_SUB => "sub.u32",
            op::I_MUL => "mul.u32",
            op::BITWISE_AND => "and.u32",
            op::BITWISE_OR => "or.u32",
            op::BITWISE_XOR => "xor.u32",
            _ => "shl.u32",
        };
        let mut lo = vec![];
        for (x, y) in a.iter().zip(&b) {
            lo.push(self.bin(mn, x.clone(), y.clone()));
        }
        // `x & 0xffffffff` on 64 bits (how clang writes zext(trunc(x))) is a
        // zero-extended 32-bit value.
        let mask = o == op::BITWISE_AND
            && [w[2], w[3]].iter().any(|&v| matches!(self.const_u64(v), Some(c) if c <= u32::MAX as u64));
        if mask {
            self.ext64.insert(id, false);
        }
        let shift = kc.unwrap_or(0) as u32;
        let (ra, rb) = (self.range_of(w[2]), self.range_of(w[3]));
        let (ca, cb) = (self.const_u64(w[2]).is_some(), self.const_u64(w[3]).is_some());
        let mut range = None;
        let k = match (o, &ka, &kb) {
            _ if mask => {
                let c = [w[2], w[3]].iter().filter_map(|&v| self.const_u64(v)).min().unwrap_or(0);
                range = Some((0, c as i128));
                K::N(Sg::U, true)
            }
            (op::BITWISE_AND, K::N(Sg::U, e), _) | (op::BITWISE_AND, _, K::N(Sg::U, e)) => K::N(Sg::U, *e),
            (op::SHIFT_LEFT_LOGICAL, k, _) if shift == 0 => {
                range = ra;
                k.clone()
            }
            (_, K::Unknown(s), _) | (_, _, K::Unknown(s)) => K::Unknown(s.clone()),
            (op::I_ADD | op::I_SUB, K::N(sa, _), K::N(sb, _)) => {
                // A sign-extended variable: int arithmetic that clang widened.
                let signed_var = (!ca && *sa == Sg::S) || (!cb && *sb == Sg::S);
                match (ra, rb) {
                    // Exact operands: the range of the result decides; beyond
                    // 32 bits it is a full 64-bit value (`(long)a + (long)b`
                    // may need 33 bits).
                    (Some(x), Some(y)) => {
                        let r = if o == op::I_ADD { (x.0 + y.0, x.1 + y.1) } else { (x.0 - y.1, x.1 - y.0) };
                        // A small constant added to a work-item id or size
                        // (`get_global_id(0) + 1` in size_t): a full 64-bit
                        // value, which a division or remainder may take as
                        // the 32-bit value it is (see `div_i64`).
                        let small = |c: bool, v: (i128, i128)| c && v.0 >= 0 && v.1 <= 1 << 16;
                        if o == op::I_ADD
                            && ((small(cb, y) && self.wi64.contains(&w[2]))
                                || (small(ca, x) && self.wi64.contains(&w[3])))
                        {
                            self.wi_bump.insert(id);
                        }
                        match sg_of_range(r) {
                            Some(s) => {
                                range = Some(r);
                                K::N(s, true)
                            }
                            None => K::W,
                        }
                    }
                    // An assumed operand (a loop counter) stepped by a
                    // constant, or by a signed value, keeps the assumption.
                    _ if ca || cb => K::N(if ca { *sb } else { *sa }, false),
                    _ if signed_var => K::N(Sg::S, false),
                    _ => K::W,
                }
            }
            (op::SHIFT_LEFT_LOGICAL, K::N(..), _) => match ra {
                Some(x) if sg_of_range((x.0 << shift, x.1 << shift)).is_some() => {
                    let r = (x.0 << shift, x.1 << shift);
                    range = Some(r);
                    K::N(sg_of_range(r).unwrap_or(Sg::S), true)
                }
                _ => K::W,
            },
            (op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR, K::N(sa, ea), K::N(sb, eb))
                if join_sg(*sa, *sb).is_some() =>
            {
                K::N(join_sg(*sa, *sb).unwrap_or(Sg::S), *ea && *eb)
            }
            _ => K::W,
        };
        if let Some(r) = range {
            self.rng.insert(id, r);
        }
        let hi = if k == K::W {
            let g = self.dce_begin();
            let ha = self.his(w[2])?;
            let hb = self.his(w[3])?;
            let mut hs = vec![];
            for c in 0..lo.len() {
                let (x, y, r) = (a[c].clone(), b[c].clone(), lo[c].clone());
                let (hx, hy) = (ha[c].clone(), hb[c].clone());
                let h = match o {
                    op::I_ADD => {
                        let carry = self.flag("lt", "u32", r, x);
                        let t = self.bin("add.u32", hx, hy);
                        self.bin("add.u32", t, carry)
                    }
                    op::I_SUB => {
                        let borrow = self.flag("lt", "u32", x, y);
                        let t = self.bin("sub.u32", hx, hy);
                        self.bin("sub.u32", t, borrow)
                    }
                    op::I_MUL => match (&ka, &kb) {
                        (K::N(sa, _), K::N(sb, _)) if join_sg(*sa, *sb).is_some() => {
                            let mh = if join_sg(*sa, *sb) == Some(Sg::S) { "mul.hi.s32" } else { "mul.hi.u32" };
                            self.bin(mh, x, y)
                        }
                        _ => {
                            let mh = self.bin("mul.hi.u32", x.clone(), y.clone());
                            let t = self.tri("mad.u32", hx, y, mh);
                            self.tri("mad.u32", x, hy, t)
                        }
                    },
                    op::BITWISE_AND => self.bin("and.u32", hx, hy),
                    op::BITWISE_OR => self.bin("or.u32", hx, hy),
                    op::BITWISE_XOR => self.bin("xor.u32", hx, hy),
                    // A left shift by a constant below 32.
                    _ => match &ka {
                        K::N(s, _) => {
                            let sh = if *s == Sg::S { "shr.s32" } else { "shr.u32" };
                            self.bin(sh, x, Opnd::Imm(32 - shift))
                        }
                        _ => {
                            let t = self.bin("shl.u32", hx, Opnd::Imm(shift));
                            let u = self.bin("shr.u32", x, Opnd::Imm(32 - shift));
                            self.bin("or.u32", t, u)
                        }
                    },
                };
                hs.push(h);
            }
            self.dce_end(g);
            Some(hs)
        } else {
            None
        };
        self.set64(id, Val::C(lo), k, hi);
        Ok(())
    }

    /// 64-bit forms of 32-bit idioms that need more than the low halves:
    /// sign extension written as `shl 32` then `ashr` (`Val::Shl64`), and
    /// the high half of a 32-bit product written as a 64-bit product shifted
    /// right (`Val::Wide`). Returns false when `i` is none of them.
    fn binary_i64_special(&mut self, i: &Inst, ka: &K) -> SimResult<bool> {
        let w = &i.w;
        let id = w[1];
        let a = self.get(w[2])?;
        let kb = self.const_u64(w[3]);
        let arith = i.op == op::SHIFT_RIGHT_ARITHMETIC;
        let sg = if arith { Sg::S } else { Sg::U };
        let sh = if arith { "shr.s32" } else { "shr.u32" };
        match (i.op, &a, kb) {
            (op::SHIFT_LEFT_LOGICAL, Val::Shl64(v, c), Some(k)) if *c as u64 + k <= 63 => {
                let (v, c) = (v.clone(), *c + k as u32);
                self.put_shl64(id, v, c);
            }
            (op::SHIFT_LEFT_LOGICAL, _, Some(k)) if (32..64).contains(&k) => {
                let v = self.mat(&a)?;
                self.put_shl64(id, v, k as u32);
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, Val::Wide { a: x, b: y, signed }, Some(k))
                if k < 64 =>
            {
                let (x, y, k) = (x.clone(), y.clone(), k as u32);
                let mh = if *signed { "mul.hi.s32" } else { "mul.hi.u32" };
                if k == 0 {
                    let lo = self.bin("mul.u32", x.clone(), y.clone());
                    let g = self.dce_begin();
                    let h = self.bin(mh, x, y);
                    self.dce_end(g);
                    self.set64(id, Val::C(vec![lo]), K::W, Some(vec![h]));
                } else {
                    let hi = self.bin(mh, x.clone(), y.clone());
                    if k >= 32 {
                        // At most 32 significant bits are left.
                        let r = if k == 32 { hi } else { self.bin(sh, hi, Opnd::Imm(k - 32)) };
                        self.set64(id, Val::C(vec![r]), K::N(sg, true), None);
                    } else {
                        let lo = self.bin("mul.u32", x, y);
                        let l = self.bin("shr.u32", lo, Opnd::Imm(k));
                        let h = self.bin("shl.u32", hi.clone(), Opnd::Imm(32 - k));
                        let r = self.bin("or.u32", l, h);
                        let g = self.dce_begin();
                        let rh = self.bin(sh, hi, Opnd::Imm(k));
                        self.dce_end(g);
                        self.set64(id, Val::C(vec![r]), K::W, Some(vec![rh]));
                    }
                }
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, Val::Shl64(v, c), Some(k)) => {
                let (v, c) = (v.clone(), *c);
                if k <= c as u64 {
                    // v extended from its bit 63 - c (all of v when c is 32),
                    // shifted left by s.
                    let s = c - k as u32;
                    let ve = if c > 32 {
                        let t = self.bin("shl.u32", v, Opnd::Imm(c - 32));
                        self.bin(sh, t, Opnd::Imm(c - 32))
                    } else {
                        v
                    };
                    if s >= 32 {
                        self.put_shl64(id, ve, s);
                    } else if s == 0 {
                        self.set64(id, Val::C(vec![ve]), K::N(sg, true), None);
                    } else {
                        let lo = self.bin("shl.u32", ve.clone(), Opnd::Imm(s));
                        let g = self.dce_begin();
                        let h = self.bin(sh, ve, Opnd::Imm(32 - s));
                        self.dce_end(g);
                        self.set64(id, Val::C(vec![lo]), K::W, Some(vec![h]));
                    }
                } else {
                    // k > c >= 32: the result comes from v's bits.
                    let mut t = v;
                    if c > 32 {
                        t = self.bin("shl.u32", t, Opnd::Imm(c - 32));
                    }
                    let n = (k - 32).min(31) as u32;
                    let r = self.bin(sh, t, Opnd::Imm(n));
                    self.set64(id, Val::C(vec![r]), K::N(sg, true), None);
                }
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, _, Some(k)) if (32..64).contains(&k) => {
                // Only the high half's bits are left.
                let k = k as u32;
                match ka {
                    K::N(s, e) => {
                        let lo = self.mat(&a)?;
                        let (r, rk) = match (arith, *s) {
                            (true, Sg::U) => (Opnd::Imm(0), K::N(Sg::U, *e)),
                            (true, _) => (self.bin("shr.s32", lo, Opnd::Imm(31)), K::N(Sg::S, *e)),
                            (false, Sg::S) => {
                                let t = self.bin("shr.s32", lo, Opnd::Imm(31));
                                let r = if k == 32 { t } else { self.bin("shr.u32", t, Opnd::Imm(k - 32)) };
                                (r, K::N(Sg::U, *e))
                            }
                            (false, _) => (Opnd::Imm(0), K::N(Sg::U, *e)),
                        };
                        self.set64(id, Val::C(vec![r]), rk, None);
                    }
                    _ => {
                        let h = self.his(w[2])?[0].clone();
                        let r = if k == 32 { h } else { self.bin(sh, h, Opnd::Imm(k - 32)) };
                        self.set64(id, Val::C(vec![r]), K::N(sg, true), None);
                    }
                }
            }
            (op::I_ADD | op::I_SUB, Val::Shl64(v, c), Some(kv)) if kv & ((1u64 << c) - 1) == 0 => {
                let mn = if i.op == op::I_ADD { "add.u32" } else { "sub.u32" };
                let (v, c) = (v.clone(), *c);
                let d = self.bin(mn, v, Opnd::Imm((kv >> c) as u32));
                self.put_shl64(id, d, c);
            }
            (op::I_ADD | op::I_SUB, Val::Shl64(v, c), None) => match self.get(w[3])? {
                Val::Shl64(v2, c2) if c2 == *c => {
                    let mn = if i.op == op::I_ADD { "add.u32" } else { "sub.u32" };
                    let (v, c) = (v.clone(), *c);
                    let d = self.bin(mn, v, v2);
                    self.put_shl64(id, d, c);
                }
                _ => return Ok(false),
            },
            (op::I_MUL, Val::Shl64(v, c), Some(k)) => {
                let (v, c) = (v.clone(), *c);
                let d = self.bin("mul.u32", v, Opnd::Imm(k as u32));
                self.put_shl64(id, d, c);
            }
            (op::I_MUL, Val::C(_), Some(k)) if k != 0 && k & 0xffff_ffff == 0 => {
                // x * (m << 32), how clang folds a sign extension into a
                // multiply (`(long)(int)(gid * m) << 2` becomes
                // `ashr(gid * (m << 32), 30)`): the low half is 0.
                let v = self.mat(&a)?;
                let d = self.bin("mul.u32", v, Opnd::Imm((k >> 32) as u32));
                self.put_shl64(id, d, 32);
            }
            (op::I_MUL, Val::C(_), _) => {
                // The product of two 32-bit extensions: keep its operands so a
                // later right shift can read the exact high half.
                let (Some((x, sx)), Some((y, sy))) = (self.ext32(w[2])?, self.ext32(w[3])?) else {
                    return Ok(false);
                };
                let signed = match (sx, sy) {
                    (Some(p), Some(q)) if p == q => p,
                    (Some(p), None) | (None, Some(p)) => p,
                    (None, None) => false,
                    _ => return Ok(false),
                };
                // A product within 32 bits is an extension (the high half is
                // still exact for a right shift).
                let range = match (self.range_of(w[2]), self.range_of(w[3])) {
                    (Some(p), Some(q)) => {
                        let c = [p.0 * q.0, p.0 * q.1, p.1 * q.0, p.1 * q.1];
                        let r = (*c.iter().min().unwrap_or(&0), *c.iter().max().unwrap_or(&0));
                        sg_of_range(r).map(|s| (s, r))
                    }
                    _ => None,
                };
                if let Some((s, r)) = range {
                    self.rng.insert(id, r);
                    self.set64(id, Val::Wide { a: x, b: y, signed }, K::N(s, true), None);
                } else {
                    let g = self.dce_begin();
                    let h = self.bin(if signed { "mul.hi.s32" } else { "mul.hi.u32" }, x.clone(), y.clone());
                    self.dce_end(g);
                    self.set64(id, Val::Wide { a: x, b: y, signed }, K::W, Some(vec![h]));
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// A 64-bit right shift (by a constant below 32, or by a variable).
    fn shr_i64(&mut self, i: &Inst, ka: &K) -> SimResult<()> {
        let w = &i.w;
        let arith = i.op == op::SHIFT_RIGHT_ARITHMETIC;
        if self.const_u64(w[3]).is_some_and(|k| k >= 64) {
            return Err(self.e("a 64-bit shift by 64 or more is undefined"));
        }
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        // An extension shifted the way it extends: one 32-bit shift (which
        // gives 0 or the sign for counts of 32 and more).
        let simple = match (ka, arith) {
            (K::N(Sg::U, e), _) => Some(("shr.u32", K::N(Sg::U, *e))),
            (K::N(s @ (Sg::S | Sg::Any), e), true) => Some(("shr.s32", K::N(*s, *e))),
            (K::N(Sg::Any, e), false) => Some(("shr.u32", K::N(Sg::Any, *e))),
            _ => None,
        };
        if let Some((mn, k)) = simple {
            if let (Some(r), Some(c)) = (self.range_of(w[2]), self.const_u64(w[3])) {
                self.rng.insert(w[1], (r.0 >> c, r.1 >> c));
            }
            let mut lo = vec![];
            for (x, y) in a.into_iter().zip(b) {
                lo.push(self.bin(mn, x, y));
            }
            self.set64(w[1], Val::C(lo), k, None);
            return Ok(());
        }
        let ha = self.his(w[2])?;
        let hsh = if arith { "shr.s32" } else { "shr.u32" };
        let (mut lo, mut hi) = (vec![], vec![]);
        for c in 0..a.len() {
            let (x, h, y) = (a[c].clone(), ha[c].clone(), b[c].clone());
            // (x >> n) | (h << (32 - n)) | (h >> (n - 32)): the shifts by
            // counts beyond 31 give 0, except an arithmetic one.
            let l = self.bin("shr.u32", x, y.clone());
            let n = match &y {
                Opnd::Imm(k) => Opnd::Imm(32 - k),
                y => self.bin("sub.u32", Opnd::Imm(32), y.clone()),
            };
            let t = self.bin("shl.u32", h.clone(), n);
            let mut l = self.bin("or.u32", l, t);
            if !matches!(y, Opnd::Imm(_)) {
                let m = self.bin("sub.u32", y.clone(), Opnd::Imm(32));
                let mut u = self.bin(hsh, h.clone(), m);
                if arith {
                    // Keep it only for counts of 32 and more.
                    let n31 = self.bin("sub.u32", Opnd::Imm(31), y.clone());
                    let mask = self.bin("shr.s32", n31, Opnd::Imm(31));
                    u = self.bin("and.u32", u, mask);
                }
                l = self.bin("or.u32", l, u);
            }
            let g = self.dce_begin();
            let hh = self.bin(hsh, h, y);
            self.dce_end(g);
            lo.push(l);
            hi.push(hh);
        }
        self.set64(w[1], Val::C(lo), K::W, Some(hi));
        Ok(())
    }

    /// A 64-bit left shift by a variable.
    fn shl_i64_var(&mut self, i: &Inst, ka: &K) -> SimResult<()> {
        let w = &i.w;
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        let mut lo = vec![];
        for (x, y) in a.iter().zip(&b) {
            lo.push(self.bin("shl.u32", x.clone(), y.clone()));
        }
        if let K::Unknown(s) = ka {
            self.set64(w[1], Val::C(lo), K::Unknown(s.clone()), None);
            return Ok(());
        }
        let g = self.dce_begin();
        let ha = self.his(w[2])?;
        let mut hi = vec![];
        for c in 0..lo.len() {
            // (h << n) | (x >> (32 - n)) | (x << (n - 32))
            let (x, h, y) = (a[c].clone(), ha[c].clone(), b[c].clone());
            let t = self.bin("shl.u32", h, y.clone());
            let n = self.bin("sub.u32", Opnd::Imm(32), y.clone());
            let u = self.bin("shr.u32", x.clone(), n);
            let m = self.bin("sub.u32", y, Opnd::Imm(32));
            let v = self.bin("shl.u32", x, m);
            let t = self.bin("or.u32", t, u);
            hi.push(self.bin("or.u32", t, v));
        }
        self.dce_end(g);
        self.set64(w[1], Val::C(lo), K::W, Some(hi));
        Ok(())
    }

    /// 64-bit division and remainder: exact as 32-bit operations on
    /// extensions of one signedness, rejected otherwise.
    fn div_i64(&mut self, i: &Inst, ka: &K, kb: &K) -> SimResult<()> {
        let w = &i.w;
        // An id plus a small constant divides as the 32-bit value it is.
        let bumped = K::N(Sg::U, false);
        let ka = if self.wi_bump.contains(&w[2]) { &bumped } else { ka };
        let kb = if self.wi_bump.contains(&w[3]) { &bumped } else { kb };
        let rem = matches!(i.op, op::U_MOD | op::S_REM);
        let signed = matches!(i.op, op::S_DIV | op::S_REM);
        let nonneg = |k: &K| matches!(k, K::N(Sg::U | Sg::Any, _));
        let sext = |k: &K| matches!(k, K::N(Sg::S | Sg::Any, _));
        let any_u = matches!(ka, K::N(Sg::U, _)) || matches!(kb, K::N(Sg::U, _));
        let exact = matches!((ka, kb), (K::N(_, true), K::N(_, true)));
        let (mn, k) = if nonneg(ka) && nonneg(kb) && (!signed || any_u) {
            (if rem { "rem.u32" } else { "div.u32" }, K::N(Sg::U, exact))
        } else if signed && sext(ka) && sext(kb) {
            // The quotient of INT_MIN by -1 is 2^31: a full 64-bit value.
            (if rem { "rem.s32" } else { "div.s32" }, if rem { K::N(Sg::S, exact) } else { K::W })
        } else {
            let (what, sym) = if rem { ("remainder", "%") } else { ("division", "/") };
            return Err(self.e(format!(
                "64-bit integer {what} (`{sym}` on long or ulong) is only supported on 32-bit values of one \
                 signedness cast to 64 bits; here an operand may exceed 32 bits (a product, a shift or a \
                 64-bit constant) or mixes signed and unsigned values. Compute it in int or uint"
            )));
        };
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        let mut lo = vec![];
        for (x, y) in a.iter().zip(&b) {
            lo.push(self.bin(mn, x.clone(), y.clone()));
        }
        let hi = if k == K::W {
            let g = self.dce_begin();
            let mut hs = vec![];
            for c in 0..lo.len() {
                // 0 for a zero quotient, else the sign of a ^ b
                let x = self.bin("xor.u32", a[c].clone(), b[c].clone());
                let s = self.bin("shr.s32", x, Opnd::Imm(31));
                hs.push(self.sel_eq(lo[c].clone(), Opnd::Imm(0), Opnd::Imm(0), s));
            }
            self.dce_end(g);
            Some(hs)
        } else {
            None
        };
        self.set64(w[1], Val::C(lo), k, hi);
        Ok(())
    }

    /// `-x` and `~x` on 64 bits; `lo` holds the low halves already computed.
    fn neg_not_i64(&mut self, i: &Inst, lo: Vec<Opnd>) -> SimResult<()> {
        let w = &i.w;
        let neg = i.op == op::S_NEGATE;
        let exact = self.range_of(w[2]);
        let k = match (self.k_of(w[2]), neg) {
            (K::Unknown(s), _) => K::Unknown(s),
            (K::N(Sg::S | Sg::Any, e), false) => K::N(Sg::S, e),
            // An exact operand: the negated range decides (`-(long)x` of
            // INT_MIN needs 33 bits).
            (K::N(..), true) if exact.is_some() => {
                let x = exact.unwrap_or_default();
                let r = (-x.1, -x.0);
                match sg_of_range(r) {
                    Some(s) => {
                        self.rng.insert(w[1], r);
                        K::N(s, true)
                    }
                    None => K::W,
                }
            }
            (K::N(Sg::S | Sg::Any, _), true) => K::N(Sg::S, false),
            _ => K::W,
        };
        let hi = if k == K::W {
            let g = self.dce_begin();
            let x = self.comps(w[2])?;
            let ha = self.his(w[2])?;
            let mut hs = vec![];
            for (h, x) in ha.into_iter().zip(x) {
                hs.push(if neg {
                    let b = self.flag("ne", "u32", x, Opnd::Imm(0));
                    let t = self.bin("sub.u32", Opnd::Imm(0), h);
                    self.bin("sub.u32", t, b)
                } else {
                    self.un("not.u32", h)
                });
            }
            self.dce_end(g);
            Some(hs)
        } else {
            None
        };
        self.set64(w[1], Val::C(lo), k, hi);
        Ok(())
    }

    /// A 64-bit integer to float, rounded to nearest.
    fn i64_to_float(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let signed = i.op == op::CONVERT_S_TO_F;
        let k = self.k_of(w[2]);
        let cs = self.comps(w[2])?;
        let narrow = match (&k, signed) {
            (K::N(Sg::U, _), _) | (K::N(Sg::Any, _), false) => Some("u32"),
            (K::N(Sg::S | Sg::Any, _), true) => Some("s32"),
            _ => None,
        };
        let mut out = vec![];
        if let Some(t) = narrow {
            for c in cs {
                out.push(self.un(&format!("cvt.f32.{t}"), c));
            }
        } else {
            let hs = self.his(w[2])?;
            for (c, h) in cs.into_iter().zip(hs) {
                out.push(self.i64_to_f32(c, h, signed));
            }
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    /// (lo, hi) to float, correctly rounded: the 32 leading bits with a
    /// sticky bit for the rest convert with one rounding, then scale.
    fn i64_to_f32(&mut self, lo: Opnd, hi: Opnd, signed: bool) -> Opnd {
        let (lo, hi, sign) = if signed {
            // |v|: complement and add 1 when negative
            let sign = self.bin("and.u32", hi.clone(), Opnd::Imm(0x8000_0000));
            let m = self.bin("shr.s32", hi.clone(), Opnd::Imm(31));
            let xl = self.bin("xor.u32", lo, m.clone());
            let xh = self.bin("xor.u32", hi, m.clone());
            let one = self.bin("and.u32", m, Opnd::Imm(1));
            let al = self.bin("add.u32", xl, one.clone());
            let c = self.flag("lt", "u32", al.clone(), one);
            let ah = self.bin("add.u32", xh, c);
            (al, ah, Some(sign))
        } else {
            (lo, hi, None)
        };
        let fl = self.un("cvt.f32.u32", lo.clone());
        let z = self.un("clz.b32", hi.clone());
        let top = self.bin("shl.u32", hi.clone(), z.clone());
        let n = self.bin("sub.u32", Opnd::Imm(31), z.clone());
        let l1 = self.bin("shr.u32", lo.clone(), Opnd::Imm(1));
        let low = self.bin("shr.u32", l1, n);
        let m = self.bin("or.u32", top, low);
        let rest = self.bin("shl.u32", lo, z.clone());
        let sticky = self.flag("ne", "u32", rest, Opnd::Imm(0));
        let m = self.bin("or.u32", m, sticky);
        let fm = self.un("cvt.f32.u32", m);
        let e = self.bin("sub.u32", Opnd::Imm(32 + 127), z);
        let sc = self.bin("shl.u32", e, Opnd::Imm(23));
        let fh = self.bin("mul.f32", fm, sc);
        let r = self.pick("cmp.eq.u32", hi, Opnd::Imm(0), "f32", fl, fh);
        match sign {
            Some(s) => self.bin("or.u32", r, s),
            None => r,
        }
    }

    /// A float to a 64-bit integer: the 32-bit conversion below 2^31 (2^32
    /// unsigned), else the significand shifted into place (such floats are
    /// integers). Out-of-range values and NaN are undefined in OpenCL C.
    fn f32_to_i64(&mut self, x: Opnd, signed: bool, rnd: &str) -> (Opnd, Opnd) {
        let p7 = || Arg::R(P7.into());
        let small = self.un(&format!("cvt{rnd}.{}.f32", if signed { "s32" } else { "u32" }), x.clone());
        let ex = self.bin("shr.u32", x.clone(), Opnd::Imm(23));
        let ex = self.bin("and.u32", ex, Opnd::Imm(0xff));
        let sh = self.bin("sub.u32", ex, Opnd::Imm(150));
        let m = self.bin("and.u32", x.clone(), Opnd::Imm(0x007f_ffff));
        let m = self.bin("or.u32", m, Opnd::Imm(0x0080_0000));
        let mut bl = self.bin("shl.u32", m.clone(), sh.clone());
        let g = self.dce_begin();
        let n = self.bin("sub.u32", Opnd::Imm(32), sh.clone());
        let h1 = self.bin("shr.u32", m.clone(), n);
        let s2 = self.bin("sub.u32", sh, Opnd::Imm(32));
        let h2 = self.bin("shl.u32", m, s2);
        let mut bh = self.bin("or.u32", h1, h2);
        let small_h = if signed { self.bin("shr.s32", small.clone(), Opnd::Imm(31)) } else { Opnd::Imm(0) };
        self.dce_end(g);
        if signed {
            // A negative value: negate the pair.
            let nl = self.bin("sub.u32", Opnd::Imm(0), bl.clone());
            let g = self.dce_begin();
            let borrow = self.flag("ne", "u32", bl.clone(), Opnd::Imm(0));
            let t = self.bin("sub.u32", Opnd::Imm(0), bh.clone());
            let nh = self.bin("sub.u32", t, borrow);
            self.dce_end(g);
            self.emit(ins("cmp.lt.f32", vec![p7(), Arg::U(x.clone()), Arg::U(Opnd::Imm(0))]));
            let l = self.nv();
            self.emit(ins("sel.u32", vec![Arg::D(l), Arg::U(nl), Arg::U(bl), p7()]));
            let g = self.dce_begin();
            let h = self.nv();
            self.emit(ins("sel.u32", vec![Arg::D(h), Arg::U(nh), Arg::U(bh), p7()]));
            self.dce_end(g);
            (bl, bh) = (Opnd::V(l), Opnd::V(h));
        }
        let ax = self.un("abs.f32", x);
        let limit = if signed { 2_147_483_648.0f32 } else { 4_294_967_296.0f32 };
        self.emit(ins("cmp.lt.f32", vec![p7(), Arg::U(ax), Arg::U(Opnd::Imm(limit.to_bits()))]));
        let l = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(l), Arg::U(small), Arg::U(bl), p7()]));
        let g = self.dce_begin();
        let h = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(h), Arg::U(small_h), Arg::U(bh), p7()]));
        self.dce_end(g);
        (Opnd::V(l), Opnd::V(h))
    }

    /// A 64-bit value that is the sign- or zero-extension of a 32-bit one:
    /// (low 32 bits, Some(signed)), or None as the signedness for a constant
    /// that reads the same both ways.
    fn ext32(&mut self, id: u32) -> SimResult<Option<(Opnd, Option<bool>)>> {
        if let Some(c) = self.const_u64(id) {
            let s = c as i64;
            let kind = if (0..1 << 31).contains(&s) {
                None
            } else if (1 << 31..1 << 32).contains(&s) {
                Some(false)
            } else if (-(1 << 31)..0).contains(&s) {
                Some(true)
            } else {
                return Ok(None);
            };
            return Ok(Some((Opnd::Imm(c as u32), kind)));
        }
        match self.ext64.get(&id).copied() {
            Some(signed) => match self.get(id)? {
                Val::C(c) if c.len() == 1 => Ok(Some((c[0].clone(), Some(signed)))),
                _ => Ok(None),
            },
            None => Ok(None),
        }
    }

    fn cmp_mnemonic(&self, o: u16, sk: Sk) -> SimResult<(String, bool, bool)> {
        // (cmp mnemonic, operands signed, negate the result). Ordered float
        // comparisons are false when an operand is NaN, unordered ones true;
        // the SIMT `ne` is unordered, so ordered "not equal" is `!equ`.
        let (c, signed, f) = match o {
            170 => ("eq", false, false),
            171 => ("ne", false, false),
            172 => ("gt", false, false),
            173 => ("gt", true, false),
            174 => ("ge", false, false),
            175 => ("ge", true, false),
            176 => ("lt", false, false),
            177 => ("lt", true, false),
            178 => ("le", false, false),
            179 => ("le", true, false),
            180 => ("eq", true, true),
            181 => ("equ", true, true),
            182 => ("equ", true, true),
            183 => ("ne", true, true),
            184 => ("lt", true, true),
            185 => ("ltu", true, true),
            186 => ("gt", true, true),
            187 => ("gtu", true, true),
            188 => ("le", true, true),
            189 => ("leu", true, true),
            190 => ("ge", true, true),
            191 => ("geu", true, true),
            op::ORDERED => ("num", true, true),
            op::UNORDERED => ("nan", true, true),
            _ => return Err(self.e(format!("unsupported comparison {}", op_name(o)))),
        };
        let negate = o == 182;
        let ty = if f {
            "f32"
        } else if signed {
            "s32"
        } else {
            "u32"
        };
        if f != (sk == Sk::F) && sk != Sk::B {
            return Err(self.e("comparison type mismatch"));
        }
        Ok((format!("cmp.{c}.{ty}"), signed, negate))
    }

    fn compare(&mut self, i: &Inst, block: u32) -> SimResult<()> {
        let w = &i.w;
        let st = self.rty(w[2])?;
        let sk = self.sk(st)?;
        let (mn, signed, neg) = self.cmp_mnemonic(i.op, sk)?;
        if sk == Sk::I(64) {
            return self.compare_i64(i, block, mn, signed);
        }
        let iw = match sk {
            Sk::I(n) => n,
            _ => 32,
        };
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        let scalar = a.len() == 1;
        if scalar && self.defer_ok(w[1], block) {
            let x = self.norm(a[0].clone(), iw, signed);
            let y = self.norm(b[0].clone(), iw, signed);
            self.set(w[1], Val::Cmp(mn, x, y, neg));
            return Ok(());
        }
        let mut out = vec![];
        for (x, y) in a.into_iter().zip(b) {
            let x = self.norm(x, iw, signed);
            let y = self.norm(y, iw, signed);
            let d = self.nv();
            self.emit(ins(mn.clone(), vec![Arg::R(P7.into()), Arg::U(x), Arg::U(y)]));
            let (t, f) = if neg { (0, 1) } else { (1, 0) };
            self.emit(ins("sel.u32", vec![Arg::D(d), Arg::U(Opnd::Imm(t)), Arg::U(Opnd::Imm(f)), Arg::R(P7.into())]));
            out.push(Opnd::V(d));
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    /// A 64-bit integer comparison: on the low halves when both values are
    /// extensions of a compatible signedness (or assumed to be), else on
    /// both halves.
    fn compare_i64(&mut self, i: &Inst, block: u32, mn: String, signed: bool) -> SimResult<()> {
        let w = &i.w;
        let (ka, kb) = (self.k_of(w[2]), self.k_of(w[3]));
        let narrow = match (&ka, &kb) {
            (K::N(sa, ea), K::N(sb, eb)) => match join_sg(*sa, *sb) {
                // Zero-extended values compare as unsigned 32-bit values.
                Some(Sg::U) if signed && *ea && *eb => Some(mn.replace(".s32", ".u32")),
                Some(_) => Some(mn.clone()),
                None if !(*ea && *eb) => Some(mn.clone()),
                None => None,
            },
            _ => None,
        };
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        let scalar = a.len() == 1;
        let mut cmps = vec![];
        if let Some(mn) = narrow {
            for (x, y) in a.into_iter().zip(b) {
                cmps.push(Val::Cmp(mn.clone(), x, y, false));
            }
        } else {
            let ha = self.his(w[2])?;
            let hb = self.his(w[3])?;
            let cond = mn.split('.').nth(1).unwrap_or("eq").to_string();
            let ty = if signed { "s32" } else { "u32" };
            for c in 0..a.len() {
                let (xl, yl, xh, yh) = (a[c].clone(), b[c].clone(), ha[c].clone(), hb[c].clone());
                cmps.push(match cond.as_str() {
                    "eq" | "ne" => {
                        let l = self.bin("xor.u32", xl, yl);
                        let h = self.bin("xor.u32", xh, yh);
                        let o = self.bin("or.u32", l, h);
                        Val::Cmp(format!("cmp.{cond}.u32"), o, Opnd::Imm(0), false)
                    }
                    _ => {
                        // x < y: the high halves decide unless they are equal.
                        let (swap, negate) = match cond.as_str() {
                            "lt" => (false, false),
                            "gt" => (true, false),
                            "ge" => (false, true),
                            _ => (true, true),
                        };
                        let (xl, yl, xh, yh) = if swap { (yl, xl, yh, xh) } else { (xl, yl, xh, yh) };
                        let l = self.flag("lt", "u32", xl, yl);
                        let h = self.flag("lt", ty, xh.clone(), yh.clone());
                        let r = self.sel_eq(xh, yh, l, h);
                        let t = if negate { "cmp.eq.u32" } else { "cmp.ne.u32" };
                        Val::Cmp(t.into(), r, Opnd::Imm(0), false)
                    }
                });
            }
        }
        if scalar && self.defer_ok(w[1], block) {
            let v = cmps.pop().unwrap_or(Val::C(vec![]));
            self.set(w[1], v);
            return Ok(());
        }
        let mut out = vec![];
        for v in cmps {
            out.push(self.mat(&v)?);
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    fn sel_suffix(&self, t: u32) -> SimResult<&'static str> {
        Ok(match self.sk(t)? {
            Sk::F => "f32",
            _ => "u32",
        })
    }

    fn select(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let rt = w[0];
        let is_ptr = matches!(self.ty(rt)?, Type::Pointer(..));
        let suf = self.sel_suffix(rt)?;
        let cond = self.get(w[2])?;
        let a = if is_ptr { vec![self.opnd(w[3])?] } else { self.comps(w[3])? };
        let b = if is_ptr { vec![self.opnd(w[4])?] } else { self.comps(w[4])? };
        // A 64-bit result: its class, and the high halves to select too.
        let k64 = (!is_ptr && self.is_i64(rt)).then(|| self.k_of(w[3]).join(&self.k_of(w[4])));
        let (ha, hb) = if k64 == Some(K::W) {
            let g = self.dce_begin();
            let h = (self.his(w[3]), self.his(w[4]));
            self.dce_end(g);
            (h.0?, h.1?)
        } else {
            (vec![], vec![])
        };
        let vector_cond = matches!(&cond, Val::C(cs) if cs.len() > 1);
        let mut out = vec![];
        let mut hs = vec![];
        if !vector_cond {
            if let Val::C(cs) = &cond {
                if let Opnd::Imm(v) = cs[0] {
                    let (pick, hpick) = if v != 0 { (a, ha) } else { (b, hb) };
                    let val =
                        if is_ptr { Val::Addr(pick[0].clone(), 0, self.space_of_ptr_type(rt)?) } else { Val::C(pick) };
                    self.set(w[1], val);
                    if let Some(k) = k64 {
                        self.set64(w[1], self.vals[&w[1]].clone(), k, (!hpick.is_empty()).then_some(hpick));
                    }
                    return Ok(());
                }
            }
        }
        let mut pred = if vector_cond { P7 } else { self.set_p7(cond.clone())? };
        let conds = if let Val::C(cs) = &cond { cs.clone() } else { vec![] };
        for (k, (x, y)) in a.into_iter().zip(b).enumerate() {
            if vector_cond {
                pred = self.set_p7(Val::C(vec![conds[k].clone()]))?;
            }
            let d = self.nv();
            self.emit(ins(format!("sel.{suf}"), vec![Arg::D(d), Arg::U(x), Arg::U(y), Arg::R(pred.into())]));
            out.push(Opnd::V(d));
            if !ha.is_empty() {
                let g = self.dce_begin();
                let h = self.nv();
                self.emit(ins(
                    "sel.u32",
                    vec![Arg::D(h), Arg::U(ha[k].clone()), Arg::U(hb[k].clone()), Arg::R(pred.into())],
                ));
                self.dce_end(g);
                hs.push(Opnd::V(h));
            }
        }
        let v = if is_ptr { Val::Addr(out[0].clone(), 0, self.space_of_ptr_type(rt)?) } else { Val::C(out) };
        if let (Some(K::N(_, true)), Some(x), Some(y)) = (&k64, self.range_of(w[3]), self.range_of(w[4])) {
            self.rng.insert(w[1], (x.0.min(y.0), x.1.max(y.1)));
        }
        match k64 {
            Some(k) => self.set64(w[1], v, k, (!hs.is_empty()).then_some(hs)),
            None => self.set(w[1], v),
        }
        Ok(())
    }

    /// Compute a boolean value into predicate p7. Returns the predicate
    /// operand that holds the value (`p7` or `!p7`).
    fn set_p7(&mut self, c: Val) -> SimResult<&'static str> {
        match c {
            Val::Cmp(setp, p, q, neg) => {
                self.emit(ins(setp, vec![Arg::R(P7.into()), Arg::U(p), Arg::U(q)]));
                return Ok(if neg { "!p7" } else { P7 });
            }
            other => {
                let o = self.mat(&other)?;
                self.emit(ins("cmp.ne.u32", vec![Arg::R(P7.into()), Arg::U(o), Arg::U(Opnd::Imm(0))]));
            }
        }
        Ok(P7)
    }

    fn un(&mut self, mn: &str, x: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x)]));
        Opnd::V(d)
    }

    fn bin(&mut self, mn: &str, x: Opnd, y: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
        Opnd::V(d)
    }

    fn tri(&mut self, mn: &str, x: Opnd, y: Opnd, z: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y), Arg::U(z)]));
        Opnd::V(d)
    }

    /// `cmp` into p7, then `sel.ty d, a, b, p7`.
    fn pick(&mut self, setp: &str, x: Opnd, y: Opnd, ty: &str, a: Opnd, b: Opnd) -> Opnd {
        self.emit(ins(setp, vec![Arg::R(P7.into()), Arg::U(x), Arg::U(y)]));
        let d = self.nv();
        self.emit(ins(format!("sel.{ty}"), vec![Arg::D(d), Arg::U(a), Arg::U(b), Arg::R(P7.into())]));
        Opnd::V(d)
    }

    /// `q * 2^n` for an integer-valued float `n` in [-160, 160]: two exact
    /// power-of-two scalings built from the exponent bits, so the result
    /// rounds once (when it is subnormal) and overflows to infinity.
    fn scale2(&mut self, q: Opnd, nf: Opnd) -> Opnd {
        let ni = self.un("cvt.rni.s32.f32", nf);
        let n1 = self.bin("shr.s32", ni.clone(), Opnd::Imm(1));
        let n2 = self.bin("sub.u32", ni, n1.clone());
        let e1 = self.bin("add.u32", n1, Opnd::Imm(127));
        let s1 = self.bin("shl.u32", e1, Opnd::Imm(23));
        let e2 = self.bin("add.u32", n2, Opnd::Imm(127));
        let s2 = self.bin("shl.u32", e2, Opnd::Imm(23));
        let q1 = self.bin("mul.f32", q, s1);
        self.bin("mul.f32", q1, s2)
    }

    /// `2^(t + e)` for a small `e` (a rounding residual): `exp2(t)` corrected
    /// to first order, `p + p * e * ln 2`, with one rounding.
    fn ex2_corrected(&mut self, t: Opnd, e: Opnd) -> Opnd {
        let p = self.un("exp2.f32", t);
        let c = self.bin("mul.f32", e, Opnd::Imm(std::f32::consts::LN_2.to_bits()));
        self.tri("fma.f32", p.clone(), c, p)
    }

    /// Full-precision OpenCL `exp` and `exp10` (within 3 ulp, as OpenCL 1.2
    /// requires; the bare SFU sequence `exp2(x * log2(b))` is off by tens of
    /// ulp for large x). Cody-Waite reduction `x = n * log_b(2) + r` with the
    /// constant split in two (the high part has 16 significant bits, so
    /// `n * hi` is exact for every n in range), then
    /// `b^x = 2^n * 2^(r * log2(b))` with the rounding residual of
    /// `r * log2(b)` (an fma) fed to [`Self::ex2_corrected`].
    fn exp_accurate(&mut self, x: Opnd, ten: bool) -> Opnd {
        // (log2(b) high and low, log_b(2) high and low, clamp range)
        let (l_hi, l_lo, c_hi, c_lo, lo, hi) = if ten {
            (0x4054_9a78, 0x3397_9a37, 0x3e9a_2100, 0xb64a_f608, -46.0f32, 39.0f32)
        } else {
            (0x3fb8_aa3b, 0x32a5_7060, 0x3f31_7200, 0x35bf_be8e, -104.0f32, 89.0f32)
        };
        let f = |v: f32| Opnd::Imm(v.to_bits());
        // Beyond the clamp range the result is 0 or infinity anyway.
        let xc = self.bin("max.f32", x.clone(), f(lo));
        let xc = self.bin("min.f32", xc, f(hi));
        let t0 = self.bin("mul.f32", xc.clone(), Opnd::Imm(l_hi));
        let nf = self.un("cvt.rni.f32.f32", t0);
        let nn = self.un("neg.f32", nf.clone());
        let r = self.tri("fma.f32", nn.clone(), Opnd::Imm(c_hi), xc);
        let r = self.tri("fma.f32", nn, Opnd::Imm(c_lo), r);
        // r * log2(b) = t + e exactly enough
        let t = self.bin("mul.f32", r.clone(), Opnd::Imm(l_hi));
        let nt = self.un("neg.f32", t.clone());
        let e = self.tri("fma.f32", r.clone(), Opnd::Imm(l_hi), nt);
        let e = self.tri("fma.f32", r, Opnd::Imm(l_lo), e);
        let q = self.ex2_corrected(t, e);
        let res = self.scale2(q, nf);
        // NaN stays NaN (the clamp would turn it into 0 or infinity).
        self.pick("cmp.nan.f32", x.clone(), x.clone(), "f32", x, res)
    }

    /// Full-precision `b^y` for `b > 0` (OpenCL `powr`, and `pow` on |x|),
    /// within a few ulp where OpenCL 1.2 allows 16. `exp2(y * log2(b))` loses
    /// the low bits of `y * log2(b)` (up to 2^7 for a finite result), so
    /// log2(b) is computed in two floats: `b = m * 2^e` with m in
    /// [sqrt(1/2), sqrt(2)), `ln m = 2 atanh(s)` with `s = (m - 1) / (m + 1)`
    /// carried as `s_hi + s_lo` (the series' first term needs the extra bits),
    /// and an fma-exact product with `y`. Zero, infinite, NaN and negative
    /// bases, and products beyond the float range, take the plain SFU result,
    /// which handles them exactly.
    fn pow_accurate(&mut self, b: Opnd, y: Opnd) -> Opnd {
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let p7 = || Arg::R(P7.into());
        let l = self.un("log2.f32", b.clone());
        let t = self.bin("mul.f32", l, y.clone());
        let plain = self.un("exp2.f32", t);
        // A subnormal base is scaled by 2^24 into the normal range.
        let bs = self.bin("mul.f32", b.clone(), f(16_777_216.0));
        self.emit(ins("cmp.lt.u32", vec![p7(), Arg::U(b.clone()), Arg::U(Opnd::Imm(0x0080_0000))]));
        let bx = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(bx), Arg::U(bs), Arg::U(b.clone()), p7()]));
        let bias = self.nv();
        self.emit(ins(
            "sel.u32",
            vec![Arg::D(bias), Arg::U(Opnd::Imm((-151i32) as u32)), Arg::U(Opnd::Imm((-127i32) as u32)), p7()],
        ));
        let bx = Opnd::V(bx);
        // m in [1, 2), halved above sqrt(2).
        let ex = self.bin("shr.u32", bx.clone(), Opnd::Imm(23));
        let mb = self.bin("and.u32", bx, Opnd::Imm(0x007f_ffff));
        let mb = self.bin("or.u32", mb, Opnd::Imm(0x3f80_0000));
        let big = self.pick("cmp.gt.u32", mb.clone(), Opnd::Imm(0x3fb5_04f3), "u32", Opnd::Imm(1), Opnd::Imm(0));
        let half = self.bin("shl.u32", big.clone(), Opnd::Imm(23));
        let m = self.bin("sub.u32", mb, half);
        let e = self.bin("add.u32", ex, big);
        let e = self.bin("add.u32", e, Opnd::V(bias));
        let ef = self.un("cvt.rn.f32.s32", e);
        // s = f / (2 + f), f = m - 1 (exact), with 2 + f = dh + dl exactly.
        let fm = self.bin("sub.f32", m, f(1.0));
        let dh = self.bin("add.f32", fm.clone(), f(2.0));
        let dt = self.bin("sub.f32", f(2.0), dh.clone());
        let dl = self.bin("add.f32", dt, fm.clone());
        let sh = self.bin("div.f32", fm.clone(), dh.clone());
        let ns = self.un("neg.f32", sh.clone());
        let r = self.tri("fma.f32", ns.clone(), dh.clone(), fm);
        let r = self.tri("fma.f32", ns, dl, r);
        let sl = self.bin("div.f32", r, dh);
        // ln m = 2s (1 + z/3 + z^2/5 + ...), z = s^2 <= 0.0295.
        let z = self.bin("mul.f32", sh.clone(), sh.clone());
        let mut p = self.tri("fma.f32", z.clone(), f(1.0 / 11.0), f(1.0 / 9.0));
        for c in [1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0] {
            p = self.tri("fma.f32", z.clone(), p, f(c));
        }
        let ah = self.bin("add.f32", sh.clone(), sh);
        let zp = self.bin("mul.f32", z, p);
        let tl = self.bin("mul.f32", ah.clone(), zp);
        let al = self.tri("fma.f32", f(2.0), sl, tl);
        // log2 m = (ah + al) / ln 2 = ph + pl, with 1 / ln 2 in two floats.
        let (k_hi, k_lo) = (Opnd::Imm(0x3fb8_aa3b), Opnd::Imm(0x32a5_7060));
        let ph = self.bin("mul.f32", ah.clone(), k_hi.clone());
        let nph = self.un("neg.f32", ph.clone());
        let pe = self.tri("fma.f32", ah.clone(), k_hi.clone(), nph);
        let pe = self.tri("fma.f32", ah, k_lo, pe);
        let pl = self.tri("fma.f32", al, k_hi, pe);
        // log2 b = e + ph + pl = th + tl (|ph| < 1 <= |e| unless e is 0).
        let th = self.bin("add.f32", ef.clone(), ph.clone());
        let u = self.bin("sub.f32", ef, th.clone());
        let u = self.bin("add.f32", u, ph);
        let tlo = self.bin("add.f32", u, pl);
        // y * log2 b = mh + ml
        let mh = self.bin("mul.f32", y.clone(), th.clone());
        let nmh = self.un("neg.f32", mh.clone());
        let me = self.tri("fma.f32", y.clone(), th, nmh);
        let ml = self.tri("fma.f32", y, tlo, me);
        // 2^(mh + ml) = 2^n * 2^(mh - n + ml)
        let mc = self.bin("max.f32", mh.clone(), f(-160.0));
        let mc = self.bin("min.f32", mc, f(160.0));
        let nf = self.un("cvt.rni.f32.f32", mc.clone());
        let fr = self.bin("sub.f32", mc, nf.clone());
        let fr = self.bin("add.f32", fr, ml);
        let q = self.un("exp2.f32", fr);
        let accurate = self.scale2(q, nf);
        // Positive finite base (bits - 1 below the largest float's) and a
        // finite product: the accurate result; otherwise the plain one.
        let bm1 = self.bin("sub.u32", b, Opnd::Imm(1));
        let amh = self.un("abs.f32", mh);
        let v = self.pick("cmp.lt.u32", bm1, Opnd::Imm(0x7f7f_ffff), "f32", amh, f(f32::INFINITY));
        self.pick("cmp.lt.f32", v, f(f32::INFINITY), "f32", accurate, plain)
    }

    /// OpenCL `pow`: |x|^y (see [`Self::pow_accurate`]), with the sign and
    /// the special cases of a negative base: an odd integer exponent keeps
    /// the sign, a non-integer one gives NaN; pow(x, 0), pow(1, y) and
    /// pow(-1, +-inf) are 1.
    fn pow(&mut self, x: Opnd, y: Opnd) -> Opnd {
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let p7 = || Arg::R(P7.into());
        let ax = self.un("abs.f32", x.clone());
        let r = self.pow_accurate(ax, y.clone());
        // y is an integer (NaN counts as not)?
        let yi = self.un("cvt.rzi.f32.f32", y.clone());
        self.emit(ins("cmp.neu.f32", vec![p7(), Arg::U(yi), Arg::U(y.clone())]));
        let nonint = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(nonint), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), p7()]));
        // ...and odd? (every float >= 2^24 is even)
        let yh = self.bin("mul.f32", y.clone(), f(0.5));
        let th = self.un("cvt.rzi.f32.f32", yh.clone());
        self.emit(ins("cmp.ne.f32", vec![p7(), Arg::U(th), Arg::U(yh)]));
        let odd = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(odd), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), p7()]));
        // Odd integer exponent: the result takes the sign of x.
        let isint = self.bin("xor.u32", Opnd::V(nonint), Opnd::Imm(1));
        let oddint = self.bin("and.u32", Opnd::V(odd), isint);
        let mask = self.bin("sub.u32", Opnd::Imm(0), oddint);
        let sx = self.bin("and.u32", x.clone(), Opnd::Imm(0x8000_0000));
        let sbit = self.bin("and.u32", sx, mask);
        let r = self.bin("or.u32", r, sbit);
        // Negative base with a non-integer exponent: NaN.
        self.emit(ins("cmp.lt.f32", vec![p7(), Arg::U(x.clone()), Arg::U(f(0.0))]));
        let r1 = self.nv();
        self.emit(ins("sel.u32", vec![Arg::D(r1), Arg::U(Opnd::V(nonint)), Arg::U(Opnd::Imm(0)), p7()]));
        self.emit(ins("cmp.ne.u32", vec![p7(), Arg::U(Opnd::V(r1)), Arg::U(Opnd::Imm(0))]));
        let r2 = self.nv();
        self.emit(ins("sel.f32", vec![Arg::D(r2), Arg::U(f(f32::NAN)), Arg::U(r), p7()]));
        // pow(x, +-0) = 1 and pow(1, y) = 1, even for NaN.
        self.emit(ins("cmp.eq.f32", vec![p7(), Arg::U(y.clone()), Arg::U(f(0.0))]));
        let r3 = self.nv();
        self.emit(ins("sel.f32", vec![Arg::D(r3), Arg::U(f(1.0)), Arg::U(Opnd::V(r2)), p7()]));
        self.emit(ins("cmp.eq.f32", vec![p7(), Arg::U(x.clone()), Arg::U(f(1.0))]));
        let r4 = self.nv();
        self.emit(ins("sel.f32", vec![Arg::D(r4), Arg::U(f(1.0)), Arg::U(Opnd::V(r3)), p7()]));
        // pow(-1, +-inf) = 1.
        if matches!(y, Opnd::Imm(v) if f32::from_bits(v).is_finite()) {
            return Opnd::V(r4);
        }
        let ay = self.un("abs.f32", y);
        let m1 = self.flag("eq", "u32", x, f(-1.0));
        let inf = self.flag("eq", "u32", ay, f(f32::INFINITY));
        let both = self.bin("and.u32", m1, inf);
        self.pick("cmp.ne.u32", both, Opnd::Imm(0), "f32", f(1.0), Opnd::V(r4))
    }

    /// A block that is not in the SPIR-V (for loops the translator adds).
    fn new_block(&mut self) -> (usize, u32) {
        self.nsynth += 1;
        let label = u32::MAX - self.nsynth;
        let idx = self.blocks.len();
        self.blocks.push(Bb { label, insts: vec![], term: Term::None, phis: vec![] });
        self.bidx.insert(label, idx);
        (idx, label)
    }

    /// The block that ends the SPIR-V block `label` (its last part, when
    /// the translator split it to add a loop).
    fn end_of(&self, label: u32) -> u32 {
        self.alias.get(&label).copied().unwrap_or(label)
    }

    /// Exponent and integer significand of a finite non-negative float
    /// `a` (as bits): `a = m * 2^(e - 150)`, `m < 2^24`.
    fn frexp_int(&mut self, a: Opnd) -> (Opnd, Opnd) {
        let e0 = self.bin("shr.u32", a.clone(), Opnd::Imm(23));
        let m0 = self.bin("and.u32", a, Opnd::Imm(0x007f_ffff));
        let normal = self.flag("ne", "u32", e0.clone(), Opnd::Imm(0));
        let bit = self.bin("shl.u32", normal, Opnd::Imm(23));
        let m = self.bin("or.u32", m0, bit);
        let e = self.bin("max.u32", e0, Opnd::Imm(1));
        (e, m)
    }

    /// Floating-point remainder with the sign of `x` (OpenCL `fmod`,
    /// OpFRem), exact for all operands as IEEE fmod is: on the integer
    /// significands, `x = mx * 2^ex`, `y = my * 2^ey` with
    /// `fmod = 2^ey * (mx * 2^(ex - ey) mod my)`, reduced 8 bits at a time in
    /// a loop (one `rem.u32` per step, none when the exponents are equal).
    /// fmod(x, 0), fmod(inf, y) and NaN operands give NaN; fmod(x, inf) and
    /// |x| < |y| give x.
    fn frem(&mut self, x: Opnd, y: Opnd) -> Opnd {
        let ax = self.bin("and.u32", x.clone(), Opnd::Imm(0x7fff_ffff));
        let ay = self.bin("and.u32", y, Opnd::Imm(0x7fff_ffff));
        let sx = self.bin("and.u32", x.clone(), Opnd::Imm(0x8000_0000));
        let (ex, mx) = self.frexp_int(ax.clone());
        let (ey, my) = self.frexp_int(ay.clone());
        // The reduction applies when 0 < |y| <= |x| < inf.
        let fin = self.flag("lt", "u32", ax.clone(), Opnd::Imm(0x7f80_0000));
        let small = self.flag("lt", "u32", ax, ay.clone());
        let nz = self.flag("ne", "u32", ay.clone(), Opnd::Imm(0));
        let big = self.bin("xor.u32", small, Opnd::Imm(1));
        let main = self.bin("and.u32", fin.clone(), big);
        let main = self.bin("and.u32", main, nz.clone());
        let mask = self.bin("sub.u32", Opnd::Imm(0), main.clone());
        let d = self.bin("sub.u32", ex, ey.clone());
        let n0 = self.bin("and.u32", d, mask);
        let my = self.bin("max.u32", my, Opnd::Imm(1));
        let r0 = self.bin("rem.u32", mx, my.clone());
        // while (n) { s = min(n, 8); r = (r << s) % my; n -= s; }
        let pre_label = self.blocks[self.cur].label;
        let (h, hl) = self.new_block();
        let (b, bl) = self.new_block();
        let (c, cl) = self.new_block();
        let (rv, nv) = (self.nv(), self.nv());
        self.blocks[self.cur].term = Term::Br(hl);
        self.cur = b;
        let s = self.bin("min.u32", Opnd::V(nv), Opnd::Imm(8));
        let t = self.bin("shl.u32", Opnd::V(rv), s.clone());
        let rn = self.bin("rem.u32", t, my);
        let nn = self.bin("sub.u32", Opnd::V(nv), s);
        self.blocks[b].term = Term::Br(hl);
        self.blocks[h].phis = vec![(rv, vec![(pre_label, r0), (bl, rn)]), (nv, vec![(pre_label, n0), (bl, nn)])];
        self.blocks[h].term = Term::Cond {
            pre: vec![ins("cmp.ne.u32", vec![Arg::R(P7.into()), Arg::U(Opnd::V(nv)), Arg::U(Opnd::Imm(0))])],
            t: bl,
            f: cl,
        };
        self.alias.insert(self.spv_block, cl);
        self.cur = c;
        // r * 2^(ey - 150), in two exact scalings, with the sign of x.
        let rf = self.un("cvt.f32.u32", Opnd::V(rv));
        let e = self.bin("sub.u32", ey, Opnd::Imm(150));
        let e1 = self.bin("shr.s32", e.clone(), Opnd::Imm(1));
        let e2 = self.bin("sub.u32", e, e1.clone());
        let b1 = self.bin("add.u32", e1, Opnd::Imm(127));
        let s1 = self.bin("shl.u32", b1, Opnd::Imm(23));
        let b2 = self.bin("add.u32", e2, Opnd::Imm(127));
        let s2 = self.bin("shl.u32", b2, Opnd::Imm(23));
        let m1 = self.bin("mul.f32", rf, s1);
        let res = self.bin("mul.f32", m1, s2);
        let res = self.bin("or.u32", res, sx);
        // NaN: x infinite or NaN, y NaN or zero.
        let g1 = self.bin("xor.u32", fin, Opnd::Imm(1));
        let g2 = self.flag("gt", "u32", ay, Opnd::Imm(0x7f80_0000));
        let g3 = self.bin("xor.u32", nz, Opnd::Imm(1));
        let nan = self.bin("or.u32", g1, g2);
        let nan = self.bin("or.u32", nan, g3);
        let other = self.pick("cmp.ne.u32", nan, Opnd::Imm(0), "u32", Opnd::Imm(0x7fc0_0000), x);
        self.pick("cmp.ne.u32", main, Opnd::Imm(0), "u32", res, other)
    }

    /// 0 or 1: `x < y` on 64-bit values given as (low, high) halves, `ty`
    /// the signedness of the high halves.
    fn lt64(&mut self, x: &(Opnd, Opnd), y: &(Opnd, Opnd), ty: &str) -> Opnd {
        let l = self.flag("lt", "u32", x.0.clone(), y.0.clone());
        let h = self.flag("lt", ty, x.1.clone(), y.1.clone());
        self.sel_eq(x.1.clone(), y.1.clone(), l, h)
    }

    fn sub64(&mut self, x: &(Opnd, Opnd), y: &(Opnd, Opnd)) -> (Opnd, Opnd) {
        let l = self.bin("sub.u32", x.0.clone(), y.0.clone());
        let b = self.flag("lt", "u32", x.0.clone(), y.0.clone());
        let t = self.bin("sub.u32", x.1.clone(), y.1.clone());
        (l, self.bin("sub.u32", t, b))
    }

    /// `c != 0 ? a : b` on 64-bit values.
    fn sel64(&mut self, c: Opnd, a: (Opnd, Opnd), b: (Opnd, Opnd)) -> (Opnd, Opnd) {
        if let Opnd::Imm(v) = c {
            return if v != 0 { a } else { b };
        }
        let l = self.pick("cmp.ne.u32", c.clone(), Opnd::Imm(0), "u32", a.0, b.0);
        let h = self.pick("cmp.ne.u32", c, Opnd::Imm(0), "u32", a.1, b.1);
        (l, h)
    }

    /// `x << s` on 64 bits for 0 <= s < 64 (shifts by 32 or more give 0).
    fn shl64v(&mut self, x: &(Opnd, Opnd), s: Opnd) -> (Opnd, Opnd) {
        let l = self.bin("shl.u32", x.0.clone(), s.clone());
        let t = self.bin("shl.u32", x.1.clone(), s.clone());
        let n = self.bin("sub.u32", Opnd::Imm(32), s.clone());
        let u = self.bin("shr.u32", x.0.clone(), n);
        let m = self.bin("sub.u32", s, Opnd::Imm(32));
        let v = self.bin("shl.u32", x.0.clone(), m);
        let t = self.bin("or.u32", t, u);
        (l, self.bin("or.u32", t, v))
    }

    /// `x >> s` (logical) on 64 bits for 0 <= s < 64.
    fn shr64v(&mut self, x: &(Opnd, Opnd), s: Opnd) -> (Opnd, Opnd) {
        let h = self.bin("shr.u32", x.1.clone(), s.clone());
        let l = self.bin("shr.u32", x.0.clone(), s.clone());
        let n = self.bin("sub.u32", Opnd::Imm(32), s.clone());
        let u = self.bin("shl.u32", x.1.clone(), n);
        let m = self.bin("sub.u32", s, Opnd::Imm(32));
        let v = self.bin("shr.u32", x.1.clone(), m);
        let l = self.bin("or.u32", l, u);
        (self.bin("or.u32", l, v), h)
    }

    /// Integer built-ins on full 64-bit values: min, max, clamp, abs,
    /// abs_diff (by 64-bit comparisons and selects), popcount, clz, ctz and
    /// rotate (on both halves).
    fn ext_i64(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let num = w[3];
        let n = self.ncomp(w[0])?;
        let mut args: Vec<Vec<(Opnd, Opnd)>> = vec![];
        for a in &w[4..] {
            let lo = self.comps(*a)?;
            let hi = self.his(*a)?;
            let mut v: Vec<(Opnd, Opnd)> = lo.into_iter().zip(hi).collect();
            if v.len() == 1 && n > 1 {
                v = vec![v[0].clone(); n];
            }
            args.push(v);
        }
        if args.iter().any(|v| v.len() < n) {
            return Err(self.e("missing built-in argument"));
        }
        let ty = if matches!(num, 141 | 142 | 149 | 156 | 158) { "s32" } else { "u32" };
        let (mut lo, mut hi) = (vec![], vec![]);
        for c in 0..n {
            let a = |k: usize| args.get(k).map(|v| v[c].clone()).unwrap_or((Opnd::Imm(0), Opnd::Imm(0)));
            let (x, y) = (a(0), a(1));
            let (l, h) = match num {
                156 | 157 => {
                    let t = self.lt64(&x, &y, ty);
                    self.sel64(t, y, x)
                }
                158 | 159 => {
                    let t = self.lt64(&y, &x, ty);
                    self.sel64(t, y, x)
                }
                149 | 150 => {
                    let t = self.lt64(&x, &y, ty);
                    let m = self.sel64(t, y, x);
                    let z = a(2);
                    let t = self.lt64(&z, &m, ty);
                    self.sel64(t, z, m)
                }
                141 => {
                    let neg = self.flag("lt", "s32", x.1.clone(), Opnd::Imm(0));
                    let nx = self.sub64(&(Opnd::Imm(0), Opnd::Imm(0)), &x);
                    self.sel64(neg, nx, x)
                }
                142 | 202 => {
                    let t = self.lt64(&x, &y, ty);
                    let d1 = self.sub64(&y, &x);
                    let d2 = self.sub64(&x, &y);
                    self.sel64(t, d1, d2)
                }
                166 => {
                    let p = self.un("popcount.b32", x.0);
                    let q = self.un("popcount.b32", x.1);
                    (self.bin("add.u32", p, q), Opnd::Imm(0))
                }
                151 => {
                    let zh = self.un("clz.b32", x.1.clone());
                    let zl = self.un("clz.b32", x.0);
                    let zl = self.bin("add.u32", zl, Opnd::Imm(32));
                    (self.sel_eq(x.1, Opnd::Imm(0), zl, zh), Opnd::Imm(0))
                }
                152 => {
                    let bl = self.un("bitrev.b32", x.0.clone());
                    let tl = self.un("clz.b32", bl);
                    let bh = self.un("bitrev.b32", x.1);
                    let th = self.un("clz.b32", bh);
                    let th = self.bin("add.u32", th, Opnd::Imm(32));
                    (self.sel_eq(x.0, Opnd::Imm(0), th, tl), Opnd::Imm(0))
                }
                161 => {
                    // (x << s) | (x >> ((64 - s) & 63)), s = n mod 64
                    let s = self.bin("and.u32", y.0, Opnd::Imm(63));
                    let a1 = self.shl64v(&x, s.clone());
                    let t = self.bin("sub.u32", Opnd::Imm(64), s);
                    let t = self.bin("and.u32", t, Opnd::Imm(63));
                    let b1 = self.shr64v(&x, t);
                    (self.bin("or.u32", a1.0, b1.0), self.bin("or.u32", a1.1, b1.1))
                }
                _ => {
                    return Err(self.e(format!("`{}` on 64-bit integers (long, ulong) is not supported", ocl_name(num))))
                }
            };
            lo.push(l);
            hi.push(h);
        }
        self.set64(w[1], Val::C(lo), K::W, Some(hi));
        Ok(())
    }

    /// `vloadn` and `vstoren`: n consecutive elements at `p + offset * n`.
    fn vload_store(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let store = w[3] == 172;
        let (off, ptr) = if store { (w[5], w[6]) } else { (w[4], w[5]) };
        let et = match self.ty(self.rty(ptr)?)? {
            Type::Pointer(_, e) => *e,
            _ => return Err(self.e("vloadn/vstoren need a pointer")),
        };
        let suf = self.ld_suffix(et)?;
        let es = self.size_of(et)?;
        let data = if store { self.comps(w[4])? } else { vec![] };
        let n = if store { data.len() as u32 } else { *w.get(6).ok_or_else(|| self.e("bad vloadn"))? };
        let (b, o, sp) = self.addr(ptr)?;
        let (b, o) = match self.opnd(off)? {
            Opnd::Imm(k) => (b, o.wrapping_add((k.wrapping_mul(n * es)) as i32)),
            k => {
                let b = self.reg_or_imm(b);
                (self.tri("mad.u32", k, Opnd::Imm(n * es), b), o)
            }
        };
        let mut out = vec![];
        for k in 0..n {
            let m = Self::mem_arg(&b, o + (k * es) as i32);
            if store {
                self.emit(ins(format!("st.{}.{suf}", Self::space_str(sp)), vec![m, Arg::U(data[k as usize].clone())]));
            } else {
                let d = self.nv();
                self.emit(ins(format!("ld.{}.{suf}", Self::space_str(sp)), vec![Arg::D(d), m]));
                out.push(Opnd::V(d));
            }
        }
        if !store {
            self.set(w[1], Val::C(out));
        }
        Ok(())
    }

    /// OpIAddCarry, OpISubBorrow, OpUMulExtended, OpSMulExtended on 32-bit
    /// values: a pair (low result, carry, borrow or high half).
    fn carry_op(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        if self.sk(self.rty(w[2])?)? != Sk::I(32) {
            return Err(self.e(format!("{} is only supported on 32-bit integers", op_name(i.op))));
        }
        let (a, b) = (self.comps(w[2])?, self.comps(w[3])?);
        if a.len() != 1 || b.len() != 1 {
            return Err(self.e(format!("{} on vectors is not supported", op_name(i.op))));
        }
        let (x, y) = (a[0].clone(), b[0].clone());
        let (r0, r1) = match i.op {
            149 => {
                let s = self.bin("add.u32", x.clone(), y);
                let c = self.flag("lt", "u32", s.clone(), x);
                (s, c)
            }
            150 => {
                let d = self.bin("sub.u32", x.clone(), y.clone());
                (d, self.flag("lt", "u32", x, y))
            }
            151 => (self.bin("mul.u32", x.clone(), y.clone()), self.bin("mul.hi.u32", x, y)),
            _ => (self.bin("mul.u32", x.clone(), y.clone()), self.bin("mul.hi.s32", x, y)),
        };
        self.set(w[1], Val::C(vec![r0, r1]));
        Ok(())
    }

    fn ext_inst(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        if !self.m.ext_ocl.contains(&w[2]) {
            return Err(self.e("only the OpenCL.std extended instruction set is supported"));
        }
        let num = w[3];
        if num == 171 || num == 172 {
            return self.vload_store(i);
        }
        if (173..=181).contains(&num) {
            return Err(self.e(format!(
                "`{}` (half-precision loads and stores) is not supported: keep the data in a float buffer, \
                 or load it as ushort and convert it yourself",
                ocl_name(num)
            )));
        }
        let n = self.ncomp(w[0])?;
        // Integer built-ins see narrow operands (char, short) normalized to
        // 32 bits: sign-extended for the signed forms, zero-extended otherwise.
        let int_sign = match num {
            141 | 142 | 143 | 145 | 147 | 149 | 155 | 156 | 158 | 160 | 162 => Some(true),
            144 | 146 | 148 | 150 | 151 | 152 | 154 | 157 | 159 | 161 | 163 | 164 | 165 | 166 | 202 | 203 => {
                Some(false)
            }
            _ => None,
        };
        let iw = match w.get(4) {
            Some(&a0) => match self.sk(self.rty(a0)?)? {
                Sk::I(b) => b,
                _ => 32,
            },
            None => 32,
        };
        if iw > 32 && matches!(num, 143..=148 | 154 | 155 | 160 | 162..=165 | 186 | 187 | 203) {
            return Err(self.e(format!("{} on 64-bit integers is not supported", ocl_name(num))));
        }
        if num == 164 || num == 165 {
            return self.upsample(i, iw);
        }
        // `select`: the width of the condition's (integer) type.
        let cw = match w.get(6) {
            Some(&c) if num == 187 => match self.sk(self.rty(c)?)? {
                Sk::I(b) if b > 32 => return Err(self.e("select with a 64-bit condition is not supported")),
                Sk::I(b) => b,
                _ => 32,
            },
            _ => 32,
        };
        if iw > 32 && matches!(num, 151 | 152 | 161 | 166) {
            return self.ext_i64(i);
        }
        // On 64-bit integers the built-ins compute on the low halves: exact
        // for extensions of the built-in's signedness.
        let mut k64 = None;
        if iw > 32 {
            let mut j = K::N(Sg::Any, true);
            for a in &w[4..] {
                let k = self.k_of(*a);
                let ok = match (&k, int_sign) {
                    (K::N(Sg::Any, _), _) | (K::N(Sg::S, _), Some(true)) | (K::N(Sg::U, _), Some(false)) => true,
                    (K::N(..), None) => !matches!(j.join(&k), K::W),
                    _ => false,
                };
                if !ok && matches!(num, 141 | 142 | 149 | 150 | 156..=159 | 202) {
                    return self.ext_i64(i);
                }
                if !ok {
                    return Err(self.e(format!(
                        "`{}` on 64-bit integers (long, ulong) is only supported on 32-bit values cast to 64 bits \
                         with the built-in's signedness",
                        ocl_name(num)
                    )));
                }
                j = j.join(&k);
            }
            let exact = matches!(j, K::N(_, true));
            k64 = Some(match (num, int_sign) {
                (141 | 142 | 202, _) => K::N(Sg::U, exact),
                (_, Some(true)) => K::N(Sg::S, exact),
                (_, Some(false)) => K::N(Sg::U, exact),
                _ => j,
            });
        }
        let mut args: Vec<Vec<Opnd>> = vec![];
        for a in &w[4..] {
            let mut c = self.comps(*a)?;
            if let Some(signed) = int_sign {
                c = c.into_iter().map(|x| self.norm(x, iw, signed)).collect();
            }
            if c.len() == 1 && n > 1 {
                c = vec![c[0].clone(); n];
            }
            args.push(c);
        }
        let need = |k: usize, me: &Self| -> SimResult<()> {
            if args.len() < k {
                Err(me.e("missing built-in argument"))
            } else {
                Ok(())
            }
        };
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let mut out = vec![];
        for c in 0..n {
            let a = |k: usize| args.get(k).map(|v| v[c].clone()).unwrap_or(Opnd::Imm(0));
            let r = match num {
                61 | 79 | 93 => {
                    need(1, self)?;
                    self.un("sqrt.f32", a(0))
                }
                56 | 77 | 91 => {
                    need(1, self)?;
                    self.un("rsqrt.f32", a(0))
                }
                23 => self.un("abs.f32", a(0)),
                28 | 98 => self.bin("min.f32", a(0), a(1)),
                27 | 97 => self.bin("max.f32", a(0), a(1)),
                57 | 78 | 92 => self.un("sin.f32", a(0)),
                14 | 67 | 81 => self.un("cos.f32", a(0)),
                62 | 80 | 94 => {
                    let s = self.un("sin.f32", a(0));
                    let co = self.un("cos.f32", a(0));
                    self.bin("div.f32", s, co)
                }
                20 | 70 | 84 => self.un("exp2.f32", a(0)),
                38 | 73 | 87 => self.un("log2.f32", a(0)),
                19 => self.exp_accurate(a(0), false),
                21 => self.exp_accurate(a(0), true),
                69 | 83 => {
                    let t = self.bin("mul.f32", a(0), f(std::f32::consts::LOG2_E));
                    self.un("exp2.f32", t)
                }
                71 | 85 => {
                    let t = self.bin("mul.f32", a(0), f(std::f32::consts::LOG2_10));
                    self.un("exp2.f32", t)
                }
                37 | 72 | 86 => {
                    let t = self.un("log2.f32", a(0));
                    self.bin("mul.f32", t, f(std::f32::consts::LN_2))
                }
                39 | 74 | 88 => {
                    let t = self.un("log2.f32", a(0));
                    self.bin("mul.f32", t, f(std::f32::consts::LOG10_2))
                }
                48 => self.pow(a(0), a(1)),
                49 => {
                    let y = self.un("cvt.rn.f32.s32", a(1));
                    self.pow(a(0), y)
                }
                50 => self.pow_accurate(a(0), a(1)),
                75 | 89 => {
                    let l = self.un("log2.f32", a(0));
                    let t = self.bin("mul.f32", l, a(1));
                    self.un("exp2.f32", t)
                }
                26 | 42 => self.tri("fma.f32", a(0), a(1), a(2)),
                25 => self.un("cvt.rmi.f32.f32", a(0)),
                12 => self.un("cvt.rpi.f32.f32", a(0)),
                66 => self.un("cvt.rzi.f32.f32", a(0)),
                53 => self.un("cvt.rni.f32.f32", a(0)),
                55 => {
                    // Round half away from zero: trunc(x), plus copysign(1, x)
                    // when the dropped fraction is at least one half (x - trunc(x)
                    // is exact). floor(|x| + 0.5) would round 0.49999997 and
                    // odd integers above 2^23 up.
                    let x = a(0);
                    let t = self.un("cvt.rzi.f32.f32", x.clone());
                    let d = self.bin("sub.f32", x.clone(), t.clone());
                    let ad = self.un("abs.f32", d);
                    let sx = self.bin("and.u32", x, Opnd::Imm(0x8000_0000));
                    let one = self.bin("or.u32", sx, f(1.0));
                    let up = self.bin("add.f32", t.clone(), one);
                    self.emit(ins("cmp.ge.f32", vec![Arg::R(P7.into()), Arg::U(ad), Arg::U(f(0.5))]));
                    let r = self.nv();
                    self.emit(ins("sel.f32", vec![Arg::D(r), Arg::U(up), Arg::U(t), Arg::R(P7.into())]));
                    Opnd::V(r)
                }
                76 | 90 => self.un("rcp.f32", a(0)),
                68 | 82 => self.bin("div.f32", a(0), a(1)),
                95 => {
                    let t = self.bin("max.f32", a(0), a(1));
                    self.bin("min.f32", t, a(2))
                }
                99 => {
                    let dlt = self.bin("sub.f32", a(1), a(0));
                    self.tri("fma.f32", dlt, a(2), a(0))
                }
                13 => {
                    let m = self.bin("and.u32", a(0), Opnd::Imm(0x7fff_ffff));
                    let s = self.bin("and.u32", a(1), Opnd::Imm(0x8000_0000));
                    self.bin("or.u32", m, s)
                }
                29 => self.frem(a(0), a(1)),
                141 => self.un("abs.s32", a(0)),
                201 => a(0),
                156 => self.bin("max.s32", a(0), a(1)),
                157 => self.bin("max.u32", a(0), a(1)),
                158 => self.bin("min.s32", a(0), a(1)),
                159 => self.bin("min.u32", a(0), a(1)),
                149 => {
                    let t = self.bin("max.s32", a(0), a(1));
                    self.bin("min.s32", t, a(2))
                }
                150 => {
                    let t = self.bin("max.u32", a(0), a(1));
                    self.bin("min.u32", t, a(2))
                }
                166 => self.un("popcount.b32", a(0)),
                151 => {
                    // On the zero-extended value: minus the bits the narrow
                    // type does not have.
                    let z = self.un("clz.b32", a(0));
                    if iw < 32 {
                        self.bin("sub.u32", z, Opnd::Imm(32 - iw))
                    } else {
                        z
                    }
                }
                152 => {
                    // clz of the bit-reversed value; a narrow zero gives its
                    // width (the bit just above the type stops the count).
                    let mut x = a(0);
                    if iw < 32 {
                        x = self.bin("or.u32", x, Opnd::Imm(1 << iw));
                    }
                    let r = self.un("bitrev.b32", x);
                    self.un("clz.b32", r)
                }
                161 => {
                    // (x << n) | (x >> (width - n)) with n = amount mod width,
                    // on the zero-extended value; the right shift count is
                    // taken mod width too, so n == 0 gives x | x.
                    let m = Opnd::Imm(iw - 1);
                    match a(1) {
                        Opnd::Imm(k) if k & (iw - 1) == 0 => a(0),
                        Opnd::Imm(k) => {
                            let hi = self.bin("shl.u32", a(0), Opnd::Imm(k & (iw - 1)));
                            let lo = self.bin("shr.u32", a(0), Opnd::Imm(iw - (k & (iw - 1))));
                            self.bin("or.u32", hi, lo)
                        }
                        k => {
                            let n = self.bin("and.u32", k, m.clone());
                            let hi = self.bin("shl.u32", a(0), n.clone());
                            let neg = self.bin("sub.u32", Opnd::Imm(0), n);
                            let rn = self.bin("and.u32", neg, m);
                            let lo = self.bin("shr.u32", a(0), rn);
                            self.bin("or.u32", hi, lo)
                        }
                    }
                }
                160 | 203 if iw < 32 => {
                    // The full product of normalized narrow operands fits in
                    // 32 bits; its high half is a shift away.
                    let p = self.bin("mul.lo.u32", a(0), a(1));
                    self.bin(if num == 160 { "shr.s32" } else { "shr.u32" }, p, Opnd::Imm(iw))
                }
                160 => self.bin("mul.hi.s32", a(0), a(1)),
                203 => self.bin("mul.hi.u32", a(0), a(1)),
                167 | 168 => self.tri("mad.u32", a(0), a(1), a(2)),
                169 | 170 => self.bin("mul.u32", a(0), a(1)),
                142 | 202 => {
                    // max - min: |a - b| does not fit the signed type.
                    let t = if num == 142 { "s32" } else { "u32" };
                    let hi = self.bin(&format!("max.{t}"), a(0), a(1));
                    let lo = self.bin(&format!("min.{t}"), a(0), a(1));
                    self.bin("sub.u32", hi, lo)
                }
                143 | 144 | 162 | 163 => self.add_sub_sat(num, a(0), a(1), iw)?,
                // (a >> 1) + (b >> 1) + carry of the low bits: no overflow.
                145..=148 => {
                    let sh = if matches!(num, 145 | 147) { "shr.s32" } else { "shr.u32" };
                    let ha = self.bin(sh, a(0), Opnd::Imm(1));
                    let hb = self.bin(sh, a(1), Opnd::Imm(1));
                    let low = self.bin(if num <= 146 { "and.u32" } else { "or.u32" }, a(0), a(1));
                    let c = self.bin("and.u32", low, Opnd::Imm(1));
                    let t = self.bin("add.u32", ha, hb);
                    self.bin("add.u32", t, c)
                }
                154 | 155 => self.mad_sat(num == 155, a(0), a(1), a(2), iw)?,
                // (a & ~c) | (b & c)
                186 => {
                    let nc = self.un("not.u32", a(2));
                    let x = self.bin("and.u32", a(0), nc);
                    let y = self.bin("and.u32", a(1), a(2));
                    self.bin("or.u32", x, y)
                }
                // Scalars: c != 0 ? b : a; vectors: the top bit of each
                // component of c.
                187 => {
                    let m = if n > 1 {
                        1u32 << (cw - 1)
                    } else if cw < 32 {
                        (1u32 << cw) - 1
                    } else {
                        u32::MAX
                    };
                    let t = if m == u32::MAX { a(2) } else { self.bin("and.u32", a(2), Opnd::Imm(m)) };
                    self.pick("cmp.ne.u32", t, Opnd::Imm(0), "u32", a(1), a(0))
                }
                // x > y ? x - y : +0, NaN if either is NaN (the ordered `le`
                // is false then, and x - y is NaN).
                24 => {
                    let d = self.bin("sub.f32", a(0), a(1));
                    self.pick("cmp.le.f32", a(0), a(1), "f32", f(0.0), d)
                }
                34 => self.ldexp(a(0), a(1)),
                101 => self.pick("cmp.lt.f32", a(1), a(0), "f32", f(0.0), f(1.0)),
                // 1.0 or -1.0 by the sign; +-0 stays; NaN gives 0.0.
                103 => {
                    let x = a(0);
                    let sx = self.bin("and.u32", x.clone(), Opnd::Imm(0x8000_0000));
                    let one = self.bin("or.u32", sx, f(1.0));
                    let r = self.pick("cmp.eq.f32", x.clone(), f(0.0), "f32", x.clone(), one);
                    self.pick("cmp.nan.f32", x.clone(), x, "f32", f(0.0), r)
                }
                other => {
                    return Err(self.e(format!(
                        "OpenCL built-in function `{}` (OpenCL.std #{other}) is not supported",
                        ocl_name(other)
                    )))
                }
            };
            out.push(r);
        }
        self.set(w[1], Val::C(out));
        if let Some(k) = k64 {
            if self.is_i64(w[0]) {
                self.k64.insert(w[1], k);
            }
        }
        Ok(())
    }

    /// `add_sat` and `sub_sat` (OpenCL.std 143, 144, 162, 163) on operands
    /// normalized from `iw` bits.
    fn add_sub_sat(&mut self, num: u32, a: Opnd, b: Opnd, iw: u32) -> SimResult<Opnd> {
        let signed = matches!(num, 143 | 162);
        let add = num <= 144;
        if !signed && !add {
            // max(a, b) - b
            let m = self.bin("max.u32", a, b.clone());
            return Ok(self.bin("sub.u32", m, b));
        }
        let r = self.bin(if add { "add.u32" } else { "sub.u32" }, a.clone(), b.clone());
        if iw < 32 {
            // The exact result fits in 32 bits: clamp it to the type.
            return Ok(if signed {
                let lo = Opnd::Imm((-(1i64 << (iw - 1))) as u32);
                let t = self.bin("max.s32", r, lo);
                self.bin("min.s32", t, Opnd::Imm((1u32 << (iw - 1)) - 1))
            } else {
                self.bin("min.u32", r, Opnd::Imm(((1u64 << iw) - 1) as u32))
            });
        }
        if !signed {
            // A carry out: all ones.
            return Ok(self.pick("cmp.lt.u32", r.clone(), a, "u32", Opnd::Imm(u32::MAX), r));
        }
        // Overflow when the result's sign differs from both operands' (sum)
        // or from a's where a and b differ in sign (difference); the
        // saturated value has a's sign.
        let ra = self.bin("xor.u32", a.clone(), r.clone());
        let o = if add {
            let rb = self.bin("xor.u32", b, r.clone());
            self.bin("and.u32", ra, rb)
        } else {
            let ab = self.bin("xor.u32", a.clone(), b);
            self.bin("and.u32", ra, ab)
        };
        let sa = self.bin("shr.s32", a, Opnd::Imm(31));
        let sat = self.bin("xor.u32", sa, Opnd::Imm(0x7fff_ffff));
        Ok(self.pick("cmp.lt.s32", o, Opnd::Imm(0), "u32", sat, r))
    }

    /// `mad_sat(a, b, c)` on operands normalized from `iw` bits.
    fn mad_sat(&mut self, signed: bool, a: Opnd, b: Opnd, c: Opnd, iw: u32) -> SimResult<Opnd> {
        if iw <= 16 {
            // a * b + c fits in 32 bits: clamp it to the type.
            let r = self.tri("mad.u32", a, b, c);
            return Ok(if signed {
                let lo = Opnd::Imm((-(1i64 << (iw - 1))) as u32);
                let t = self.bin("max.s32", r, lo);
                self.bin("min.s32", t, Opnd::Imm((1u32 << (iw - 1)) - 1))
            } else {
                self.bin("min.u32", r, Opnd::Imm(((1u64 << iw) - 1) as u32))
            });
        }
        // The 64-bit product plus the extended c, then saturated to 32 bits.
        let lo = self.bin("mul.lo.u32", a.clone(), b.clone());
        let hi = self.bin(if signed { "mul.hi.s32" } else { "mul.hi.u32" }, a, b);
        let l2 = self.bin("add.u32", lo.clone(), c.clone());
        let carry = self.flag("lt", "u32", l2.clone(), lo);
        let h1 = self.bin("add.u32", hi, carry);
        if signed {
            let ch = self.bin("shr.s32", c, Opnd::Imm(31));
            let h2 = self.bin("add.u32", h1, ch);
            // Fits when the high half is the sign extension of the low one.
            let sl = self.bin("shr.s32", l2.clone(), Opnd::Imm(31));
            let sh = self.bin("shr.s32", h2.clone(), Opnd::Imm(31));
            let sat = self.bin("xor.u32", sh, Opnd::Imm(0x7fff_ffff));
            Ok(self.pick("cmp.eq.u32", h2, sl, "u32", l2, sat))
        } else {
            Ok(self.pick("cmp.eq.u32", h1, Opnd::Imm(0), "u32", l2, Opnd::Imm(u32::MAX)))
        }
    }

    /// `ldexp(x, k)`: x * 2^k rounded once, as musl's `scalbnf`. Factors
    /// of 2^127 (exact) or 2^-102 (which keeps 24 bits of headroom, so only
    /// the last product rounds) bring k into the range of a normal power of
    /// two.
    fn ldexp(&mut self, x: Opnd, k: Opnd) -> Opnd {
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let (mut y, mut n) = (x, k);
        for _ in 0..2 {
            let up = self.bin("mul.f32", y.clone(), f(2f32.powi(127)));
            let nu = self.bin("sub.u32", n.clone(), Opnd::Imm(127));
            self.emit(ins("cmp.gt.s32", vec![Arg::R(P7.into()), Arg::U(n.clone()), Arg::U(Opnd::Imm(127))]));
            let (y2, n2) = (self.nv(), self.nv());
            self.emit(ins("sel.f32", vec![Arg::D(y2), Arg::U(up), Arg::U(y), Arg::R(P7.into())]));
            self.emit(ins("sel.u32", vec![Arg::D(n2), Arg::U(nu), Arg::U(n), Arg::R(P7.into())]));
            (y, n) = (Opnd::V(y2), Opnd::V(n2));
        }
        n = self.bin("min.s32", n, Opnd::Imm(127));
        for _ in 0..2 {
            let dn = self.bin("mul.f32", y.clone(), f(2f32.powi(-102)));
            let nd = self.bin("add.u32", n.clone(), Opnd::Imm(102));
            self.emit(ins(
                "cmp.lt.s32",
                vec![Arg::R(P7.into()), Arg::U(n.clone()), Arg::U(Opnd::Imm((-126i32) as u32))],
            ));
            let (y2, n2) = (self.nv(), self.nv());
            self.emit(ins("sel.f32", vec![Arg::D(y2), Arg::U(dn), Arg::U(y), Arg::R(P7.into())]));
            self.emit(ins("sel.u32", vec![Arg::D(n2), Arg::U(nd), Arg::U(n), Arg::R(P7.into())]));
            (y, n) = (Opnd::V(y2), Opnd::V(n2));
        }
        n = self.bin("max.s32", n, Opnd::Imm((-126i32) as u32));
        let e = self.bin("add.u32", n, Opnd::Imm(127));
        let p = self.bin("shl.u32", e, Opnd::Imm(23));
        self.bin("mul.f32", y, p)
    }

    /// `upsample(hi, lo)` (OpenCL.std 164, 165): `hi << iw | lo` in the
    /// type twice as wide; for `int` and `uint` operands a 64-bit value.
    fn upsample(&mut self, i: &Inst, iw: u32) -> SimResult<()> {
        let w = &i.w;
        if w.len() < 6 {
            return Err(self.e("missing built-in argument"));
        }
        let n = self.ncomp(w[0])?;
        let mut his = self.comps(w[4])?;
        let mut los = self.comps(w[5])?;
        if his.len() == 1 && n > 1 {
            his = vec![his[0].clone(); n];
        }
        if los.len() == 1 && n > 1 {
            los = vec![los[0].clone(); n];
        }
        let mut out = vec![];
        let mut hi64 = vec![];
        for (h, l) in his.into_iter().zip(los) {
            if iw >= 32 {
                out.push(l);
                hi64.push(h);
            } else {
                let h = self.norm(h, iw, false);
                let l = self.norm(l, iw, false);
                let t = self.bin("shl.u32", h, Opnd::Imm(iw));
                out.push(self.bin("or.u32", t, l));
            }
        }
        if iw >= 32 {
            self.set64(w[1], Val::C(out), K::W, Some(hi64));
        } else {
            self.set(w[1], Val::C(out));
        }
        Ok(())
    }

    fn atomic_op(&mut self, ptr: u32, rt: u32, opname: &str, ty: &str, vals: Vec<Opnd>) -> SimResult<Opnd> {
        let (b, off, sp) = self.addr(ptr)?;
        let _ = rt;
        let d = self.nv();
        let mut args = vec![Arg::D(d), Self::mem_arg(&b, off)];
        args.extend(vals.into_iter().map(Arg::U));
        let order = std::mem::take(&mut self.atomic_order);
        self.emit(ins(format!("atom.{}.{opname}{order}.{ty}", Self::space_str(sp)), args));
        Ok(Opnd::V(d))
    }

    /// A memory fence with ordering `order` at ISA scope `scope` (none:
    /// nothing to order).
    fn fence(&mut self, order: &str, scope: Option<&str>) {
        if let Some(sc) = scope {
            self.emit(ins(format!("fence.{order}.{sc}"), vec![]));
        }
    }

    fn atomic(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let rt = w[0];
        let sk = self.sk(rt)?;
        if !matches!(sk, Sk::I(32) | Sk::F) {
            return Err(self.e("atomics are only supported on 32-bit int, uint and float"));
        }
        // Ordering and scope (relaxed atomics, such as OpenCL 1.2's, keep the
        // plain form): read-modify-writes are always performed at the
        // coherence point, the scope only decides what the ordering reaches.
        let (scope, sem) = (self.const_u64(w[3]), self.const_u64(w[4]));
        self.atomic_order = match sem_order(sem) {
            Some(o) => format!(".{o}.{}", scope_name(scope)),
            None => String::new(),
        };
        let fl = sk == Sk::F;
        let ty = if fl { "f32" } else { "u32" };
        let p = w[2];
        let r = match i.op {
            op::ATOMIC_I_INCREMENT => self.atomic_op(p, rt, "add", "u32", vec![Opnd::Imm(1)])?,
            op::ATOMIC_I_DECREMENT => self.atomic_op(p, rt, "add", "u32", vec![Opnd::Imm(u32::MAX)])?,
            op::ATOMIC_COMPARE_EXCHANGE | op::ATOMIC_COMPARE_EXCHANGE_WEAK => {
                let val = self.opnd(w[6])?;
                let cmp = self.opnd(w[7])?;
                self.atomic_op(p, rt, "cas", "u32", vec![cmp, val])?
            }
            _ => {
                let v = self.opnd(w[5])?;
                let (name, t) = match i.op {
                    op::ATOMIC_EXCHANGE => ("exch", ty),
                    op::ATOMIC_I_ADD => ("add", "u32"),
                    op::ATOMIC_F_ADD_EXT => ("add", "f32"),
                    op::ATOMIC_I_SUB => {
                        let n = self.bin("sub.u32", Opnd::Imm(0), v);
                        let r = self.atomic_op(p, rt, "add", "u32", vec![n])?;
                        self.set(w[1], Val::C(vec![r]));
                        return Ok(());
                    }
                    op::ATOMIC_S_MIN => ("min", "s32"),
                    op::ATOMIC_U_MIN => ("min", "u32"),
                    op::ATOMIC_S_MAX => ("max", "s32"),
                    op::ATOMIC_U_MAX => ("max", "u32"),
                    op::ATOMIC_AND => ("and", "u32"),
                    op::ATOMIC_OR => ("or", "u32"),
                    op::ATOMIC_XOR => ("xor", "u32"),
                    o => return Err(self.e(format!("unsupported atomic instruction {}", op_name(o)))),
                };
                self.atomic_op(p, rt, name, t, vec![v])?
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }

    /// A register operand (shuffle sources must be registers).
    fn in_reg(&mut self, o: Opnd) -> Opnd {
        match o {
            Opnd::V(_) => o,
            other => self.un("mov.u32", other),
        }
    }

    /// `sub_group_barrier`. The lanes of a sub-group run in lockstep under
    /// SIMT, but not under the ITS and MIMD execution models, so the barrier
    /// is a sub-group collective (a vote whose result is unused): under MIMD
    /// a thread waits there for the other threads of its sub-group. Local
    /// memory needs no fence (a CU's sub-groups see its accesses in order);
    /// a global fence adds `fence`.
    fn subgroup_barrier(&mut self, global: Option<&str>) {
        self.fence("acq_rel", global);
        self.emit(ins("sgvote.any", vec![Arg::R(P7.into()), Arg::R(P7.into())]));
    }

    /// The value type of a sub-group function: a scalar 32-bit int or float.
    fn group_type(&self, t: u32) -> SimResult<Sk> {
        let sk = self.sk(t)?;
        if !matches!(sk, Sk::F | Sk::I(32)) || self.ncomp(t)? != 1 {
            return Err(self.e(format!(
                "sub-group functions on `{}` are not supported; they work on int, uint and float \
                 (cast 64-bit values such as size_t to int or uint)",
                self.type_name(t)
            )));
        }
        Ok(sk)
    }

    /// SPIR-V group instructions (clang's lowering of the cl_khr_subgroups,
    /// cl_khr_subgroup_shuffle and cl_khr_subgroup_shuffle_relative
    /// functions) at sub-group scope.
    fn group(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        match self.const_u64(w[2]) {
            Some(SCOPE_SUBGROUP) => {}
            Some(SCOPE_WORKGROUP) => return self.wg_group(i),
            _ => return Err(self.e("group instructions are only supported at sub-group and work-group scope")),
        }
        let r = match i.op {
            op::GROUP_ALL | op::GROUP_ANY => {
                let c = self.get(w[3])?;
                let p = self.set_p7(c)?;
                let mode = if i.op == op::GROUP_ANY { "sgvote.any" } else { "sgvote.all" };
                self.emit(ins(mode, vec![Arg::R(P7.into()), Arg::R(p.into())]));
                let d = self.nv();
                self.emit(ins(
                    "sel.u32",
                    vec![Arg::D(d), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                ));
                Opnd::V(d)
            }
            op::GROUP_BROADCAST | op::GROUP_NON_UNIFORM_SHUFFLE..=op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                self.group_type(w[0])?;
                let mode = match i.op {
                    op::GROUP_BROADCAST | op::GROUP_NON_UNIFORM_SHUFFLE => "idx",
                    op::GROUP_NON_UNIFORM_SHUFFLE_XOR => "xor",
                    op::GROUP_NON_UNIFORM_SHUFFLE_UP => "up",
                    _ => "down",
                };
                let lane = self.comps(w[4])?;
                if lane.len() != 1 {
                    return Err(self.e("sub-group broadcast takes a scalar sub-group local id"));
                }
                let v = self.opnd(w[3])?;
                let v = self.in_reg(v);
                self.bin(&format!("sgshuffle.{mode}.b32"), v, lane[0].clone())
            }
            _ => {
                let sk = self.group_type(w[0])?;
                let (aop, ty) = match i.op {
                    op::GROUP_I_ADD => ("add", "u32"),
                    op::GROUP_F_ADD => ("add", "f32"),
                    op::GROUP_F_MIN => ("min", "f32"),
                    op::GROUP_U_MIN => ("min", "u32"),
                    op::GROUP_S_MIN => ("min", "s32"),
                    op::GROUP_F_MAX => ("max", "f32"),
                    op::GROUP_U_MAX => ("max", "u32"),
                    _ => ("max", "s32"),
                };
                if (ty == "f32") != (sk == Sk::F) {
                    return Err(self.e("group operation type mismatch"));
                }
                let base = match w[3] {
                    0 => "sgreduce",
                    1 => "sgscan",
                    2 => "sgscan.excl",
                    g => return Err(self.e(format!("group operation {g} (clustered or partitioned) is not supported"))),
                };
                let v = self.opnd(w[4])?;
                self.un(&format!("{base}.{aop}.{ty}"), v)
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }

    /// SPIR-V group instructions at work-group scope (the OpenCL C 2.0
    /// work-group functions): the WG collectives `wgreduce`, `wgscan` and
    /// `wgbcast`. `work_group_any` and `work_group_all` reduce 0/1 values
    /// with max and min.
    fn wg_group(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let r = match i.op {
            op::GROUP_ALL | op::GROUP_ANY => {
                let c = self.get(w[3])?;
                let p = self.set_p7(c)?;
                let d = self.nv();
                self.emit(ins(
                    "sel.u32",
                    vec![Arg::D(d), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), Arg::R(p.into())],
                ));
                let mn = if i.op == op::GROUP_ANY { "wgreduce.max.u32" } else { "wgreduce.min.u32" };
                self.un(mn, Opnd::V(d))
            }
            op::GROUP_BROADCAST => {
                self.group_type(w[0])?;
                // The source work-item's linear local id:
                // x + wgsize.x * (y + wgsize.y * z).
                let id = self.comps(w[4])?;
                let lin = match id.len() {
                    1 => id[0].clone(),
                    2 => self.tri("mad.u32", Opnd::S("%wgsize.x"), id[1].clone(), id[0].clone()),
                    3 => {
                        let yz = self.tri("mad.u32", Opnd::S("%wgsize.y"), id[2].clone(), id[1].clone());
                        self.tri("mad.u32", Opnd::S("%wgsize.x"), yz, id[0].clone())
                    }
                    _ => return Err(self.e("work_group_broadcast takes 1 to 3 local ids")),
                };
                let v = self.opnd(w[3])?;
                self.bin("wgbcast.b32", v, lin)
            }
            op::GROUP_I_ADD..=op::GROUP_S_MAX => {
                let sk = self.group_type(w[0]).map_err(|_| {
                    self.e(format!(
                        "work-group functions on `{}` are not supported; they work on int, uint and float",
                        self.type_name(w[0])
                    ))
                })?;
                let (aop, ty) = match i.op {
                    op::GROUP_I_ADD => ("add", "u32"),
                    op::GROUP_F_ADD => ("add", "f32"),
                    op::GROUP_F_MIN => ("min", "f32"),
                    op::GROUP_U_MIN => ("min", "u32"),
                    op::GROUP_S_MIN => ("min", "s32"),
                    op::GROUP_F_MAX => ("max", "f32"),
                    op::GROUP_U_MAX => ("max", "u32"),
                    _ => ("max", "s32"),
                };
                if (ty == "f32") != (sk == Sk::F) {
                    return Err(self.e("group operation type mismatch"));
                }
                let base = match w[3] {
                    0 => "wgreduce",
                    1 => "wgscan",
                    2 => "wgscan.excl",
                    g => return Err(self.e(format!("work-group operation {g} is not supported"))),
                };
                let v = self.opnd(w[4])?;
                self.un(&format!("{base}.{aop}.{ty}"), v)
            }
            _ => return Err(self.e("sub-group shuffles have no work-group form")),
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }

    /// Calls to built-in functions that clang did not lower to SPIR-V
    /// instructions (some atomics, `sub_group_barrier`). User functions must
    /// be inlined.
    fn call(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let callee = w[2];
        let name = self.m.names.get(&callee).cloned().unwrap_or_else(|| format!("%{callee}"));
        let has_body = self.m.funcs.get(&callee).map(|f| !f.blocks.is_empty()).unwrap_or(false);
        let base = demangle(&name);
        if has_body {
            return Err(self.e(format!(
                "call to `{base}` was not inlined; kernels must not call other kernels or non-inlinable functions"
            )));
        }
        if base == "sub_group_barrier" {
            // sub_group_barrier(flags [, scope]): a global fence orders global
            // memory too (an unknown flags value counts as one), at the
            // sub-group unless a wider scope is given.
            let global = self.const_u64(w[3]).is_none_or(|f| f & CLK_GLOBAL_MEM_FENCE != 0);
            let scope = match w.get(4) {
                Some(&s) => cl_scope_name(self.const_u64(s)),
                None => "sg",
            };
            self.subgroup_barrier(global.then_some(scope));
            return Ok(());
        }
        if matches!(base.as_str(), "mem_fence" | "read_mem_fence" | "write_mem_fence") {
            // OpenCL C 2.0 defines mem_fence(flags) as
            // atomic_work_item_fence(flags, memory_order_acq_rel,
            // memory_scope_work_group); the read and write forms are its
            // acquire and release halves.
            let order = match base.as_str() {
                "read_mem_fence" => "acquire",
                "write_mem_fence" => "release",
                _ => "acq_rel",
            };
            self.fence(order, Some("wg"));
            return Ok(());
        }
        let suffix = name.chars().last().unwrap_or('i');
        let ty = match suffix {
            'i' => "s32",
            'j' => "u32",
            'f' => "f32",
            _ if base.starts_with("atom") => {
                return Err(self
                    .e(format!("`{base}` on this type is not supported: atomics work on 32-bit int, uint and float")))
            }
            _ => "s32",
        };
        let args = &w[3..];
        let r = match base.as_str() {
            "atomic_add" | "atom_add" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "add", if ty == "f32" { "f32" } else { "u32" }, vec![v])?
            }
            "atomic_sub" | "atom_sub" => {
                let v = self.opnd(args[1])?;
                let n = self.bin("sub.u32", Opnd::Imm(0), v);
                self.atomic_op(args[0], w[0], "add", "u32", vec![n])?
            }
            "atomic_inc" | "atom_inc" => self.atomic_op(args[0], w[0], "add", "u32", vec![Opnd::Imm(1)])?,
            "atomic_dec" | "atom_dec" => self.atomic_op(args[0], w[0], "add", "u32", vec![Opnd::Imm(u32::MAX)])?,
            "atomic_min" | "atom_min" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "min", ty, vec![v])?
            }
            "atomic_max" | "atom_max" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "max", ty, vec![v])?
            }
            "atomic_xchg" | "atom_xchg" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "exch", if ty == "f32" { "f32" } else { "u32" }, vec![v])?
            }
            "atomic_and" | "atom_and" | "atomic_or" | "atom_or" | "atomic_xor" | "atom_xor" => {
                let v = self.opnd(args[1])?;
                let o = base.trim_start_matches("atomic_").trim_start_matches("atom_").to_string();
                self.atomic_op(args[0], w[0], &o, "u32", vec![v])?
            }
            "atomic_cmpxchg" | "atom_cmpxchg" => {
                let c = self.opnd(args[1])?;
                let v = self.opnd(args[2])?;
                self.atomic_op(args[0], w[0], "cas", "u32", vec![c, v])?
            }
            other => {
                return Err(self.e(format!("call to unsupported built-in function `{other}`")));
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }
}

/// Base name of an Itanium-mangled OpenCL builtin (`_Z10atomic_minPU3AS1Vii` -> `atomic_min`).
fn demangle(s: &str) -> String {
    if let Some(rest) = s.strip_prefix("_Z") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<usize>() {
            let start = digits.len();
            if rest.len() >= start + n {
                return rest[start..start + n].to_string();
            }
        }
    }
    s.to_string()
}

/// OpenCL C name of an OpenCL.std extended instruction (the signed and
/// unsigned integer forms share it: `s_max` and `u_max` are both `max`).
/// The name of a SPIR-V BuiltIn (the OpenCL C function where there is one).
fn builtin_name(b: u32) -> &'static str {
    match b {
        0 => "Position",
        3 => "ClipDistance",
        4 => "CullDistance",
        5 => "VertexId",
        6 => "InstanceId",
        7 => "PrimitiveId",
        15 => "FragCoord",
        24 => "NumWorkgroups (get_num_groups)",
        25 => "WorkgroupSize",
        26 => "WorkgroupId (get_group_id)",
        27 => "LocalInvocationId (get_local_id)",
        28 => "GlobalInvocationId (get_global_id)",
        29 => "LocalInvocationIndex (get_local_linear_id)",
        30 => "WorkDim (get_work_dim)",
        31 => "GlobalSize (get_global_size)",
        32 => "EnqueuedWorkgroupSize (get_enqueued_local_size)",
        33 => "GlobalOffset (get_global_offset)",
        34 => "GlobalLinearId (get_global_linear_id)",
        36 => "SubgroupSize (get_sub_group_size)",
        37 => "SubgroupMaxSize (get_max_sub_group_size)",
        38 => "NumSubgroups (get_num_sub_groups)",
        39 => "NumEnqueuedSubgroups (get_enqueued_num_sub_groups)",
        40 => "SubgroupId (get_sub_group_id)",
        41 => "SubgroupLocalInvocationId (get_sub_group_local_id)",
        4416 => "SubgroupEqMask",
        4417 => "SubgroupGeMask",
        4418 => "SubgroupGtMask",
        4419 => "SubgroupLeMask",
        4420 => "SubgroupLtMask",
        _ => "(unknown)",
    }
}

fn ocl_name(n: u32) -> &'static str {
    match n {
        0 => "acos",
        1 => "acosh",
        2 => "acospi",
        3 => "asin",
        4 => "asinh",
        5 => "asinpi",
        6 => "atan",
        7 => "atan2",
        8 => "atanh",
        9 => "atanpi",
        10 => "atan2pi",
        11 => "cbrt",
        12 => "ceil",
        13 => "copysign",
        14 => "cos",
        15 => "cosh",
        16 => "cospi",
        17 => "erfc",
        18 => "erf",
        19 => "exp",
        20 => "exp2",
        21 => "exp10",
        22 => "expm1",
        23 => "fabs",
        24 => "fdim",
        25 => "floor",
        26 => "fma",
        27 => "fmax",
        28 => "fmin",
        29 => "fmod",
        30 => "fract",
        31 => "frexp",
        32 => "hypot",
        33 => "ilogb",
        34 => "ldexp",
        35 => "lgamma",
        36 => "lgamma_r",
        37 => "log",
        38 => "log2",
        39 => "log10",
        40 => "log1p",
        41 => "logb",
        42 => "mad",
        43 => "maxmag",
        44 => "minmag",
        45 => "modf",
        46 => "nan",
        47 => "nextafter",
        48 => "pow",
        49 => "pown",
        50 => "powr",
        51 => "remainder",
        52 => "remquo",
        53 => "rint",
        54 => "rootn",
        55 => "round",
        56 => "rsqrt",
        57 => "sin",
        58 => "sincos",
        59 => "sinh",
        60 => "sinpi",
        61 => "sqrt",
        62 => "tan",
        63 => "tanh",
        64 => "tanpi",
        65 => "tgamma",
        66 => "trunc",
        67 => "half_cos",
        68 => "half_divide",
        69 => "half_exp",
        70 => "half_exp2",
        71 => "half_exp10",
        72 => "half_log",
        73 => "half_log2",
        74 => "half_log10",
        75 => "half_powr",
        76 => "half_recip",
        77 => "half_rsqrt",
        78 => "half_sin",
        79 => "half_sqrt",
        80 => "half_tan",
        81 => "native_cos",
        82 => "native_divide",
        83 => "native_exp",
        84 => "native_exp2",
        85 => "native_exp10",
        86 => "native_log",
        87 => "native_log2",
        88 => "native_log10",
        89 => "native_powr",
        90 => "native_recip",
        91 => "native_rsqrt",
        92 => "native_sin",
        93 => "native_sqrt",
        94 => "native_tan",
        95 => "clamp",
        96 => "degrees",
        97 => "max",
        98 => "min",
        99 => "mix",
        100 => "radians",
        101 => "step",
        102 => "smoothstep",
        103 => "sign",
        104 => "cross",
        105 => "distance",
        106 => "length",
        107 => "normalize",
        108 => "fast_distance",
        109 => "fast_length",
        110 => "fast_normalize",
        141 => "abs",
        142 => "abs_diff",
        143 => "add_sat",
        144 => "add_sat",
        145 => "hadd",
        146 => "hadd",
        147 => "rhadd",
        148 => "rhadd",
        149 => "clamp",
        150 => "clamp",
        151 => "clz",
        152 => "ctz",
        153 => "mad_hi",
        154 => "mad_sat",
        155 => "mad_sat",
        156 => "max",
        157 => "max",
        158 => "min",
        159 => "min",
        160 => "mul_hi",
        161 => "rotate",
        162 => "sub_sat",
        163 => "sub_sat",
        164 => "upsample",
        165 => "upsample",
        166 => "popcount",
        167 => "mad24",
        168 => "mad24",
        169 => "mul24",
        170 => "mul24",
        171 => "vloadn",
        172 => "vstoren",
        173 => "vload_half",
        174 => "vload_halfn",
        175 => "vstore_half",
        176 => "vstore_half_r",
        177 => "vstore_halfn",
        178 => "vstore_halfn_r",
        179 => "vloada_halfn",
        180 => "vstorea_halfn",
        181 => "vstorea_halfn_r",
        182 => "shuffle",
        183 => "shuffle2",
        184 => "printf",
        185 => "prefetch",
        186 => "bitselect",
        187 => "select",
        201 => "abs",
        202 => "abs_diff",
        203 => "mul_hi",
        204 => "mad_hi",
        _ => "unknown",
    }
}

// --------------------------------------------------- liveness & alloc
struct Layout {
    order: Vec<usize>,
    /// For each block (index): (start, term use position, end).
    pos: HashMap<usize, (u32, u32, u32)>,
}

fn inst_uses(i: &Ins) -> impl Iterator<Item = u32> + '_ {
    i.args.iter().filter_map(|a| match a {
        Arg::U(Opnd::V(v)) | Arg::M(Opnd::V(v), _) => Some(*v),
        _ => None,
    })
}

fn inst_defs(i: &Ins) -> impl Iterator<Item = u32> + '_ {
    i.args.iter().filter_map(|a| match a {
        Arg::D(v) => Some(*v),
        _ => None,
    })
}

fn term_insts(t: &Term) -> &[Ins] {
    match t {
        Term::Cond { pre, .. } => pre,
        _ => &[],
    }
}

fn term_uses(t: &Term) -> Vec<u32> {
    let mut v: Vec<u32> = term_insts(t).iter().flat_map(|i| inst_uses(i).collect::<Vec<_>>()).collect();
    if let Term::Switch { sel: Opnd::V(x), .. } = t {
        v.push(*x);
    }
    v
}

impl<'m> Tr<'m> {
    fn layout(&self) -> SimResult<Layout> {
        // Reverse post-order from the entry block.
        let n = self.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some((b, k)) = stack.pop() {
            let succs = self.blocks[b].term.succs();
            if k < succs.len() {
                stack.push((b, k + 1));
                let s = *self.bidx.get(&succs[k]).ok_or_else(|| err("branch to an unknown block"))?;
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
            }
        }
        post.reverse();
        let mut pos = HashMap::new();
        let mut p = 0u32;
        for &b in &post {
            let bb = &self.blocks[b];
            let start = p;
            p += 2 * bb.insts.len() as u32 + 2 * term_insts(&bb.term).len() as u32;
            let tu = p;
            p += 2;
            pos.insert(b, (start, tu, tu + 1));
        }
        Ok(Layout { order: post, pos })
    }

    /// Linear-scan register allocation over live-interval hulls.
    fn allocate(&self, lay: &Layout) -> SimResult<(HashMap<u32, u32>, u32)> {
        let nb = self.blocks.len();
        let mut uses: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut defs: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        for &b in &lay.order {
            let bb = &self.blocks[b];
            for (d, _) in &bb.phis {
                defs[b].insert(*d);
            }
            let all: Vec<&Ins> = bb.insts.iter().chain(term_insts(&bb.term)).collect();
            for i in all {
                for u in inst_uses(i) {
                    if !defs[b].contains(&u) {
                        uses[b].insert(u);
                    }
                }
                for d in inst_defs(i) {
                    defs[b].insert(d);
                }
            }
            if let Term::Switch { sel: Opnd::V(x), .. } = &bb.term {
                if !defs[b].contains(x) {
                    uses[b].insert(*x);
                }
            }
        }
        // Edge uses: phi sources per (pred, succ).
        let mut edge_uses: HashMap<(u32, usize), Vec<u32>> = HashMap::new();
        for &b in &lay.order {
            for (_, srcs) in &self.blocks[b].phis {
                for (pred, o) in srcs {
                    if let Opnd::V(v) = o {
                        edge_uses.entry((*pred, b)).or_default().push(*v);
                    }
                }
            }
        }
        let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in lay.order.iter().rev() {
                let mut out: HashSet<u32> = HashSet::new();
                for s in self.blocks[b].term.succs() {
                    let si = self.bidx[&s];
                    out.extend(live_in[si].iter().copied());
                    if let Some(e) = edge_uses.get(&(self.blocks[b].label, si)) {
                        out.extend(e.iter().copied());
                    }
                }
                let mut inn: HashSet<u32> = uses[b].clone();
                for v in &out {
                    if !defs[b].contains(v) {
                        inn.insert(*v);
                    }
                }
                if out != live_out[b] || inn != live_in[b] {
                    live_out[b] = out;
                    live_in[b] = inn;
                    changed = true;
                }
            }
        }
        let mut iv: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut ext = |v: u32, p: u32| {
            let e = iv.entry(v).or_insert((p, p));
            e.0 = e.0.min(p);
            e.1 = e.1.max(p);
        };
        for &b in &lay.order {
            let (start, tu, end) = lay.pos[&b];
            let bb = &self.blocks[b];
            let mut p = start;
            for i in bb.insts.iter().chain(term_insts(&bb.term)) {
                for u in inst_uses(i) {
                    ext(u, p);
                }
                for d in inst_defs(i) {
                    ext(d, p + 1);
                }
                p += 2;
            }
            for u in term_uses(&bb.term) {
                ext(u, tu);
            }
            for v in &live_in[b] {
                ext(*v, start);
            }
            for v in &live_out[b] {
                ext(*v, end);
            }
            for (d, srcs) in &bb.phis {
                ext(*d, start);
                for (pred, o) in srcs {
                    if let Some(&pi) = self.bidx.get(pred) {
                        if let Some(&(_, ptu, pend)) = lay.pos.get(&pi) {
                            ext(*d, pend);
                            if let Opnd::V(v) = o {
                                ext(*v, ptu);
                            }
                        }
                    }
                }
            }
        }
        let mut ivs: Vec<(u32, u32, u32)> = iv.into_iter().map(|(v, (s, e))| (s, e, v)).collect();
        ivs.sort();
        let mut active: Vec<(u32, u32)> = Vec::new(); // (end, reg)
        let mut free: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut next_reg = 0u32;
        let mut map = HashMap::new();
        for (s, e, v) in ivs {
            active.retain(|&(end, r)| {
                if end < s {
                    free.insert(r);
                    false
                } else {
                    true
                }
            });
            let r = match free.iter().next().copied() {
                Some(r) => {
                    free.remove(&r);
                    r
                }
                None => {
                    next_reg += 1;
                    next_reg - 1
                }
            };
            map.insert(v, r);
            active.push((e, r));
        }
        if next_reg > 250 {
            return Err(err(format!(
                "kernel needs {next_reg} registers per work-item; the SIMT ISA has 256 (simplify the kernel)"
            )));
        }
        Ok((map, next_reg))
    }

    fn emit_text(&self, name: &str) -> SimResult<String> {
        let lay = self.layout()?;
        let (regs, nregs) = self.allocate(&lay)?;
        let scratch = nregs; // phi-cycle temporary
        let label_of: HashMap<u32, String> =
            lay.order.iter().enumerate().map(|(k, &b)| (self.blocks[b].label, format!("BB{k}"))).collect();
        let r = |v: u32| -> String { format!("r{}", regs.get(&v).copied().unwrap_or(0)) };
        let fmt_imm = |x: u32, float: bool| -> String {
            if float {
                format!("0f{x:08X}")
            } else {
                format!("{}", x as i32)
            }
        };
        let fmt_op = |o: &Opnd, float: bool| -> String {
            match o {
                Opnd::V(v) => r(*v),
                Opnd::Imm(x) => fmt_imm(*x, float),
                Opnd::S(s) => s.to_string(),
            }
        };
        let fmt_ins = |i: &Ins| -> String {
            // Immediate format follows the operand type: cvt's source type,
            // otherwise the instruction type.
            let parts: Vec<&str> = i.op.split('.').collect();
            let float = if parts[0] == "cvt" { parts.last() == Some(&"f32") } else { parts.contains(&"f32") };
            let args: Vec<String> = i
                .args
                .iter()
                .map(|a| match a {
                    Arg::D(v) => r(*v),
                    Arg::U(o) => fmt_op(o, float),
                    Arg::M(Opnd::Imm(x), _) => format!("[{}]", *x as i32),
                    Arg::M(b, off) => {
                        let base = fmt_op(b, false);
                        if *off == 0 {
                            format!("[{base}]")
                        } else if *off > 0 {
                            format!("[{base}+{off}]")
                        } else {
                            format!("[{base}{off}]")
                        }
                    }
                    Arg::R(s) => s.clone(),
                })
                .collect();
            let g = i.guard.as_ref().map(|g| format!("{g} ")).unwrap_or_default();
            if args.is_empty() {
                format!("    {g}{}", i.op)
            } else {
                format!("    {g}{} {}", i.op, args.join(", "))
            }
        };
        // Parallel copies for the edge pred -> succ.
        let copies = |pred_label: u32, succ: usize| -> Vec<String> {
            let mut moves: Vec<(u32, String, Option<u32>)> = vec![]; // (dst reg, src text, src reg)
            for (d, srcs) in &self.blocks[succ].phis {
                if let Some((_, o)) = srcs.iter().find(|(p, _)| *p == pred_label) {
                    let dr = regs.get(d).copied().unwrap_or(0);
                    let (txt, sr) = match o {
                        Opnd::V(v) => {
                            let x = regs.get(v).copied().unwrap_or(0);
                            (format!("r{x}"), Some(x))
                        }
                        other => (fmt_op(other, false), None),
                    };
                    if sr != Some(dr) {
                        moves.push((dr, txt, sr));
                    }
                }
            }
            let mut out = vec![];
            while !moves.is_empty() {
                let pos = moves.iter().position(|(d, _, _)| !moves.iter().any(|(_, _, s)| *s == Some(*d)));
                match pos {
                    Some(k) => {
                        let (d, t, _) = moves.remove(k);
                        out.push(format!("    mov.b32 r{d}, {t}"));
                    }
                    None => {
                        // A cycle: save one source to the scratch register.
                        let (_, _, s) = moves[0].clone();
                        let s = s.unwrap();
                        out.push(format!("    mov.b32 r{scratch}, r{s}"));
                        for m in moves.iter_mut() {
                            if m.2 == Some(s) {
                                m.1 = format!("r{scratch}");
                                m.2 = None;
                            }
                        }
                    }
                }
            }
            out
        };
        let mut body = String::new();
        let mut edges: Vec<(String, Vec<String>, String)> = vec![];
        let mut edge_n = 0;
        for (k, &b) in lay.order.iter().enumerate() {
            let bb = &self.blocks[b];
            let next = lay.order.get(k + 1).map(|&n| self.blocks[n].label);
            let _ = writeln!(body, "{}:", label_of[&bb.label]);
            for i in &bb.insts {
                let _ = writeln!(body, "{}", fmt_ins(i));
            }
            let succs = bb.term.succs();
            // Target label for an edge, creating an edge block for phi copies.
            let mut target = |s: u32, multi: bool| -> String {
                let si = self.bidx[&s];
                let cps = copies(bb.label, si);
                if multi && !cps.is_empty() {
                    let l = format!("EDGE{edge_n}");
                    edge_n += 1;
                    edges.push((l.clone(), cps, label_of[&s].clone()));
                    l
                } else {
                    label_of[&s].clone()
                }
            };
            match &bb.term {
                Term::Br(t) => {
                    for c in copies(bb.label, self.bidx[t]) {
                        let _ = writeln!(body, "{c}");
                    }
                    if next != Some(*t) {
                        let _ = writeln!(body, "    bra {}", label_of[t]);
                    }
                }
                Term::Cond { pre, t, f } => {
                    if succs.len() == 1 {
                        for c in copies(bb.label, self.bidx[t]) {
                            let _ = writeln!(body, "{c}");
                        }
                        if next != Some(*t) {
                            let _ = writeln!(body, "    bra {}", label_of[t]);
                        }
                    } else {
                        for i in pre {
                            let _ = writeln!(body, "{}", fmt_ins(i));
                        }
                        let tl = target(*t, true);
                        let fl = target(*f, true);
                        let f_next = next == Some(*f) && fl == label_of[f];
                        let t_next = next == Some(*t) && tl == label_of[t];
                        if f_next {
                            let _ = writeln!(body, "    @p7 bra {tl}");
                        } else if t_next {
                            let _ = writeln!(body, "    @!p7 bra {fl}");
                        } else {
                            let _ = writeln!(body, "    @p7 bra {tl}");
                            let _ = writeln!(body, "    bra {fl}");
                        }
                    }
                }
                Term::Switch { sel, cases, default } => {
                    let multi = succs.len() > 1;
                    for (lit, l) in cases {
                        let tl = target(*l, multi);
                        let _ = writeln!(body, "    cmp.eq.u32 p7, {}, {}", fmt_op(sel, false), *lit as i32);
                        let _ = writeln!(body, "    @p7 bra {tl}");
                    }
                    let dl = target(*default, multi);
                    let _ = writeln!(body, "    bra {dl}");
                }
                Term::Exit | Term::None => {
                    let _ = writeln!(body, "    exit");
                }
            }
        }
        for (l, cps, t) in &edges {
            let _ = writeln!(body, "{l}:");
            for c in cps {
                let _ = writeln!(body, "{c}");
            }
            let _ = writeln!(body, "    bra {t}");
        }
        let mut out = String::new();
        let _ = writeln!(out, "// Generated by simpipe from SPIR-V (OpenCL C kernel `{name}`).");
        let _ = writeln!(out, "// Parameters (ld.arg index):");
        for p in &self.params_desc {
            let _ = writeln!(out, "//   {p}");
        }
        let _ = writeln!(out, ".kernel {name}");
        // The parameters' kinds, so that buffers and scalars given apart
        // (`simpipe gpu --buffer ... --scalar ...`, the app) bind to them in
        // any order (see `Kernel::bind`).
        if !self.param_kinds.is_empty() {
            let _ = writeln!(out, ".params {}", self.param_kinds.join(", "));
        }
        if self.shared_size > 0 {
            let _ = writeln!(out, ".local {}", self.shared_size);
        }
        out.push_str(&body);
        Ok(out)
    }
}

/// Translate kernel `name` (or the first kernel) of a SPIR-V module to SIMT
/// assembly text.
pub fn to_simt(bytes: &[u8], name: Option<&str>) -> SimResult<String> {
    let m = parse(bytes)?;
    if m.entries.is_empty() {
        return Err(err("module has no kernel entry points"));
    }
    let (fid, kname) = match name {
        Some(n) => m.entries.iter().find(|e| e.1 == n).cloned().ok_or_else(|| {
            err(format!(
                "kernel `{n}` not found; available: {}",
                m.entries.iter().map(|e| e.1.as_str()).collect::<Vec<_>>().join(", ")
            ))
        })?,
        None => m.entries[0].clone(),
    };
    let f = m.funcs.get(&fid).cloned().ok_or_else(|| err("entry point has no body"))?;
    if f.blocks.is_empty() {
        return Err(err("entry point has no body"));
    }
    translate(&m, &f, &kname)
}

/// Lower `f` to SIMT text. A 64-bit phi's class depends on values defined
/// later in the function, so the translation runs again with the classes
/// the previous attempt found until they are stable (each attempt raises at
/// least one; most kernels need a single attempt).
fn translate(m: &Module, f: &Func, kname: &str) -> SimResult<String> {
    let mut guess = HashMap::new();
    loop {
        let mut t = Tr {
            m,
            vals: HashMap::new(),
            nv: 0,
            blocks: vec![],
            bidx: HashMap::new(),
            cur: 0,
            entry_extra: vec![],
            builtin_cache: HashMap::new(),
            atomic_order: String::new(),
            shared_off: HashMap::new(),
            shared_size: 0,
            ext64: HashMap::new(),
            uses: HashMap::new(),
            pending_phis: vec![],
            line: None,
            params_desc: vec![],
            param_kinds: vec![],
            k64: HashMap::new(),
            wi64: Default::default(),
            wi_bump: Default::default(),
            hi64: HashMap::new(),
            rng: HashMap::new(),
            hi_cache: HashMap::new(),
            phi_guess: guess,
            phi64: vec![],
            pending_hi_phis: vec![],
            dce_phis: HashSet::new(),
            dce_group: None,
            ngroups: 0,
            spv_block: 0,
            alias: HashMap::new(),
            nsynth: 0,
        };
        // __local variables (module-scope Workgroup variables) used by this kernel.
        let mut used: HashSet<u32> = HashSet::new();
        for (_, insts) in &f.blocks {
            for i in insts {
                used.extend(i.w.iter().copied());
            }
        }
        let mut locals: Vec<u32> = m.gvars.keys().copied().filter(|g| used.contains(g)).collect();
        locals.sort();
        for g in locals {
            let pt = m.gvars[&g];
            if let Some(Type::Pointer(sc, pointee)) = m.types.get(&pt) {
                match *sc {
                    SC_WORKGROUP => {
                        let size = t.size_of(*pointee)?;
                        let al = t.align_of(*pointee)?.max(4);
                        let off = t.shared_size.div_ceil(al) * al;
                        t.shared_off.insert(g, off);
                        t.shared_size = off + size;
                    }
                    SC_INPUT => {}
                    _ => {}
                }
            }
        }
        t.lower_fn(f)?;
        match t.phi_updates() {
            Some(g) => guess = g,
            None => {
                t.dce();
                return t.emit_text(kname);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangles_builtin_names() {
        assert_eq!(demangle("_Z10atomic_minPU3AS1Vii"), "atomic_min");
        assert_eq!(demangle("_Z11atomic_xchgPU3AS1Vii"), "atomic_xchg");
        assert_eq!(demangle("plain"), "plain");
    }

    #[test]
    fn spec_constant_ops_fold_at_load_time() {
        let mut m = Module::default();
        m.types.insert(1, Type::Int(32));
        m.types.insert(2, Type::Int(16));
        m.consts.insert(10, Const::Scalar(7));
        m.consts.insert(11, Const::Scalar(0xffff_fffe)); // -2 as a 32-bit int
        m.consts.insert(12, Const::Scalar(0x8000)); // -32768 as a 16-bit int
        m.rtypes.insert(12, 2);
        m.consts.insert(13, Const::Scalar(0));
        m.undefs.insert(20);
        let fold = |opc: u16, args: &[u32]| fold_spec_op(&m, 1, opc, args);
        let val = |r: SimResult<Option<Const>>| match r {
            Ok(Some(Const::Scalar(v))) => Some(v),
            _ => None,
        };
        // An operation on undef is undef; a bitcast keeps the bits.
        assert!(matches!(fold(op::BITCAST, &[20]), Ok(None)));
        assert!(matches!(fold(op::I_ADD, &[10, 20]), Ok(None)));
        assert_eq!(val(fold(op::BITCAST, &[10])), Some(7));
        assert_eq!(val(fold(op::I_ADD, &[10, 11])), Some(5));
        assert_eq!(val(fold(op::I_SUB, &[10, 11])), Some(9));
        assert_eq!(val(fold(op::S_DIV, &[11, 10])), Some(0)); // -2 / 7 truncates to 0
        assert_eq!(val(fold(op::U_DIV, &[11, 10])), Some(0xffff_fffe / 7));
        assert_eq!(val(fold(op::SHIFT_RIGHT_ARITHMETIC, &[11, 10])), Some(0xffff_ffff));
        assert_eq!(val(fold(op::S_CONVERT, &[12])), Some(0xffff_8000));
        assert_eq!(val(fold(op::U_CONVERT, &[12])), Some(0x8000));
        assert!(fold(op::SHIFT_LEFT_LOGICAL, &[10, 10 + 100]).is_err()); // unknown operand
        assert!(fold(op::U_DIV, &[10, 13]).is_err());
        assert!(fold(op::F_ADD, &[10, 10]).is_err());
    }

    #[test]
    fn translates_spec_constant_ops_from_clang_21() {
        // clang 21 (Ubuntu 26.04) compiled testdata/spec_constant_op.cl, a
        // kernel from the OpenCL fuzz test, with OpSpecConstantOp Bitcast of
        // OpUndef in two vector constants.
        let spv = include_bytes!("testdata/spec_constant_op.spv");
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(words.iter().any(|w| w & 0xffff == op::SPEC_CONSTANT_OP as u32));
        let simt = to_simt(spv, Some("k0")).expect("translates");
        assert!(simt.contains("k0"));
    }

    #[test]
    fn names_opcodes_and_opencl_builtins() {
        assert_eq!(op_name(154), "OpAny");
        assert_eq!(op_name(op::I_ADD), "OpIAdd");
        assert_eq!(op_name(op::ATOMIC_F_ADD_EXT), "OpAtomicFAddEXT");
        assert_eq!(op_name(9999), "opcode 9999");
        // Every core opcode the translator can meet in a function body has a name.
        for o in (1..=107u16).chain(109..=403) {
            let reserved = [9, 13, 18, 40, 47, 53, 58, 76, 85, 108, 125, 153, 192, 193, 206, 216, 217, 222, 223, 226];
            let gap = [243, 244, 258, 272, 273, 289, 290];
            if reserved.contains(&o) || gap.contains(&o) || (367..400).contains(&o) {
                continue;
            }
            assert!(!op_name(o).starts_with("opcode"), "opcode {o} has no name");
        }
        // The whole OpenCL.std set.
        for n in (0..=110).chain(141..=187).chain(201..=204) {
            assert_ne!(ocl_name(n), "unknown", "OpenCL.std #{n}");
        }
        assert_eq!(ocl_name(187), "select");
        assert_eq!(ocl_name(106), "length");
        assert_eq!(ocl_name(157), "max");
    }

    #[test]
    fn rejects_garbage() {
        assert!(to_simt(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], None).is_err());
    }
}
