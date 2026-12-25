/* simpipe OpenCL C prelude: the types and constants of opencl-c-base.h that
 * simpipe supports. Builtin functions are declared by clang itself
 * (-fdeclare-opencl-builtins), plus the few declared at the end. */
#ifndef SIMPIPE_OPENCL_PRELUDE
#define SIMPIPE_OPENCL_PRELUDE
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef unsigned int cl_mem_fence_flags;
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
typedef __INTPTR_TYPE__ intptr_t;
typedef __UINTPTR_TYPE__ uintptr_t;
typedef char char2 __attribute__((ext_vector_type(2)));
typedef char char3 __attribute__((ext_vector_type(3)));
typedef char char4 __attribute__((ext_vector_type(4)));
typedef char char8 __attribute__((ext_vector_type(8)));
typedef char char16 __attribute__((ext_vector_type(16)));
typedef unsigned char uchar2 __attribute__((ext_vector_type(2)));
typedef unsigned char uchar3 __attribute__((ext_vector_type(3)));
typedef unsigned char uchar4 __attribute__((ext_vector_type(4)));
typedef unsigned char uchar8 __attribute__((ext_vector_type(8)));
typedef unsigned char uchar16 __attribute__((ext_vector_type(16)));
typedef short short2 __attribute__((ext_vector_type(2)));
typedef short short3 __attribute__((ext_vector_type(3)));
typedef short short4 __attribute__((ext_vector_type(4)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef unsigned short ushort2 __attribute__((ext_vector_type(2)));
typedef unsigned short ushort3 __attribute__((ext_vector_type(3)));
typedef unsigned short ushort4 __attribute__((ext_vector_type(4)));
typedef unsigned short ushort8 __attribute__((ext_vector_type(8)));
typedef unsigned short ushort16 __attribute__((ext_vector_type(16)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef int int3 __attribute__((ext_vector_type(3)));
typedef int int4 __attribute__((ext_vector_type(4)));
typedef int int8 __attribute__((ext_vector_type(8)));
typedef int int16 __attribute__((ext_vector_type(16)));
typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint3 __attribute__((ext_vector_type(3)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));
typedef unsigned int uint8 __attribute__((ext_vector_type(8)));
typedef unsigned int uint16 __attribute__((ext_vector_type(16)));
typedef long long2 __attribute__((ext_vector_type(2)));
typedef long long3 __attribute__((ext_vector_type(3)));
typedef long long4 __attribute__((ext_vector_type(4)));
typedef long long8 __attribute__((ext_vector_type(8)));
typedef long long16 __attribute__((ext_vector_type(16)));
typedef unsigned long ulong2 __attribute__((ext_vector_type(2)));
typedef unsigned long ulong3 __attribute__((ext_vector_type(3)));
typedef unsigned long ulong4 __attribute__((ext_vector_type(4)));
typedef unsigned long ulong8 __attribute__((ext_vector_type(8)));
typedef unsigned long ulong16 __attribute__((ext_vector_type(16)));
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef float float16 __attribute__((ext_vector_type(16)));
/* Memory scopes and orders (OpenCL C 2.0; used by atomic_work_item_fence
 * and work_group_barrier, which simpipe also declares for OpenCL C 1.2). */
typedef enum memory_scope {
  memory_scope_work_item = __OPENCL_MEMORY_SCOPE_WORK_ITEM,
  memory_scope_work_group = __OPENCL_MEMORY_SCOPE_WORK_GROUP,
  memory_scope_device = __OPENCL_MEMORY_SCOPE_DEVICE,
  memory_scope_all_svm_devices = __OPENCL_MEMORY_SCOPE_ALL_SVM_DEVICES,
  memory_scope_sub_group = __OPENCL_MEMORY_SCOPE_SUB_GROUP
} memory_scope;
#define memory_scope_all_devices memory_scope_all_svm_devices
typedef enum memory_order {
  memory_order_relaxed = __ATOMIC_RELAXED,
  memory_order_acquire = __ATOMIC_ACQUIRE,
  memory_order_release = __ATOMIC_RELEASE,
  memory_order_acq_rel = __ATOMIC_ACQ_REL,
  memory_order_seq_cst = __ATOMIC_SEQ_CST
} memory_order;
#define CLK_LOCAL_MEM_FENCE 0x01
#define CLK_GLOBAL_MEM_FENCE 0x02
#define CLK_IMAGE_MEM_FENCE 0x04
#define CHAR_BIT 8
#define INT_MAX 2147483647
#define INT_MIN (-2147483647-1)
#define UINT_MAX 0xffffffffU
#define FLT_MAX 0x1.fffffep127f
#define FLT_MIN 0x1.0p-126f
#define FLT_EPSILON 0x1.0p-23f
#define MAXFLOAT FLT_MAX
#define M_PI_F 3.14159274101257f
#define M_E_F 2.71828174591064f
#define M_LOG2E_F 1.44269502162933f
#define M_LN2_F 0.693147182464600f
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
#define HUGE_VALF __builtin_huge_valf()
/* Reinterpretation (as_T), as in opencl-c-base.h. */
#define as_char(x) __builtin_astype((x), char)
#define as_char2(x) __builtin_astype((x), char2)
#define as_char3(x) __builtin_astype((x), char3)
#define as_char4(x) __builtin_astype((x), char4)
#define as_char8(x) __builtin_astype((x), char8)
#define as_char16(x) __builtin_astype((x), char16)
#define as_uchar(x) __builtin_astype((x), uchar)
#define as_uchar2(x) __builtin_astype((x), uchar2)
#define as_uchar3(x) __builtin_astype((x), uchar3)
#define as_uchar4(x) __builtin_astype((x), uchar4)
#define as_uchar8(x) __builtin_astype((x), uchar8)
#define as_uchar16(x) __builtin_astype((x), uchar16)
#define as_short(x) __builtin_astype((x), short)
#define as_short2(x) __builtin_astype((x), short2)
#define as_short3(x) __builtin_astype((x), short3)
#define as_short4(x) __builtin_astype((x), short4)
#define as_short8(x) __builtin_astype((x), short8)
#define as_short16(x) __builtin_astype((x), short16)
#define as_ushort(x) __builtin_astype((x), ushort)
#define as_ushort2(x) __builtin_astype((x), ushort2)
#define as_ushort3(x) __builtin_astype((x), ushort3)
#define as_ushort4(x) __builtin_astype((x), ushort4)
#define as_ushort8(x) __builtin_astype((x), ushort8)
#define as_ushort16(x) __builtin_astype((x), ushort16)
#define as_int(x) __builtin_astype((x), int)
#define as_int2(x) __builtin_astype((x), int2)
#define as_int3(x) __builtin_astype((x), int3)
#define as_int4(x) __builtin_astype((x), int4)
#define as_int8(x) __builtin_astype((x), int8)
#define as_int16(x) __builtin_astype((x), int16)
#define as_uint(x) __builtin_astype((x), uint)
#define as_uint2(x) __builtin_astype((x), uint2)
#define as_uint3(x) __builtin_astype((x), uint3)
#define as_uint4(x) __builtin_astype((x), uint4)
#define as_uint8(x) __builtin_astype((x), uint8)
#define as_uint16(x) __builtin_astype((x), uint16)
#define as_float(x) __builtin_astype((x), float)
#define as_float2(x) __builtin_astype((x), float2)
#define as_float3(x) __builtin_astype((x), float3)
#define as_float4(x) __builtin_astype((x), float4)
#define as_float8(x) __builtin_astype((x), float8)
#define as_float16(x) __builtin_astype((x), float16)
/* Sub-groups: cl_khr_subgroups, cl_khr_subgroup_shuffle and
 * cl_khr_subgroup_shuffle_relative. clang declares their functions once
 * __opencl_subgroup_builtins is defined, as opencl-c-base.h does for OpenCL
 * C 2.0 and later; its SPIR-V backend lowers them to group instructions. */
#ifndef cl_khr_subgroups
#define cl_khr_subgroups 1
#endif
#ifndef cl_khr_subgroup_shuffle
#define cl_khr_subgroup_shuffle 1
#endif
#ifndef cl_khr_subgroup_shuffle_relative
#define cl_khr_subgroup_shuffle_relative 1
#endif
#ifndef __opencl_subgroup_builtins
#define __opencl_subgroup_builtins 1
#endif
/* ctz is an OpenCL C 2.0 built-in that clang only declares from 2.0 on. */
#if __OPENCL_C_VERSION__ < 200
#define __SIMPIPE_CTZ(T) \
  T __attribute__((overloadable, const)) ctz(T); \
  T##2 __attribute__((overloadable, const)) ctz(T##2); \
  T##3 __attribute__((overloadable, const)) ctz(T##3); \
  T##4 __attribute__((overloadable, const)) ctz(T##4); \
  T##8 __attribute__((overloadable, const)) ctz(T##8); \
  T##16 __attribute__((overloadable, const)) ctz(T##16);
__SIMPIPE_CTZ(char)
__SIMPIPE_CTZ(uchar)
__SIMPIPE_CTZ(short)
__SIMPIPE_CTZ(ushort)
__SIMPIPE_CTZ(int)
__SIMPIPE_CTZ(uint)
__SIMPIPE_CTZ(long)
__SIMPIPE_CTZ(ulong)
#undef __SIMPIPE_CTZ
#endif
/* Address-space overloads (__global, __local, __private) of the built-ins
 * that take a pointer, such as vloadn and vstoren: opencl-c-base.h defines
 * this internal feature macro when there is no generic address space. */
#if !defined(__opencl_c_generic_address_space) && !defined(__opencl_c_named_address_space_builtins)
#define __opencl_c_named_address_space_builtins 1
#endif
/* Work-group functions (OpenCL C 2.0): clang declares them once this
 * feature macro is defined, and its SPIR-V backend lowers them to group
 * instructions at work-group scope. */
#ifndef __opencl_c_work_group_collective_functions
#define __opencl_c_work_group_collective_functions 1
#endif
/* OpenCL C 2.0 fences and barriers, declared for OpenCL C 1.2 kernels. */
#if __OPENCL_C_VERSION__ < 200
void __attribute__((overloadable)) work_group_barrier(cl_mem_fence_flags);
void __attribute__((overloadable)) work_group_barrier(cl_mem_fence_flags, memory_scope);
void __attribute__((overloadable)) atomic_work_item_fence(cl_mem_fence_flags, memory_order, memory_scope);
#endif
/* Saturating conversions between integer types (convert_T_sat). clang's
 * SPIR-V backend picks OpSatConvertSToU or OpSatConvertUToS by the
 * destination's signedness alone, losing the source's, so they are defined
 * here with clamp, min or max and a plain conversion. simpipe defines
 * __SIMPIPE_INT_SAT for kernels that mention `_sat`, sparing the others the
 * time to parse these definitions. */
#ifdef __SIMPIPE_INT_SAT
#define __SIMPIPE_SAT_F(D, S, E) \
  static inline __attribute__((overloadable, always_inline)) D convert_##D##_sat(S x) { return (D)(E); }
#define __SIMPIPE_SAT_V(D, S, N, E) \
  static inline __attribute__((overloadable, always_inline)) D##N convert_##D##N##_sat(S##N x) { \
    return convert_##D##N(E); \
  }
#define __SIMPIPE_SAT_ALL(D, S, E) \
  __SIMPIPE_SAT_F(D, S, E) \
  __SIMPIPE_SAT_V(D, S, 2, E) \
  __SIMPIPE_SAT_V(D, S, 3, E) \
  __SIMPIPE_SAT_V(D, S, 4, E) \
  __SIMPIPE_SAT_V(D, S, 8, E) \
  __SIMPIPE_SAT_V(D, S, 16, E)
#define __SIMPIPE_SAT_ID(D, S) __SIMPIPE_SAT_ALL(D, S, x)
/* Declaring these names hides clang's own declarations of them, so the
 * conversions from float (lowered by the backend) are declared again. */
#define __SIMPIPE_SAT_FLOAT(D) \
  D __attribute__((overloadable, const)) convert_##D##_sat(float); \
  D##2 __attribute__((overloadable, const)) convert_##D##2_sat(float2); \
  D##3 __attribute__((overloadable, const)) convert_##D##3_sat(float3); \
  D##4 __attribute__((overloadable, const)) convert_##D##4_sat(float4); \
  D##8 __attribute__((overloadable, const)) convert_##D##8_sat(float8); \
  D##16 __attribute__((overloadable, const)) convert_##D##16_sat(float16);
__SIMPIPE_SAT_FLOAT(char)
__SIMPIPE_SAT_FLOAT(uchar)
__SIMPIPE_SAT_FLOAT(short)
__SIMPIPE_SAT_FLOAT(ushort)
__SIMPIPE_SAT_FLOAT(int)
__SIMPIPE_SAT_FLOAT(uint)
__SIMPIPE_SAT_FLOAT(long)
__SIMPIPE_SAT_FLOAT(ulong)
#define __SIMPIPE_SAT_clamp(S, LO, HI) clamp(x, (S)(LO), (S)(HI))
#define __SIMPIPE_SAT_max(S, LO, HI) max(x, (S)(LO))
#define __SIMPIPE_SAT_min(S, LO, HI) min(x, (S)(LO))
#define __SIMPIPE_SAT(F, D, S, LO, HI) __SIMPIPE_SAT_ALL(D, S, __SIMPIPE_SAT_##F(S, LO, HI))
__SIMPIPE_SAT_ID(char, char)
__SIMPIPE_SAT(min, char, uchar, 127,)
__SIMPIPE_SAT(clamp, char, short, -128, 127)
__SIMPIPE_SAT(min, char, ushort, 127,)
__SIMPIPE_SAT(clamp, char, int, -128, 127)
__SIMPIPE_SAT(min, char, uint, 127U,)
__SIMPIPE_SAT(clamp, char, long, -128L, 127L)
__SIMPIPE_SAT(min, char, ulong, 127UL,)
__SIMPIPE_SAT(max, uchar, char, 0,)
__SIMPIPE_SAT_ID(uchar, uchar)
__SIMPIPE_SAT(clamp, uchar, short, 0, 255)
__SIMPIPE_SAT(min, uchar, ushort, 255,)
__SIMPIPE_SAT(clamp, uchar, int, 0, 255)
__SIMPIPE_SAT(min, uchar, uint, 255U,)
__SIMPIPE_SAT(clamp, uchar, long, 0L, 255L)
__SIMPIPE_SAT(min, uchar, ulong, 255UL,)
__SIMPIPE_SAT_ID(short, char)
__SIMPIPE_SAT_ID(short, uchar)
__SIMPIPE_SAT_ID(short, short)
__SIMPIPE_SAT(min, short, ushort, 32767,)
__SIMPIPE_SAT(clamp, short, int, -32768, 32767)
__SIMPIPE_SAT(min, short, uint, 32767U,)
__SIMPIPE_SAT(clamp, short, long, -32768L, 32767L)
__SIMPIPE_SAT(min, short, ulong, 32767UL,)
__SIMPIPE_SAT(max, ushort, char, 0,)
__SIMPIPE_SAT_ID(ushort, uchar)
__SIMPIPE_SAT(max, ushort, short, 0,)
__SIMPIPE_SAT_ID(ushort, ushort)
__SIMPIPE_SAT(clamp, ushort, int, 0, 65535)
__SIMPIPE_SAT(min, ushort, uint, 65535U,)
__SIMPIPE_SAT(clamp, ushort, long, 0L, 65535L)
__SIMPIPE_SAT(min, ushort, ulong, 65535UL,)
__SIMPIPE_SAT_ID(int, char)
__SIMPIPE_SAT_ID(int, uchar)
__SIMPIPE_SAT_ID(int, short)
__SIMPIPE_SAT_ID(int, ushort)
__SIMPIPE_SAT_ID(int, int)
__SIMPIPE_SAT(min, int, uint, 2147483647U,)
__SIMPIPE_SAT(clamp, int, long, (-2147483647 - 1), 2147483647L)
__SIMPIPE_SAT(min, int, ulong, 2147483647UL,)
__SIMPIPE_SAT(max, uint, char, 0,)
__SIMPIPE_SAT_ID(uint, uchar)
__SIMPIPE_SAT(max, uint, short, 0,)
__SIMPIPE_SAT_ID(uint, ushort)
__SIMPIPE_SAT(max, uint, int, 0,)
__SIMPIPE_SAT_ID(uint, uint)
__SIMPIPE_SAT(clamp, uint, long, 0L, 4294967295L)
__SIMPIPE_SAT(min, uint, ulong, 4294967295UL,)
__SIMPIPE_SAT_ID(long, char)
__SIMPIPE_SAT_ID(long, uchar)
__SIMPIPE_SAT_ID(long, short)
__SIMPIPE_SAT_ID(long, ushort)
__SIMPIPE_SAT_ID(long, int)
__SIMPIPE_SAT_ID(long, uint)
__SIMPIPE_SAT_ID(long, long)
__SIMPIPE_SAT(min, long, ulong, 9223372036854775807UL,)
__SIMPIPE_SAT(max, ulong, char, 0,)
__SIMPIPE_SAT_ID(ulong, uchar)
__SIMPIPE_SAT(max, ulong, short, 0,)
__SIMPIPE_SAT_ID(ulong, ushort)
__SIMPIPE_SAT(max, ulong, int, 0,)
__SIMPIPE_SAT_ID(ulong, uint)
__SIMPIPE_SAT(max, ulong, long, 0L,)
__SIMPIPE_SAT_ID(ulong, ulong)
#undef __SIMPIPE_SAT
#undef __SIMPIPE_SAT_min
#undef __SIMPIPE_SAT_max
#undef __SIMPIPE_SAT_clamp
#undef __SIMPIPE_SAT_FLOAT
#undef __SIMPIPE_SAT_ID
#undef __SIMPIPE_SAT_ALL
#undef __SIMPIPE_SAT_V
#undef __SIMPIPE_SAT_F
#endif
#endif
