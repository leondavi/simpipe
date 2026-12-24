__kernel void k0(__global uint *o, __global const uint *in, __global uint *cnt) {
    __local uint lm[64];
    uint gid = get_global_id(0), lid = get_local_id(0);
    uint v0 = in[gid * 13 + 0];
    uint v1 = in[gid * 13 + 1];
    uint v2 = in[gid * 13 + 2];
    uint v3 = in[gid * 13 + 3];
    uint v4 = in[gid * 13 + 4];
    uint v5 = in[gid * 13 + 5];
    uint v6 = in[gid * 13 + 6];
    uint v7 = in[gid * 13 + 7];
    uint v8 = in[gid * 13 + 8];
    uint v9 = in[gid * 13 + 9];
    float f0 = as_float(in[gid * 13 + 10]);
    float f1 = as_float(in[gid * 13 + 11]);
    float f2 = as_float(in[gid * 13 + 12]);
    for (uint i = 0; i < ((2147483647u | v3) & 7u); i++) {
        v1 = (((uint)get_local_id(0) << ((uint)get_global_id(0) & 31u)) + v8);
        v0 = (uint)(ushort)v3;
        v6 = (uint)((int)v8 >> ((uint)(short)(uint)get_global_id(0) & 31u));
    }
    if (!(7u < 47u)) {
        v0 = (uint)max((char)(isunordered(f1, f2) ? v0 : (uint)get_local_id(0)), (char)(uint)get_global_id(0));
        { uint4 t = (uint4)(2147483647u, v5, (uint)convert_short_sat_rtp(0.0f), ((v0 < 79u) ? 31u : v4)) ^ (uint4)((uint)(((int)(uint)get_global_id(0) < (int)(uint)get_global_id(0))), (uint)convert_int_sat(f1), (uint)convert_short_sat_rtp(0.0f), ((uint)get_global_id(0) + v0)).wzyx; v2 = (t.x ^ t.y) + (t.z * t.w); }
        v7 = (isless((f2 * (f2 / 0.0f)), (((v5 < 25u) && ((uint)get_local_id(0) >= v0)) ? copysign(0.1f, f1) : copysign(f1, f2))) ? ((((uint)get_local_id(0) < 99u) && islessgreater(3.0f, f2)) ? (uint)convert_uint_sat(1e20f) : (31u | (uint)get_global_id(0))) : ((uint)min((short)v6, (short)(uint)get_local_id(0)) * (v5 << (v2 & 31u))));
    } else {
        { uint4 t = (uint4)(((uint)get_local_id(0) / ((v9 & 0xffu) + 1u)), (uint)convert_uchar_sat(0.0f), (v7 + (uint)get_local_id(0)), v2) - (uint4)(31u, (v5 | v0), (((uint)get_local_id(0) < v4) ? v8 : 4294967295u), (uint)get_global_id(0)).wzyx; v8 = (t.x ^ t.y) + (t.z * t.w); }
        v3 = (uint)(uchar)(uint)abs((char)(((uint)get_global_id(0) < 65u) ? (uint)get_local_id(0) : v5));
    }
    lm[lid] = v8;
    barrier(CLK_LOCAL_MEM_FENCE);
    v8 ^= lm[(lid * 3u + 32u) % 64u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (((int)(uint)convert_short_sat_rtp(1e20f) >= (int)(uint)((int)v0 / (int)((1000u & 0xffu) + 1u)))) {
        v1 = (uint)convert_int_sat_rte(((float)(uint)get_global_id(0) / (f0 - f2)));
        for (uint i = 0; i < (abs_diff((uint)get_global_id(0), v3) & 7u); i++) {
            v1 = abs_diff((v0 + v5), ((v3 <= 7u) ? 7u : (uint)get_global_id(0)));
            if (((v0 >= 4294967295u) || ((uint)get_local_id(0) < 3u))) {
                { uint4 t = (uint4)(((uint)get_local_id(0) >> ((uint)get_global_id(0) & 31u)), (1000u / (((uint)get_local_id(0) & 0xffu) + 1u)), (((uint)get_global_id(0) >= (uint)get_local_id(0)) ? v3 : v5), v3) ^ (uint4)((v7 % ((v7 & 0xffu) + 1u)), v0, (uint)(ushort)0u, (1u | (uint)get_local_id(0))).wzyx; v5 = (t.x ^ t.y) + (t.z * t.w); }
                v1 = 31u;
            } else {
                v0 = (uint)get_global_id(0);
            }
            f0 = ((!(v5 < 80u) && ((v0 < 51u) && (v9 < 63u))) ? f0 : (copysign(0.1f, f2) * 1e20f));
        }
    } else {
        v7 = ((uint)max((int)(uint)get_global_id(0), (int)v7) >> ((uint)(ushort)v2 & 31u));
        f1 = (((f2 <= f1) || ((uint)get_global_id(0) >= v5)) ? 1e20f : floor(f2));
    }
    o[gid * 13 + 0] = v0;
    o[gid * 13 + 1] = v1;
    o[gid * 13 + 2] = v2;
    o[gid * 13 + 3] = v3;
    o[gid * 13 + 4] = v4;
    o[gid * 13 + 5] = v5;
    o[gid * 13 + 6] = v6;
    o[gid * 13 + 7] = v7;
    o[gid * 13 + 8] = v8;
    o[gid * 13 + 9] = v9;
    o[gid * 13 + 10] = as_uint(f0);
    o[gid * 13 + 11] = as_uint(f1);
    o[gid * 13 + 12] = as_uint(f2);
}
