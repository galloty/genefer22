/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

static const char * const src_ocl_rns3_1 = \
"/*\n" \
"Copyright 2022, Yves Gallot\n" \
"\n" \
"genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.\n" \
"Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.\n" \
"*/\n" \
"\n" \
"#if !defined(N_SZ)	// make syntax checking happy\n" \
"#define INLINE\n" \
"typedef uint	sz_t;\n" \
"typedef uint	uint_32;\n" \
"typedef int		int_32;\n" \
"typedef long	int_64;\n" \
"typedef ulong	uint_64;\n" \
"typedef long	int_96;\n" \
"typedef uint	ZP;\n" \
"typedef uint2	ZP2;\n" \
"typedef uint4	ZP4;\n" \
"#define N_LENGTH		65540u\n" \
"#define PRM_COUNT		3\n" \
"#define P2				5u\n" \
"#define Q0				2u\n" \
"#define Q1				2u\n" \
"#define INVP1_P0		3u\n" \
"#define INVP2_P0		3u\n" \
"#define INVP2_P1		3u\n" \
"typedef struct { ZP r[PRM_COUNT]; } RNS_K;\n" \
"__constant uint2 c_pq[3] = { (uint2)(3u, 2u), (uint2)(5u, 4u), (uint2)(7u, 6u) };\n" \
"__constant uint2 c_two31[3] = { (uint2)(1u, 2u), (uint2)(1u, 2u), (uint2)(1u, 2u) };\n" \
"ZP submulmod(const ZP lhs, const ZP rhs, const ZP m, const uint_32 p, const uint_32 q) { return 0u; }\n" \
"int_32 int_96_get_i32(const int_96 x) { return 0; }\n" \
"int_96 int_96_set_i32(const int_32 x) { return 0; }\n" \
"int_64 int_96_get_i64(const int_96 x) { return 0; }\n" \
"int_96 int_96_set_i64(const int_64 x) { return 0; }\n" \
"int_96 int_96_add(const int_96 x, const int_96 y) { return 0; }\n" \
"int_96 int_96_mad(const int_64 a, const uint_32 b, const uint_32 c) { return 0; }\n" \
"int_32 int_96_divrem_32(int_96 * const x, const uint_32 ds, const uint_32 dinv, const int shift) { return 0; }\n" \
"RNS_K setK_i32(const int_32 i) { RNS_K r; return r; }\n" \
"#endif\n" \
"\n" \
"typedef int_96 big_type;\n" \
"typedef int_32 pck_type;	// PCK_FACTOR = 1\n" \
"typedef int_64 cy_type;\n" \
"\n" \
"cy_type big_to_cy(const big_type x) { return int_96_get_i64(x); }\n" \
"big_type cy_to_big(const cy_type x) { return int_96_set_i64(x); }\n" \
"\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	__global const ZP4 * const x4 = (__global const ZP4 *)x;\n" \
"	const ZP4 t = x4[0 * N_LENGTH / 4];\n" \
"	r[0] = t.s0; r[1] = t.s1; r[2] = t.s2; r[3] = t.s3;\n" \
"}\n" \
"\n" \
"INLINE void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r)\n" \
"{\n" \
"	for (size_t i = 0; i < 4; ++i) y[i].r[0] = r[i];\n" \
"}\n" \
"\n" \
"#define big_zero	int_96_zero\n" \
"#define big_add		int_96_add\n" \
"#define big_neg		int_96_neg\n" \
"#define big_mul_u32	int_96_mul_u32\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y)\n" \
"{\n" \
"	return int_96_add(x, int_96_set_i32((int_32)(y)));\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P2 < P1 < P0\n" \
"	const ZP u2 = r.r[2];\n" \
"	const ZP p1 = c_pq[1].s0;\n" \
"	const ZP u1 = submulmod(r.r[1], u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = c_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(r.r[0], u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p2 = c_pq[2].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	return int_96_mad(i01, P2, u2);\n" \
"}\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv)\n" \
"{\n" \
"	const uint_32 b = bdiv[16], b_inv = bdiv[18];\n" \
"	const int s = (int)(bdiv[17]);\n" \
"\n" \
"	return (pck_type)int_96_divrem_32(f, b, b_inv, s);\n" \
"}\n" \
"\n" \
"INLINE RNS_K encode(const pck_type r)\n" \
"{\n" \
"	return setK_i32((int_32)(r));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv)\n" \
"{\n" \
"	return encode(extract_shift(f, bdiv));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f)\n" \
"{\n" \
"	return encode((pck_type)int_96_get_i32(f));\n" \
"}\n" \
"";
