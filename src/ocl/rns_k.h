/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

static const char * const src_ocl_rns_k = \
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
"typedef uint	ZP;\n" \
"typedef uint4	ZP4;\n" \
"#define N_LENGTH		65540u\n" \
"#define PRM_COUNT		2\n" \
"__constant uint2 c_pq[3] = { (uint2)(3u, 2u), (uint2)(5u, 4u), (uint2)(7u, 6u) };\n" \
"ZP set_i32(const int_32 i, const uint_32 p) { return 0u; }\n" \
"#endif\n" \
"\n" \
"typedef struct { ZP r[PRM_COUNT]; } RNS_K;\n" \
"\n" \
"INLINE RNS_K setK_i32(const int_32 i) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = set_i32(i, c_pq[k].s0); return r; }\n" \
"\n" \
"INLINE void loadRNS_K4(RNS_K r[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	__global const ZP4 * const x4 = (__global const ZP4 *)x;\n" \
"	for (sz_t k = 0; k < PRM_COUNT; ++k)\n" \
"	{\n" \
"		const ZP4 t = x4[k * N_LENGTH / 4];\n" \
"		r[0].r[k] = t.s0; r[1].r[k] = t.s1; r[2].r[k] = t.s2; r[3].r[k] = t.s3;\n" \
"	}\n" \
"}\n" \
"\n" \
"INLINE void storeRNS_K4(__global ZP * restrict const x, const RNS_K r[4])\n" \
"{\n" \
"	__global ZP4 * const x4 = (__global ZP4 *)x;\n" \
"	for (sz_t k = 0; k < PRM_COUNT; ++k)\n" \
"	{\n" \
"		ZP4 t; t.s0 = r[0].r[k]; t.s1 = r[1].r[k]; t.s2 = r[2].r[k]; t.s3 = r[3].r[k];\n" \
"		x4[k * N_LENGTH / 4] = t;\n" \
"	}\n" \
"}\n" \
"";
