/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

static const char * const src_ocl_carry = \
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
"typedef uint	ZP;\n" \
"typedef uint4	ZP4;\n" \
"#define N_SZ			65536u\n" \
"#define N_LENGTH		655440u\n" \
"#define PRM_COUNT		3\n" \
"#define CARRY_LENGTH	4u\n" \
"#define CARRY_WG_SZ		256u\n" \
"typedef struct { ZP r[PRM_COUNT]; } RNS_K;\n" \
"typedef long big_type;\n" \
"typedef int pck_type;\n" \
"big_type big_zero() { return (big_type)(0); }\n" \
"big_type big_add(const big_type x, const big_type y) { return (big_type)(0); }\n" \
"big_type big_neg(const big_type x) { return (big_type)(0); }\n" \
"big_type big_mul_u32(const big_type x, const uint_32 y) { return (big_type)(0); }\n" \
"big_type big_add_pck(const big_type x, const pck_type y) { return (big_type)(0); }\n" \
"big_type getK_i(const RNS_K r) { return (big_type)(0); }\n" \
"pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv) { return (pck_type)(0); }\n" \
"RNS_K encode(const pck_type t) { RNS_K r; return r; }\n" \
"RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv) { RNS_K r; return r; }\n" \
"RNS_K extract_encode_last(const big_type f) { RNS_K r; return r; }\n" \
"void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x) {}\n" \
"void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r) {}\n" \
"#endif\n" \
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
"\n" \
"INLINE void carry_1(__global const ZP * restrict const z, __local big_type * const cl, pck_type * const r,\n" \
"	__global const uint_32 * restrict const bdiv, const sz_t lid, const bool dup, const uint_32 a)\n" \
"{\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	RNS_K y[4]; loadRNS_K4(y, z);\n" \
"\n" \
"	big_type f = big_zero();\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH; ++j)\n" \
"	{\n" \
"		big_type l = getK_i(y[j]);\n" \
"		if (dup) l = big_add(l, l);\n" \
"		if (a != 1) l = big_mul_u32(l, a);\n" \
"		f = big_add(f, l);\n" \
"		r[j] = extract_shift(&f, bdiv);\n" \
"	}\n" \
"\n" \
"	cl[lid] = f;\n" \
"}\n" \
"\n" \
"INLINE void carry_2(__global ZP * restrict const z, const __local big_type * const cl, const pck_type * const r,\n" \
"	__global const uint_32 * restrict const bdiv, const sz_t lid)\n" \
"{\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	RNS_K y[4];\n" \
"\n" \
"	big_type f = (lid != 0) ? cl[lid - 1] : big_zero();\n" \
"	for (size_t j = 0; j < 2; ++j)\n" \
"	{\n" \
"		// j = 0: |f| < 2 * N * (B - 1) + (B - 1) < B^2, j = 1: |f| < B + (B - 1), j = 2: |f| <= 1\n" \
"		f = big_add_pck(f, r[j]);\n" \
"		y[j] = extract_encode(&f, bdiv);\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, r[2]);\n" \
"	y[2] = extract_encode_last(f);\n" \
"\n" \
"	for (size_t j = 3; j < CARRY_LENGTH; ++j) y[j] = encode(r[j]);\n" \
"\n" \
"	if (lid == 0) copy_pck_to_RNS_K4(y, r);\n" \
"\n" \
"	storeRNS_K4(z, y);\n" \
"}\n" \
"\n" \
"// size of cl is CARRY_WG_SZ * PRM_COUNT * 4 bytes. TODO: max size is LN + LBASE\n" \
"#define DECLARE_VAR_CARRY() \\\n" \
"	const sz_t id = (sz_t)get_global_id(0), lid = id % CARRY_WG_SZ; \\\n" \
"	__global ZP * restrict const z = &zg[CARRY_LENGTH * id]; \\\n" \
"	__local big_type cl[CARRY_WG_SZ]; \\\n" \
"	pck_type r[CARRY_LENGTH];\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void carry(__global ZP * restrict const zg, __global big_type * restrict const carry,\n" \
"	__global const uint_32 * restrict const bdiv)\n" \
"{\n" \
"	DECLARE_VAR_CARRY();\n" \
"\n" \
"	carry_1(z, cl, r, bdiv, lid, false, 1);\n" \
"\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	carry_2(z, cl, r, bdiv, lid);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void carry_dup(__global ZP * restrict const zg, __global big_type * restrict const carry,\n" \
"	__global const uint_32 * restrict const bdiv)\n" \
"{\n" \
"	DECLARE_VAR_CARRY();\n" \
"\n" \
"	carry_1(z, cl, r, bdiv, lid, true, 1);\n" \
"\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	carry_2(z, cl, r, bdiv, lid);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void carry_complete(__global ZP * restrict const zg, __global const big_type * restrict const carry,\n" \
"	__global const uint_32 * restrict const bdiv)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const z = &zg[CARRY_LENGTH * CARRY_WG_SZ * id];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	pck_type r[4]; loadRNS_K_pck4(r, z);\n" \
"	RNS_K y[4];\n" \
"\n" \
"	big_type f = carry[((id == 0) ? (N_SZ / CARRY_LENGTH / CARRY_WG_SZ) : id) - 1];\n" \
"	if (id == 0) f = big_neg(f);\n" \
"	for (sz_t j = 0; j < 2; ++j)\n" \
"	{\n" \
"		f = big_add_pck(f, r[j]);\n" \
"		y[j] = extract_encode(&f, bdiv);\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, r[2]);\n" \
"	y[2] = extract_encode_last(f);\n" \
"\n" \
"	for (size_t j = 3; j < CARRY_LENGTH; ++j) y[j] = encode(r[j]);\n" \
"\n" \
"	storeRNS_K4(z, y);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void mul_scalar(__global ZP * restrict const zg, __global big_type * restrict const carry,\n" \
"	__global const uint_32 * restrict const bdiv, const uint_32 a)\n" \
"{\n" \
"	DECLARE_VAR_CARRY();\n" \
"\n" \
"	carry_1(z, cl, r, bdiv, lid, false, a);\n" \
"\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	carry_2(z, cl, r, bdiv, lid);\n" \
"}\n" \
"\n" \
"// --- misc ---\n" \
"\n" \
"__kernel\n" \
"void set(__global ZP4 * restrict const zg, const uint_32 a)\n" \
"{\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);\n" \
"	__global ZP4 * restrict const z = &zg[(0 * PRM_COUNT + lid) * N_LENGTH / 4];\n" \
"\n" \
"	const uint_32 u = (id == 0) ? a : 0;\n" \
"	z[id] = (ZP4)(u, 0, 0, 0);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void copy(__global ZP4 * restrict const zg, const uint_32 reg_y, const uint_32 reg_x)\n" \
"{\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);\n" \
"	__global ZP4 * restrict const zy = &zg[(reg_y * PRM_COUNT + lid) * N_LENGTH / 4];\n" \
"	__global const ZP4 * restrict const zx = &zg[(reg_x * PRM_COUNT + lid) * N_LENGTH / 4];\n" \
"\n" \
"	zy[id] = zx[id];\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void copyp(__global const ZP4 * restrict const zg, __global ZP4 * restrict const zpg, const uint_32 reg)\n" \
"{\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);\n" \
"	__global const ZP4 * restrict const z = &zg[(reg * PRM_COUNT + lid) * N_LENGTH / 4];\n" \
"	__global ZP4 * restrict const zp = &zpg[lid * N_LENGTH / 4];\n" \
"\n" \
"	zp[id] = z[id];\n" \
"}\n" \
"\n" \
"// __kernel\n" \
"// void latency(__global ZP * restrict const z)\n" \
"// {\n" \
"// 	const sz_t id = (sz_t)get_global_id(0);\n" \
"\n" \
"// 	uint t[4]; const sz_t size = 4;\n" \
"// 	for (sz_t j = 0; j < size; ++j) t[j] = z[id + j];\n" \
"// 	const ZP c = z[id + size + 1];\n" \
"// 	for (uint i = 0; i < (1u << 28) / size; ++i)\n" \
"// 	{\n" \
"// 		for (sz_t j = 0; j < size; ++j) t[j] = t[j] * t[j] + c;\n" \
"// 	}\n" \
"// 	for (sz_t j = 0; j < size; ++j) z[id + j] = t[j];\n" \
"// }\n" \
"";
