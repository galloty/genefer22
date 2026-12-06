/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

static const char * const src_ocl_kernel = \
"/*\n" \
"Copyright 2022, Yves Gallot\n" \
"\n" \
"genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.\n" \
"Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.\n" \
"*/\n" \
"\n" \
"#if __OPENCL_VERSION__ >= 120\n" \
"	#define INLINE	static inline\n" \
"#else\n" \
"	#define INLINE\n" \
"#endif\n" \
"\n" \
"#if defined(__NV_CL_C_VERSION)\n" \
"	#define PTX_ASM	1\n" \
"#endif\n" \
"\n" \
"#if !defined(N_SZ)\n" \
"#define LN_SZ			10\n" \
"#define N_SZ			1024u\n" \
"#define PRM_COUNT		4\n" \
"#define PCK_FACTOR		2\n" \
"#define P0				4194304001u\n" \
"#define Q0				100663297u\n" \
"#define RSQ0			232465106u\n" \
"#define P1				4076863489u\n" \
"#define Q1				218103809u\n" \
"#define RSQ1			3444438393u\n" \
"#define P2				3942645761u\n" \
"#define Q2				352321537u\n" \
"#define RSQ2			3810498414u\n" \
"#define P3				3892314113u\n" \
"#define Q3				402653185u\n" \
"#define RSQ3			1703176688u\n" \
"#define P4				3489660929u\n" \
"#define Q4				805306369u\n" \
"#define RSQ4			1961643719u\n" \
"#define P5				3238002689u\n" \
"#define Q5				1056964609u\n" \
"#define RSQ5			1601137523u\n" \
"#define P6				3221225473u\n" \
"#define Q6				1073741825u\n" \
"#define RSQ6			1789569709u\n" \
"#define P7				2885681153u\n" \
"#define Q7				1409286145u\n" \
"#define RSQ7			1727663083u\n" \
"#define P8				2868903937u\n" \
"#define Q8				1426063361u\n" \
"#define RSQ8			2445254707u\n" \
"#define P9				2717908993u\n" \
"#define Q9				1577058305u\n" \
"#define RSQ9			2541023286u\n" \
"#define P10				2634022913u\n" \
"#define Q10				1660944385u\n" \
"#define RSQ10			2593308780u\n" \
"#define P11				2533359617u\n" \
"#define Q11				1761607681u\n" \
"#define RSQ11			2298256381u\n" \
"#define P12				2483027969u\n" \
"#define Q12				1811939329u\n" \
"#define RSQ12			288386743u\n" \
"#define P13				2281701377u\n" \
"#define Q13				2013265921u\n" \
"#define RSQ13			773725730u\n" \
"#define CNORM			const uint c_norm[4] = { 3670016001u, 3567255553u, 3449815041u, 3405774849u };\n" \
"#define CTWO31			const uint c_two31[4] = { 116232553u, 3760650941u, 1905249207u, 851588344u };\n" \
"#define CBASE			const uint c_base[4] = { 3174786139u, 3997810352u, 1461973742u, 212897086u };\n" \
"#define INVP1_P0		1797558821u\n" \
"#define INVP2_P0		3075822917u\n" \
"#define INVP2_P1		4076863457u\n" \
"#define INVP3_P0		3262236431u\n" \
"#define INVP3_P1		2223743698u\n" \
"#define INVP3_P2		2628430422u\n" \
"#define P4567_LO		6339942388265385985ul\n" \
"#define P4567_HI		5693904534452617219ul\n" \
"#define CARRY_LENGTH	4u\n" \
"#define CARRY_WG_SZ		256u\n" \
"#define Z_OFFSET		10240u\n" \
"#define REG0			2\n" \
"#define REG_XP			1\n" \
"#define BLK16			8\n" \
"#define BLK32			8\n" \
"#define BLK64			8\n" \
"#define BLK128			4\n" \
"#define BLK256			2\n" \
"#define BLK512			1\n" \
"#define BLK1024 		1\n" \
"#define BLK2048 		1\n" \
"#define CHUNK64 		8\n" \
"#define CHUNK512		4\n" \
"#endif\n" \
"\n" \
"typedef uint	sz_t;\n" \
"typedef uint	uint_32;\n" \
"typedef int		int_32;\n" \
"typedef ulong	uint_64;\n" \
"typedef long	int_64;\n" \
"typedef uint2	uint2_32;\n" \
"typedef uint4	uint4_32;\n" \
"\n" \
"// --- modular arithmetic\n" \
"\n" \
"typedef uint_32		ZP;\n" \
"typedef uint2_32	ZP2;\n" \
"typedef uint4_32	ZP4;\n" \
"\n" \
"#define	PQ0		(ZP2)(P0, Q0)\n" \
"#define	PQ1		(ZP2)(P1, Q1)\n" \
"#define	PQ2		(ZP2)(P2, Q2)\n" \
"#define	PQ3		(ZP2)(P3, Q3)\n" \
"#define	PQ4		(ZP2)(P4, Q4)\n" \
"#define	PQ5		(ZP2)(P5, Q5)\n" \
"#define	PQ6		(ZP2)(P6, Q6)\n" \
"#define	PQ7		(ZP2)(P7, Q7)\n" \
"#define	PQ8		(ZP2)(P8, Q8)\n" \
"#define	PQ9		(ZP2)(P9, Q9)\n" \
"#define	PQ10	(ZP2)(P10, Q10)\n" \
"#define	PQ11	(ZP2)(P11, Q11)\n" \
"#define	PQ12	(ZP2)(P12, Q12)\n" \
"#define	PQ13	(ZP2)(P13, Q13)\n" \
"\n" \
"__constant ZP2 g_pq[14] = { PQ0, PQ1, PQ2, PQ3, PQ4, PQ5, PQ6, PQ7, PQ8, PQ9, PQ10, PQ11, PQ12, PQ13 };\n" \
"__constant ZP g_rsq[14] = { RSQ0, RSQ1, RSQ2, RSQ3, RSQ4, RSQ5, RSQ6, RSQ7, RSQ8, RSQ9, RSQ10, RSQ11, RSQ12, RSQ13 };\n" \
"\n" \
"INLINE ZP addmod(const ZP lhs, const ZP rhs, const ZP p)\n" \
"{\n" \
"	return lhs + rhs - ((lhs >= p - rhs) ? p : 0);\n" \
"}\n" \
"\n" \
"INLINE ZP submod(const ZP lhs, const ZP rhs, const ZP p)\n" \
"{\n" \
"	return lhs - rhs + ((lhs < rhs) ? p : 0);\n" \
"}\n" \
"\n" \
"// Montgomery multiplication by a constant: 1 mul + 2 mul_hi\n" \
"INLINE ZP mulmod_const(const ZP lhs, const ZP rhs, const ZP rhs_q, const uint_32 p)\n" \
"{\n" \
"	return submod(mul_hi(lhs, rhs), mul_hi(lhs * rhs_q, p), p);\n" \
"}\n" \
"\n" \
"// Montgomery multiplication: 2 mul + 2 mul_hi\n" \
"INLINE ZP mulmod(const ZP lhs, const ZP rhs, const uint2_32 pq)\n" \
"{\n" \
"	const uint_64 t = lhs * (uint_64)(rhs);\n" \
"	const uint_32 lo = (uint_32)(t), hi = (uint_32)(t >> 32);\n" \
"	return submod(hi, mul_hi(lo * pq.s1, pq.s0), pq.s0);\n" \
"}\n" \
"\n" \
"INLINE ZP submulmod(const ZP lhs, const ZP rhs, const ZP m, const uint_32 p, const uint_32 q)\n" \
"{\n" \
"	return mulmod_const(submod(lhs, rhs, p), m, m * q, p);\n" \
"}\n" \
"\n" \
"INLINE uint_32 set_i32(const int_32 i, const uint_32 p) { return (uint_32)(i) + ((i < 0) ? p : 0); }\n" \
"\n" \
"// --- v2\n" \
"\n" \
"INLINE ZP2 addmod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p)\n" \
"{\n" \
"	return (ZP2)(addmod(lhs.s0, rhs.s0, p), addmod(lhs.s1, rhs.s1, p));\n" \
"}\n" \
"\n" \
"INLINE ZP2 submod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p)\n" \
"{\n" \
"	return (ZP2)(submod(lhs.s0, rhs.s0, p), submod(lhs.s1, rhs.s1, p));\n" \
"}\n" \
"\n" \
"INLINE ZP2 mulmod_const2(const ZP2 lhs, const ZP2 rhs, const ZP2 rhs_q, const uint_32 p)\n" \
"{\n" \
"	return (ZP2)(mulmod_const(lhs.s0, rhs.s0, rhs_q.s0, p), mulmod_const(lhs.s1, rhs.s1, rhs_q.s1, p));\n" \
"}\n" \
"\n" \
"INLINE ZP2 mulmod2(const ZP2 lhs, const ZP2 rhs, const uint2_32 pq)\n" \
"{\n" \
"	return (uint2_32)(mulmod(lhs.s0, rhs.s0, pq), mulmod(lhs.s1, rhs.s1, pq));\n" \
"}\n" \
"\n" \
"// --- v4\n" \
"\n" \
"INLINE ZP4 addmod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p)\n" \
"{\n" \
"	return (ZP4)(addmod2(lhs.s01, rhs.s01, p), addmod2(lhs.s23, rhs.s23, p));\n" \
"}\n" \
"\n" \
"INLINE ZP4 submod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p)\n" \
"{\n" \
"	return (ZP4)(submod2(lhs.s01, rhs.s01, p), submod2(lhs.s23, rhs.s23, p));\n" \
"}\n" \
"\n" \
"INLINE ZP4 mulmod_const4(const ZP4 lhs, const ZP4 rhs, const ZP4 rhs_q, const uint_32 p)\n" \
"{\n" \
"	return (ZP4)(mulmod_const2(lhs.s01, rhs.s01, rhs_q.s01, p), mulmod_const2(lhs.s23, rhs.s23, rhs_q.s23, p));\n" \
"}\n" \
"\n" \
"INLINE ZP4 mulmod4(const ZP4 lhs, const ZP4 rhs, const uint2_32 pq)\n" \
"{\n" \
"	return (ZP4)(mulmod2(lhs.s01, rhs.s01, pq), mulmod2(lhs.s23, rhs.s23, pq));\n" \
"}\n" \
"\n" \
"// --- RNS\n" \
"\n" \
"typedef struct { ZP r[PRM_COUNT]; } RNS_K;\n" \
"\n" \
"INLINE RNS_K setK_u32(const uint_32 u) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = u; return r; }\n" \
"INLINE RNS_K setK_i32(const int_32 i) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = set_i32(i, g_pq[k].s0); return r; }\n" \
"\n" \
"INLINE RNS_K addmodK(const RNS_K lhs, const RNS_K rhs)\n" \
"{\n" \
"	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = addmod(lhs.r[k], rhs.r[k], g_pq[k].s0); return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K submodK(const RNS_K lhs, const RNS_K rhs)\n" \
"{\n" \
"	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = submod(lhs.r[k], rhs.r[k], g_pq[k].s0); return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K mulmodK(const RNS_K lhs, const RNS_K rhs)\n" \
"{\n" \
"	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = mulmod(lhs.r[k], rhs.r[k], g_pq[k]); return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K NORM_K() { CNORM; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_norm[k]; return r; }\n" \
"INLINE RNS_K BASE_K() { CBASE; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_base[k]; return r; }\n" \
"INLINE RNS_K TWO31_K() { CTWO31; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_two31[k]; return r; }\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"typedef struct { int_32 r; } pck_type;\n" \
"#else\n" \
"typedef struct { int_64 r[PCK_FACTOR / 2]; } pck_type;\n" \
"#endif\n" \
"\n" \
"// --- I/O ---\n" \
"\n" \
"INLINE void loadg(const sz_t n, ZP * const xl, __global const ZP * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = x[l * s]; }\n" \
"INLINE void storeg(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP * const xl) { for (sz_t l = 0; l < n; ++l) x[l * s] = xl[l]; }\n" \
"\n" \
"INLINE void loadg4(const sz_t n, ZP4 * const xl, __global const ZP * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = ((__global const ZP4 *)x)[l * s]; }\n" \
"INLINE void storeg4(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) ((__global ZP4 *)x)[l * s] = xl[l]; }\n" \
"\n" \
"// INLINE void loadg4(const sz_t n, ZP4 * const xl, __global const ZP * restrict const x, const sz_t s)\n" \
"// {\n" \
"// 	for (sz_t l = 0; l < n; ++l) { ZP4 r; r.s0 = x[4 * l * s + 0]; r.s1 = x[4 * l * s + 1]; r.s2 = x[4 * l * s + 2]; r.s3 = x[4 * l * s + 3]; xl[l] = r; }\n" \
"// }\n" \
"// INLINE void storeg4(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP4 * const xl)\n" \
"// {\n" \
"// 	for (sz_t l = 0; l < n; ++l) { const ZP4 r = xl[l]; x[4 * l * s + 0] = r.s0; x[4 * l * s + 1] = r.s1; x[4 * l * s + 2] = r.s2; x[4 * l * s + 3] = r.s3; }\n" \
"// }\n" \
"\n" \
"// #define LOADG(m)	ZP xl[8]; loadg(8, xl, x, m);\n" \
"// #define LOAD4G(m)	ZP4 xl[2]; loadg4(2, xl, x, m);\n" \
"\n" \
"\n" \
"\n" \
"INLINE void loadg44(const sz_t n, ZP4 * const xl, __global const ZP4 * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = x[l * s]; }\n" \
"INLINE void storeg44(const sz_t n, __global ZP4 * restrict const x, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) x[l * s] = xl[l]; }\n" \
"\n" \
"INLINE void loadl(const sz_t n, ZP * const xl, __local const ZP * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = X[l * s]; }\n" \
"INLINE void storel(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP * const xl) { for (sz_t l = 0; l < n; ++l) X[l * s] = xl[l]; }\n" \
"\n" \
"// INLINE void loadl4(const sz_t n, ZP4 * const xl, __local const ZP * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = ((__local const ZP4 *)X)[l * s]; }\n" \
"// INLINE void storel4(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) ((__local ZP4 *)X)[l * s] = xl[l]; }\n" \
"\n" \
"INLINE void loadl4(const sz_t n, ZP4 * const xl, __local const ZP * restrict const X, const sz_t s)\n" \
"{\n" \
"	for (sz_t l = 0; l < n; ++l) { ZP4 r; r.s0 = X[4 * l * s + 0]; r.s1 = X[4 * l * s + 1]; r.s2 = X[4 * l * s + 2]; r.s3 = X[4 * l * s + 3]; xl[l] = r; }\n" \
"}\n" \
"\n" \
"INLINE void storel4(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP4 * const xl)\n" \
"{\n" \
"	for (sz_t l = 0; l < n; ++l) { const ZP4 r = xl[l]; X[4 * l * s + 0] = r.s0; X[4 * l * s + 1] = r.s1; X[4 * l * s + 2] = r.s2; X[4 * l * s + 3] = r.s3; }\n" \
"}\n" \
"\n" \
"INLINE void loadl44(const sz_t n, ZP4 * const xl, __local const ZP4 * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = X[l * s]; }\n" \
"INLINE void storel44(const sz_t n, __local ZP4 * restrict const X, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) X[l * s] = xl[l]; }\n" \
"\n" \
"INLINE ZP load1g(__global const ZP * restrict const x, const sz_t j) { return x[j]; }\n" \
"INLINE ZP2 load2g(__global const ZP * restrict const x, const sz_t j) { return ((__global const ZP2 *)x)[j]; }\n" \
"INLINE ZP4 load4g(__global const ZP * restrict const x, const sz_t j) { return ((__global const ZP4 *)x)[j]; }\n" \
"\n" \
"INLINE RNS_K loadRNS_K(__global const ZP * restrict const x) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = x[k * Z_OFFSET]; return r; }\n" \
"INLINE void storeRNS_K(__global ZP * restrict const x, const RNS_K r) { for (sz_t k = 0; k < PRM_COUNT; ++k) x[k * Z_OFFSET] = r.r[k]; }\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r) { x[0 * Z_OFFSET] = r.r; }\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	const ZP4 x4 = load4g(x, 0 * Z_OFFSET / 4);\n" \
"	y[0].r = x4.s0; y[1].r = x4.s1; y[2].r = x4.s2; y[3].r = x4.s3;\n" \
"}\n" \
"\n" \
"#else\n" \
"\n" \
"INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r)\n" \
"{\n" \
"	for (sz_t l = 0; l < PCK_FACTOR / 2; ++l)\n" \
"	{\n" \
"		x[(2 * l + 0) * Z_OFFSET] = (ZP)(r.r[l]);\n" \
"		x[(2 * l + 1) * Z_OFFSET] = (ZP)(r.r[l] >> 32);\n" \
"	}\n" \
"}\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	ZP4 x4[PCK_FACTOR]; for (sz_t l = 0; l < PCK_FACTOR; ++l) x4[l] = load4g(x, l * Z_OFFSET / 4);\n" \
"	for (sz_t l = 0; l < PCK_FACTOR / 2; ++l)\n" \
"	{\n" \
"		y[0].r[l] = x4[2 * l + 0].s0 | ((int_64)(x4[2 * l + 1].s0) << 32);\n" \
"		y[1].r[l] = x4[2 * l + 0].s1 | ((int_64)(x4[2 * l + 1].s1) << 32);\n" \
"		y[2].r[l] = x4[2 * l + 0].s2 | ((int_64)(x4[2 * l + 1].s2) << 32);\n" \
"		y[3].r[l] = x4[2 * l + 0].s3 | ((int_64)(x4[2 * l + 1].s3) << 32);\n" \
"	}\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"// --- transform/macro ---\n" \
"\n" \
"#define FWD2(x0, x1, w) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod(x1, w, pq); \\\n" \
"	x1 = submod(x0, t, pq.s0); x0 = addmod(x0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define FWD2v4(x0, x1, w) \\\n" \
"{ \\\n" \
"	const ZP4 t = mulmod4(x1, w, pq); \\\n" \
"	x1 = submod4(x0, t, pq.s0); x0 = addmod4(x0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define FWD2_CONST(x0, x1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod_const(x1, w, w_q, pq.s0); \\\n" \
"	x1 = submod(x0, t, pq.s0); x0 = addmod(x0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define FWD2_CONSTv4(x0, x1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP4 t = mulmod_const4(x1, w, w_q, pq.s0); \\\n" \
"	x1 = submod4(x0, t, pq.s0); x0 = addmod4(x0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define BCK2(x0, x1, w_i) \\\n" \
"{ \\\n" \
"	const ZP t = submod(x0, x1, pq.s0); x0 = addmod(x0, x1, pq.s0); \\\n" \
"	x1 = mulmod(t, w_i, pq); \\\n" \
"}\n" \
"\n" \
"#define BCK2v4(x0, x1, w_i) \\\n" \
"{ \\\n" \
"	const ZP4 t = submod4(x0, x1, pq.s0); x0 = addmod4(x0, x1, pq.s0); \\\n" \
"	x1 = mulmod4(t, w_i, pq); \\\n" \
"}\n" \
"\n" \
"#define BCK2_CONST(x0, x1, w_i, w_i_q) \\\n" \
"{ \\\n" \
"	const ZP t = submod(x0, x1, pq.s0); x0 = addmod(x0, x1, pq.s0); \\\n" \
"	x1 = mulmod_const(t, w_i, w_i_q, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define BCK2_CONSTv4(x0, x1, w_i, w_i_q) \\\n" \
"{ \\\n" \
"	const ZP4 t = submod4(x0, x1, pq.s0); x0 = addmod4(x0, x1, pq.s0); \\\n" \
"	x1 = mulmod_const4(t, w_i, w_i_q, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define SQR2(x0, x1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod_const(mulmod(x1, x1, pq), w, w_q, pq.s0); \\\n" \
"	x1 = mulmod(addmod(x0, x0, pq.s0), x1, pq); \\\n" \
"	x0 = addmod(mulmod(x0, x0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define SQR2N(x0, x1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod_const(mulmod(x1, x1, pq), w, w_q, pq.s0); \\\n" \
"	x1 = mulmod(addmod(x0, x0, pq.s0), x1, pq); \\\n" \
"	x0 = submod(mulmod(x0, x0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define MUL2(x0, x1, xp0, xp1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod_const(mulmod(x1, xp1, pq), w, w_q, pq.s0); \\\n" \
"	x1 = addmod(mulmod(x0, xp1, pq), mulmod(xp0, x1, pq), pq.s0); \\\n" \
"	x0 = addmod(mulmod(x0, xp0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define MUL2N(x0, x1, xp0, xp1, w, w_q) \\\n" \
"{ \\\n" \
"	const ZP t = mulmod_const(mulmod(x1, xp1, pq), w, w_q, pq.s0); \\\n" \
"	x1 = addmod(mulmod(x0, xp1, pq), mulmod(xp0, x1, pq), pq.s0); \\\n" \
"	x0 = submod(mulmod(x0, xp0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"// --- transform/inline ---\n" \
"\n" \
"INLINE void _forward8(const ZP2 pq, ZP x[8], const ZP w1, const ZP2 w2, const ZP4 w4)\n" \
"{\n" \
"	const ZP w1_q = w1 * pq.s1;\n" \
"	FWD2_CONST(x[0], x[4], w1, w1_q); FWD2_CONST(x[1], x[5], w1, w1_q);\n" \
"	FWD2_CONST(x[2], x[6], w1, w1_q); FWD2_CONST(x[3], x[7], w1, w1_q);\n" \
"	const ZP w20_q = w2.s0 * pq.s1;\n" \
"	FWD2_CONST(x[0], x[2], w2.s0, w20_q); FWD2_CONST(x[1], x[3], w2.s0, w20_q);\n" \
"	const ZP w21_q = w2.s1 * pq.s1;\n" \
"	FWD2_CONST(x[4], x[6], w2.s1, w21_q); FWD2_CONST(x[5], x[7], w2.s1, w21_q);\n" \
"	FWD2(x[0], x[1], w4.s0); FWD2(x[2], x[3], w4.s1);\n" \
"	FWD2(x[4], x[5], w4.s2); FWD2(x[6], x[7], w4.s3);\n" \
"}\n" \
"\n" \
"INLINE void _forward8v4(const ZP2 pq, ZP4 x[8], const ZP w1, const ZP2 w2, const ZP4 w4)\n" \
"{\n" \
"	const ZP w1_q = w1 * pq.s1;\n" \
"	FWD2_CONSTv4(x[0], x[4], w1, w1_q); FWD2_CONSTv4(x[1], x[5], w1, w1_q);\n" \
"	FWD2_CONSTv4(x[2], x[6], w1, w1_q); FWD2_CONSTv4(x[3], x[7], w1, w1_q);\n" \
"	const ZP w20_q = w2.s0 * pq.s1;\n" \
"	FWD2_CONSTv4(x[0], x[2], w2.s0, w20_q); FWD2_CONSTv4(x[1], x[3], w2.s0, w20_q);\n" \
"	const ZP w21_q = w2.s1 * pq.s1;\n" \
"	FWD2_CONSTv4(x[4], x[6], w2.s1, w21_q); FWD2_CONSTv4(x[5], x[7], w2.s1, w21_q);\n" \
"	FWD2v4(x[0], x[1], w4.s0); FWD2v4(x[2], x[3], w4.s1);\n" \
"	FWD2v4(x[4], x[5], w4.s2); FWD2v4(x[6], x[7], w4.s3);\n" \
"}\n" \
"\n" \
"INLINE void _backward8(const ZP2 pq, ZP x[8], const ZP w1_i, const ZP2 w2_i, const ZP4 w4_i)\n" \
"{\n" \
"	BCK2(x[0], x[1], w4_i.s0); BCK2(x[2], x[3], w4_i.s1);\n" \
"	BCK2(x[4], x[5], w4_i.s2); BCK2(x[6], x[7], w4_i.s3);\n" \
"	const ZP w20_i_q = w2_i.s0 * pq.s1;\n" \
"	BCK2_CONST(x[0], x[2], w2_i.s0, w20_i_q); BCK2_CONST(x[1], x[3], w2_i.s0, w20_i_q);\n" \
"	const ZP w21_i_q = w2_i.s1 * pq.s1;\n" \
"	BCK2_CONST(x[4], x[6], w2_i.s1, w21_i_q); BCK2_CONST(x[5], x[7], w2_i.s1, w21_i_q);\n" \
"	const ZP w1_i_q = w1_i * pq.s1;\n" \
"	BCK2_CONST(x[0], x[4], w1_i, w1_i_q); BCK2_CONST(x[1], x[5], w1_i, w1_i_q);\n" \
"	BCK2_CONST(x[2], x[6], w1_i, w1_i_q); BCK2_CONST(x[3], x[7], w1_i, w1_i_q);\n" \
"}\n" \
"\n" \
"INLINE void _backward8v4(const ZP2 pq, ZP4 x[8], const ZP w1_i, const ZP2 w2_i, const ZP4 w4_i)\n" \
"{\n" \
"	BCK2v4(x[0], x[1], w4_i.s0); BCK2v4(x[2], x[3], w4_i.s1);\n" \
"	BCK2v4(x[4], x[5], w4_i.s2); BCK2v4(x[6], x[7], w4_i.s3);\n" \
"	const ZP w20_i_q = w2_i.s0 * pq.s1;\n" \
"	BCK2_CONSTv4(x[0], x[2], w2_i.s0, w20_i_q); BCK2_CONSTv4(x[1], x[3], w2_i.s0, w20_i_q);\n" \
"	const ZP w21_i_q = w2_i.s1 * pq.s1;\n" \
"	BCK2_CONSTv4(x[4], x[6], w2_i.s1, w21_i_q); BCK2_CONSTv4(x[5], x[7], w2_i.s1, w21_i_q);\n" \
"	const ZP w1_i_q = w1_i * pq.s1;\n" \
"	BCK2_CONSTv4(x[0], x[4], w1_i, w1_i_q); BCK2_CONSTv4(x[1], x[5], w1_i, w1_i_q);\n" \
"	BCK2_CONSTv4(x[2], x[6], w1_i, w1_i_q); BCK2_CONSTv4(x[3], x[7], w1_i, w1_i_q);\n" \
"}\n" \
"\n" \
"INLINE void _forward8_0(const ZP2 pq, ZP x[8], const ZP w1, const ZP2 w2, const ZP4 w4, const ZP rsq)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) x[i] = mulmod(x[i], rsq, pq);\n" \
"	_forward8(pq, x, w1, w2, w4);\n" \
"}\n" \
"\n" \
"INLINE void _forward8_0v4(const ZP2 pq, ZP4 x[8], const ZP w1, const ZP2 w2, const ZP4 w4, const ZP rsq)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) x[i] = mulmod4(x[i], rsq, pq);\n" \
"	_forward8v4(pq, x, w1, w2, w4);\n" \
"}\n" \
"\n" \
"INLINE void _square2x4(const ZP2 pq, ZP4 x[2], const ZP2 w2, const ZP2 w2_q)\n" \
"{\n" \
"	SQR2(x[0].s0, x[0].s1, w2.s0, w2_q.s0); SQR2N(x[0].s2, x[0].s3, w2.s0, w2_q.s0);\n" \
"	SQR2(x[1].s0, x[1].s1, w2.s1, w2_q.s1); SQR2N(x[1].s2, x[1].s3, w2.s1, w2_q.s1);\n" \
"}\n" \
"\n" \
"INLINE void _square4x2(const ZP2 pq, ZP4 x[2], const ZP2 w2, const ZP2 w2_i)\n" \
"{\n" \
"	const ZP2 w2_q = w2 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);\n" \
"	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);\n" \
"	_square2x4(pq, x, w2, w2_q);\n" \
"	const ZP2 w2_i_q = w2_i * pq.s1;\n" \
"	BCK2_CONST(x[0].s0, x[0].s2, w2_i.s0, w2_i_q.s0); BCK2_CONST(x[0].s1, x[0].s3, w2_i.s0, w2_i_q.s0);\n" \
"	BCK2_CONST(x[1].s0, x[1].s2, w2_i.s1, w2_i_q.s1); BCK2_CONST(x[1].s1, x[1].s3, w2_i.s1, w2_i_q.s1);\n" \
"}\n" \
"\n" \
"INLINE void _square8(const ZP2 pq, ZP4 x[2], const ZP w1, const ZP w1_i, const ZP2 w2, const ZP2 w2_i)\n" \
"{\n" \
"	const ZP w1_q = w1 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);\n" \
"	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);\n" \
"	_square4x2(pq, x, w2, w2_i);\n" \
"	const ZP w1_i_q = w1_i * pq.s1;\n" \
"	BCK2_CONST(x[0].s0, x[1].s0, w1_i, w1_i_q); BCK2_CONST(x[0].s1, x[1].s1, w1_i, w1_i_q);\n" \
"	BCK2_CONST(x[0].s2, x[1].s2, w1_i, w1_i_q); BCK2_CONST(x[0].s3, x[1].s3, w1_i, w1_i_q);\n" \
"}\n" \
"\n" \
"INLINE void _mul2x4(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP2 w2, const ZP2 w2_q)\n" \
"{\n" \
"	MUL2(x[0].s0, x[0].s1, xp[0].s0, xp[0].s1, w2.s0, w2_q.s0); MUL2N(x[0].s2, x[0].s3, xp[0].s2, xp[0].s3, w2.s0, w2_q.s0);\n" \
"	MUL2(x[1].s0, x[1].s1, xp[1].s0, xp[1].s1, w2.s1, w2_q.s1); MUL2N(x[1].s2, x[1].s3, xp[1].s2, xp[1].s3, w2.s1, w2_q.s1);\n" \
"}\n" \
"\n" \
"INLINE void _mul4x2(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP2 w2, const ZP2 w2_i)\n" \
"{\n" \
"	const ZP2 w2_q = w2 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);\n" \
"	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);\n" \
"	_mul2x4(pq, x, xp, w2, w2_q);\n" \
"	const ZP2 w2_i_q = w2_i * pq.s1;\n" \
"	BCK2_CONST(x[0].s0, x[0].s2, w2_i.s0, w2_i_q.s0); BCK2_CONST(x[0].s1, x[0].s3, w2_i.s0, w2_i_q.s0);\n" \
"	BCK2_CONST(x[1].s0, x[1].s2, w2_i.s1, w2_i_q.s1); BCK2_CONST(x[1].s1, x[1].s3, w2_i.s1, w2_i_q.s1);\n" \
"}\n" \
"\n" \
"INLINE void _mul8(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP w1, const ZP w1_i, const ZP2 w2, const ZP2 w2_i)\n" \
"{\n" \
"	const ZP w1_q = w1 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);\n" \
"	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);\n" \
"	_mul4x2(pq, x, xp, w2, w2_i);\n" \
"	const ZP w1_i_q = w1_i * pq.s1;\n" \
"	BCK2_CONST(x[0].s0, x[1].s0, w1_i, w1_i_q); BCK2_CONST(x[0].s1, x[1].s1, w1_i, w1_i_q);\n" \
"	BCK2_CONST(x[0].s2, x[1].s2, w1_i, w1_i_q); BCK2_CONST(x[0].s3, x[1].s3, w1_i, w1_i_q);\n" \
"}\n" \
"\n" \
"INLINE void _fwd4x2(const ZP2 pq, ZP4 x[2], const ZP2 w2)\n" \
"{\n" \
"	const ZP2 w2_q = w2 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);\n" \
"	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);\n" \
"}\n" \
"\n" \
"INLINE void _fwd8(const ZP2 pq, ZP4 x[2], const ZP w1, const ZP2 w2)\n" \
"{\n" \
"	const ZP w1_q = w1 * pq.s1;\n" \
"	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);\n" \
"	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);\n" \
"	_fwd4x2(pq, x, w2);\n" \
"}\n" \
"\n" \
"// ---\n" \
"\n" \
"#define LOADG(m)	ZP xl[8]; loadg(8, xl, x, m);\n" \
"#define LOADPG(m)	ZP xpl[8]; loadg(8, xpl, xp, m);\n" \
"#define STOREG(m)	storeg(8, x, m, xl);\n" \
"\n" \
"#define LOADL(m)	ZP xl[8]; loadl(8, xl, X, m);\n" \
"#define STOREL(m)	storel(8, X, m, xl);\n" \
"\n" \
"#define LOAD4G(m)	ZP4 xl[2]; loadg4(2, xl, x, m);\n" \
"#define LOAD4PG(m)	ZP4 xpl[2]; loadg4(2, xpl, xp, m);\n" \
"#define STORE4G(m)	storeg4(2, x, m, xl);\n" \
"\n" \
"#define LOAD4L(m)	ZP4 xl[2]; loadl4(2, xl, X, m);\n" \
"#define STORE4L(m)	storel4(2, X, m, xl);\n" \
"\n" \
"#define LOAD4Lv4(m)	ZP4 xl[2]; xl[0] = X[0]; xl[1] = X[m];\n" \
"#define STORE4Lv4(m)	X[0] = xl[0]; X[m] = xl[1];\n" \
"\n" \
"#define LOAD4PGv4(m)	ZP4 xpl[2]; xpl[0] = xp[0]; xpl[1] = xp[m];\n" \
"#define STORE4Gv4(m)	x[0] = xl[0]; x[m] = xl[1];\n" \
"\n" \
"#define LOAD42L(m)	ZP4 xl[4]; loadl44(4, xl, X, m / 4);\n" \
"#define STORE42L(m)	storel44(4, X, m / 4, xl);\n" \
"#define STORE42G(m)	storeg44(4, x, m / 4, xl);\n" \
"\n" \
"#define LOAD44G(m)	ZP4 xl[8]; loadg44(8, xl, x, m / 4);\n" \
"#define STORE44G(m)	storeg44(8, x, m / 4, xl);\n" \
"\n" \
"#define LOAD44L(m)	ZP4 xl[8]; loadl44(8, xl, X, m / 4);\n" \
"#define STORE44L(m)	storel44(8, X, m / 4, xl);\n" \
"\n" \
"\n" \
"#define DECLARE_W124() \\\n" \
"	const ZP w1 = load1g(w, sj); const ZP2 w2 = load2g(w, sj); const ZP4 w4 = load4g(w, sj);\n" \
"\n" \
"#define DECLARE_WI124() \\\n" \
"	__global const ZP * restrict const w_i = &w[N_SZ / 2]; \\\n" \
"	const ZP w1_i = load1g(w_i, sj); const ZP2 w2_i = load2g(w_i, sj); const ZP4 w4_i = load4g(w_i, sj);\n" \
"\n" \
"#define DECLARE_W124_0() \\\n" \
"	const ZP w1 = load1g(w, 0); const ZP2 w2 = load2g(w, 1); const ZP4 w4 = load4g(w, 1);\n" \
"\n" \
"#define DECLARE_W2()	const ZP2 w2 = load2g(w, sj);\n" \
"#define DECLARE_W12()	const ZP w1 = load1g(w, sj); const ZP2 w2 = load2g(w, sj);\n" \
"\n" \
"#define DECLARE_W2I2() \\\n" \
"	__global const ZP * restrict const w_i = &w[N_SZ / 2]; \\\n" \
"	const ZP2 w2 = load2g(w, sj), w2_i = load2g(w_i, sj);\n" \
"\n" \
"#define DECLARE_W12I12() \\\n" \
"	DECLARE_W2I2(); \\\n" \
"	const ZP w1 = load1g(w, sj), w1_i = load1g(w_i, sj);\n" \
"\n" \
"// ---\n" \
"\n" \
"INLINE void forward8gv1(const ZP2 pq, const sz_t m, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOADG(m);\n" \
"	_forward8(pq, xl, w1, w2, w4);\n" \
"	STOREG(m);\n" \
"}\n" \
"\n" \
"INLINE void forward8g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOAD44G(m);\n" \
"	_forward8v4(pq, xl, w1, w2, w4);\n" \
"	STORE44G(m);\n" \
"}\n" \
"\n" \
"INLINE void forward8i(const ZP2 pq, const sz_t ml, __local ZP * restrict const X, const sz_t mg,\n" \
"	__global ZP * restrict const x, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOADG(mg);\n" \
"	_forward8(pq, xl, w1, w2, w4);\n" \
"	STOREL(ml);\n" \
"}\n" \
"\n" \
"INLINE void forward8iv4(const ZP2 pq, const sz_t ml, __local ZP4 * restrict const X, const sz_t mg,\n" \
"	__global ZP4 * restrict const x, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOAD44G(mg);\n" \
"	_forward8v4(pq, xl, w1, w2, w4);\n" \
"	STORE44L(ml);\n" \
"}\n" \
"\n" \
"INLINE void forward8l(const ZP2 pq, const sz_t m, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOADL(m);\n" \
"	_forward8(pq, xl, w1, w2, w4);\n" \
"	STOREL(m);\n" \
"}\n" \
"\n" \
"INLINE void forward8l2(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOAD42L(4);\n" \
"\n" \
"	ZP xl0[8], xl1[8];\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }\n" \
"	_forward8(pq, xl0, w1, w2, w4);\n" \
"	_forward8(pq, xl1, w1, w2, w4);\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }\n" \
"\n" \
"	STORE42L(4);\n" \
"}\n" \
"\n" \
"INLINE void forward8lv4(const ZP2 pq, const sz_t m, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOAD44L(m);\n" \
"	_forward8v4(pq, xl, w1, w2, w4);\n" \
"	STORE44L(m);\n" \
"}\n" \
"\n" \
"INLINE void forward8o(const ZP2 pq, const sz_t mg, __global ZP * restrict const x, const sz_t ml,\n" \
"	__local ZP * restrict const X, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOADL(ml);\n" \
"	_forward8(pq, xl, w1, w2, w4);\n" \
"	STOREG(mg);\n" \
"}\n" \
"\n" \
"INLINE void forward8o2(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W124();\n" \
"	LOAD42L(4);\n" \
"\n" \
"	ZP xl0[8], xl1[8];\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }\n" \
"	_forward8(pq, xl0, w1, w2, w4);\n" \
"	_forward8(pq, xl1, w1, w2, w4);\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }\n" \
"\n" \
"	STORE42G(4);\n" \
"}\n" \
"\n" \
"INLINE void backward8g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOAD44G(m);\n" \
"	_backward8v4(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STORE44G(m);\n" \
"}\n" \
"\n" \
"INLINE void backward8i(const ZP2 pq, const sz_t ml, __local ZP * restrict const X, const sz_t mg,\n" \
"	__global ZP * restrict const x, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOADG(mg);\n" \
"	_backward8(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STOREL(ml);\n" \
"}\n" \
"\n" \
"INLINE void backward8l(const ZP2 pq, const sz_t m, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOADL(m);\n" \
"	_backward8(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STOREL(m);\n" \
"}\n" \
"\n" \
"INLINE void backward8lv4(const ZP2 pq, const sz_t m, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOAD44L(m);\n" \
"	_backward8v4(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STORE44L(m);\n" \
"}\n" \
"\n" \
"INLINE void backward8l2(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOAD42L(4);\n" \
"\n" \
"	ZP xl0[8], xl1[8];\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }\n" \
"	_backward8(pq, xl0, w1_i, w2_i, w4_i);\n" \
"	_backward8(pq, xl1, w1_i, w2_i, w4_i);\n" \
"	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }\n" \
"\n" \
"	STORE42L(4);\n" \
"}\n" \
"\n" \
"INLINE void backward8o(const ZP2 pq, const sz_t mg, __global ZP * restrict const x, const sz_t ml,\n" \
"	__local ZP * restrict const X, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOADL(ml);\n" \
"	_backward8(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STOREG(mg);\n" \
"}\n" \
"\n" \
"INLINE void backward8ov4(const ZP2 pq, const sz_t mg, __global ZP4 * restrict const x, const sz_t ml,\n" \
"	__local ZP4 * restrict const X, __global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_WI124();\n" \
"	LOAD44L(ml);\n" \
"	_backward8v4(pq, xl, w1_i, w2_i, w4_i);\n" \
"	STORE44G(mg);\n" \
"}\n" \
"\n" \
"INLINE void forward8_0g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,\n" \
"	__global const ZP * restrict const w, const ZP rsq)\n" \
"{\n" \
"	// Montgomery form of MF of I to convert input into MF\n" \
"	DECLARE_W124_0();\n" \
"	LOAD44G(m);\n" \
"	_forward8_0v4(pq, xl, w1, w2, w4, rsq);\n" \
"	STORE44G(m);\n" \
"}\n" \
"\n" \
"INLINE void forward8_0i(const ZP2 pq,const sz_t ml, __local ZP * restrict const X, const sz_t mg,\n" \
"	__global ZP * restrict const x, __global const ZP * restrict const w, const ZP rsq)\n" \
"{\n" \
"	DECLARE_W124_0();\n" \
"	LOADG(mg);\n" \
"	_forward8_0(pq, xl, w1, w2, w4, rsq);\n" \
"	STOREL(ml);\n" \
"}\n" \
"\n" \
"INLINE void square2x4gv1(const ZP2 pq, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	// LOAD42G(4);\n" \
"	LOAD4G(1);\n" \
"	_square2x4(pq, xl, w2, w2 * pq.s1);\n" \
"	// STORE42G(4);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void square2x4l(const ZP2 pq, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4L(1);\n" \
"	_square2x4(pq, xl, w2, w2 * pq.s1);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void square2x4lv4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4Lv4(1);\n" \
"	_square2x4(pq, xl, w2, w2 * pq.s1);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void square2x4l4v4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) square2x4lv4(pq, &X[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void square4x2gv1(const ZP2 pq, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4G(1);\n" \
"	_square4x2(pq, xl, w2, w2_i);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void square4x2l(const ZP2 pq, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4L(1);\n" \
"	_square4x2(pq, xl, w2, w2_i);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void square4x2lv4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4Lv4(1);\n" \
"	_square4x2(pq, xl, w2, w2_i);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void square4x2l4v4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) square4x2lv4(pq, &X[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void square8gv1(const ZP2 pq, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4G(1);\n" \
"	_square8(pq, xl, w1, w1_i, w2, w2_i);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void square8l(const ZP2 pq, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4L(1);\n" \
"	_square8(pq, xl, w1, w1_i, w2, w2_i);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void square8lv4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4Lv4(1);\n" \
"	_square8(pq, xl, w1, w1_i, w2, w2_i);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void square8l4v4(const ZP2 pq, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) square8lv4(pq, &X[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void mul2x4gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4G(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void mul2x4l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4L(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void mul2x4lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4Lv4(1);\n" \
"	LOAD4PGv4(1);\n" \
"	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void mul2x4l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) mul2x4lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void mul4x2gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4G(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul4x2(pq, xl, xpl, w2, w2_i);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void mul4x2l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4L(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul4x2(pq, xl, xpl, w2, w2_i);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void mul4x2lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2I2();\n" \
"	LOAD4Lv4(1);\n" \
"	LOAD4PGv4(1);\n" \
"	_mul4x2(pq, xl, xpl, w2, w2_i);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void mul4x2l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) mul4x2lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void mul8gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4G(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void mul8l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4L(1);\n" \
"	LOAD4PG(1);\n" \
"	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);\n" \
"	STORE4L(1);\n" \
"}\n" \
"\n" \
"INLINE void mul8lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12I12();\n" \
"	LOAD4Lv4(1);\n" \
"	LOAD4PGv4(1);\n" \
"	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);\n" \
"	STORE4Lv4(1);\n" \
"}\n" \
"\n" \
"INLINE void mul8l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) mul8lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2gv1(const ZP2 pq, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4G(1);\n" \
"	_fwd4x2(pq, xl, w2);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2o(const ZP2 pq, __global ZP * restrict const x, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4L(1);\n" \
"	_fwd4x2(pq, xl, w2);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2ov4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2();\n" \
"	LOAD4Lv4(1);\n" \
"	_fwd4x2(pq, xl, w2);\n" \
"	STORE4Gv4(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2o4v4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) fwd4x2ov4(pq, &x[2 * i], &X[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"INLINE void fwd8gv1(const ZP2 pq, __global ZP * restrict const x,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12();\n" \
"	LOAD4G(1);\n" \
"	_fwd8(pq, xl, w1, w2);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd8o(const ZP2 pq, __global ZP * restrict const x, __local ZP * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12();\n" \
"	LOAD4L(1);\n" \
"	_fwd8(pq, xl, w1, w2);\n" \
"	STORE4G(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd8ov4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12();\n" \
"	LOAD4Lv4(1);\n" \
"	_fwd8(pq, xl, w1, w2);\n" \
"	STORE4Gv4(1);\n" \
"}\n" \
"\n" \
"INLINE void fwd8o4v4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,\n" \
"	__global const ZP * restrict const w, const sz_t sj)\n" \
"{\n" \
"	for (sz_t i = 0; i < 4; ++i) fwd8ov4(pq, &x[2 * i], &X[2 * i], w, sj + i);\n" \
"}\n" \
"\n" \
"// --- transform/macro ---\n" \
"\n" \
"#define DECLARE_VAR_REG(REG_X) \\\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 8), id = gid % (N_SZ / 8); \\\n" \
"	const ZP2 pq = g_pq[lid]; \\\n" \
"	__global ZP * restrict const reg = &regm[lid * Z_OFFSET]; \\\n" \
"	__global ZP * restrict const x = &reg[REG_X * N_SZ]; \\\n" \
"	__global const ZP * restrict const w = &reg[0 * N_SZ];	// Reg_w = 0\n" \
"\n" \
"#define DECLARE_VARP_REG(REG_XP)	__global const ZP * restrict const xp = &reg[REG_XP * N_SZ];\n" \
"\n" \
"#define DECLARE_VAR_REGv4(REG_X) \\\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 8 / 4), id = gid % (N_SZ / 8 / 4), id4 = 4 * id; \\\n" \
"	const ZP2 pq = g_pq[lid]; \\\n" \
"	__global ZP * restrict const reg = &regm[lid * Z_OFFSET]; \\\n" \
"	__global ZP * restrict const x = &reg[REG_X * N_SZ]; \\\n" \
"	__global ZP4 * restrict const x4 = (__global ZP4 * restrict const)x; \\\n" \
"	__global const ZP * restrict const w = &reg[0 * N_SZ];	// Reg_w = 0\n" \
"\n" \
"#define DECLARE_VARP_REGv4(REG_XP)	__global const ZP4 * restrict const xp4 = (__global const ZP4 * restrict const)&reg[REG_XP * N_SZ];\n" \
"\n" \
"\n" \
"// --- transform without local mem ---\n" \
"\n" \
"#if (LN_SZ >= 21)\n" \
"__kernel\n" \
"void forward8(__global ZP * restrict const regm, const uint_32 reg_x, const int_32 lm, const uint_32 s)\n" \
"{\n" \
"	DECLARE_VAR_REGv4(reg_x);\n" \
"	const sz_t m = 1u << lm, sj = s + (id4 >> lm), k4 = 7 * (id4 & ~(m - 1)) + id4;\n" \
"	forward8g(pq, m, &x4[k4 / 4], w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void backward8(__global ZP * restrict const regm, const int_32 lm, const uint_32 s)\n" \
"{\n" \
"	DECLARE_VAR_REGv4(REG0);\n" \
"	const sz_t m = 1u << lm, sj = s + (id4 >> lm), k4 = 7 * (id4 & ~(m - 1)) + id4;\n" \
"	backward8g(pq, m, &x4[k4 / 4], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ <= 12)\n" \
"__kernel\n" \
"void forward8_0(__global ZP * restrict const regm, const uint_32 reg_x)\n" \
"{\n" \
"	DECLARE_VAR_REGv4(reg_x);\n" \
"	const sz_t m = N_SZ / 8, k = id;\n" \
"	forward8_0g(pq, m, &x4[k], w, g_rsq[lid]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void backward8_0(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REGv4(REG0);\n" \
"	const sz_t m = N_SZ / 8, sj = 1, k = id;\n" \
"	backward8g(pq, m, &x4[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// ---\n" \
"\n" \
"#if (LN_SZ == 4)\n" \
"__kernel\n" \
"void square2x4(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	square2x4gv1(pq, &x[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 5)\n" \
"__kernel\n" \
"void square4x2(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	square4x2gv1(pq, &x[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 6)\n" \
"__kernel\n" \
"void square8(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	square8gv1(pq, &x[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// ---\n" \
"\n" \
"#if (LN_SZ == 4)\n" \
"__kernel\n" \
"void mul2x4(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	mul2x4gv1(pq, &x[k], &xp[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 5)\n" \
"__kernel\n" \
"void mul4x2(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	mul4x2gv1(pq, &x[k], &xp[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 6)\n" \
"__kernel\n" \
"void mul8(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	mul8gv1(pq, &x[k], &xp[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// ---\n" \
"\n" \
"#if (LN_SZ == 5)\n" \
"__kernel\n" \
"void fwd4x2(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	fwd4x2gv1(pq, &x[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 6)\n" \
"__kernel\n" \
"void fwd8(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k = 8 * id;\n" \
"	fwd8gv1(pq, &x[k], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 7)\n" \
"__kernel\n" \
"void fwd16(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_REG(REG_XP);\n" \
"	const sz_t sj = N_SZ / 8 + id, k2 = 7 * (id & ~(2 - 1)) + id;\n" \
"	forward8gv1(pq, 2, &x[k2], w, sj / 2);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// --- transform using local mem ---\n" \
"\n" \
"#define DECLARE_VAR_FB(N, CHUNK_N, REG_X) \\\n" \
"	__local ZP X[N * CHUNK_N]; \\\n" \
"	DECLARE_VAR_REG(REG_X); \\\n" \
"	const size_t chunk_id = id % CHUNK_N, local_id = (id / CHUNK_N) % (N / 8), block_id = id & ~(N / 8 * CHUNK_N - 1); \\\n" \
"	__global ZP * restrict const xt = &x[block_id / (N / 8) + chunk_id]; \\\n" \
"	__local ZP * const Xt = &X[N * chunk_id];\n" \
"\n" \
"#if (LN_SZ > 12) && (LN_SZ <= 16)\n" \
"\n" \
"#define DECLARE_VAR_FB64() \\\n" \
"	const sz_t kl0 = local_id, k0 = kl0 * (N_SZ / 64), ml0 = 8, m0 = ml0 * (N_SZ / 64); \\\n" \
"	const sz_t kl8 = local_id * 8, k8 = kl8 * (N_SZ / 64), ml8 = 1, m8 = ml8 * (N_SZ / 64); \\\n" \
"	const sz_t sj8 = 8 + local_id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(64 / 8 * CHUNK64, 1, 1)))\n" \
"void forward64_0(__global ZP * restrict const regm, const uint_32 reg_x)\n" \
"{\n" \
"	DECLARE_VAR_FB(64, CHUNK64, reg_x);\n" \
"	DECLARE_VAR_FB64();\n" \
"\n" \
"	forward8_0i(pq, ml0, &Xt[kl0], m0, &xt[k0], w, g_rsq[lid]);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, m8, &xt[k8], ml8, &Xt[kl8], w, sj8);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(64 / 8 * CHUNK64, 1, 1)))\n" \
"void backward64_0(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_FB(64, CHUNK64, REG0);\n" \
"	DECLARE_VAR_FB64();\n" \
"\n" \
"	backward8i(pq, ml8, &Xt[kl8], m8, &xt[k8], w, sj8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, m0, &xt[k0], ml0, &Xt[kl0], w, 1);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ > 16)\n" \
"\n" \
"#define DECLARE_VAR_FB512() \\\n" \
"	const sz_t kl0 = local_id, k0 = kl0 * (N_SZ / 512), ml0 = 64, m0 = ml0 * (N_SZ / 512); \\\n" \
"	const sz_t kl8 = (local_id % 8) + (local_id / 8) * 64, ml8 = 8; \\\n" \
"	const sz_t kl64 = local_id * 8, k64 = kl64 * (N_SZ / 512), ml64 = 1, m64 = ml64 * (N_SZ / 512); \\\n" \
"	const sz_t sj64 = 64 + local_id, sj8 = 8 + (local_id / 8) % 8;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(512 / 8 * CHUNK512, 1, 1)))\n" \
"void forward512_0(__global ZP * restrict const regm, const uint_32 reg_x)\n" \
"{\n" \
"	DECLARE_VAR_FB(512, CHUNK512, reg_x);\n" \
"	DECLARE_VAR_FB512();\n" \
"\n" \
"	forward8_0i(pq, ml0, &Xt[kl0], m0, &xt[k0], w, g_rsq[lid]);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, ml8, &Xt[kl8], w, sj8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, m64, &xt[k64], ml64, &Xt[kl64], w, sj64);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(512 / 8 * CHUNK512, 1, 1)))\n" \
"void backward512_0(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_FB(512, CHUNK512, REG0);\n" \
"	DECLARE_VAR_FB512();\n" \
"\n" \
"	backward8i(pq, ml64, &Xt[kl64], m64, &xt[k64], w, sj64);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, ml8, &Xt[kl8], w, sj8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, m0, &xt[k0], ml0, &Xt[kl0], w, 1);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// ---\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL(N, BLK_N, REG_X) \\\n" \
"	__local ZP X[N * BLK_N]; \\\n" \
"	DECLARE_VAR_REG(REG_X); \\\n" \
"	const sz_t block_id = (id / (N / 8)) % BLK_N; \\\n" \
"	__local ZP * const Xb = &X[N * block_id]; \\\n" \
"	const sz_t s = N_SZ / 8, sj = s + id, k = 8 * id;\n" \
"\n" \
"#if (LN_SZ == 7)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL16(REG_X) \\\n" \
"	DECLARE_VAR_SQRMUL(16, BLK16, REG_X); \\\n" \
"	const sz_t k2 = 7 * (id & ~(2 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(16 / 8 * BLK16, 1, 1)))\n" \
"void square16(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL16(REG0);\n" \
"\n" \
"	forward8i(pq, 2, &Xb[k2 % 16], 2, &x[k2], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	square2x4l(pq, &Xb[k % 16], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8o(pq, 2, &x[k2], 2, &Xb[k2 % 16], w, sj / 2);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(16 / 8 * BLK16, 1, 1)))\n" \
"void mul16(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL16(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"\n" \
"	forward8i(pq, 2, &Xb[k2 % 16], 2, &x[k2], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul2x4l(pq, &Xb[k % 16], &xp[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8o(pq, 2, &x[k2], 2, &Xb[k2 % 16], w, sj / 2);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#define DECLARE_VAR_SQRMULv4(N, BLK_N, REG_X) \\\n" \
"	__local ZP4 X[N  / 4 * BLK_N]; \\\n" \
"	DECLARE_VAR_REGv4(REG_X); \\\n" \
"	const sz_t block_id = (id4 / (N / 8)) % BLK_N; \\\n" \
"	__local ZP4 * const Xb = &X[N / 4 * block_id]; \\\n" \
"	const sz_t s = N_SZ / 8, sj = s + id4, k = 8 * id;\n" \
"\n" \
"#if (LN_SZ == 8)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL32(REG_X) \\\n" \
"	DECLARE_VAR_SQRMULv4(32, BLK32, REG_X); \\\n" \
"	const sz_t k4 = 7 * (id & ~(4 / 4 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))\n" \
"void square32(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL32(REG0);\n" \
"\n" \
"	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); \n" \
"	square4x2l4v4(pq, &Xb[k % (32 / 4)], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); \n" \
"	backward8ov4(pq, 4, &x4[k4], 4, &Xb[k4 % (32 / 4)], w, sj / 4);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))\n" \
"void mul32(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL32(REG0);\n" \
"	DECLARE_VARP_REGv4(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul4x2l4v4(pq, &Xb[k % (32 / 4)], &xp4[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 4, &x4[k4], 4, &Xb[k4 % (32 / 4)], w, sj / 4);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))\n" \
"void fwd32(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL32(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	fwd4x2o4v4(pq, &x4[k], &Xb[k % (32 / 4)], w, sj);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 9)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL64(REG_X) \\\n" \
"	DECLARE_VAR_SQRMULv4(64, BLK64, REG_X); \\\n" \
"	const sz_t k8 = 7 * (id & ~(8 / 4 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))\n" \
"void square64(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL64(REG0);\n" \
"\n" \
"	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	square8l4v4(pq, &Xb[k % (64 / 4)], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 8, &x4[k8], 8, &Xb[k8 % (64 / 4)], w, sj / 8);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))\n" \
"void mul64(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL64(REG0);\n" \
"	DECLARE_VARP_REGv4(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul8l4v4(pq, &Xb[k % (64 / 4)], &xp4[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 8, &x4[k8], 8, &Xb[k8 % (64 / 4)], w, sj / 8);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))\n" \
"void fwd64(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL64(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	fwd8o4v4(pq, &x4[k], &Xb[k % (64 / 4)], w, sj);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 10) || (LN_SZ == 13)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL128(REG_X) \\\n" \
"	DECLARE_VAR_SQRMULv4(128, BLK128, REG_X); \\\n" \
"	const sz_t k16 = 7 * (id & ~(16 / 4 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))\n" \
"void square128(__global ZP * restrict const regm)	// TODO 2 radix-4 loops\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL128(REG0);\n" \
"\n" \
"	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	for (sz_t i = 0; i < 2; ++i) forward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	square2x4l4v4(pq, &Xb[k % (128 / 4)], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	for (sz_t i = 0; i < 2; ++i) backward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);\n" \
"	backward8ov4(pq, 16, &x4[k16], 16, &Xb[k16 % (128 / 4)], w, sj / 16);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))\n" \
"void mul128(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL128(REG0);\n" \
"	DECLARE_VARP_REGv4(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	for (sz_t i = 0; i < 2; ++i) forward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul2x4l4v4(pq, &Xb[k % (128 / 4)], &xp4[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	for (sz_t i = 0; i < 2; ++i) backward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);\n" \
"	backward8ov4(pq, 16, &x4[k16], 16, &Xb[k16 % (128 / 4)], w, sj / 16);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))\n" \
"void fwd128(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL128(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	for (sz_t i = 0; i < 2; ++i) forward8o2(pq, &x4[8 * id + 4 * i], &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 11) || (LN_SZ == 14) || (LN_SZ == 17)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL256(REG_X) \\\n" \
"	DECLARE_VAR_SQRMULv4(256, BLK256, REG_X); \\\n" \
"	const sz_t k4 = 7 * (id & ~(4 / 4 - 1)) + id, k32 = 7 * (id & ~(32 / 4 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))\n" \
"void square256(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL256(REG0);\n" \
"\n" \
"	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	square4x2l4v4(pq, &Xb[k % (256 / 4)], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 32, &x4[k32], 32, &Xb[k32 % (256 / 4)], w, sj / 32);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))\n" \
"void mul256(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL256(REG0);\n" \
"	DECLARE_VARP_REGv4(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul4x2l4v4(pq, &Xb[k % (256 / 4)], &xp4[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 32, &x4[k32], 32, &Xb[k32 % (256 / 4)], w, sj / 32);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))\n" \
"void fwd256(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL256(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	fwd4x2o4v4(pq, &x4[k], &Xb[k % (256 / 4)], w, sj);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 12) || (LN_SZ == 15) || (LN_SZ == 18) || (LN_SZ == 21)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL512(REG_X) \\\n" \
"	DECLARE_VAR_SQRMULv4(512, BLK512, REG_X); \\\n" \
"	const sz_t k8 = 7 * (id & ~(8 / 4 - 1)) + id, k64 = 7 * (id & ~(64 / 4 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))\n" \
"void square512(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL512(REG0);\n" \
"\n" \
"	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	square8l4v4(pq, &Xb[k % (512 / 4)], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 64, &x4[k64], 64, &Xb[k64 % (512 / 4)], w, sj / 64);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))\n" \
"void mul512(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL512(REG0);\n" \
"	DECLARE_VARP_REGv4(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	mul8l4v4(pq, &Xb[k % (512 / 4)], &xp4[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	backward8ov4(pq, 64, &x4[k64], 64, &Xb[k64 % (512 / 4)], w, sj / 64);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))\n" \
"void fwd512(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL512(REG_XP);\n" \
"\n" \
"	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	fwd8o4v4(pq, &x4[k], &Xb[k % (512 / 4)], w, sj);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 16) || (LN_SZ == 19) || (LN_SZ == 22)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL1024(REG_X) \\\n" \
"	DECLARE_VAR_SQRMUL(1024, BLK1024, REG_X); \\\n" \
"	const sz_t k2 = 7 * (id & ~(2 - 1)) + id, k16 = 7 * (id & ~(16 - 1)) + id, k128 = 7 * (id & ~(128 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))\n" \
"void square1024(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL1024(REG0);\n" \
"\n" \
"	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); square2x4l(pq, &Xb[k % 1024], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 128, &x[k128], 128, &Xb[k128 % 1024], w, sj / 128);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))\n" \
"void mul1024(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL1024(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"\n" \
"	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); mul2x4l(pq, &Xb[k % 1024], &xp[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 128, &x[k128], 128, &Xb[k128 % 1024], w, sj / 128);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))\n" \
"void fwd1024(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL1024(REG_XP);\n" \
"\n" \
"	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, 2, &x[k2], 2, &Xb[k2 % 1024], w, sj / 2);\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (LN_SZ == 20) || (LN_SZ == 23)\n" \
"\n" \
"#define DECLARE_VAR_SQRMUL2048(REG_X) \\\n" \
"	DECLARE_VAR_SQRMUL(2048, BLK2048, REG_X); \\\n" \
"	const sz_t k4 = 7 * (id & ~(4 - 1)) + id, k32 = 7 * (id & ~(32 - 1)) + id, k256 = 7 * (id & ~(256 - 1)) + id;\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))\n" \
"void square2048(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL2048(REG0);\n" \
"\n" \
"	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); square4x2l(pq, &Xb[k % 2048], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 256, &x[k256], 256, &Xb[k256 % 2048], w, sj / 256);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))\n" \
"void mul2048(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL2048(REG0);\n" \
"	DECLARE_VARP_REG(REG_XP);\n" \
"\n" \
"	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); mul4x2l(pq, &Xb[k % 2048], &xp[k], w, sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 256, &x[k256], 256, &Xb[k256 % 2048], w, sj / 256);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))\n" \
"void fwd2048(__global ZP * restrict const regm)\n" \
"{\n" \
"	DECLARE_VAR_SQRMUL2048(REG_XP);\n" \
"\n" \
"	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE); fwd4x2o(pq, &x[k], &Xb[k % 2048], w, sj);\n" \
"}\n" \
"#endif\n" \
"\n" \
"// --- carry ---\n" \
"\n" \
"// carry-in and carry-out addition\n" \
"INLINE uint_64 _addcc(const uint_64 a, const uint_64 b, bool * const carry)\n" \
"{\n" \
"	const uint_64 t = a + b;\n" \
"	const bool c1 = (t < b);\n" \
"	const uint_64 c = t + ((*carry) ? 1 : 0);\n" \
"	const bool c2 = (c < (*carry));\n" \
"	(*carry) = c1 | c2;\n" \
"	return c;\n" \
"}\n" \
"\n" \
"// carry-in and carry-out subtraction\n" \
"INLINE uint_64 _subcc(const uint_64 a, const uint_64 b, bool * const carry)\n" \
"{\n" \
"	const uint_64 t = a - b;\n" \
"	const bool c1 = (a < b);\n" \
"	const uint_64 c = t - ((*carry)  ? 1 : 0);\n" \
"	const bool c2 = (t < (*carry));\n" \
"	(*carry) = c1 | c2;\n" \
"	return c;\n" \
"}\n" \
"\n" \
"// Niels Moller and Torbjorn Granlund, Improved division by invariant integers, Algorithm 4\n" \
"INLINE void _udiv32(uint_32 * const q, uint_32 * const r, const uint_32 u1, const uint_32 u0, const uint_32 d, const uint_32 v)\n" \
"{\n" \
"	const uint_64 m = u1 * (uint_64)(v) + (u0 | ((uint_64)(u1) << 32));\n" \
"	uint_32 q0 = (uint_32)(m), q1 = (uint_32)(m >> 32) + 1;\n" \
"\n" \
"	uint_32 t = u0 - q1 * d;\n" \
"	if (t > q0) { t += d; q1 -= 1; }\n" \
"	if (t >= d) { t -= d; q1 += 1; }	// unlikely condition\n" \
"\n" \
"	(*r) = t; (*q) = q1;\n" \
"}\n" \
"\n" \
"// Niels Moller and Torbjorn Granlund, Improved division by invariant integers, Algorithm 4\n" \
"INLINE void _udiv64(uint_64 * const q, uint_64 * const r, const uint_64 u1, const uint_64 u0, const uint_64 d, const uint_64 v)\n" \
"{\n" \
"	uint_64 q0 = u1 * v, q1 = mul_hi(u1, v);\n" \
"	q0 += u0; q1 += u1 + ((q0 < u0) ? 1 : 0) + 1;\n" \
"\n" \
"	uint_64 t = u0 - q1 * d;\n" \
"	if (t > q0) { t += d; q1 -= 1; }\n" \
"	if (t >= d) { t -= d; q1 += 1; }	// unlikely condition\n" \
"\n" \
"	(*r) = t; (*q) = q1;\n" \
"}\n" \
"\n" \
"INLINE uint_32 _udivrem64_32(uint_64 * const x, const uint_32 ds, const uint_32 dinv, const int shift)\n" \
"{\n" \
"	// TODO barrett is faster\n" \
"	const uint_32 nh = (uint_32)((*x) >> 32), nl = (uint_32)(*x);\n" \
"	uint_32 r = nh >> (32 - shift);\n" \
"	const uint_32 nshift = (nh << shift) | (nl >> (32 - shift));\n" \
"	uint_32 qh; _udiv32(&qh, &r, r, nshift, ds, dinv);\n" \
"	uint_32 ql; _udiv32(&ql, &r, r, nl << shift, ds, dinv);\n" \
"	(*x) = ql | ((uint_64)(qh) << 32);\n" \
"	return r >> shift;\n" \
"}\n" \
"\n" \
"INLINE int_32 _divrem64_32(int_64 * const x, const uint_32 ds, const uint_32 dinv, const int shift)\n" \
"{\n" \
"	const bool is_neg = ((*x) < 0);\n" \
"	uint_64 u = abs(*x);\n" \
"	const uint_32 ru = _udivrem64_32(&u, ds, dinv, shift);\n" \
"	(*x) = is_neg ? -(int_64)(u) : (int_64)(u);\n" \
"	return is_neg ? -(int_32)(ru) : (int_32)(ru);\n" \
"}\n" \
"\n" \
"#if (PRM_COUNT == 2)\n" \
"\n" \
"typedef struct { int_64 l[1]; } big_type;		// 64-bit, size = PRM_COUNT * 32 > LN + 2 * LBASE\n" \
"\n" \
"INLINE big_type big_zero() { big_type r; r.l[0] = 0; return r; }\n" \
"INLINE big_type big_add(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] + y.l[0]; return r; }\n" \
"INLINE big_type big_sub(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] - y.l[0]; return r; }\n" \
"INLINE big_type big_neg(const big_type x) { big_type r; r.l[0] = -x.l[0]; return r; }\n" \
"INLINE big_type big_inc(const big_type x) { big_type r; r.l[0] = x.l[0] + 1; return r; }\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y) { big_type r; r.l[0] = x.l[0] + y.r; return r; }	// PCK_FACTOR = 1\n" \
"INLINE big_type big_mul_u32(const big_type x, const uint_32 y) { big_type r; r.l[0] = x.l[0] * (int_64)(y); return r; }\n" \
"INLINE int_32 big_div_rem32_2(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift) { return _divrem64_32(&(x->l[0]), ds, dinv, shift); }\n" \
"\n" \
"INLINE big_type garner2(const ZP r0, const ZP r1)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P1 < P0\n" \
"	const uint_32 u1 = r1;\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(r0, u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	big_type r; r.l[0] = (int_64)(p1) * i0 + u1;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner2(r.r[0], r.r[1]); }\n" \
"\n" \
"#else\n" \
"\n" \
"// size = PRM_COUNT * 32 > LN + 2 * LBASE\n" \
"#define BIG_LSIZE	((PRM_COUNT - 1) / 2)\n" \
"#if (PRM_COUNT % 2 == 1)\n" \
"#define HTYPE	int_32\n" \
"#else\n" \
"#define HTYPE	int_64\n" \
"#endif\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PRM_COUNT > 2)\n" \
"\n" \
"typedef struct { uint_64 l; uint_64 h; } uint_128;\n" \
"\n" \
"INLINE uint_128 uint_128_add(const uint_128 x, const uint_128 y, bool * const carry)\n" \
"{\n" \
"	uint_128 r;\n" \
"	r.l = x.l + y.l;\n" \
"	(*carry) = (r.l < y.l);\n" \
"	r.h = _addcc(x.h, y.h, carry);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE uint_128 uint_128_mul(const uint_64 a, const uint_64 b) { uint_128 r; r.l = a * b; r.h = mul_hi(a, b); return r; }\n" \
"\n" \
"INLINE uint_128 uint_128_mad(const uint_64 a, const uint_64 b, const uint_64 c)\n" \
"{\n" \
"	uint_128 r = uint_128_mul(a, b);\n" \
"	r.l += c; r.h += (r.l < c) ? 1: 0;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"typedef struct { uint_64 l; int_64 h; } int_128;\n" \
"\n" \
"INLINE int_128 int_128_mad(const uint_64 a, const int_64 b, const uint_64 c)\n" \
"{\n" \
"	const uint_32 al = (uint_32)(a), ah = (uint_32)(a >> 32);\n" \
"	const uint_32 bl = (uint_32)(b); const int_32 bh = (int_32)(b >> 32);\n" \
"\n" \
"	const uint_64 s00 = al * (uint_64)(bl);\n" \
"	const uint_64 s10 = ah * (uint_64)(bl) + (uint_32)(s00 >> 32);\n" \
"	const int_64 s01 = al * (int_64)(bh) + (uint_32)(s10);\n" \
"	const int_64 s11 = ah * (int_64)(bh) + (uint_32)(s10 >> 32) + (int_32)(s01 >> 32);\n" \
"\n" \
"	int_128 r; r.l = (uint_64)(s01 << 32) | (uint_32)(s00); r.h = s11;\n" \
"	r.l += c; r.h += (r.l < c) ? 1: 0;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE int_128 int_128_add_i64(const int_128 x, const int_64 y)\n" \
"{\n" \
"	const uint_64 l = (uint_64)(y); const int_64 h = (y < 0) ? -1 : 0;\n" \
"	int_128 r; r.l = x.l + l; r.h = x.h + h + ((r.l < l) ? 1: 0);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"typedef struct { uint_128 l; int_128 h; } int_256;\n" \
"\n" \
"INLINE int_256 int_256_mad(const uint_128 a, const int_128 b, const uint_128 c)\n" \
"{\n" \
"	const uint_128 s00 = uint_128_mul(a.l, b.l);\n" \
"	const uint_128 s10 = uint_128_mad(a.h, b.l, s00.h);\n" \
"	const int_128 s01 = int_128_mad(a.l, b.h, s10.l);\n" \
"	const int_128 s11 = int_128_add_i64(int_128_mad(a.h, b.h, s10.h), s01.h);\n" \
"\n" \
"	int_256 r; r.l.l = s00.l; r.l.h = s01.l; r.h = s11;\n" \
"	bool carry;\n" \
"	r.l = uint_128_add(r.l, c, &carry); r.h = int_128_add_i64(r.h, carry ? 1 : 0);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"typedef struct { uint_64 l[BIG_LSIZE]; HTYPE h; } big_type;\n" \
"\n" \
"INLINE big_type big_zero() { big_type r; for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = 0; r.h = 0; return r; }\n" \
"\n" \
"INLINE big_type big_set_u64(const uint_64 x)\n" \
"{\n" \
"	big_type r; r.l[0] = x; for (sz_t i = 1; i < BIG_LSIZE; ++i) r.l[i] = 0; r.h = 0;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE big_type big_set_i64(const int_64 x)\n" \
"{\n" \
"	big_type r; r.l[0] = (uint_64)(x);\n" \
"	for (sz_t i = 1; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x < 0) ? -1 : 0);\n" \
"	r.h = (HTYPE)((x < 0) ? -1 : 0);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"#if (PRM_COUNT >= 4)\n" \
"INLINE big_type big_set_i128(const int_128 x)\n" \
"{\n" \
"	big_type r; r.l[0] = x.l;\n" \
"	if (BIG_LSIZE == 1) r.h = x.h;\n" \
"	else\n" \
"	{\n" \
"		r.l[1] = (uint_64)(x.h);\n" \
"		for (sz_t i = 2; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h < 0) ? -1 : 0);\n" \
"		r.h = (HTYPE)((x.h < 0) ? -1 : 0);\n" \
"	}\n" \
"	return r;\n" \
"}\n" \
"#endif\n" \
"\n" \
"#if (PRM_COUNT >= 8)\n" \
"INLINE big_type big_set_i256(const int_256 x)\n" \
"{\n" \
"	big_type r; r.l[0] = x.l.l; r.l[1] = x.l.h; r.l[2] = x.h.l;\n" \
"	if (BIG_LSIZE == 3) r.h = x.h.h;\n" \
"	else\n" \
"	{\n" \
"		r.l[3] = (uint_64)(x.h.h);\n" \
"		for (sz_t i = 4; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h.h < 0) ? -1 : 0);\n" \
"		r.h = (HTYPE)((x.h.h < 0) ? -1 : 0);\n" \
"	}\n" \
"	return r;\n" \
"}\n" \
"#endif\n" \
"\n" \
"INLINE big_type big_add(const big_type x, const big_type y)\n" \
"{\n" \
"	big_type r;\n" \
"// #if defined(PTX_ASM)\n" \
"// 	asm volatile (\"add.cc.u64 %0, %1, %2;\" : \"=r\" (r.s0) : \"r\" (x.s0), \"r\" (y.s0));\n" \
"// 	asm volatile (\"addc.s64 %0, %1, %2;\" : \"=r\" (r.s1) : \"r\" (x.s1), \"r\" (y.s1));\n" \
"// #else\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h + y.h + (carry ? 1: 0);\n" \
"// #endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE big_type big_sub(const big_type x, const big_type y)\n" \
"{\n" \
"	big_type r;\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h - y.h - (carry ? 1: 0);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE big_type big_neg(const big_type x) { return big_sub(big_zero(), x); }\n" \
"\n" \
"INLINE big_type big_add_u64(const big_type x, const uint_64 y)\n" \
"{\n" \
"	return big_add(x, big_set_u64(y));\n" \
"}\n" \
"\n" \
"INLINE big_type big_add_i64(const big_type x, const int_64 y)\n" \
"{\n" \
"	return big_add(x, big_set_i64(y));\n" \
"}\n" \
"\n" \
"INLINE big_type big_add_u32(const big_type x, const uint_32 y) { return big_add_u64(x, (uint_64)(y)); }\n" \
"\n" \
"INLINE big_type big_inc(const big_type x) { return big_add_u64(x, 1); }\n" \
"\n" \
"INLINE big_type big_mul_u32(const big_type x, const uint_32 y)\n" \
"{\n" \
"	big_type r;\n" \
"	uint_32 carry = 0;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i)\n" \
"	{\n" \
"		const uint_32 x0 = (uint_32)(x.l[i]), x1 = (uint_32)(x.l[i] >> 32);\n" \
"		const uint_64 s0 = x0 * (uint_64)(y) + carry;\n" \
"		carry = (uint_32)(s0 >> 32);\n" \
"		const uint_64 s1 = x1 * (uint_64)(y) + carry;\n" \
"		carry = (uint_32)(s1 >> 32);\n" \
"		r.l[i] = (s1 << 32) | (uint_32)(s0);\n" \
"	}\n" \
"	r.h = x.h * (HTYPE)(y) + (HTYPE)(carry);\n" \
"	// r.h = (HTYPE)(x.h * (int_64)(y) + carry);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"#if (PRM_COUNT >= 6)\n" \
"\n" \
"INLINE big_type big_mul_u64(const big_type x, const uint_64 y)\n" \
"{\n" \
"	const uint_32 y0 = (uint_32)(y), y1 = (uint_32)(y >> 32);\n" \
"	big_type r;\n" \
"	uint_64 carry = 0;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i)\n" \
"	{\n" \
"		const uint_32 x0 = (uint_32)(x.l[i]), x1 = (uint_32)(x.l[i] >> 32);\n" \
"		const uint_64 s00 = x0 * (uint_64)(y0) + (uint_32)(carry);\n" \
"		const uint_64 s01 = x0 * (uint_64)(y1) + (carry >> 32) + (s00 >> 32);\n" \
"		const uint_64 s10 = x1 * (uint_64)(y0) + (uint_32)(s01);\n" \
"		carry = x1 * (uint_64)(y1) + (s01 >> 32) + (s10 >> 32);\n" \
"		r.l[i] = (s10 << 32) | (uint_32)(s00);\n" \
"	}\n" \
"	r.h = x.h * (HTYPE)(y) + (HTYPE)(carry);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"INLINE int_32 big_div_rem32_3(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)\n" \
"{\n" \
"	const bool is_neg = (x->h < 0);\n" \
"	const big_type u = is_neg ? big_neg(*x) : (*x);\n" \
"\n" \
"	const uint_32 n2 = (uint_32)(u.h), n1 = (uint_32)(u.l[0] >> 32), n0 = (uint_32)(u.l[0]);\n" \
"	uint_32 q2, q1, q0;\n" \
"	uint_32 r = n2 >> (32 - shift);\n" \
"	const uint_32 nshift12 = (n2 << shift) | (n1 >> (32 - shift));\n" \
"	_udiv32(&q2, &r, r, nshift12, ds, dinv);\n" \
"	const uint_32 nshift01 = (n1 << shift) | (n0 >> (32 - shift));\n" \
"	_udiv32(&q1, &r, r, nshift01, ds, dinv);\n" \
"	_udiv32(&q0, &r, r, n0 << shift, ds, dinv);\n" \
"	r >>= shift;\n" \
"\n" \
"	x->h = (int_32)(q2); x->l[0] = q0 | ((uint_64)(q1) << 32);\n" \
"\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"	return is_neg ? -(int_32)(r) : (int_32)(r);\n" \
"}\n" \
"\n" \
"#else\n" \
"\n" \
"INLINE int_64 big_div_rem64(big_type * const x, const uint_64 ds, const uint_64 dinv, const int shift)\n" \
"{\n" \
"	const bool is_neg = (x->h < 0);\n" \
"	big_type xu = is_neg ? big_neg(*x) : (*x);\n" \
"\n" \
"	uint_64 nh = (uint_64)(xu.h), nl = xu.l[BIG_LSIZE - 1];\n" \
"	uint_64 r = nh >> (64 - shift);\n" \
"	const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));\n" \
"	uint_64 h; _udiv64(&h, &r, r, nshift, ds, dinv); x->h = (int_64)(h);\n" \
"\n" \
"	for (size_t i = 1; i < BIG_LSIZE; ++i)\n" \
"	{\n" \
"		nh = nl; nl = xu.l[BIG_LSIZE - 1 - i];\n" \
"		const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));\n" \
"		_udiv64(&(x->l[BIG_LSIZE - i]), &r, r, nshift, ds, dinv);\n" \
"	}\n" \
"	_udiv64(&(x->l[0]), &r, r, nl << shift, ds, dinv);\n" \
"	r >>= shift;\n" \
"\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"	return is_neg ? -(int_64)(r) : (int_64)(r);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add_i64(x, y.r); }\n" \
"\n" \
"#elif (PCK_FACTOR == 2)\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add_i64(x, y.r[0]); }\n" \
"\n" \
"#elif (PCK_FACTOR == 4)\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y)\n" \
"{\n" \
"	const uint_64 r01 = y.r[0] + ((uint_64)(BASE) * y.r[1]);\n" \
"	const uint_64 r23 = y.r[2] + ((uint_64)(BASE) * y.r[3]);\n" \
"	big_type t;\n" \
"	// t.l[0] = (r23 << 2*LBASE) | r01;		// TODO\n" \
"	// t.l[1] = r23 >> (64 - 2*LBASE);\n" \
"	for (sz_t i = 2; i < BIG_LSIZE; ++i) t.l[i] = 0;\n" \
"	t.h = 0;\n" \
"	return big_add(x, t);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#endif	// (PRM_COUNT > 2)\n" \
"\n" \
"#if (PRM_COUNT == 3)\n" \
"\n" \
"INLINE big_type garner3(const ZP r0, const ZP r1, const ZP r2)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P2 < P1 < P0\n" \
"	const uint_32 u2 = r2;\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(r1, u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(r0, u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	return big_add_u32(big_mul_u32(big_set_i64(i01), P2), u2);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner3(r.r[0], r.r[1], r.r[2]); }\n" \
"\n" \
"#elif (PRM_COUNT == 4)\n" \
"\n" \
"INLINE big_type garner4(const ZP r0, const ZP r1, const ZP r2, const ZP r3)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P3 < P2 < P1 < P0\n" \
"	const uint_32 u3 = r3;\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const ZP u2 = submulmod(r2, u3, INVP3_P2, p2, Q2);\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(submulmod(r1, u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(submulmod(r0, u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p3 = g_pq[3].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	const uint_64 u23 = (uint_64)(p3) * u2 + u3;\n" \
"	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);\n" \
"	return big_set_i128(i0123);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner4(r.r[0], r.r[1], r.r[2], r.r[3]); }\n" \
"\n" \
"#elif (PRM_COUNT == 5)\n" \
"\n" \
"INLINE big_type garner5(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P4 < P3 < P2 < P1 < P0\n" \
"	const uint_32 u4 = r4;\n" \
"	const ZP p3 = g_pq[3].s0;\n" \
"	const ZP u3 = submulmod(r3, u4, INVP4_P3, p3, Q3);\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const ZP u2 = submulmod(submulmod(r2, u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(submulmod(submulmod(r1, u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(submulmod(submulmod(r0, u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p4 = g_pq[4].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	const uint_64 u23 = (uint_64)(p3) * u2 + u3;\n" \
"	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);\n" \
"	return big_add_u32(big_mul_u32(big_set_i128(i0123), p4), u4);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner5(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4]); }\n" \
"\n" \
"#elif (PRM_COUNT == 6)\n" \
"\n" \
"INLINE big_type garner6(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P5 < P4 < P3 < P2 < P1 < P0\n" \
"	const uint_32 u5 = r5;\n" \
"	const ZP p4 = g_pq[4].s0;\n" \
"	const ZP u4 = submulmod(r4, u5, INVP5_P4, p4, Q4);\n" \
"	const ZP p3 = g_pq[3].s0;\n" \
"	const ZP u3 = submulmod(submulmod(r3, u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const ZP u2 = submulmod(submulmod(submulmod(r2, u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(submulmod(submulmod(submulmod(r1, u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(r0, u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p5 = g_pq[5].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;\n" \
"	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);\n" \
"	return big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner6(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5]); }\n" \
"\n" \
"#elif (PRM_COUNT == 7)\n" \
"\n" \
"INLINE big_type garner7(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P6 < P5 < P4 < P3 < P2 < P1 < P0\n" \
"	const uint_32 u6 = r6;\n" \
"	const ZP p5 = g_pq[5].s0;\n" \
"	const ZP u5 = submulmod(r5, u6, INVP6_P5, p5, Q5);\n" \
"	const ZP p4 = g_pq[4].s0;\n" \
"	const ZP u4 = submulmod(submulmod(r4, u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);\n" \
"	const ZP p3 = g_pq[3].s0;\n" \
"	const ZP u3 = submulmod(submulmod(submulmod(r3, u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const ZP u2 = submulmod(submulmod(submulmod(submulmod(r2, u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(r1, u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p6 = g_pq[6].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;\n" \
"	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);\n" \
"	const big_type i012345 = big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);\n" \
"	return big_add_u64(big_mul_u32(i012345, p6), u6);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner7(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6]); }\n" \
"\n" \
"#elif (PRM_COUNT == 8)\n" \
"\n" \
"INLINE big_type garner8(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6, const ZP r7)\n" \
"{\n" \
"	// convert to mixed-radix representation, we must have P7 < P6 < P5 < P4 < P3 < P2 < P1 < P0\n" \
"	const uint_32 u7 = r7;\n" \
"	const ZP p6 = g_pq[6].s0;\n" \
"	const ZP u6 = submulmod(r6, u7, INVP7_P6, p6, Q6);\n" \
"	const ZP p5 = g_pq[5].s0;\n" \
"	const ZP u5 = submulmod(submulmod(r5, u7, INVP7_P5, p5, Q5), u6, INVP6_P5, p5, Q5);\n" \
"	const ZP p4 = g_pq[4].s0;\n" \
"	const ZP u4 = submulmod(submulmod(submulmod(r4, u7, INVP7_P4, p4, Q4), u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);\n" \
"	const ZP p3 = g_pq[3].s0;\n" \
"	const ZP u3 = submulmod(submulmod(submulmod(submulmod(r3, u7, INVP7_P3, p3, Q3), u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);\n" \
"	const ZP p2 = g_pq[2].s0;\n" \
"	const ZP u2 = submulmod(submulmod(submulmod(submulmod(submulmod(r2, u7, INVP7_P2, p2, Q2), u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);\n" \
"	const ZP p1 = g_pq[1].s0;\n" \
"	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r1, u7, INVP7_P1, p1, Q1), u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);\n" \
"	const ZP p0 = g_pq[0].s0;\n" \
"	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u7, INVP7_P0, p0, Q0), u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);\n" \
"	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);\n" \
"\n" \
"	const ZP p7 = g_pq[7].s0;\n" \
"	const int_64 i01 = (int_64)(p1) * i0 + u1;\n" \
"	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5, u67 = (uint_64)(p7) * u6 + u7;\n" \
"	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);\n" \
"	const uint_128 u4567 = uint_128_mad(P6 * (uint_64)(P7), u45, u67);\n" \
"	uint_128 P4567; P4567.l = P4567_LO; P4567.h = P4567_HI;\n" \
"	const int_256 i01234567 = int_256_mad(P4567, i0123, u4567);\n" \
"	return big_set_i256(i01234567);\n" \
"}\n" \
"\n" \
"INLINE big_type getK_i(const RNS_K r) { return garner8(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6], r.r[7]); }\n" \
"\n" \
"#endif\n" \
"\n" \
"INLINE RNS_K encode(const RNS_K x, const int_32 r) { return addmodK(mulmodK(x, BASE_K()), setK_i32(r)); }\n" \
"INLINE RNS_K encode31(const RNS_K x, const uint_32 r) { return addmodK(mulmodK(x, TWO31_K()), setK_u32(r)); }\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const int base_shl_32 = (int)(base_const.s2 >> 32);\n" \
"	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);\n" \
"\n" \
"	pck_type r;\n" \
"#if (PRM_COUNT == 2)\n" \
"	r.r = big_div_rem32_2(f, base_32, base_inv_32, base_shl_32);\n" \
"#else\n" \
"	r.r = big_div_rem32_3(f, base_32, base_inv_32, base_shl_32);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const pck_type r = extract_shift(f, base_const);\n" \
"	return setK_i32(r.r);\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)\n" \
"{\n" \
"	return setK_i32((int_32)(f.l[0]));\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 2)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const int base2_shl_64 = (int)(base_const.s2);\n" \
"	const uint_64 base2_64 = (uint_64)(base_const.s0), base2_inv_64 = (uint_64)(base_const.s1);\n" \
"\n" \
"	pck_type r; r.r[0] = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const int base_shl_32 = (int)(base_const.s2 >> 32);\n" \
"	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);\n" \
"\n" \
"	const pck_type r = extract_shift(f, base_const);\n" \
"	const uint_32 r0 = (uint_32)(r.r[0]) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r.r[0] >> 31);\n" \
"	const RNS_K x = setK_i32(r1);\n" \
"	return encode31(x, r0);\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)\n" \
"{\n" \
"	const int base_shl_32 = (int)(base_const.s2 >> 32);\n" \
"	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);\n" \
"\n" \
"	const int_64 r = (int_64)(f.l[0]);\n" \
"	const uint_32 r0 = (uint_32)(r) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r >> 31);\n" \
"	const RNS_K x = setK_i32(r1);\n" \
"	return encode31(x, r0);\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 4)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const uint_64 r01 = (*f).l[0] & (BASE2 - 1);\n" \
"	pck_type r; r.r[0] = (uint_32)(r01) & (BASE - 1); r.r[1] = (uint_32)(r01 >> LBASE);\n" \
"	(*f) = big_rshift((*f), 2 * LBASE);\n" \
"	const uint_64 r23 = (*f).l[0] & (BASE2 - 1);\n" \
"	r.r[2] = (uint_32)(r23) & (BASE - 1); r.r[3] = (uint_32)(r23 >> LBASE);\n" \
"	(*f) = big_rshift((*f), 2 * LBASE);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)\n" \
"{\n" \
"	const pck_type r = extract_shift(f, base_const);\n" \
"	int_32 r3 = (int_32)(r.r[3]);\n" \
"	if (r3 >= (int_32)(BASE / 2)) { r3 -= (int_32)(BASE); (*f) = big_inc((*f)); }	// balanced\n" \
"	RNS_K x = setK_i32(r3); x = encode(x, r.r[2]); x = encode(x, r.r[1]);\n" \
"	return encode(x, r.r[0]);\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)\n" \
"{\n" \
"	const uint_64 r01 = f.l[0] & (BASE2 - 1);\n" \
"	const uint_32 r0 = (uint_32)(r01) & (BASE - 1), r1 = (uint_32)(r01 >> LBASE);\n" \
"	const big_type f23 = big_rshift(f, 2 * LBASE);\n" \
"	const int_64 r23 = (int_64)(f23.l[0]);\n" \
"	const uint_32 r2 = (uint_32)(r23) & (BASE - 1); const int_32 r3 = (int_32)(r23 >> LBASE);\n" \
"	RNS_K x = setK_i32(r3); x = encode(x, r2); x = encode(x, r1);\n" \
"	return encode(x, r0);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void carry_mul(__global ZP * restrict const reg, __global big_type * restrict const carry, const ulong4 base_const, const uint_32 a)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const xi = &reg[REG0 * N_SZ + CARRY_LENGTH * id];\n" \
"	__local big_type cl[CARRY_WG_SZ];	// size is CARRY_WG_SZ * PRM_COUNT * 4 bytes. TODO: max size is LN + LBASE\n" \
"	pck_type r[CARRY_LENGTH];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	ZP4 x4[PRM_COUNT]; for (sz_t k = 0; k < PRM_COUNT; ++k) x4[k] = load4g(xi, k * Z_OFFSET / 4);\n" \
"	RNS_K y[4]; for (sz_t k = 0; k < PRM_COUNT; ++k) { y[0].r[k] = x4[k].s0; y[1].r[k] = x4[k].s1; y[2].r[k] = x4[k].s2; y[3].r[k] = x4[k].s3; }\n" \
"\n" \
"	big_type f = big_zero();\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH; ++j)\n" \
"	{\n" \
"		// norm is not converted into Montgomery form such that x[i] * norm is converted out of MF\n" \
"		f = big_add(f, big_mul_u32(getK_i(mulmodK(y[j], NORM_K())), a));\n" \
"		r[j] = extract_shift(&f, base_const);\n" \
"	}\n" \
"\n" \
"	const sz_t lid = id % CARRY_WG_SZ;\n" \
"	cl[lid] = f;\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = f;\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	f = (lid != 0) ? cl[lid - 1] : big_zero();\n" \
"	for (size_t j = 0; j < CARRY_LENGTH - 1; ++j)\n" \
"	{\n" \
"		f = big_add_pck(f, r[j]);\n" \
"		const RNS_K u = extract_encode(&f, base_const);\n" \
"		if (lid > 0) storeRNS_K(&xi[j], u); else storeRNS_K_pck(&xi[j], r[j]);\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, r[CARRY_LENGTH - 1]);\n" \
"	const RNS_K u = extract_encode_last(f, base_const);\n" \
"	storeRNS_K(&xi[CARRY_LENGTH - 1], u);\n" \
"	if (lid > 0) storeRNS_K(&xi[CARRY_LENGTH - 1], u); else storeRNS_K_pck(&xi[CARRY_LENGTH - 1], r[CARRY_LENGTH - 1]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void carry_complete(__global ZP * restrict const reg, __global const big_type * restrict const carry, const ulong4 base_const)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const xi = &reg[REG0 * N_SZ + CARRY_LENGTH * CARRY_WG_SZ * id];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	pck_type y[4]; loadRNS_K_pck4(y, xi);\n" \
"\n" \
"	big_type f = carry[((id == 0) ? (N_SZ / CARRY_LENGTH / CARRY_WG_SZ) : id) - 1];\n" \
"	if (id == 0) f = big_neg(f);\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH - 1; ++j)\n" \
"	{\n" \
"		f = big_add_pck(f, y[j]);\n" \
"		storeRNS_K(&xi[j], extract_encode(&f, base_const));\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, y[CARRY_LENGTH - 1]);\n" \
"	storeRNS_K(&xi[CARRY_LENGTH - 1], extract_encode_last(f, base_const));\n" \
"}\n" \
"\n" \
"// --- misc ---\n" \
"\n" \
"__kernel\n" \
"void set(__global ZP4 * restrict const reg, const uint_32 a)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP4 * restrict const x = &reg[REG0 * N_SZ / 4];\n" \
"\n" \
"	for (sz_t k = 0; k < PRM_COUNT; ++k) x[k * Z_OFFSET / 4 + id] = (id == 0) ? (ZP4)(a, 0, 0, 0) : (ZP4)(0, 0, 0, 0);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void copy(__global ZP4 * restrict const reg, const uint_32 reg_y, const uint_32 reg_x)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP4 * restrict const y = &reg[reg_y * N_SZ / 4];\n" \
"	__global const ZP4 * restrict const x = &reg[reg_x * N_SZ / 4];\n" \
"\n" \
"	for (sz_t k = 0; k < PRM_COUNT; ++k) y[k * Z_OFFSET / 4 + id] = x[k * Z_OFFSET / 4 + id];\n" \
"}\n" \
"";
