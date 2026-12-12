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
"#define LN_SZ			16\n" \
"#define N_SZ			65536u\n" \
"#define VSIZE			4\n" \
"#define LVSIZE			2\n" \
"#define PRM_COUNT		3\n" \
"#define PCK_FACTOR		1\n" \
"#define P0				4194304001u\n" \
"#define Q0				100663297u\n" \
"#define RSQ0			232465106u\n" \
"#define IM0				1486287593u\n" \
"#define MFIM0			3645424034u\n" \
"#define SQRTI0			3580437317u\n" \
"#define ISQRTI0 		2017881188u\n" \
"#define P1				4076863489u\n" \
"#define Q1				218103809u\n" \
"#define RSQ1			3444438393u\n" \
"#define IM1				99906823u\n" \
"#define MFIM1			1773796560u\n" \
"#define SQRTI1			2024944857u\n" \
"#define ISQRTI1 		2119710515u\n" \
"#define P2				3942645761u\n" \
"#define Q2				352321537u\n" \
"#define RSQ2			3810498414u\n" \
"#define IM2				2213106415u\n" \
"#define MFIM2			2454519270u\n" \
"#define SQRTI2			3448990025u\n" \
"#define ISQRTI2 		3659377330u\n" \
"#define P3				3892314113u\n" \
"#define Q3				402653185u\n" \
"#define RSQ3			1703176688u\n" \
"#define IM3				995870086u\n" \
"#define MFIM3			377503879u\n" \
"#define SQRTI3			181025785u\n" \
"#define ISQRTI3 		3774345428u\n" \
"#define P4				3489660929u\n" \
"#define Q4				805306369u\n" \
"#define RSQ4			1961643719u\n" \
"#define IM4				1759649835u\n" \
"#define MFIM4			787067143u\n" \
"#define SQRTI4			1655180167u\n" \
"#define ISQRTI4 		557531314u\n" \
"#define P5				3238002689u\n" \
"#define Q5				1056964609u\n" \
"#define RSQ5			1601137523u\n" \
"#define IM5				1380231206u\n" \
"#define MFIM5			216047354u\n" \
"#define SQRTI5			2843852342u\n" \
"#define ISQRTI5 		554325515u\n" \
"#define P6				3221225473u\n" \
"#define Q6				1073741825u\n" \
"#define RSQ6			1789569709u\n" \
"#define IM6				795555010u\n" \
"#define MFIM6			13001811u\n" \
"#define SQRTI6			1846273549u\n" \
"#define ISQRTI6 		817875328u\n" \
"#define P7				2885681153u\n" \
"#define Q7				1409286145u\n" \
"#define RSQ7			1727663083u\n" \
"#define IM7				466855915u\n" \
"#define MFIM7			311777645u\n" \
"#define SQRTI7			383721053u\n" \
"#define ISQRTI7 		1334905891u\n" \
"#define P8				2868903937u\n" \
"#define Q8				1426063361u\n" \
"#define RSQ8			2445254707u\n" \
"#define IM8				2850261681u\n" \
"#define MFIM8			1521081099u\n" \
"#define SQRTI8			2012912954u\n" \
"#define ISQRTI8 		221202592u\n" \
"#define P9				2717908993u\n" \
"#define Q9				1577058305u\n" \
"#define RSQ9			2541023286u\n" \
"#define IM9				708544489u\n" \
"#define MFIM9			1262689431u\n" \
"#define SQRTI9			74698244u\n" \
"#define ISQRTI9 		1435367705u\n" \
"#define P10				2634022913u\n" \
"#define Q10				1660944385u\n" \
"#define RSQ10			2593308780u\n" \
"#define IM10			97906114u\n" \
"#define MFIM10			746326574u\n" \
"#define SQRTI10 		188822286u\n" \
"#define ISQRTI10		83295621u\n" \
"#define P11				2533359617u\n" \
"#define Q11				1761607681u\n" \
"#define RSQ11			2298256381u\n" \
"#define IM11			147714645u\n" \
"#define MFIM11			1326628178u\n" \
"#define SQRTI11 		2380419066u\n" \
"#define ISQRTI11		785064378u\n" \
"#define P12				2483027969u\n" \
"#define Q12				1811939329u\n" \
"#define RSQ12			288386743u\n" \
"#define IM12			1326497907u\n" \
"#define MFIM12			591198287u\n" \
"#define SQRTI12 		2030912398u\n" \
"#define ISQRTI12		1650530905u\n" \
"#define P13				2281701377u\n" \
"#define Q13				2013265921u\n" \
"#define RSQ13			773725730u\n" \
"#define IM13			2036354324u\n" \
"#define MFIM13			864482931u\n" \
"#define SQRTI13 		834141693u\n" \
"#define ISQRTI13		559090460u\n" \
"#define CNORM	const uint c_norm[3] = { 4194176001u, 4076739073u, 3942525441u };\n" \
"#define CTWO31	const uint c_two31[3] = { 116232553u, 3760650941u, 1905249207u };\n" \
"#define INVP1_P0		1797558821u\n" \
"#define INVP2_P0		3075822917u\n" \
"#define INVP2_P1		4076863457u\n" \
"#define P4567_LO		6339942388265385985ul\n" \
"#define P4567_HI		5693904534452617219ul\n" \
"#define CARRY_LENGTH	4u\n" \
"#define CARRY_WG_SZ		256u\n" \
"#define W_SHFT			65536u\n" \
"#define WI_SHFT			32768u\n" \
"#define BLK32			32\n" \
"#define BLK64			16\n" \
"#define BLK128			8\n" \
"#define BLK256			4\n" \
"#define BLK512			2\n" \
"#define BLK1024 		1\n" \
"#define CHUNK64 		4\n" \
"#define CHUNK256		4\n" \
"#define CHUNK1024		1\n" \
"#define ALL_FUNC		1\n" \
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
"__constant ZP4 g_f0[14] = { (ZP4)(RSQ0, MFIM0, SQRTI0, ISQRTI0), (ZP4)(RSQ1, MFIM1, SQRTI1, ISQRTI1), (ZP4)(RSQ2, MFIM2, SQRTI2, ISQRTI2),\n" \
"							(ZP4)(RSQ3, MFIM3, SQRTI3, ISQRTI3), (ZP4)(RSQ4, MFIM4, SQRTI4, ISQRTI4), (ZP4)(RSQ5, MFIM5, SQRTI5, ISQRTI5),\n" \
"							(ZP4)(RSQ6, MFIM6, SQRTI6, ISQRTI6), (ZP4)(RSQ7, MFIM7, SQRTI7, ISQRTI7), (ZP4)(RSQ8, MFIM8, SQRTI8, ISQRTI8),\n" \
"							(ZP4)(RSQ9, MFIM9, SQRTI9, ISQRTI9), (ZP4)(RSQ10, MFIM10, SQRTI10, ISQRTI10), (ZP4)(RSQ11, MFIM11, SQRTI11, ISQRTI11),\n" \
"							(ZP4)(RSQ12, MFIM12, SQRTI12, ISQRTI12), (ZP4)(RSQ13, MFIM13, SQRTI13, ISQRTI13) };\n" \
"\n" \
"__constant ZP4 g_b0[14] = { (ZP4)(ISQRTI0, SQRTI0, IM0, 0), (ZP4)(ISQRTI1, SQRTI1, IM1, 0), (ZP4)(ISQRTI2, SQRTI2, IM2, 0),\n" \
"							(ZP4)(ISQRTI3, SQRTI3, IM3, 0), (ZP4)(ISQRTI4, SQRTI4, IM4, 0), (ZP4)(ISQRTI5, SQRTI5, IM5, 0),\n" \
"							(ZP4)(ISQRTI6, SQRTI6, IM6, 0), (ZP4)(ISQRTI7, SQRTI7, IM7, 0), (ZP4)(ISQRTI8, SQRTI8, IM8, 0),\n" \
"							(ZP4)(ISQRTI9, SQRTI9, IM9, 0), (ZP4)(ISQRTI10, SQRTI10, IM10, 0), (ZP4)(ISQRTI11, SQRTI11, IM11, 0),\n" \
"							(ZP4)(ISQRTI12, SQRTI12, IM12, 0), (ZP4)(ISQRTI13, SQRTI13, IM13, 0) };\n" \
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
"INLINE ZP sqrmod(const ZP lhs, const uint2_32 pq) { return mulmod(lhs, lhs, pq); }\n" \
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
"INLINE RNS_K TWO31_K() { CTWO31; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_two31[k]; return r; }\n" \
"\n" \
"// --- I/O ---\n" \
"\n" \
"INLINE void _loadg1(const sz_t n, uint_32 * const zl, __global const uint_32 * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }\n" \
"INLINE void _loadl1(const sz_t n, uint_32 * const zl, __local const uint_32 * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }\n" \
"INLINE void _storeg1(const sz_t n, __global uint_32 * restrict const z, const sz_t s, const uint_32 * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }\n" \
"INLINE void _storel1(const sz_t n, __local uint_32 * restrict const Z, const sz_t s, const uint_32 * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }\n" \
"\n" \
"INLINE void _loadg2(const sz_t n, uint2_32 * const zl, __global const uint2_32 * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }\n" \
"INLINE void _loadl2(const sz_t n, uint2_32 * const zl, __local const uint2_32 * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }\n" \
"INLINE void _storeg2(const sz_t n, __global uint2_32 * restrict const z, const sz_t s, const uint2_32 * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }\n" \
"INLINE void _storel2(const sz_t n, __local uint2_32 * restrict const Z, const sz_t s, const uint2_32 * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }\n" \
"\n" \
"INLINE void _loadg4(const sz_t n, uint4_32 * const zl, __global const uint4_32 * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }\n" \
"INLINE void _loadl4(const sz_t n, uint4_32 * const zl, __local const uint4_32 * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }\n" \
"INLINE void _storeg4(const sz_t n, __global uint4_32 * restrict const z, const sz_t s, const uint4_32 * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }\n" \
"INLINE void _storel4(const sz_t n, __local uint4_32 * restrict const Z, const sz_t s, const uint4_32 * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }\n" \
"\n" \
"INLINE ZP4 load4g(__global const ZP * restrict const x, const sz_t j) { return ((__global const ZP4 *)x)[j]; }\n" \
"\n" \
"INLINE RNS_K loadRNS_K(__global const ZP * restrict const x) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = x[k * N_SZ]; return r; }\n" \
"INLINE void storeRNS_K(__global ZP * restrict const x, const RNS_K r) { for (sz_t k = 0; k < PRM_COUNT; ++k) x[k * N_SZ] = r.r[k]; }\n" \
"\n" \
"// --- transform/macro ---\n" \
"\n" \
"#define FWD2(z0, z1, w) \\\n" \
"{ \\\n" \
"	const uint_32 t = mulmod(z1, w, pq); \\\n" \
"	z1 = submod(z0, t, pq.s0); z0 = addmod(z0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define BCK2(z0, z1, win) \\\n" \
"{ \\\n" \
"	const uint_32 t = submod(z1, z0, pq.s0); z0 = addmod(z0, z1, pq.s0); \\\n" \
"	z1 = mulmod(t, win, pq); \\\n" \
"}\n" \
"\n" \
"#define SQR2(z0, z1, w) \\\n" \
"{ \\\n" \
"	const uint_32 t = mulmod(sqrmod(z1, pq), w, pq); \\\n" \
"	z1 = mulmod(addmod(z0, z0, pq.s0), z1, pq); \\\n" \
"	z0 = addmod(sqrmod(z0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define SQR2N(z0, z1, w) \\\n" \
"{ \\\n" \
"	const uint_32 t = mulmod(sqrmod(z1, pq), w, pq); \\\n" \
"	z1 = mulmod(addmod(z0, z0, pq.s0), z1, pq); \\\n" \
"	z0 = submod(sqrmod(z0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define MUL2(z0, z1, zp0, zp1, w) \\\n" \
"{ \\\n" \
"	const uint_32 t = mulmod(mulmod(z1, zp1, pq), w, pq); \\\n" \
"	z1 = addmod(mulmod(z0, zp1, pq), mulmod(zp0, z1, pq), pq.s0); \\\n" \
"	z0 = addmod(mulmod(z0, zp0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define MUL2N(z0, z1, zp0, zp1, w) \\\n" \
"{ \\\n" \
"	const uint_32 t = mulmod(mulmod(z1, zp1, pq), w, pq); \\\n" \
"	z1 = addmod(mulmod(z0, zp1, pq), mulmod(zp0, z1, pq), pq.s0); \\\n" \
"	z0 = submod(mulmod(z0, zp0, pq), t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define FWD2v2(z0, z1, w) \\\n" \
"{ \\\n" \
"	const uint2_32 t = mulmod2(z1, w, pq); \\\n" \
"	z1 = submod2(z0, t, pq.s0); z0 = addmod2(z0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define BCK2v2(z0, z1, win) \\\n" \
"{ \\\n" \
"	const uint2_32 t = submod2(z1, z0, pq.s0); z0 = addmod2(z0, z1, pq.s0); \\\n" \
"	z1 = mulmod2(t, win, pq); \\\n" \
"}\n" \
"\n" \
"#define FWD2v4(z0, z1, w) \\\n" \
"{ \\\n" \
"	const uint4_32 t = mulmod4(z1, w, pq); \\\n" \
"	z1 = submod4(z0, t, pq.s0); z0 = addmod4(z0, t, pq.s0); \\\n" \
"}\n" \
"\n" \
"#define BCK2v4(z0, z1, win) \\\n" \
"{ \\\n" \
"	const uint4_32 t = submod4(z1, z0, pq.s0); z0 = addmod4(z0, z1, pq.s0); \\\n" \
"	z1 = mulmod4(t, win, pq); \\\n" \
"}\n" \
"\n" \
"// --- transform/inline ---\n" \
"\n" \
"INLINE void _forward4x1(const uint2_32 pq, uint_32 z[4], const uint_32 w1, const uint_32 w2[2])\n" \
"{\n" \
"	FWD2(z[0], z[2], w1); FWD2(z[1], z[3], w1);\n" \
"	FWD2(z[0], z[1], w2[0]); FWD2(z[2], z[3], w2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x1(const uint2_32 pq, uint_32 z[4], const uint_32 win1, const uint_32 win2[2])\n" \
"{\n" \
"	BCK2(z[0], z[1], win2[0]); BCK2(z[2], z[3], win2[1]);\n" \
"	BCK2(z[0], z[2], win1); BCK2(z[1], z[3], win1);\n" \
"}\n" \
"\n" \
"INLINE void _forward4x1_0(const uint2_32 pq, const uint4_32 f0, uint_32 z[4])\n" \
"{\n" \
"	const uint_32 rsq = f0.s0, mfim = f0.s1, sqrti = f0.s2, isqrti = f0.s3;\n" \
"	z[0] = mulmod(z[0], rsq, pq); z[1] = mulmod(z[1], rsq, pq);\n" \
"	FWD2(z[0], z[2], mfim); FWD2(z[1], z[3], mfim);\n" \
"	FWD2(z[0], z[1], sqrti); FWD2(z[2], z[3], isqrti);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x1_0(const uint2_32 pq, const uint4_32 b0, uint_32 z[4])\n" \
"{\n" \
"	const uint_32 isqrti = b0.s0, sqrti = b0.s1, im = b0.s2;\n" \
"	BCK2(z[0], z[1], isqrti); BCK2(z[2], z[3], sqrti);\n" \
"	BCK2(z[0], z[2], im); BCK2(z[1], z[3], im);\n" \
"}\n" \
"\n" \
"INLINE void _square2x2(const uint2_32 pq, uint_32 z[4], const uint_32 w)\n" \
"{\n" \
"	SQR2(z[0], z[1], w); SQR2N(z[2], z[3], w);\n" \
"}\n" \
"\n" \
"INLINE void _square4(const uint2_32 pq, uint_32 z[4], const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	FWD2(z[0], z[2], w); FWD2(z[1], z[3], w);\n" \
"	_square2x2(pq, z, w);\n" \
"	BCK2(z[0], z[2], win); BCK2(z[1], z[3], win);\n" \
"}\n" \
"\n" \
"INLINE void _fwd4(const uint2_32 pq, uint_32 z[4], const uint_32 w)\n" \
"{\n" \
"	FWD2(z[0], z[2], w); FWD2(z[1], z[3], w);\n" \
"}\n" \
"\n" \
"INLINE void _mul2x2(const uint2_32 pq, uint_32 z[4], const uint_32 zp[4], const uint_32 w)\n" \
"{\n" \
"	MUL2(z[0], z[1], zp[0], zp[1], w); MUL2N(z[2], z[3], zp[2], zp[3], w);\n" \
"}\n" \
"\n" \
"INLINE void _mul4(const uint2_32 pq, uint_32 z[4], const uint_32 zp[4], const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	_fwd4(pq, z, w);\n" \
"	_mul2x2(pq, z, zp, w);\n" \
"	BCK2(z[0], z[2], win); BCK2(z[1], z[3], win);\n" \
"}\n" \
"\n" \
"// --- v2\n" \
"\n" \
"INLINE void _forward4x2(const uint2_32 pq, uint2_32 z[4], const uint_32 w1, const uint_32 w2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[2], w1); FWD2v2(z[1], z[3], w1);\n" \
"	FWD2v2(z[0], z[1], w2[0]); FWD2v2(z[2], z[3], w2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x2(const uint2_32 pq, uint2_32 z[4], const uint_32 win1, const uint_32 win2[2])\n" \
"{\n" \
"	BCK2v2(z[0], z[1], win2[0]); BCK2v2(z[2], z[3], win2[1]);\n" \
"	BCK2v2(z[0], z[2], win1); BCK2v2(z[1], z[3], win1);\n" \
"}\n" \
"\n" \
"INLINE void _forward4x2_0(const uint2_32 pq, const uint4_32 f0, uint2_32 z[4])\n" \
"{\n" \
"	const uint_32 rsq = f0.s0, mfim = f0.s1, sqrti = f0.s2, isqrti = f0.s3;\n" \
"	z[0] = mulmod2(z[0], rsq, pq); z[1] = mulmod2(z[1], rsq, pq);\n" \
"	FWD2v2(z[0], z[2], mfim); FWD2v2(z[1], z[3], mfim);\n" \
"	FWD2v2(z[0], z[1], sqrti); FWD2v2(z[2], z[3], isqrti);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x2_0(const uint2_32 pq, const uint4_32 b0, uint2_32 z[4])\n" \
"{\n" \
"	const uint_32 isqrti = b0.s0, sqrti = b0.s1, im = b0.s2;\n" \
"	BCK2v2(z[0], z[1], isqrti); BCK2v2(z[2], z[3], sqrti);\n" \
"	BCK2v2(z[0], z[2], im); BCK2v2(z[1], z[3], im);\n" \
"}\n" \
"\n" \
"INLINE void _square4x2(const uint2_32 pq, uint2_32 z[4], const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[1], w2[0]); FWD2v2(z[2], z[3], w2[1]);\n" \
"	SQR2(z[0].s0, z[0].s1, w2[0]); SQR2N(z[1].s0, z[1].s1, w2[0]);\n" \
"	SQR2(z[2].s0, z[2].s1, w2[1]); SQR2N(z[3].s0, z[3].s1, w2[1]);\n" \
"	BCK2v2(z[0], z[1], win2[0]); BCK2v2(z[2], z[3], win2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _square8(const uint2_32 pq, uint2_32 z[4], const uint_32 w1, const uint_32 win1, const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[2], w1); FWD2v2(z[1], z[3], w1);\n" \
"	_square4x2(pq, z, w2, win2);\n" \
"	BCK2v2(z[0], z[2], win1); BCK2v2(z[1], z[3], win1);\n" \
"}\n" \
"\n" \
"INLINE void _fwd4x2(const uint2_32 pq, uint2_32 z[4], const uint_32 w2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[1], w2[0]); FWD2v2(z[2], z[3], w2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _fwd8(const uint2_32 pq, uint2_32 z[4], const uint_32 w1, const uint_32 w2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[2], w1); FWD2v2(z[1], z[3], w1);\n" \
"	_fwd4x2(pq, z, w2);\n" \
"}\n" \
"\n" \
"INLINE void _mul4x2(const uint2_32 pq, uint2_32 z[4], const uint2_32 zp[4], const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[1], w2[0]); FWD2v2(z[2], z[3], w2[1]);\n" \
"	MUL2(z[0].s0, z[0].s1, zp[0].s0, zp[0].s1, w2[0]); MUL2N(z[1].s0, z[1].s1, zp[1].s0, zp[1].s1, w2[0]);\n" \
"	MUL2(z[2].s0, z[2].s1, zp[2].s0, zp[2].s1, w2[1]); MUL2N(z[3].s0, z[3].s1, zp[3].s0, zp[3].s1, w2[1]);\n" \
"	BCK2v2(z[0], z[1], win2[0]); BCK2v2(z[2], z[3], win2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _mul8(const uint2_32 pq, uint2_32 z[4], const uint2_32 zp[4], const uint_32 w1, const uint_32  win1, const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v2(z[0], z[2], w1); FWD2v2(z[1], z[3], w1);\n" \
"	_mul4x2(pq, z, zp, w2, win2);\n" \
"	BCK2v2(z[0], z[2], win1); BCK2v2(z[1], z[3], win1);\n" \
"}\n" \
"\n" \
"// --- v4\n" \
"\n" \
"INLINE void _forward4x4(const uint2_32 pq, uint4_32 z[4], const uint_32 w1, const uint_32 w2[2])\n" \
"{\n" \
"	FWD2v4(z[0], z[2], w1); FWD2v4(z[1], z[3], w1);\n" \
"	FWD2v4(z[0], z[1], w2[0]); FWD2v4(z[2], z[3], w2[1]);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x4(const uint2_32 pq, uint4_32 z[4], const uint_32 win1, const uint_32 win2[2])\n" \
"{\n" \
"	BCK2v4(z[0], z[1], win2[0]); BCK2v4(z[2], z[3], win2[1]);\n" \
"	BCK2v4(z[0], z[2], win1); BCK2v4(z[1], z[3], win1);\n" \
"}\n" \
"\n" \
"INLINE void _forward4x4_0(const uint2_32 pq, const uint4_32 f0, uint4_32 z[4])\n" \
"{\n" \
"	const uint_32 rsq = f0.s0, mfim = f0.s1, sqrti = f0.s2, isqrti = f0.s3;\n" \
"	z[0] = mulmod4(z[0], rsq, pq); z[1] = mulmod4(z[1], rsq, pq);\n" \
"	FWD2v4(z[0], z[2], mfim); FWD2v4(z[1], z[3], mfim);\n" \
"	FWD2v4(z[0], z[1], sqrti); FWD2v4(z[2], z[3], isqrti);\n" \
"}\n" \
"\n" \
"INLINE void _backward4x4_0(const uint2_32 pq, const uint4_32 b0, uint4_32 z[4])\n" \
"{\n" \
"	const uint_32 isqrti = b0.s0, sqrti = b0.s1, im = b0.s2;\n" \
"	BCK2v4(z[0], z[1], isqrti); BCK2v4(z[2], z[3], sqrti);\n" \
"	BCK2v4(z[0], z[2], im); BCK2v4(z[1], z[3], im);\n" \
"}\n" \
"\n" \
"INLINE void _square4x2v4(const uint2_32 pq, uint4_32 z[2], const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	for (sz_t i = 0; i < 2; ++i)\n" \
"	{\n" \
"		FWD2v2(z[i].s01, z[i].s23, w2[i]);\n" \
"		SQR2(z[i].s0, z[i].s1, w2[i]); SQR2N(z[i].s2, z[i].s3, w2[i]);\n" \
"		BCK2v2(z[i].s01, z[i].s23, win2[i]);\n" \
"	}\n" \
"}\n" \
"\n" \
"INLINE void _square8v4(const uint2_32 pq, uint4_32 z[2], const uint_32 w1, const uint_32 win1, const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v4(z[0], z[1], w1);\n" \
"	_square4x2v4(pq, z, w2, win2);\n" \
"	BCK2v4(z[0], z[1], win1);\n" \
"}\n" \
"\n" \
"INLINE void _fwd4x2v4(const uint2_32 pq, uint4_32 z[2], const uint_32 w2[2])\n" \
"{\n" \
"	for (sz_t i = 0; i < 2; ++i) FWD2v2(z[i].s01, z[i].s23, w2[i]);\n" \
"}\n" \
"\n" \
"INLINE void _fwd8v4(const uint2_32 pq, uint4_32 z[2], const uint_32 w1, const uint_32 w2[2])\n" \
"{\n" \
"	FWD2v4(z[0], z[1], w1);\n" \
"	_fwd4x2v4(pq, z, w2);\n" \
"}\n" \
"\n" \
"INLINE void _mul4x2v4(const uint2_32 pq, uint4_32 z[2], const uint4_32 zp[2], const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	for (sz_t i = 0; i < 2; ++i)\n" \
"	{\n" \
"		FWD2v2(z[i].s01, z[i].s23, w2[i]);\n" \
"		MUL2(z[i].s0, z[i].s1, zp[i].s0, zp[i].s1, w2[i]); MUL2N(z[i].s2, z[i].s3, zp[i].s2, zp[i].s3, w2[i]);\n" \
"		BCK2v2(z[i].s01, z[i].s23, win2[i]);\n" \
"	}\n" \
"}\n" \
"\n" \
"INLINE void _mul8v4(const uint2_32 pq, uint4_32 z[2], const uint4_32 zp[2], const uint_32 w1, const uint_32  win1, const uint_32 w2[2], const uint_32 win2[2])\n" \
"{\n" \
"	FWD2v4(z[0], z[1], w1);\n" \
"	_mul4x2v4(pq, z, zp, w2, win2);\n" \
"	BCK2v4(z[0], z[1], win1);\n" \
"}\n" \
"\n" \
"// --- inverse of roots is wi[s + j] or w[s + s - j - 1] ---\n" \
"\n" \
"#define DECLARE_W1(sj)			const uint_32 w1 = w[sj];\n" \
"#define DECLARE_W2(sj)			uint_32 w2[2]; { const uint2_32 t = ((__global const uint2_32 *)w)[sj]; w2[0] = t.s0; w2[1] = t.s1; }\n" \
"#define DECLARE_W12(sj)			DECLARE_W1(sj); DECLARE_W2(sj);\n" \
"#define DECLARE_W1_2(sj)		uint_32 w1[2]; { const uint2_32 t = ((__global const uint2_32 *)w)[sj]; w1[0] = t.s0; w1[1] = t.s1; }\n" \
"#define DECLARE_W2_4(sj)		uint_32 w2[4]; { const uint4_32 t = ((__global const uint4_32 *)w)[sj]; w2[0] = t.s0; w2[1] = t.s1; w2[2] = t.s2; w2[3] = t.s3; }\n" \
"#define DECLARE_W12_24(sj)		DECLARE_W1_2(sj); DECLARE_W2_4(sj);\n" \
"\n" \
"#define DECLARE_WIN1(sji)		const uint_32 win1 = wi[sji];\n" \
"#if defined(USE_WI)\n" \
"#define DECLARE_IVAR(s, j)		const sz_t sji = s + j; __global const uint_32 * restrict const wi = &w[WI_SHFT];\n" \
"#define DECLARE_WIN2(sji)		uint_32 win2[2]; { const uint2_32 t = ((__global const uint2_32 *)wi)[sji]; win2[0] = t.s0; win2[1] = t.s1; }\n" \
"#define DECLARE_WIN1_2(sji)		uint_32 win1[2]; { const uint2_32 t = ((__global const uint2_32 *)wi)[sji]; win1[0] = t.s0; win1[1] = t.s1; }\n" \
"#define DECLARE_WIN2_4(sji)		uint_32 win2[4]; { const uint4_32 t = ((__global const uint4_32 *)wi)[sji]; win2[0] = t.s0; win2[1] = t.s1; win2[2] = t.s2; win2[3] = t.s3; }\n" \
"#else\n" \
"#define DECLARE_IVAR(s, j)		const sz_t sji = s + s - j - 1; __global const uint_32 * restrict const wi = w;\n" \
"#define DECLARE_WIN2(sji)		uint_32 win2[2]; { const uint2_32 t = ((__global const uint2_32 *)wi)[sji]; win2[0] = t.s1; win2[1] = t.s0; }\n" \
"#define DECLARE_WIN1_2(sji)		uint_32 win1[2]; { const uint2_32 t = ((__global const uint2_32 *)wi)[sji]; win1[0] = t.s1; win1[1] = t.s0; }\n" \
"#define DECLARE_WIN2_4(sji)		uint_32 win2[4]; { const uint4_32 t = ((__global const uint4_32 *)wi)[sji]; win2[0] = t.s3; win2[1] = t.s2; win2[2] = t.s1; win2[3] = t.s0; }\n" \
"#endif\n" \
"#define DECLARE_WIN12(sj)		DECLARE_WIN1(sj); DECLARE_WIN2(sj);\n" \
"#define DECLARE_WIN12_24(sj)	DECLARE_WIN1_2(sj); DECLARE_WIN2_4(sj);\n" \
"\n" \
"// --- vector size (1, 2 or 4) ---\n" \
"\n" \
"#if VSIZE == 4\n" \
"#define VTYPE				uint4_32\n" \
"#define _loadg				_loadg4\n" \
"#define _loadl				_loadl4\n" \
"#define _storeg				_storeg4\n" \
"#define _storel				_storel4\n" \
"#define _forward4			_forward4x4\n" \
"#define _backward4			_backward4x4\n" \
"#define _forward4_0			_forward4x4_0\n" \
"#define _backward4_0		_backward4x4_0\n" \
"#elif VSIZE == 2\n" \
"#define VTYPE				uint2_32\n" \
"#define _loadg				_loadg2\n" \
"#define _loadl				_loadl2\n" \
"#define _storeg				_storeg2\n" \
"#define _storel				_storel2\n" \
"#define _forward4			_forward4x2\n" \
"#define _backward4			_backward4x2\n" \
"#define _forward4_0			_forward4x2_0\n" \
"#define _backward4_0		_backward4x2_0\n" \
"#else\n" \
"#define VTYPE				uint_32\n" \
"#define _loadg				_loadg1\n" \
"#define _loadl				_loadl1\n" \
"#define _storeg				_storeg1\n" \
"#define _storel				_storel1\n" \
"#define _forward4			_forward4x1\n" \
"#define _backward4			_backward4x1\n" \
"#define _forward4_0			_forward4x1_0\n" \
"#define _backward4_0		_backward4x1_0\n" \
"#endif\n" \
"\n" \
"// --- transform/inline global mem ---\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"\n" \
"INLINE void forward4io(const uint2_32 pq, const sz_t m, __global VTYPE * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, m);\n" \
"	_forward4(pq, zl, w1, w2);\n" \
"	_storeg(4, z, m, zl);\n" \
"}\n" \
"\n" \
"INLINE void backward4io(const uint2_32 pq, const sz_t m, __global VTYPE * restrict const z, __global const uint_32 * restrict const wi, const sz_t sji)\n" \
"{\n" \
"	DECLARE_WIN12(sji);\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, m);\n" \
"	_backward4(pq, zl, win1, win2);\n" \
"	_storeg(4, z, m, zl);\n" \
"}\n" \
"\n" \
"INLINE void forward4io_0(const uint2_32 pq, const uint4_32 f0, __global VTYPE * restrict const z)\n" \
"{\n" \
"	const sz_t m = N_SZ / 4 / VSIZE;\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, m);\n" \
"	_forward4_0(pq, f0, zl);\n" \
"	_storeg(4, z, m, zl);\n" \
"}\n" \
"\n" \
"INLINE void backwardio_0(const uint2_32 pq, const uint4_32 b0, __global VTYPE * restrict const z)\n" \
"{\n" \
"	const sz_t m = N_SZ / 4 / VSIZE;\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, m);\n" \
"	_backward4_0(pq, b0, zl);\n" \
"	_storeg(4, z, m, zl);\n" \
"}\n" \
"\n" \
"// --- v1\n" \
"\n" \
"INLINE void square2x2io(const uint2_32 pq, __global uint_32 * restrict const z, const uint_32 w)\n" \
"{\n" \
"	uint_32 zl[4]; _loadg1(4, zl, z, 1);\n" \
"	_square2x2(pq, zl, w);\n" \
"	_storeg1(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square4x1io(const uint2_32 pq, __global uint_32 * restrict const z, const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	uint_32 zl[4]; _loadg1(4, zl, z, 1);\n" \
"	_square4(pq, zl, w, win);\n" \
"	_storeg1(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x1io(const uint2_32 pq, __global uint_32 * restrict const z, const uint_32 w)\n" \
"{\n" \
"	uint_32 zl[4]; _loadg1(4, zl, z, 1);\n" \
"	_fwd4(pq, zl, w);\n" \
"	_storeg1(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul2x2io(const uint2_32 pq, __global uint_32 * restrict const z, const __global uint_32 * restrict const zp, const uint_32 w)\n" \
"{\n" \
"	uint_32 zpl[4]; _loadg1(4, zpl, zp, 1);\n" \
"	uint_32 zl[4]; _loadg1(4, zl, z, 1);\n" \
"	_mul2x2(pq, zl, zpl, w);\n" \
"	_storeg1(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul4x1io(const uint2_32 pq, __global uint_32 * restrict const z, const __global uint_32 * restrict const zp, const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	uint_32 zpl[4]; _loadg1(4, zpl, zp, 1);\n" \
"	uint_32 zl[4]; _loadg1(4, zl, z, 1);\n" \
"	_mul4(pq, zl, zpl, w, win);\n" \
"	_storeg1(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v2\n" \
"\n" \
"INLINE void square4x2io(const uint2_32 pq, __global uint2_32 * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	DECLARE_WIN2(sji);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_square4x2(pq, zl, w2, win2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square8x1io(const uint2_32 pq, __global uint2_32 * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	DECLARE_WIN12(sji);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_square8(pq, zl, w1, win1, w2, win2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2io(const uint2_32 pq, __global uint2_32 * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_fwd4x2(pq, zl, w2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd8x1io(const uint2_32 pq, __global uint2_32 * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_fwd8(pq, zl, w1, w2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul4x2io(const uint2_32 pq, __global uint2_32 * restrict const z, const __global uint2_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	DECLARE_WIN2(sji);\n" \
"	uint2_32 zpl[4]; _loadg2(4, zpl, zp, 1);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_mul4x2(pq, zl, zpl, w2, win2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul8x1io(const uint2_32 pq, __global uint2_32 * restrict const z, const __global uint2_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	DECLARE_WIN12(sji);\n" \
"	uint2_32 zpl[4]; _loadg2(4, zpl, zp, 1);\n" \
"	uint2_32 zl[4]; _loadg2(4, zl, z, 1);\n" \
"	_mul8(pq, zl, zpl, w1, win1, w2, win2);\n" \
"	_storeg2(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v4\n" \
"\n" \
"INLINE void square4x4io(const uint2_32 pq, __global uint4_32 * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	DECLARE_WIN2_4(sji);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_square4x2v4(pq, &zl[0], &w2[0], &win2[0]);\n" \
"	_square4x2v4(pq, &zl[2], &w2[2], &win2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square8x2io(const uint2_32 pq, __global uint4_32 * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	DECLARE_WIN12_24(sji);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_square8v4(pq, &zl[0], w1[0], win1[0], &w2[0], &win2[0]);\n" \
"	_square8v4(pq, &zl[2], w1[1], win1[1], &w2[2], &win2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x4io(const uint2_32 pq, __global uint4_32 * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_fwd4x2v4(pq, &zl[0], &w2[0]);\n" \
"	_fwd4x2v4(pq, &zl[2], &w2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd8x2io(const uint2_32 pq, __global uint4_32 * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_fwd8v4(pq, &zl[0], w1[0], &w2[0]);\n" \
"	_fwd8v4(pq, &zl[2], w1[1], &w2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul4x4io(const uint2_32 pq, __global uint4_32 * restrict const z, const __global uint4_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	DECLARE_WIN2_4(sji);\n" \
"	uint4_32 zpl[4]; _loadg4(4, zpl, zp, 1);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_mul4x2v4(pq, &zl[0], &zpl[0], &w2[0], &win2[0]);\n" \
"	_mul4x2v4(pq, &zl[2], &zpl[2], &w2[2], &win2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul8x2io(const uint2_32 pq, __global uint4_32 * restrict const z, const __global uint4_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	DECLARE_WIN12_24(sji);\n" \
"	uint4_32 zpl[4]; _loadg4(4, zpl, zp, 1);\n" \
"	uint4_32 zl[4]; _loadg4(4, zl, z, 1);\n" \
"	_mul8v4(pq, &zl[0], &zpl[0], w1[0], win1[0], &w2[0], &win2[0]);\n" \
"	_mul8v4(pq, &zl[2], &zpl[2], w1[1], win1[1], &w2[2], &win2[2]);\n" \
"	_storeg4(4, z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v1, v2, v4\n" \
"\n" \
"INLINE void square4io(const uint2_32 pq, __global VTYPE * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	square4x4io(pq, z, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	square4x2io(pq, z, w, wi, sj, sji);\n" \
"#else\n" \
"	square4x1io(pq, z, w[sj], wi[sji]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void fwd4io(const uint2_32 pq, __global VTYPE * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	fwd4x4io(pq, z, w, sj);\n" \
"#elif VSIZE == 2\n" \
"	fwd4x2io(pq, z, w, sj);\n" \
"#else\n" \
"	fwd4x1io(pq, z, w[sj]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void mul4io(const uint2_32 pq, __global VTYPE * restrict const z, const __global VTYPE * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	mul4x4io(pq, z, zp, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	mul4x2io(pq, z, zp, w, wi, sj, sji);\n" \
"#else\n" \
"	mul4x1io(pq, z, zp, w[sj], wi[sji]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"// --- v2, v4\n" \
"\n" \
"INLINE void square8io(const uint2_32 pq, __global VTYPE * restrict const z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	square8x2io(pq, z, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	square8x1io(pq, z, w, wi, sj, sji);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void fwd8io(const uint2_32 pq, __global VTYPE * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	fwd8x2io(pq, z, w, sj);\n" \
"#elif VSIZE == 2\n" \
"	fwd8x1io(pq, z, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void mul8io(const uint2_32 pq, __global VTYPE * restrict const z, const __global VTYPE * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	mul8x2io(pq, z, zp, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	mul8x1io(pq, z, zp, w, wi, sj, sji);\n" \
"#endif\n" \
"}\n" \
"\n" \
"#endif // ALL_FUNC\n" \
"\n" \
"// --- transform/inline local & global mem ---\n" \
"\n" \
"INLINE void forward_4(const uint2_32 pq, const sz_t m, __local VTYPE * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, m);\n" \
"	_forward4(pq, zl, w1, w2);\n" \
"	_storel(4, Z, m, zl);\n" \
"}\n" \
"\n" \
"INLINE void forward_4i(const uint2_32 pq, const sz_t ml, __local VTYPE * restrict const Z, const sz_t mg,\n" \
"	__global const VTYPE * restrict const z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, mg);\n" \
"	_forward4(pq, zl, w1, w2);\n" \
"	_storel(4, Z, ml, zl);\n" \
"}\n" \
"\n" \
"INLINE void forward_4i_0(const uint2_32 pq, const uint4_32 f0, const sz_t ml, __local VTYPE * restrict const Z,\n" \
"	const sz_t mg, __global const VTYPE * restrict const z)\n" \
"{\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, mg);\n" \
"	_forward4_0(pq, f0, zl);\n" \
"	_storel(4, Z, ml, zl);\n" \
"}\n" \
"\n" \
"INLINE void forward_4o(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z, const sz_t ml,\n" \
"	__local const VTYPE * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, ml);\n" \
"	_forward4(pq, zl, w1, w2);\n" \
"	_storeg(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void backward_4(const uint2_32 pq, const sz_t m, __local VTYPE * restrict const Z, __global const uint_32 * restrict const wi, const sz_t sji)\n" \
"{\n" \
"	DECLARE_WIN12(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, m);\n" \
"	_backward4(pq, zl, win1, win2);\n" \
"	_storel(4, Z, m, zl);\n" \
"}\n" \
"\n" \
"INLINE void backward_4i(const uint2_32 pq, const sz_t ml, __local VTYPE * restrict const Z, const sz_t mg,\n" \
"	__global const VTYPE * restrict const z, __global const uint_32 * restrict const wi, const sz_t sji)\n" \
"{\n" \
"	DECLARE_WIN12(sji);\n" \
"	VTYPE zl[4]; _loadg(4, zl, z, mg);\n" \
"	_backward4(pq, zl, win1, win2);\n" \
"	_storel(4, Z, ml, zl);\n" \
"}\n" \
"\n" \
"INLINE void backward_4o(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z, const sz_t ml,\n" \
"	__local const VTYPE * restrict const Z, __global const uint_32 * restrict const wi, const sz_t sji)\n" \
"{\n" \
"	DECLARE_WIN12(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, ml);\n" \
"	_backward4(pq, zl, win1, win2);\n" \
"	_storeg(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void backward_4o_0(const uint2_32 pq, const uint4_32 b0, const sz_t mg, __global VTYPE * restrict const z,\n" \
"	const sz_t ml, __local const VTYPE * restrict const Z)\n" \
"{\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, ml);\n" \
"	_backward4_0(pq, b0, zl);\n" \
"	_storeg(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"// --- v1\n" \
"\n" \
"INLINE void square_2x2(const uint2_32 pq, __local uint_32 * restrict const Z, const uint_32 w)\n" \
"{\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint_32 zl[4]; _loadl1(4, zl, Z, 1);\n" \
"	_square2x2(pq, zl, w);\n" \
"	_storel1(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square_4x1(const uint2_32 pq, __local uint_32 * restrict const Z, const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint_32 zl[4]; _loadl1(4, zl, Z, 1);\n" \
"	_square4(pq, zl, w, win);\n" \
"	_storel1(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void write_4(const sz_t mg, __global VTYPE * restrict const z, __local const VTYPE * restrict const Z)\n" \
"{\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	VTYPE zl[4]; _loadl(4, zl, Z, 1);\n" \
"	_storeg(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x1_write(const uint2_32 pq, const sz_t mg, __global uint_32 * restrict const z,\n" \
"	__local const uint_32 * restrict const Z, const uint_32 w)\n" \
"{\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint_32 zl[4]; _loadl1(4, zl, Z, 1);\n" \
"	_fwd4(pq, zl, w);\n" \
"	_storeg1(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_2x2(const uint2_32 pq, __local uint_32 * restrict const Z, const sz_t mg,\n" \
"	__global const uint_32 * restrict const zp, const uint_32 w)\n" \
"{\n" \
"	uint_32 zpl[4]; _loadg1(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint_32 zl[4]; _loadl1(4, zl, Z, 1);\n" \
"	_mul2x2(pq, zl, zpl, w);\n" \
"	_storel1(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_4x1(const uint2_32 pq, __local uint_32 * restrict const Z, const sz_t mg,\n" \
"	__global const uint_32 * restrict const zp, const uint_32 w, const uint_32 win)\n" \
"{\n" \
"	uint_32 zpl[4]; _loadg1(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint_32 zl[4]; _loadl1(4, zl, Z, 1);\n" \
"	_mul4(pq, zl, zpl, w, win);\n" \
"	_storel1(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v2\n" \
"\n" \
"INLINE void square_4x2(const uint2_32 pq, __local uint2_32 * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	DECLARE_WIN2(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_square4x2(pq, zl, w2, win2);\n" \
"	_storel2(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square_8x1(const uint2_32 pq, __local uint2_32 * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	DECLARE_WIN12(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_square8(pq, zl, w1, win1, w2, win2);\n" \
"	_storel2(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x2_write(const uint2_32 pq, const sz_t mg, __global uint2_32 * restrict const z,\n" \
"	__local const uint2_32 * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_fwd4x2(pq, zl, w2);\n" \
"	_storeg2(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd8x1_write(const uint2_32 pq, const sz_t mg, __global uint2_32 * restrict const z,\n" \
"	__local const uint2_32 * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_fwd8(pq, zl, w1, w2);\n" \
"	_storeg2(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_4x2(const uint2_32 pq, __local uint2_32 * restrict const Z, const sz_t mg, const __global uint2_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2(sj);\n" \
"	DECLARE_WIN2(sji);\n" \
"	uint2_32 zpl[4]; _loadg2(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_mul4x2(pq, zl, zpl, w2, win2);\n" \
"	_storel2(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_8x1(const uint2_32 pq, __local uint2_32 * restrict const Z, const sz_t mg, const __global uint2_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12(sj);\n" \
"	DECLARE_WIN12(sji);\n" \
"	uint2_32 zpl[4]; _loadg2(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint2_32 zl[4]; _loadl2(4, zl, Z, 1);\n" \
"	_mul8(pq, zl, zpl, w1, win1, w2, win2);\n" \
"	_storel2(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v4\n" \
"\n" \
"INLINE void square_4x4(const uint2_32 pq, __local uint4_32 * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	DECLARE_WIN2_4(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_square4x2v4(pq, &zl[0], &w2[0], &win2[0]);\n" \
"	_square4x2v4(pq, &zl[2], &w2[2], &win2[2]);\n" \
"	_storel4(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void square_8x2(const uint2_32 pq, __local uint4_32 * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	DECLARE_WIN12_24(sji);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_square8v4(pq, &zl[0], w1[0], win1[0], &w2[0], &win2[0]);\n" \
"	_square8v4(pq, &zl[2], w1[1], win1[1], &w2[2], &win2[2]);\n" \
"	_storel4(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd4x4_write(const uint2_32 pq, const sz_t mg, __global uint4_32 * restrict const z,\n" \
"	__local const uint4_32 * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_fwd4x2v4(pq, &zl[0], &w2[0]);\n" \
"	_fwd4x2v4(pq, &zl[2], &w2[2]);\n" \
"	_storeg4(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void fwd8x2_write(const uint2_32 pq, const sz_t mg, __global uint4_32 * restrict const z,\n" \
"	__local const uint4_32 * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_fwd8v4(pq, &zl[0], w1[0], &w2[0]);\n" \
"	_fwd8v4(pq, &zl[2], w1[1], &w2[2]);\n" \
"	_storeg4(4, z, mg, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_4x4(const uint2_32 pq, __local uint4_32 * restrict const Z, const sz_t mg, const __global uint4_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W2_4(sj);\n" \
"	DECLARE_WIN2_4(sji);\n" \
"	uint4_32 zpl[4]; _loadg4(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_mul4x2v4(pq, &zl[0], &zpl[0], &w2[0], &win2[0]);\n" \
"	_mul4x2v4(pq, &zl[2], &zpl[2], &w2[2], &win2[2]);\n" \
"	_storel4(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"INLINE void mul_8x2(const uint2_32 pq, __local uint4_32 * restrict const Z, const sz_t mg, const __global uint4_32 * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"	DECLARE_W12_24(sj);\n" \
"	DECLARE_WIN12_24(sji);\n" \
"	uint4_32 zpl[4]; _loadg4(4, zpl, zp, mg);\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"	uint4_32 zl[4]; _loadl4(4, zl, Z, 1);\n" \
"	_mul8v4(pq, &zl[0], &zpl[0], w1[0], win1[0], &w2[0], &win2[0]);\n" \
"	_mul8v4(pq, &zl[2], &zpl[2], w1[1], win1[1], &w2[2], &win2[2]);\n" \
"	_storel4(4, Z, 1, zl);\n" \
"}\n" \
"\n" \
"// --- v1, v2, v4 -- no barrier\n" \
"\n" \
"INLINE void square_4(const uint2_32 pq, __local VTYPE * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	square_4x4(pq, Z, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	square_4x2(pq, Z, w, wi, sj, sji);\n" \
"#else\n" \
"	square_4x1(pq, Z, w[sj], wi[sji]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void fwd4_write(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z,\n" \
"	__local const VTYPE * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	fwd4x4_write(pq, mg, z, Z, w, sj);\n" \
"#elif VSIZE == 2\n" \
"	fwd4x2_write(pq, mg, z, Z, w, sj);\n" \
"#else\n" \
"	fwd4x1_write(pq, mg, z, Z, w[sj]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void mul_4(const uint2_32 pq, __local VTYPE * restrict const Z, const sz_t mg, const __global VTYPE * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	mul_4x4(pq, Z, mg, zp, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	mul_4x2(pq, Z, mg, zp, w, wi, sj, sji);\n" \
"#else\n" \
"	mul_4x1(pq, Z, mg, zp, w[sj], wi[sji]);\n" \
"#endif\n" \
"}\n" \
"\n" \
"// --- v2, v4 -- no barrier\n" \
"\n" \
"INLINE void square_8(const uint2_32 pq, __local VTYPE * restrict const Z,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	square_8x2(pq, Z, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	square_8x1(pq, Z, w, wi, sj, sji);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void fwd8_write(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z,\n" \
"	__local const VTYPE * restrict const Z, __global const uint_32 * restrict const w, const sz_t sj)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	fwd8x2_write(pq, mg, z, Z, w, sj);\n" \
"#elif VSIZE == 2\n" \
"	fwd8x1_write(pq, mg, z, Z, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE void mul_8(const uint2_32 pq, __local VTYPE * restrict const Z, const sz_t mg, const __global VTYPE * restrict const zp,\n" \
"	__global const uint_32 * restrict const w, __global const uint_32 * restrict const wi, const sz_t sj, const sz_t sji)\n" \
"{\n" \
"#if VSIZE == 4\n" \
"	mul_8x2(pq, Z, mg, zp, w, wi, sj, sji);\n" \
"#elif VSIZE == 2\n" \
"	mul_8x1(pq, Z, mg, zp, w, wi, sj, sji);\n" \
"#endif\n" \
"}\n" \
"\n" \
"// --- transform/macro ---\n" \
"\n" \
"#define DECLARE_VAR_REGv1() \\\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid >> (LN_SZ - 2), mid = gid & ~((N_SZ / 4) - 1), id = gid %  (N_SZ / 4); \\\n" \
"	const uint2_32 pq = g_pq[lid]; \\\n" \
"	__global uint_32 * restrict const z = &zg[4 * mid]; \\\n" \
"	__global const uint_32 * restrict const w = &wg[lid * W_SHFT];\n" \
"\n" \
"#define DECLARE_VARP_REGv1() \\\n" \
"	__global const uint_32 * restrict const zp = &zpg[4 * mid];\n" \
"\n" \
"#define DECLARE_VAR_REGv2() \\\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid >> (LN_SZ - 3), mid = gid & ~((N_SZ / 8) - 1), id = gid %  (N_SZ / 8); \\\n" \
"	const uint2_32 pq = g_pq[lid]; \\\n" \
"	__global uint2_32 * restrict const z = &zg[4 * mid]; \\\n" \
"	__global const uint_32 * restrict const w = &wg[lid * W_SHFT];\n" \
"\n" \
"#define DECLARE_VARP_REGv2() \\\n" \
"	__global const uint2_32 * restrict const zp = &zpg[4 * mid];\n" \
"\n" \
"#define DECLARE_VAR_REGv4() \\\n" \
"	const sz_t gid = (sz_t)get_global_id(0), lid = gid >> (LN_SZ - 4), mid = gid & ~((N_SZ / 16) - 1), id = gid %  (N_SZ / 16); \\\n" \
"	const uint2_32 pq = g_pq[lid]; \\\n" \
"	__global uint4_32 * restrict const z = &zg[4 * mid]; \\\n" \
"	__global const uint_32 * restrict const w = &wg[lid * W_SHFT];\n" \
"\n" \
"#define DECLARE_VARP_REGv4() \\\n" \
"	__global const uint4_32 * restrict const zp = &zpg[4 * mid];\n" \
"\n" \
"#if VSIZE == 4\n" \
"#define DECLARE_VAR_REG		DECLARE_VAR_REGv4\n" \
"#define DECLARE_VARP_REG	DECLARE_VARP_REGv4\n" \
"#elif VSIZE == 2\n" \
"#define DECLARE_VAR_REG		DECLARE_VAR_REGv2\n" \
"#define DECLARE_VARP_REG	DECLARE_VARP_REGv2\n" \
"#else\n" \
"#define DECLARE_VAR_REG		DECLARE_VAR_REGv1\n" \
"#define DECLARE_VARP_REG	DECLARE_VARP_REGv1\n" \
"#endif\n" \
"\n" \
"// --- transform without local mem ---\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"\n" \
"__kernel\n" \
"void forward4(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t m = (sz_t)(1) << lm, j = id >> lm, k = 3 * (id & ~(m - 1)) + id;\n" \
"	forward4io(pq, m, &z[k], w, s + j);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void backward4(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t m = (sz_t)(1) << lm, j = id >> lm, k = 3 * (id & ~(m - 1)) + id; DECLARE_IVAR(s, j);\n" \
"	backward4io(pq, m, &z[k], wi, sji);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void forward4_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t k = id;\n" \
"	forward4io_0(pq, g_f0[lid], &z[k]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void backward4_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t k = id;\n" \
"	backwardio_0(pq, g_b0[lid], &z[k]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void square2x2(__global uint_32 * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REGv1();\n" \
"	const sz_t j = id, k = 4 * id;\n" \
"	square2x2io(pq, &z[k], w[N_SZ / 4 + j]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void square4(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j);\n" \
"	square4io(pq, &z[k], w, wi, sj, sji);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void fwd4p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j;\n" \
"	fwd4io(pq, &z[k], w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void mul4(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	DECLARE_VARP_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j);\n" \
"	mul4io(pq, &z[k], &zp[k], w, wi, sj, sji);\n" \
"}\n" \
"\n" \
"// --- v1\n" \
"\n" \
"__kernel\n" \
"void mul2x2(__global uint_32 * restrict const zg, __global const uint_32 * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REGv1();\n" \
"	DECLARE_VARP_REGv1();\n" \
"	const sz_t j = id, k = 4 * id;\n" \
"	mul2x2io(pq, &z[k], &zp[k], w[N_SZ / 4 + j]);\n" \
"}\n" \
"\n" \
"// --- v2, v4\n" \
"\n" \
"__kernel\n" \
"void square8(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j);\n" \
"	square8io(pq, &z[k], w, wi, sj, sji);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void fwd8p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j;\n" \
"	fwd8io(pq, &z[k], w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void mul8(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_REG();\n" \
"	DECLARE_VARP_REG();\n" \
"	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j);\n" \
"	mul8io(pq, &z[k], &zp[k], w, wi, sj, sji);\n" \
"}\n" \
"\n" \
"#endif // ALL_FUNC\n" \
"\n" \
"// --- transform ---\n" \
"\n" \
"#if !defined(SHORT_FUNC)\n" \
"\n" \
"#define DECLARE_VAR(B_N, CHUNK_N) \\\n" \
"	/* threadIdx < B_N */ \\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (B_N * CHUNK_N), group_id = id / (B_N * CHUNK_N); \\\n" \
"	const sz_t i = local_id, chunk_idx = i % CHUNK_N, threadIdx = i / CHUNK_N, blockIdx = group_id * CHUNK_N + chunk_idx; \\\n" \
"	__local VTYPE * const Zi = &Z[chunk_idx]; \\\n" \
"	\\\n" \
"	const sz_t blockIdx_m = blockIdx >> lm, idx_m = blockIdx_m * B_N + threadIdx; \\\n" \
"	const sz_t blockIdx_mm = blockIdx_m << lm, idx_mm = idx_m << lm; \\\n" \
"	\\\n" \
"	const sz_t ki = blockIdx + blockIdx_mm * (B_N * 3 - 1) + idx_mm, ko = blockIdx - blockIdx_mm + idx_mm * 4; \\\n" \
"	\\\n" \
"	const sz_t sj = s + idx_m; DECLARE_IVAR(s, idx_m);\n" \
"\n" \
"#define DECLARE_VAR_FORWARD() \\\n" \
"	__global VTYPE * restrict const zi = &z[ki]; \\\n" \
"	__global VTYPE * restrict const zo = &z[ko];\n" \
"\n" \
"#define DECLARE_VAR_BACKWARD() \\\n" \
"	__global VTYPE * restrict const zi = &z[ko]; \\\n" \
"	__global VTYPE * restrict const zo = &z[ki];\n" \
"\n" \
"#define FORWARD_I(B_N, CHUNK_N) \\\n" \
"	DECLARE_VAR(B_N, CHUNK_N); \\\n" \
"	DECLARE_VAR_FORWARD(); \\\n" \
"	\\\n" \
"	forward_4i(pq, B_N * CHUNK_N, &Z[i], B_N << lm, zi, w, sj / B_N);\n" \
"\n" \
"#define FORWARD_I_0(B_N, CHUNK_N) \\\n" \
"	DECLARE_VAR(B_N, CHUNK_N); \\\n" \
"	DECLARE_VAR_FORWARD(); \\\n" \
"	\\\n" \
"	forward_4i_0(pq, g_f0[lid], B_N * CHUNK_N, &Z[i], B_N << lm, zi);\n" \
"\n" \
"#define BACKWARD_I(B_N, CHUNK_N) \\\n" \
"	DECLARE_VAR(B_N, CHUNK_N); \\\n" \
"	DECLARE_VAR_BACKWARD(); \\\n" \
"	\\\n" \
"	backward_4i(pq, 1 * CHUNK_N, &Zi[CHUNK_N * 4 * threadIdx], (sz_t)1 << lm, zi, wi, sji / 1);\n" \
"\n" \
"// -----------------\n" \
"\n" \
"#define B_64	(64 / 4)\n" \
"\n" \
"#if MAX_WG_SZ >= B_64 * CHUNK64\n" \
"#define ATTR_64() \\\n" \
"	__attribute__((reqd_work_group_size(B_64 * CHUNK64, 1, 1)))\n" \
"#else\n" \
"#define ATTR_64()\n" \
"#endif\n" \
"\n" \
"#define FORWARD_64() \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	forward_4(pq, 4 * CHUNK64, &Zi[CHUNK64 * k4], w, sj / 4); \\\n" \
"	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK64, &Zi[CHUNK64 * 4 * threadIdx], w, sj / 1);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void forward64(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	__local VTYPE Z[4 * B_64 * CHUNK64];\n" \
"	FORWARD_I(B_64, CHUNK64);\n" \
"	FORWARD_64();\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void forward64_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 6; const unsigned int s = 64 / 4;\n" \
"	__local VTYPE Z[4 * B_64 * CHUNK64];\n" \
"	FORWARD_I_0(B_64, CHUNK64);\n" \
"	FORWARD_64();\n" \
"}\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void forward64_9(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = 9 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;\n" \
"	__local VTYPE Z[4 * B_64 * CHUNK64];\n" \
"	FORWARD_I(B_64, CHUNK64);\n" \
"	FORWARD_64();\n" \
"}\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void forward64_11(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = 11 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;\n" \
"	__local VTYPE Z[4 * B_64 * CHUNK64];\n" \
"	FORWARD_I(B_64, CHUNK64);\n" \
"	FORWARD_64();\n" \
"}\n" \
"\n" \
"#define BACKWARD_64() \\\n" \
"	__local VTYPE Z[4 * B_64 * CHUNK64]; \\\n" \
"	BACKWARD_I(B_64, CHUNK64); \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	backward_4(pq, 4 * CHUNK64, &Zi[CHUNK64 * k4], wi, sji / 4);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void backward64(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	BACKWARD_64();\n" \
"	backward_4o(pq, B_64 << lm, zo, B_64 * CHUNK64, &Z[i], wi, sji / B_64);\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void backward64_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 6; const unsigned int s = 64 / 4;\n" \
"	BACKWARD_64();\n" \
"	backward_4o_0(pq, g_b0[lid], B_64 << lm, zo, B_64 * CHUNK64, &Z[i]);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void backward64_9(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = 9 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;\n" \
"	BACKWARD_64();\n" \
"	backward_4o(pq, B_64 << lm, zo, B_64 * CHUNK64, &Z[i], wi, sji / B_64);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"ATTR_64()\n" \
"void backward64_11(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = 11 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;\n" \
"	BACKWARD_64();\n" \
"	backward_4o(pq, B_64 << lm, zo, B_64 * CHUNK64, &Z[i], wi, sji / B_64);\n" \
"}\n" \
"\n" \
"// -----------------\n" \
"\n" \
"#define B_256	(256 / 4)\n" \
"\n" \
"#if MAX_WG_SZ >= B_256 * CHUNK256\n" \
"#define ATTR_256() \\\n" \
"	__attribute__((reqd_work_group_size(B_256 * CHUNK256, 1, 1)))\n" \
"#else\n" \
"#define ATTR_256()\n" \
"#endif\n" \
"\n" \
"#define FORWARD_256() \\\n" \
"	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \\\n" \
"	forward_4(pq, 16 * CHUNK256, &Zi[CHUNK256 * k16], w, sj / 16); \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	forward_4(pq, 4 * CHUNK256, &Zi[CHUNK256 * k4], w, sj / 4); \\\n" \
"	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK256, &Zi[CHUNK256 * 4 * threadIdx], w, sj / 1);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_256()\n" \
"void forward256(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	__local VTYPE Z[4 * B_256 * CHUNK256];\n" \
"	FORWARD_I(B_256, CHUNK256);\n" \
"	FORWARD_256();\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_256()\n" \
"void forward256_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 8; const unsigned int s = 256 / 4;\n" \
"	__local VTYPE Z[4 * B_256 * CHUNK256];\n" \
"	FORWARD_I_0(B_256, CHUNK256);\n" \
"	FORWARD_256();\n" \
"}\n" \
"\n" \
"#define BACKWARD_256() \\\n" \
"	__local VTYPE Z[4 * B_256 * CHUNK256]; \\\n" \
"	BACKWARD_I(B_256, CHUNK256); \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	backward_4(pq, 4 * CHUNK256, &Zi[CHUNK256 * k4], wi, sji / 4); \\\n" \
"	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \\\n" \
"	backward_4(pq, 16 * CHUNK256, &Zi[CHUNK256 * k16], wi, sji / 16);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_256()\n" \
"void backward256(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	BACKWARD_256();\n" \
"	backward_4o(pq, B_256 << lm, zo, B_256 * CHUNK256, &Z[i], wi, sji / B_256);\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_256()\n" \
"void backward256_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 8; const unsigned int s = 256 / 4;\n" \
"	BACKWARD_256();\n" \
"	backward_4o_0(pq, g_b0[lid], B_256 << lm, zo, B_256 * CHUNK256, &Z[i]);\n" \
"}\n" \
"\n" \
"// -----------------\n" \
"\n" \
"#define B_1024	(1024 / 4)\n" \
"\n" \
"#if MAX_WG_SZ >= B_1024 * CHUNK1024\n" \
"#define ATTR_1024() \\\n" \
"	__attribute__((reqd_work_group_size(B_1024 * CHUNK1024, 1, 1)))\n" \
"#else\n" \
"#define ATTR_1024()\n" \
"#endif\n" \
"\n" \
"#define FORWARD_1024() \\\n" \
"	const sz_t k64 = ((4 * threadIdx) & ~(4 * 64 - 1)) + (threadIdx % 64); \\\n" \
"	forward_4(pq, 64 * CHUNK1024, &Zi[CHUNK1024 * k64], w, sj / 64); \\\n" \
"	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \\\n" \
"	forward_4(pq, 16 * CHUNK1024, &Zi[CHUNK1024 * k16], w, sj / 16); \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	forward_4(pq, 4 * CHUNK1024, &Zi[CHUNK1024 * k4], w, sj / 4); \\\n" \
"	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK1024, &Zi[CHUNK1024 * 4 * threadIdx], w, sj / 1);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_1024()\n" \
"void forward1024(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	__local VTYPE Z[4 * B_1024 * CHUNK1024];\n" \
"	FORWARD_I(B_1024, CHUNK1024);\n" \
"	FORWARD_1024();\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_1024()\n" \
"void forward1024_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 10; const unsigned int s = 1024 / 4;\n" \
"	__local VTYPE Z[4 * B_1024 * CHUNK1024];\n" \
"	FORWARD_I_0(B_1024, CHUNK1024);\n" \
"	FORWARD_1024();\n" \
"}\n" \
"\n" \
"#define BACKWARD_1024() \\\n" \
"	__local VTYPE Z[4 * B_1024 * CHUNK1024]; \\\n" \
"	BACKWARD_I(B_1024, CHUNK1024); \\\n" \
"	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \\\n" \
"	backward_4(pq, 4 * CHUNK1024, &Zi[CHUNK1024 * k4], wi, sji / 4); \\\n" \
"	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \\\n" \
"	backward_4(pq, 16 * CHUNK1024, &Zi[CHUNK1024 * k16], wi, sji / 16); \\\n" \
"	const sz_t k64 = ((4 * threadIdx) & ~(4 * 64 - 1)) + (threadIdx % 64); \\\n" \
"	backward_4(pq, 64 * CHUNK1024, &Zi[CHUNK1024 * k64], wi, sji / 64);\n" \
"\n" \
"#if defined(ALL_FUNC)\n" \
"__kernel\n" \
"ATTR_1024()\n" \
"void backward1024(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg, const int lm, const unsigned int s)\n" \
"{\n" \
"	BACKWARD_1024();\n" \
"	backward_4o(pq, B_1024 << lm, zo, B_1024 * CHUNK1024, &Z[i], wi, sji / B_1024);\n" \
"}\n" \
"#endif\n" \
"\n" \
"__kernel\n" \
"ATTR_1024()\n" \
"void backward1024_0(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	const int lm = LN_SZ - LVSIZE - 10; const unsigned int s = 1024 / 4;\n" \
"	BACKWARD_1024();\n" \
"	backward_4o_0(pq, g_b0[lid], B_1024 << lm, zo, B_1024 * CHUNK1024, &Z[i]);\n" \
"}\n" \
"\n" \
"// -----------------\n" \
"\n" \
"#define L32S	(32 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_32() \\\n" \
"	__local VTYPE Z[L32S * BLK32]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L32S / 4 * BLK32), group_id = id / (L32S / 4 * BLK32); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i32 = (local_id & ~(L32S / 4 - 1)) * 4, i8 = local_id % (L32S / 4); \\\n" \
"	const sz_t k32 = group_id * L32S * BLK32 + i32 + i8; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k32]; \\\n" \
"	__local VTYPE * const Z32 = &Z[i32]; \\\n" \
"	__local VTYPE * const Zi8 = &Z32[i8]; \\\n" \
"	const sz_t i2 = ((4 * i8) & ~(4 * 2 - 1)) + (i8 % 2); \\\n" \
"	__local VTYPE * const Zi2 = &Z32[i2]; \\\n" \
"	__local VTYPE * const Z4 = &Z32[4 * i8];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L32S / 4 * BLK32\n" \
"	__attribute__((reqd_work_group_size(L32S / 4 * BLK32, 1, 1)))\n" \
"#endif\n" \
"void square32(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_32();\n" \
"\n" \
"	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	square_2x2(pq, Z4, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	square_8(pq, Z4, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4o(pq, L32S / 4, zk, L32S / 4, Zi8, wi, sji / (L32S / 4));\n" \
"}\n" \
"\n" \
"#define L64S	(64 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_64() \\\n" \
"	__local VTYPE Z[L64S * BLK64]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L64S / 4 * BLK64), group_id = id / (L64S / 4 * BLK64); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i64 = (local_id & ~(L64S / 4 - 1)) * 4, i16 = local_id % (L64S / 4); \\\n" \
"	const sz_t k64 = group_id * L64S * BLK64 + i64 + i16; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k64]; \\\n" \
"	__local VTYPE * const Z64 = &Z[i64]; \\\n" \
"	__local VTYPE * const Zi16 = &Z64[i16]; \\\n" \
"	const sz_t i4 = ((4 * i16) & ~(4 * (L64S / 16) - 1)) + (i16 % (L64S / 16)); \\\n" \
"	__local VTYPE * const Zi4 = &Z64[i4]; \\\n" \
"	__local VTYPE * const Z4 = &Z64[4 * i16];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L64S / 4 * BLK64\n" \
"	__attribute__((reqd_work_group_size(L64S / 4 * BLK64, 1, 1)))\n" \
"#endif\n" \
"void square64(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_64();\n" \
"\n" \
"	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));\n" \
"	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));\n" \
"	square_4(pq, Z4, w, wi, sj, sji);\n" \
"	backward_4(pq, L64S / 16, Zi4, wi, sji / (L64S / 16));\n" \
"	backward_4o(pq, L64S / 4, zk, L64S / 4, Zi16, wi, sji / (L64S / 4));\n" \
"}\n" \
"\n" \
"#define L128S	(128 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_128() \\\n" \
"	__local VTYPE Z[L128S * BLK128]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L128S / 4 * BLK128), group_id = id / (L128S / 4 * BLK128); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i128 = (local_id & ~(L128S / 4 - 1)) * 4, i32 = local_id % (L128S / 4); \\\n" \
"	const sz_t k128 = group_id * L128S * BLK128 + i128 + i32; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k128]; \\\n" \
"	__local VTYPE * const Z128 = &Z[i128]; \\\n" \
"	__local VTYPE * const Zi32 = &Z128[i32]; \\\n" \
"	const sz_t i8 = ((4 * i32) & ~(4 * (L128S / 16) - 1)) + (i32 % (L128S / 16)); \\\n" \
"	__local VTYPE * const Zi8 = &Z128[i8]; \\\n" \
"	const sz_t i2 = ((4 * i32) & ~(4 * 2 - 1)) + (i32 % 2); \\\n" \
"	__local VTYPE * const Zi2 = &Z128[i2]; \\\n" \
"	__local VTYPE * const Z4 = &Z128[4 * i32];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L128S / 4 * BLK128\n" \
"	__attribute__((reqd_work_group_size(L128S / 4 * BLK128, 1, 1)))\n" \
"#endif\n" \
"void square128(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_128();\n" \
"\n" \
"	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));\n" \
"	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	square_2x2(pq, Z4, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	square_8(pq, Z4, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L128S / 16, Zi8, wi, sji / (L128S / 16));\n" \
"	backward_4o(pq, L128S / 4, zk, L128S / 4, Zi32, wi, sji / (L128S / 4));\n" \
"}\n" \
"\n" \
"#define L256S	(256 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_256() \\\n" \
"	__local VTYPE Z[L256S * BLK256]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L256S / 4 * BLK256), group_id = id / (L256S / 4 * BLK256); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i256 = (local_id & ~(L256S / 4 - 1)) * 4, i64 = local_id % (L256S / 4); \\\n" \
"	const sz_t k256 = group_id * L256S * BLK256 + i256 + i64; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k256]; \\\n" \
"	__local VTYPE * const Z256 = &Z[i256]; \\\n" \
"	__local VTYPE * const Zi64 = &Z256[i64]; \\\n" \
"	const sz_t i16 = ((4 * i64) & ~(4 * (L256S / 16) - 1)) + (i64 % (L256S / 16)); \\\n" \
"	__local VTYPE * const Zi16 = &Z256[i16]; \\\n" \
"	const sz_t i4 = ((4 * i64) & ~(4 * (L256S / 64) - 1)) + (i64 % (L256S / 64)); \\\n" \
"	__local VTYPE * const Zi4 = &Z256[i4]; \\\n" \
"	__local VTYPE * const Z4 = &Z256[4 * i64];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L256S / 4 * BLK256\n" \
"	__attribute__((reqd_work_group_size(L256S / 4 * BLK256, 1, 1)))\n" \
"#endif\n" \
"void square256(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_256();\n" \
"\n" \
"	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));\n" \
"	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));\n" \
"	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));\n" \
"	square_4(pq, Z4, w, wi, sj, sji);\n" \
"	backward_4(pq, L256S / 64, Zi4, wi, sji / (L256S / 64));\n" \
"	backward_4(pq, L256S / 16, Zi16, wi, sji / (L256S / 16));\n" \
"	backward_4o(pq, L256S / 4, zk, L256S / 4, Zi64, wi, sji / (L256S / 4));\n" \
"}\n" \
"\n" \
"#define L512S	(512 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_512() \\\n" \
"	__local VTYPE Z[L512S * BLK512]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L512S / 4 * BLK512), group_id = id / (L512S / 4 * BLK512); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i512 = (local_id & ~(L512S / 4 - 1)) * 4, i128 = local_id % (L512S / 4); \\\n" \
"	const sz_t k512 = group_id * L512S * BLK512 + i512 + i128; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k512]; \\\n" \
"	__local VTYPE * const Z512 = &Z[i512]; \\\n" \
"	__local VTYPE * const Zi128 = &Z512[i128]; \\\n" \
"	const sz_t i32 = ((4 * i128) & ~(4 * (L512S / 16) - 1)) + (i128 % (L512S / 16)); \\\n" \
"	__local VTYPE * const Zi32 = &Z512[i32]; \\\n" \
"	const sz_t i8 = ((4 * i128) & ~(4 * (L512S / 64) - 1)) + (i128 % (L512S / 64)); \\\n" \
"	__local VTYPE * const Zi8 = &Z512[i8]; \\\n" \
"	const sz_t i2 = ((4 * i128) & ~(4 * 2 - 1)) + (i128 % 2); \\\n" \
"	__local VTYPE * const Zi2 = &Z512[i2]; \\\n" \
"	__local VTYPE * const Z4 = &Z512[4 * i128];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L512S / 4 * BLK512\n" \
"	__attribute__((reqd_work_group_size(L512S / 4 * BLK512, 1, 1)))\n" \
"#endif\n" \
"void square512(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_512();\n" \
"\n" \
"	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));\n" \
"	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));\n" \
"	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	square_2x2(pq, Z4, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	square_8(pq, Z4, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L512S / 64, Zi8, wi, sji / (L512S / 64));\n" \
"	backward_4(pq, L512S / 16, Zi32, wi, sji / (L512S / 16));\n" \
"	backward_4o(pq, L512S / 4, zk, L512S / 4, Zi128, wi, sji / (L512S / 4));\n" \
"}\n" \
"\n" \
"#define L1024S	(1024 / VSIZE)\n" \
"\n" \
"// if BLK1024 != 1 then const sz_t i1024 = (local_id & ~(L1024S / 4 - 1)) * 4, i256 = local_id % (L1024S / 4);\n" \
"// if BLK1024 = 1 then const sz_t i1024 = 0, i256 = local_id;\n" \
"#define DECLARE_VAR_1024() \\\n" \
"	__local VTYPE Z[L1024S * BLK1024]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L1024S / 4 * BLK1024), group_id = id / (L1024S / 4 * BLK1024); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i1024 = 0, i256 = local_id; \\\n" \
"	const sz_t k1024 = group_id * L1024S * BLK1024 + i1024 + i256; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k1024]; \\\n" \
"	__local VTYPE * const Z1024 = &Z[i1024]; \\\n" \
"	__local VTYPE * const Zi256 = &Z1024[i256]; \\\n" \
"	const sz_t i64 = ((4 * i256) & ~(4 * (L1024S / 16) - 1)) + (i256 % (L1024S / 16)); \\\n" \
"	__local VTYPE * const Zi64 = &Z1024[i64]; \\\n" \
"	const sz_t i16 = ((4 * i256) & ~(4 * (L1024S / 64) - 1)) + (i256 % (L1024S / 64)); \\\n" \
"	__local VTYPE * const Zi16 = &Z1024[i16]; \\\n" \
"	const sz_t i4 = ((4 * i256) & ~(4 * (L1024S / 256) - 1)) + (i256 % (L1024S / 256)); \\\n" \
"	__local VTYPE * const Zi4 = &Z1024[i4]; \\\n" \
"	__local VTYPE * const Z4 = &Z1024[4 * i256];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L1024S / 4 * BLK1024\n" \
"	__attribute__((reqd_work_group_size(L1024S / 4 * BLK1024, 1, 1)))\n" \
"#endif\n" \
"void square1024(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_1024();\n" \
"\n" \
"	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));\n" \
"	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));\n" \
"	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));\n" \
"	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));\n" \
"	square_4(pq, Z4, w, wi, sj, sji);\n" \
"	backward_4(pq, L1024S / 256, Zi4, wi, sji / (L1024S / 256));\n" \
"	backward_4(pq, L1024S / 64, Zi16, wi, sji / (L1024S / 64));\n" \
"	backward_4(pq, L1024S / 16, Zi64, wi, sji / (L1024S / 16));\n" \
"	backward_4o(pq, L1024S / 4, zk, L1024S / 4, Zi256, wi, sji / (L1024S / 4));\n" \
"}\n" \
"\n" \
"#define L2048S	(2048 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_2048() \\\n" \
"	__local VTYPE Z[L2048S]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L2048S / 4), group_id = id / (L2048S / 4); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i512 = local_id, k2048 = group_id * L2048S + i512; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k2048]; \\\n" \
"	__local VTYPE * const Zi512 = &Z[i512]; \\\n" \
"	const sz_t i128 = ((4 * i512) & ~(4 * (L2048S / 16) - 1)) + (i512 % (L2048S / 16)); \\\n" \
"	__local VTYPE * const Zi128 = &Z[i128]; \\\n" \
"	const sz_t i32 = ((4 * i512) & ~(4 * (L2048S / 64) - 1)) + (i512 % (L2048S / 64)); \\\n" \
"	__local VTYPE * const Zi32 = &Z[i32]; \\\n" \
"	const sz_t i8 = ((4 * i512) & ~(4 * (L2048S / 256) - 1)) + (i512 % (L2048S / 256)); \\\n" \
"	__local VTYPE * const Zi8 = &Z[i8]; \\\n" \
"	const sz_t i2 = ((4 * i512) & ~(4 * 2 - 1)) + (i512 % 2); \\\n" \
"	__local VTYPE * const Zi2 = &Z[i2]; \\\n" \
"	__local VTYPE * const Z4 = &Z[4 * i512];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L2048S / 4\n" \
"	__attribute__((reqd_work_group_size(L2048S / 4, 1, 1)))\n" \
"#endif\n" \
"void square2048(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_2048();\n" \
"\n" \
"	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));\n" \
"	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));\n" \
"	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));\n" \
"	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	square_2x2(pq, Z4, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	square_8(pq, Z4, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L2048S / 256, Zi8, wi, sji / (L2048S / 256));\n" \
"	backward_4(pq, L2048S / 64, Zi32, wi, sji / (L2048S / 64));\n" \
"	backward_4(pq, L2048S / 16, Zi128, wi, sji / (L2048S / 16));\n" \
"	backward_4o(pq, L2048S / 4, zk, L2048S / 4, Zi512, wi, sji / (L2048S / 4));\n" \
"}\n" \
"\n" \
"#define L4096S	(4096 / VSIZE)\n" \
"\n" \
"#define DECLARE_VAR_4096() \\\n" \
"	__local VTYPE Z[L4096S]; \\\n" \
"	\\\n" \
"	DECLARE_VAR_REG(); \\\n" \
"	const sz_t local_id = id % (L4096S / 4), group_id = id / (L4096S / 4); \\\n" \
"	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j; DECLARE_IVAR(N_SZ / 4 / VSIZE, j); \\\n" \
"	\\\n" \
"	const sz_t i1024 = local_id, k4096 = group_id * L4096S + i1024; \\\n" \
"	\\\n" \
"	__global VTYPE * restrict const zk = &z[k4096]; \\\n" \
"	__local VTYPE * const Zi1024 = &Z[i1024]; \\\n" \
"	const sz_t i256 = ((4 * i1024) & ~(4 * (L4096S / 16) - 1)) + (i1024 % (L4096S / 16)); \\\n" \
"	__local VTYPE * const Zi256 = &Z[i256]; \\\n" \
"	const sz_t i64 = ((4 * i1024) & ~(4 * (L4096S / 64) - 1)) + (i1024 % (L4096S / 64)); \\\n" \
"	__local VTYPE * const Zi64 = &Z[i64]; \\\n" \
"	const sz_t i16 = ((4 * i1024) & ~(4 * (L4096S / 256) - 1)) + (i1024 % (L4096S / 256)); \\\n" \
"	__local VTYPE * const Zi16 = &Z[i16]; \\\n" \
"	const sz_t i4 = ((4 * i1024) & ~(4 * (L4096S / 1024) - 1)) + (i1024 % (L4096S / 1024)); \\\n" \
"	__local VTYPE * const Zi4 = &Z[i4]; \\\n" \
"	__local VTYPE * const Z4 = &Z[4 * i1024];\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L4096S / 4\n" \
"	__attribute__((reqd_work_group_size(L4096S / 4, 1, 1)))\n" \
"#endif\n" \
"void square4096(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_4096();\n" \
"\n" \
"	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));\n" \
"	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));\n" \
"	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));\n" \
"	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));\n" \
"	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));\n" \
"	square_4(pq, Z4, w, wi, sj, sji);\n" \
"	backward_4(pq, L4096S / 1024, Zi4, wi, sji / (L4096S / 1024));\n" \
"	backward_4(pq, L4096S / 256, Zi16, wi, sji / (L4096S / 256));\n" \
"	backward_4(pq, L4096S / 64, Zi64, wi, sji / (L4096S / 64));\n" \
"	backward_4(pq, L4096S / 16, Zi256, wi, sji / (L4096S / 16));\n" \
"	backward_4o(pq, L4096S / 4, zk, L4096S / 4, Zi1024, wi, sji / (L4096S / 4));\n" \
"}\n" \
"\n" \
"// -----------------\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L32S / 4 * BLK32\n" \
"	__attribute__((reqd_work_group_size(L32S / 4 * BLK32, 1, 1)))\n" \
"#endif\n" \
"void fwd32p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_32();\n" \
"\n" \
"	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	write_4(8, zk, Z4);\n" \
"#else\n" \
"	fwd8_write(pq, L32S / 4, zk, Z4, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L64S / 4 * BLK64\n" \
"	__attribute__((reqd_work_group_size(L64S / 4 * BLK64, 1, 1)))\n" \
"#endif\n" \
"void fwd64p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_64();\n" \
"\n" \
"	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));\n" \
"	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));\n" \
"	fwd4_write(pq, L64S / 4, zk, Z4, w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L128S / 4 * BLK128\n" \
"	__attribute__((reqd_work_group_size(L128S / 4 * BLK128, 1, 1)))\n" \
"#endif\n" \
"void fwd128p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_128();\n" \
"\n" \
"	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));\n" \
"	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	write_4(32, zk, Z4);\n" \
"#else\n" \
"	fwd8_write(pq, L128S / 4, zk, Z4, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L256S / 4 * BLK256\n" \
"	__attribute__((reqd_work_group_size(L256S / 4 * BLK256, 1, 1)))\n" \
"#endif\n" \
"void fwd256p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_256();\n" \
"\n" \
"	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));\n" \
"	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));\n" \
"	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));\n" \
"	fwd4_write(pq, L256S / 4, zk, Z4, w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L512S / 4 * BLK512\n" \
"	__attribute__((reqd_work_group_size(L512S / 4 * BLK512, 1, 1)))\n" \
"#endif\n" \
"void fwd512p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_512();\n" \
"\n" \
"	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));\n" \
"	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));\n" \
"	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	write_4(128, zk, Z4);\n" \
"#else\n" \
"	fwd8_write(pq, L512S / 4, zk, Z4, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L1024S / 4 * BLK1024\n" \
"	__attribute__((reqd_work_group_size(L1024S / 4 * BLK1024, 1, 1)))\n" \
"#endif\n" \
"void fwd1024p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_1024();\n" \
"\n" \
"	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));\n" \
"	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));\n" \
"	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));\n" \
"	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));\n" \
"	fwd4_write(pq, L1024S / 4, zk, Z4, w, sj);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L2048S / 4\n" \
"	__attribute__((reqd_work_group_size(L2048S / 4, 1, 1)))\n" \
"#endif\n" \
"void fwd2048p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_2048();\n" \
"\n" \
"	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));\n" \
"	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));\n" \
"	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));\n" \
"	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	write_4(512, zk, Z4);\n" \
"#else\n" \
"	fwd8_write(pq, L2048S / 4, zk, Z4, w, sj);\n" \
"#endif\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L4096S / 4\n" \
"	__attribute__((reqd_work_group_size(L4096S / 4, 1, 1)))\n" \
"#endif\n" \
"void fwd4096p(__global VTYPE * restrict const zg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_4096();\n" \
"\n" \
"	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));\n" \
"	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));\n" \
"	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));\n" \
"	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));\n" \
"	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));\n" \
"	fwd4_write(pq, L4096S / 4, zk, Z4, w, sj);\n" \
"}\n" \
"\n" \
"// -----------------\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L32S / 4 * BLK32\n" \
"	__attribute__((reqd_work_group_size(L32S / 4 * BLK32, 1, 1)))\n" \
"#endif\n" \
"void mul32(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_32();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k32];\n" \
"\n" \
"	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	mul_2x2(pq, Z4, 8, zpk, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	mul_8(pq, Z4, L32S / 4, zpk, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4o(pq, L32S / 4, zk, L32S / 4, Zi8, wi, sji / (L32S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L64S / 4 * BLK64\n" \
"	__attribute__((reqd_work_group_size(L64S / 4 * BLK64, 1, 1)))\n" \
"#endif\n" \
"void mul64(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_64();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k64];\n" \
"\n" \
"	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));\n" \
"	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));\n" \
"	mul_4(pq, Z4, L64S / 4, zpk, w, wi, sj, sji);\n" \
"	backward_4(pq, L64S / 16, Zi4, wi, sji / (L64S / 16));\n" \
"	backward_4o(pq, L64S / 4, zk, L64S / 4, Zi16, wi, sji / (L64S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L128S / 4 * BLK128\n" \
"	__attribute__((reqd_work_group_size(L128S / 4 * BLK128, 1, 1)))\n" \
"#endif\n" \
"void mul128(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_128();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k128];\n" \
"\n" \
"	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));\n" \
"	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	mul_2x2(pq, Z4, 32, zpk, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	mul_8(pq, Z4, L128S / 4, zpk, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L128S / 16, Zi8, wi, sji / (L128S / 16));\n" \
"	backward_4o(pq, L128S / 4, zk, L128S / 4, Zi32, wi, sji / (L128S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L256S / 4 * BLK256\n" \
"	__attribute__((reqd_work_group_size(L256S / 4 * BLK256, 1, 1)))\n" \
"#endif\n" \
"void mul256(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_256();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k256];\n" \
"\n" \
"	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));\n" \
"	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));\n" \
"	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));\n" \
"	mul_4(pq, Z4, L256S / 4, zpk, w, wi, sj, sji);\n" \
"	backward_4(pq, L256S / 64, Zi4, wi, sji / (L256S / 64));\n" \
"	backward_4(pq, L256S / 16, Zi16, wi, sji / (L256S / 16));\n" \
"	backward_4o(pq, L256S / 4, zk, L256S / 4, Zi64, wi, sji / (L256S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L512S / 4 * BLK512\n" \
"	__attribute__((reqd_work_group_size(L512S / 4 * BLK512, 1, 1)))\n" \
"#endif\n" \
"void mul512(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_512();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k512];\n" \
"\n" \
"	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));\n" \
"	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));\n" \
"	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	mul_2x2(pq, Z4, 128, zpk, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	mul_8(pq, Z4, L512S / 4, zpk, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L512S / 64, Zi8, wi, sji / (L512S / 64));\n" \
"	backward_4(pq, L512S / 16, Zi32, wi, sji / (L512S / 16));\n" \
"	backward_4o(pq, L512S / 4, zk, L512S / 4, Zi128, wi, sji / (L512S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L1024S / 4 * BLK1024\n" \
"	__attribute__((reqd_work_group_size(L1024S / 4 * BLK1024, 1, 1)))\n" \
"#endif\n" \
"void mul1024(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_1024();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k1024];\n" \
"\n" \
"	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));\n" \
"	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));\n" \
"	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));\n" \
"	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));\n" \
"	mul_4(pq, Z4, L1024S / 4, zpk, w, wi, sj, sji);\n" \
"	backward_4(pq, L1024S / 256, Zi4, wi, sji / (L1024S / 256));\n" \
"	backward_4(pq, L1024S / 64, Zi16, wi, sji / (L1024S / 64));\n" \
"	backward_4(pq, L1024S / 16, Zi64, wi, sji / (L1024S / 16));\n" \
"	backward_4o(pq, L1024S / 4, zk, L1024S / 4, Zi256, wi, sji / (L1024S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L2048S / 4\n" \
"	__attribute__((reqd_work_group_size(L2048S / 4, 1, 1)))\n" \
"#endif\n" \
"void mul2048(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_2048();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k2048];\n" \
"\n" \
"	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));\n" \
"	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));\n" \
"	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));\n" \
"	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));\n" \
"#if VSIZE == 1\n" \
"	forward_4(pq, 2, Zi2, w, sj / 2);\n" \
"	mul_2x2(pq, Z4, 512, zpk, w[sj]);\n" \
"	backward_4(pq, 2, Zi2, wi, sji / 2);\n" \
"#else\n" \
"	mul_8(pq, Z4, L2048S / 4, zpk, w, wi, sj, sji);\n" \
"#endif\n" \
"	backward_4(pq, L2048S / 256, Zi8, wi, sji / (L2048S / 256));\n" \
"	backward_4(pq, L2048S / 64, Zi32, wi, sji / (L2048S / 64));\n" \
"	backward_4(pq, L2048S / 16, Zi128, wi, sji / (L2048S / 16));\n" \
"	backward_4o(pq, L2048S / 4, zk, L2048S / 4, Zi512, wi, sji / (L2048S / 4));\n" \
"}\n" \
"\n" \
"__kernel\n" \
"#if MAX_WG_SZ >= L4096S / 4\n" \
"	__attribute__((reqd_work_group_size(L4096S / 4, 1, 1)))\n" \
"#endif\n" \
"void mul4096(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const uint_32 * restrict const wg)\n" \
"{\n" \
"	DECLARE_VAR_4096();\n" \
"	DECLARE_VARP_REG();\n" \
"	__global const VTYPE * restrict const zpk = &zp[k4096];\n" \
"\n" \
"	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));\n" \
"	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));\n" \
"	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));\n" \
"	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));\n" \
"	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));\n" \
"	mul_4(pq, Z4, L4096S / 4, zpk, w, wi, sj, sji);\n" \
"	backward_4(pq, L4096S / 1024, Zi4, wi, sji / (L4096S / 1024));\n" \
"	backward_4(pq, L4096S / 256, Zi16, wi, sji / (L4096S / 256));\n" \
"	backward_4(pq, L4096S / 64, Zi64, wi, sji / (L4096S / 64));\n" \
"	backward_4(pq, L4096S / 16, Zi256, wi, sji / (L4096S / 16));\n" \
"	backward_4o(pq, L4096S / 4, zk, L4096S / 4, Zi1024, wi, sji / (L4096S / 4));\n" \
"}\n" \
"\n" \
"#endif	// SHORT_FUNC\n" \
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
"	uint_64 q0 = u1 * v, q1 = mad_hi(u1, v, (uint_64)(1));\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %0, %2;\\n\\t\"\n" \
"		\"addc.u64 %1, %1, %3;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"+l\" (q0), \"+l\" (q1)\n" \
"		: \"l\" (u0), \"l\" (u1));\n" \
"#else\n" \
"	q0 += u0; q1 += u1 + ((q0 < u0) ? 1 : 0);\n" \
"#endif\n" \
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
"#if (PRM_COUNT >= 3)\n" \
"\n" \
"typedef struct { uint_64 l; uint_32 h; } uint_96;\n" \
"\n" \
"INLINE uint_96 uint_96_add(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	uint_96 r;\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"addc.u32 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l), \"=r\" (r.h)\n" \
"		: \"l\" (a.l), \"r\" (a.h),\n" \
"		  \"l\" (b.l), \"r\" (b.h));\n" \
"#else\n" \
"	r.l = a.l + b.l; r.h = a.h + b.h + ((r.l < b.l) ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_sub(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	uint_96 r;\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"subc.u32 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l), \"=r\" (r.h)\n" \
"		: \"l\" (a.l), \"r\" (a.h),\n" \
"		  \"l\" (b.l), \"r\" (b.h));\n" \
"#else\n" \
"	r.l = a.l - b.l; r.h = a.h - b.h - ((a.l < b.l) ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_add32(const uint_96 a, const uint_32 b)\n" \
"{\n" \
"	uint_96 b96; b96.l = b; b96.h = 0;\n" \
"	return uint_96_add(a, b96);\n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_sub32(const uint_96 a, const uint_32 b)\n" \
"{\n" \
"	uint_96 b96; b96.l = b; b96.h = 0;\n" \
"	return uint_96_sub(a, b96);\n" \
"}\n" \
"\n" \
"INLINE void uint_192_add(uint_96 * const yh, uint_96 * const yl, const uint_96 xh, const uint_96 xl)\n" \
"{\n" \
"	uint_64 x0 = xl.l, x1 = xl.h | (xh.l << 32), x2 = (xh.l >> 32) | ((uint_64)(xh.h) << 32);\n" \
"	uint_64 y0 = yl->l, y1 = yl->h | (yh->l << 32), y2 = (yh->l >> 32) | ((uint_64)(yh->h) << 32);\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %0, %3;\\n\\t\"\n" \
"		\"addc.cc.u64 %1, %1, %4;\\n\\t\"\n" \
"		\"addc.u64 %2, %2, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"+l\" (y0), \"+l\" (y1), \"+l\" (y2)\n" \
"		: \"l\" (x0), \"l\" (x1), \"l\" (x2));\n" \
"#else\n" \
"	bool carry = false;\n" \
"	y0 = _addcc(y0, x0, &carry);\n" \
"	y1 = _addcc(y1, x1, &carry);\n" \
"	y2 += x2 + (carry ? 1: 0);\n" \
"#endif\n" \
"	yl->l = y0; yl->h = (uint_32)(y1);\n" \
"	yh->l = (y1 >> 32) | (y2 << 32); yh->h = (uint_32)(y2 >> 32);\n" \
"}\n" \
"\n" \
"INLINE bool uint_96_gt(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	return ((a.h > b.h) || ((a.h == b.h) && (a.l > b.l)));\n" \
"}\n" \
"\n" \
"INLINE bool uint_96_gte(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	return ((a.h > b.h) || ((a.h == b.h) && (a.l >= b.l)));\n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_lshift(const uint_96 a, const int s)	// 0 < s < 32\n" \
"{\n" \
"	uint_96 r; r.h = (a.h << s) | (uint_32)(a.l >> (64 - s)); r.l = a.l << s;\n" \
"	return r; \n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_brshift(const uint_96 a, const int s)	// 64 <= s < 96\n" \
"{\n" \
"	uint_96 r; r.h = 0; r.l = a.h >> (s - 64);\n" \
"	return r; \n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_or(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	uint_96 r; r.l = a.l | b.l; r.h = a.h | b.h;\n" \
"	return r; \n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_mul(const uint_96 a, const uint_96 b)\n" \
"{\n" \
"	const uint_32 a0 = (uint_32)(a.l), a1 = (uint_32)(a.l >> 32), a2 = a.h;\n" \
"	const uint_32 b0 = (uint_32)(b.l), b1 = (uint_32)(b.l >> 32), b2 = b.h;\n" \
"\n" \
"	const uint_64 s00 = a0 * (uint_64)(b0);\n" \
"\n" \
"	const uint_64 s01 = a0 * (uint_64)(b1) + (uint_32)(s00 >> 32);\n" \
"	const uint_64 s10 = a1 * (uint_64)(b0) + (uint_32)(s01);\n" \
"\n" \
"	const uint_32 s02 = a0 * b2 + (uint_32)(s01 >> 32);\n" \
"	const uint_32 s11 = a1 * b1 + (uint_32)(s10 >> 32);\n" \
"	const uint_32 s20 = a2 * b0 + s02 + s11;\n" \
"	\n" \
"	uint_96 r; r.l = (uint_64)(s10 << 32) | (uint_32)(s00); r.h = s20;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE uint_96 uint_96_mul_wide(const uint_96 a, const uint_96 b, uint_96 * const hi)\n" \
"{\n" \
"	const uint_32 a0 = (uint_32)(a.l), a1 = (uint_32)(a.l >> 32), a2 = a.h;\n" \
"	const uint_32 b0 = (uint_32)(b.l), b1 = (uint_32)(b.l >> 32), b2 = b.h;\n" \
"\n" \
"	const uint_64 s00 = a0 * (uint_64)(b0);\n" \
"\n" \
"	const uint_64 s01 = a0 * (uint_64)(b1) + (uint_32)(s00 >> 32);\n" \
"	const uint_64 s10 = a1 * (uint_64)(b0) + (uint_32)(s01);\n" \
"\n" \
"	const uint_64 s02 = a0 * (uint_64)(b2) + (uint_32)(s01 >> 32);\n" \
"	const uint_64 s11 = a1 * (uint_64)(b1) + (uint_32)(s10 >> 32);\n" \
"	const uint_64 s20 = a2 * (uint_64)(b0) + (uint_32)(s02) + (uint_32)(s11);\n" \
"\n" \
"	const uint_64 s12 = a1 * (uint_64)(b2) + (uint_32)(s02 >> 32) + (uint_32)(s11 >> 32);\n" \
"	const uint_64 s21 = a2 * (uint_64)(b1) + (uint_32)(s20 >> 32) + (uint_32)(s12);\n" \
"	\n" \
"	const uint_64 s22 = a2 * (uint_64)(b2) + (uint_32)(s12 >> 32) + (uint_32)(s21 >> 32);\n" \
"\n" \
"	uint_96 lo; lo.l = (uint_64)(s10 << 32) | (uint_32)(s00); lo.h = (uint_32)(s20);\n" \
"	hi->l = (uint_64)(s22 << 32) | (uint_32)(s21); hi->h = (uint_32)(s22 >> 32);\n" \
"	return lo;\n" \
"}\n" \
"\n" \
"INLINE void _udiv96(uint_96 * const q, uint_96 * const r, const uint_96 u1, const uint_96 u0, const uint_96 d, const uint_96 v)\n" \
"{\n" \
"	uint_96 q1, q0 = uint_96_mul_wide(u1, v, &q1);\n" \
"	uint_192_add(&q1, &q0, u1, u0); q1 = uint_96_add32(q1, 1);\n" \
"\n" \
"	uint_96 t = uint_96_sub(u0, uint_96_mul(q1, d));\n" \
"	if (uint_96_gt(t, q0)) { t = uint_96_add(t, d); q1 = uint_96_sub32(q1, 1); }\n" \
"	if (uint_96_gte(t, d)) { t = uint_96_sub(t, d); q1 = uint_96_add32(q1, 1); }	// unlikely condition\n" \
"\n" \
"	(*r) = t; (*q) = q1;\n" \
"}\n" \
"\n" \
"#endif\n" \
"#if (PRM_COUNT >= 4)\n" \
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
"	r.l += c; r.h += (r.l < c) ? 1: 0;	// TODO PTX_ASM\n" \
"	return r;\n" \
"}\n" \
"\n" \
"typedef struct { uint_64 l; int_64 h; } int_128;\n" \
"\n" \
"INLINE int_128 int_128_add_u64(const int_128 x, const uint_64 y)\n" \
"{\n" \
"	int_128 r; \n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"addc.s64 %1, %3, 0;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l), \"=l\" (r.h)\n" \
"		: \"l\" (x.l), \"l\" (x.h),\n" \
"		  \"l\" (y));\n" \
"#else\n" \
"	r.l = x.l + y; r.h = x.h + ((r.l < y) ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE int_128 int_128_add_i64(const int_128 x, const int_64 y)\n" \
"{\n" \
"	const uint_64 l = (uint_64)(y); const int_64 h = (y < 0) ? -1 : 0;\n" \
"	int_128 r;\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"addc.s64 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l), \"=l\" (r.h)\n" \
"		: \"l\" (x.l), \"l\" (x.h),\n" \
"		  \"l\" (l), \"l\" (h));\n" \
"#else\n" \
"	r.l = x.l + l; r.h = x.h + h + ((r.l < l) ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE int_128 int_128_mul(const uint_64 a, const int_64 b)\n" \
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
"	return r;\n" \
"}\n" \
"\n" \
"INLINE int_128 int_128_madu(const uint_64 a, const int_64 b, const uint_64 c)\n" \
"{\n" \
"	const int_128 r = int_128_mul(a, b);\n" \
"	return int_128_add_u64(r, c);\n" \
"}\n" \
"\n" \
"INLINE int_128 int_128_madi(const uint_64 a, const int_64 b, const int_64 c)\n" \
"{\n" \
"	const int_128 r = int_128_mul(a, b);\n" \
"	return int_128_add_i64(r, c);\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PRM_COUNT >= 8)\n" \
"\n" \
"typedef struct { uint_128 l; int_128 h; } int_256;\n" \
"\n" \
"INLINE int_256 int_256_mad(const uint_128 a, const int_128 b, const uint_128 c)\n" \
"{\n" \
"	const uint_128 s00 = uint_128_mul(a.l, b.l);\n" \
"	const uint_128 s10 = uint_128_mad(a.h, b.l, s00.h);\n" \
"	const int_128 s01 = int_128_madu(a.l, b.h, s10.l);\n" \
"	const int_128 s11 = int_128_add_i64(int_128_madu(a.h, b.h, s10.h), s01.h);\n" \
"\n" \
"	int_256 r; r.l.l = s00.l; r.l.h = s01.l; r.h = s11;\n" \
"	bool carry;	// TODO PTX_ASM\n" \
"	r.l = uint_128_add(r.l, c, &carry); r.h = int_128_add_i64(r.h, carry ? 1 : 0);\n" \
"	return r;\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"typedef int_32 pck_type;\n" \
"\n" \
"INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r) { x[0 * N_SZ] = r; }\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	const ZP4 x4 = load4g(x, 0 * N_SZ / 4);\n" \
"	y[0] = x4.s0; y[1] = x4.s1; y[2] = x4.s2; y[3] = x4.s3;\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 2)\n" \
"\n" \
"typedef int_64 pck_type;\n" \
"\n" \
"INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r) { x[0 * N_SZ] = (ZP)(r); x[1 * N_SZ] = (ZP)(r >> 32); }\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	ZP4 x4[PCK_FACTOR]; for (sz_t l = 0; l < PCK_FACTOR; ++l) x4[l] = load4g(x, l * N_SZ / 4);\n" \
"	y[0] = x4[0].s0 | ((int_64)(x4[1].s0) << 32);\n" \
"	y[1] = x4[0].s1 | ((int_64)(x4[1].s1) << 32);\n" \
"	y[2] = x4[0].s2 | ((int_64)(x4[1].s2) << 32);\n" \
"	y[3] = x4[0].s3 | ((int_64)(x4[1].s3) << 32);\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 4)\n" \
"\n" \
"typedef int_128 pck_type;\n" \
"\n" \
"INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r)\n" \
"{\n" \
"	x[0 * N_SZ] = (ZP)(r.l); x[1 * N_SZ] = (ZP)(r.l >> 32);\n" \
"	x[2 * N_SZ] = (ZP)(r.h); x[3 * N_SZ] = (ZP)(r.h >> 32);\n" \
"}\n" \
"\n" \
"INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)\n" \
"{\n" \
"	ZP4 x4[PCK_FACTOR]; for (sz_t l = 0; l < PCK_FACTOR; ++l) x4[l] = load4g(x, l * N_SZ / 4);\n" \
"	y[0].l = x4[0].s0 | ((int_64)(x4[1].s0) << 32); y[0].h = x4[2].s0 | ((int_64)(x4[3].s0) << 32);\n" \
"	y[1].l = x4[0].s1 | ((int_64)(x4[1].s1) << 32); y[1].h = x4[2].s1 | ((int_64)(x4[3].s1) << 32);\n" \
"	y[2].l = x4[0].s2 | ((int_64)(x4[1].s2) << 32); y[2].h = x4[2].s2 | ((int_64)(x4[3].s2) << 32);\n" \
"	y[3].l = x4[0].s3 | ((int_64)(x4[1].s3) << 32); y[3].h = x4[2].s3 | ((int_64)(x4[3].s3) << 32);\n" \
"}\n" \
"\n" \
"#endif\n" \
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
"INLINE big_type big_add_pck(const big_type x, const pck_type y, const ulong8 base_const) { big_type r; r.l[0] = x.l[0] + y; return r; }	// PCK_FACTOR = 1\n" \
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
"#if (PRM_COUNT >= 3)\n" \
"\n" \
"typedef struct { uint_64 l; int_32 h; } int_96;\n" \
"\n" \
"INLINE int_96 uint_96_rshift(const uint_96 a, const int s)	// 0 < s < 32\n" \
"{\n" \
"	int_96 r; r.h = (int_32)(a.h >> s); r.l = (a.l >> s) | ((uint_64)(a.h) << (64 - s));\n" \
"	return r; \n" \
"}\n" \
"\n" \
"INLINE int_96 int_96_neg(const int_96 a)\n" \
"{\n" \
"	int_96 r;\n" \
"#if defined(PTX_ASM)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, 0, %2;\\n\\t\"\n" \
"		\"subc.s32 %1, 0, %3;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l), \"=r\" (r.h)\n" \
"		: \"l\" (a.l), \"r\" (a.h));\n" \
"#else\n" \
"	r.l = -a.l; r.h = -a.h - ((0 < a.l) ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE int_96 int_96_mad(const int_64 a, const uint_32 b, const uint_32 c)\n" \
"{\n" \
"	const uint_32 al = (uint_32)(a); const int_32 ah = (int_32)(a >> 32);\n" \
"\n" \
"	const uint_64 s00 = al * (uint_64)(b);\n" \
"	const int_64 s10 = ah * (int_64)(b) + (uint_32)(s00 >> 32);\n" \
"\n" \
"	int_96 r; r.l = (uint_64)(s10 << 32) | (uint_32)(s00); r.h = (int_32)(s10 >> 32);\n" \
"\n" \
"#if defined(PTX_ASM)\n" \
"	const uint_64 c64 = c;\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %0, %2;\\n\\t\"\n" \
"		\"addc.s32 %1, %1, 0;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"+l\" (r.l), \"+r\" (r.h)\n" \
"		: \"l\" (c64));\n" \
"#else\n" \
"	r.l += c; r.h += (r.l < c) ? 1: 0;\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PRM_COUNT >= 3)\n" \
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
"INLINE big_type big_set_i96(const int_96 x)\n" \
"{\n" \
"	big_type r; r.l[0] = x.l;\n" \
"	if (BIG_LSIZE == 1) r.h = x.h;\n" \
"	else\n" \
"	{\n" \
"		r.l[1] = (uint_64)(int_64)(x.h);\n" \
"		for (sz_t i = 2; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h < 0) ? -1 : 0);\n" \
"		r.h = (HTYPE)((x.h < 0) ? -1 : 0);\n" \
"	}\n" \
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
"#if defined(PTX_ASM)\n" \
"#if (PRM_COUNT == 3)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"addc.s32 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=r\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"r\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"r\" (y.h));\n" \
"#elif (PRM_COUNT == 4)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"addc.s64 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.h));\n" \
"#elif (PRM_COUNT == 5)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %3, %6;\\n\\t\"\n" \
"		\"addc.cc.u64 %1, %4, %7;\\n\\t\"\n" \
"		\"addc.s32 %2, %5, %8;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.l[1]), \"=r\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.l[1]), \"r\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.l[1]), \"r\" (y.h));\n" \
"#elif (PRM_COUNT == 6)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"add.cc.u64 %0, %3, %6;\\n\\t\"\n" \
"		\"addc.cc.u64 %1, %4, %7;\\n\\t\"\n" \
"		\"addc.s64 %2, %5, %8;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.l[1]), \"=l\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.l[1]), \"l\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.l[1]), \"l\" (y.h));\n" \
"#else\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h + y.h + (carry ? 1: 0);\n" \
"#endif	// PRM_COUNT\n" \
"#else	// PTX_ASM\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h + y.h + (carry ? 1: 0);\n" \
"#endif\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE big_type big_sub(const big_type x, const big_type y)\n" \
"{\n" \
"	big_type r;\n" \
"#if defined(PTX_ASM)\n" \
"#if (PRM_COUNT == 3)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"subc.s32 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=r\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"r\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"r\" (y.h));\n" \
"#elif (PRM_COUNT == 4)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, %2, %4;\\n\\t\"\n" \
"		\"subc.s64 %1, %3, %5;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.h));\n" \
"#elif (PRM_COUNT == 5)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, %3, %6;\\n\\t\"\n" \
"		\"subc.cc.u64 %1, %4, %7;\\n\\t\"\n" \
"		\"subc.s32 %2, %5, %8;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.l[1]), \"=r\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.l[1]), \"r\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.l[1]), \"r\" (y.h));\n" \
"#elif (PRM_COUNT == 6)\n" \
"	asm (\"{\\n\\t\"\n" \
"		\"sub.cc.u64 %0, %3, %6;\\n\\t\"\n" \
"		\"subc.cc.u64 %1, %4, %7;\\n\\t\"\n" \
"		\"subc.s64 %2, %5, %8;\\n\\t\"\n" \
"		\"}\"\n" \
"		: \"=l\" (r.l[0]), \"=l\" (r.l[1]), \"=l\" (r.h)\n" \
"		: \"l\" (x.l[0]), \"l\" (x.l[1]), \"l\" (x.h),\n" \
"		  \"l\" (y.l[0]), \"l\" (y.l[1]), \"l\" (y.h));\n" \
"#else\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h - y.h - (carry ? 1: 0);\n" \
"#endif	// PRM_COUNT\n" \
"#else	// PTX_ASM\n" \
"	bool carry = false;\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);\n" \
"	r.h = x.h - y.h - (carry ? 1: 0);\n" \
"#endif\n" \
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
"	if (is_neg) (*x) = big_neg(*x);\n" \
"\n" \
"	const uint_32 n2 = (uint_32)(x->h), n1 = (uint_32)(x->l[0] >> 32), n0 = (uint_32)(x->l[0]);\n" \
"	uint_32 r = n2 >> (32 - shift);\n" \
"	const uint_32 nshift12 = (n2 << shift) | (n1 >> (32 - shift));\n" \
"	uint_32 q2; _udiv32(&q2, &r, r, nshift12, ds, dinv);\n" \
"	const uint_32 nshift01 = (n1 << shift) | (n0 >> (32 - shift));\n" \
"	uint_32 q1; _udiv32(&q1, &r, r, nshift01, ds, dinv);\n" \
"	uint_32 q0; _udiv32(&q0, &r, r, n0 << shift, ds, dinv);\n" \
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
"	if (is_neg) (*x) = big_neg(*x);\n" \
"\n" \
"	uint_64 nh = (uint_64)(x->h), nl = x->l[BIG_LSIZE - 1];\n" \
"	uint_64 r = nh >> (64 - shift);\n" \
"	const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));\n" \
"	uint_64 h; _udiv64(&h, &r, r, nshift, ds, dinv); x->h = (int_64)(h);\n" \
"\n" \
"	for (size_t i = 1; i < BIG_LSIZE; ++i)\n" \
"	{\n" \
"		nh = nl; nl = x->l[BIG_LSIZE - 1 - i];\n" \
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
"/*INLINE uint_32 _big_div_rem32u(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)\n" \
"{\n" \
"	uint_32 nh = (uint_32)((uint_64)(x->h) >> 32), nl = (uint_32)(x->h);\n" \
"	uint_32 r = nh >> (32 - shift);\n" \
"	const uint_32 nshift = (nh << shift) | (nl >> (32 - shift));\n" \
"	uint_32 h; _udiv32(&h, &r, r, nshift, ds, dinv);\n" \
"\n" \
"	for (sz_t i = 0; i < BIG_LSIZE; ++i)\n" \
"	{\n" \
"		nh = nl; nl = (uint_32)(x->l[BIG_LSIZE - 1 - i] >> 32);\n" \
"		const uint_32 nshift_h = (nh << shift) | (nl >> (32 - shift));\n" \
"		uint_32 l; _udiv32(&l, &r, r, nshift_h, ds, dinv);\n" \
"\n" \
"		const uint_64 hl = ((uint_64)(h) << 32) | l;\n" \
"		if (i == 0) x->h = (HTYPE)(hl); else x->l[BIG_LSIZE - i] = hl;\n" \
"\n" \
"		nh = nl; nl = (uint_32)(x->l[BIG_LSIZE - 1 - i]);\n" \
"		const uint_32 nshift_l = (nh << shift) | (nl >> (32 - shift));\n" \
"		_udiv32(&h, &r, r, nshift_l, ds, dinv);\n" \
"	}\n" \
"	uint_32 l; _udiv32(&l, &r, r, nl << shift, ds, dinv);\n" \
"	x->l[0] = ((uint_64)(h) << 32) | l;\n" \
"\n" \
"	return r >> shift;\n" \
"}\n" \
"\n" \
"INLINE int_64 big_div_rem32x2(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)\n" \
"{\n" \
"	const bool is_neg = (x->h < 0);\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"\n" \
"	const uint_32 r_l = _big_div_rem32u(x, ds, dinv, shift);\n" \
"	const uint_32 r_h = _big_div_rem32u(x, ds, dinv, shift);\n" \
"	const uint_32 d = ds >> shift;\n" \
"	const uint_64 r = r_h * (uint_64)(d) + r_l;\n" \
"\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"	return is_neg ? -(int_64)(r) : (int_64)(r);\n" \
"}*/\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PCK_FACTOR == 4) && (PRM_COUNT == 6)\n" \
"\n" \
"INLINE int_96 big_div_rem96(big_type * const x, const uint_96 ds, const uint_96 dinv, const int shift)\n" \
"{\n" \
"	const bool is_neg = (x->h < 0);\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"\n" \
"	uint_96 nh; nh.h = (uint_32)(x->h >> 32); nh.l = (uint_64)(x->h << 32) | (uint_32)(x->l[1] >> 32);\n" \
"	uint_96 nl; nl.h = (uint_32)(x->l[1]); nl.l = x->l[0];\n" \
"	uint_96 r = uint_96_brshift(nh, 96 - shift);\n" \
"\n" \
"	const uint_96 nshift = uint_96_or(uint_96_lshift(nh, shift), uint_96_brshift(nl, 96 - shift));\n" \
"	uint_96 h; _udiv96(&h, &r, r, nshift, ds, dinv);\n" \
"	uint_96 l; _udiv96(&l, &r, r, uint_96_lshift(nl, shift), ds, dinv);\n" \
"\n" \
"	x->h = ((uint_64)(h.h) << 32) | (h.l >> 32); x->l[1] = (h.l << 32) | l.h; x->l[0] = l.l;\n" \
"\n" \
"	const int_96 ri = uint_96_rshift(r, shift);\n" \
"\n" \
"	if (is_neg) (*x) = big_neg(*x);\n" \
"	return is_neg ? int_96_neg(ri) : ri;\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"#if (PCK_FACTOR <= 2)\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y, const ulong8 base_const) { return big_add_i64(x, y); }\n" \
"\n" \
"#elif (PCK_FACTOR == 4)\n" \
"\n" \
"INLINE big_type big_add_pck(const big_type x, const pck_type y, const ulong8 base_const) { return big_add(x, big_set_i128(y)); }\n" \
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
"	const int_96 i012 = int_96_mad(i01, P2, u2);\n" \
"	return big_set_i96(i012);\n" \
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
"	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);\n" \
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
"	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);\n" \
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
"	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);\n" \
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
"	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);\n" \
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
"	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);\n" \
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
"INLINE RNS_K encode31(const RNS_K x, const uint_32 r) { return addmodK(mulmodK(x, TWO31_K()), setK_u32(r)); }\n" \
"\n" \
"#if (PCK_FACTOR == 1)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"	const int base_shl_32 = (int)(base_const.s2 >> 32);\n" \
"	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);\n" \
"\n" \
"#if (PRM_COUNT == 2)\n" \
"	return (pck_type)(big_div_rem32_2(f, base_32, base_inv_32, base_shl_32));\n" \
"#else\n" \
"	return (pck_type)(big_div_rem32_3(f, base_32, base_inv_32, base_shl_32));\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE RNS_K encode(const pck_type r)\n" \
"{\n" \
"	return setK_i32((int_32)(r));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"	return encode(extract_shift(f, base_const));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong8 base_const)\n" \
"{\n" \
"	return encode((pck_type)(f.l[0]));\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 2)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"	const int base2_shl_64 = (int)(base_const.s2);\n" \
"	const uint_64 base2_64 = (uint_64)(base_const.s0), base2_inv_64 = (uint_64)(base_const.s1);\n" \
"\n" \
"	return (pck_type)(big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64));\n" \
"\n" \
"	/* two 32-bit divisions are slower\n" \
"	const int base_shl_32 = (int)(base_const.s2 >> 32);\n" \
"	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);\n" \
"\n" \
"	return (pck_type)(big_div_rem32x2(f, base_32, base_inv_32, base_shl_32));*/\n" \
"}\n" \
"\n" \
"INLINE RNS_K encode(const pck_type r)\n" \
"{\n" \
"	const uint_32 r0 = (uint_32)(r) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r >> 31);\n" \
"	return encode31(setK_i32(r1), r0);\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"	return encode(extract_shift(f, base_const));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong8 base_const)\n" \
"{\n" \
"	return encode((pck_type)(f.l[0]));\n" \
"}\n" \
"\n" \
"#elif (PCK_FACTOR == 4)\n" \
"\n" \
"INLINE pck_type extract_shift(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"#ifdef DIVREM96\n" \
"	const int base4_shl_96 = (int)(base_const.s4 >> 32);\n" \
"	uint_96 base4_96; base4_96.h = (uint_32)(base_const.s4); base4_96.l = base_const.s5;\n" \
"	uint_96 base4_inv_96; base4_inv_96.h = (uint_32)(base_const.s6); base4_inv_96.l = base_const.s7;\n" \
"\n" \
"	const int_96 r96 = big_div_rem96(f, base4_96, base4_inv_96, base4_shl_96);\n" \
"	pck_type r; r.l = r96.l; r.h = r96.h;\n" \
"	return r;\n" \
"#else\n" \
"	const int base2_shl_64 = (int)(base_const.s2);\n" \
"	const uint_64 base2_64 = (uint_64)(base_const.s0), base2_inv_64 = (uint_64)(base_const.s1);\n" \
"	const uint_64 base2 = base2_64 >> base2_shl_64;\n" \
"\n" \
"	const int_64 r0 = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);\n" \
"	const int_64 r1 = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);\n" \
"\n" \
"	return (pck_type)(int_128_madi(base2, r1, r0));\n" \
"#endif\n" \
"}\n" \
"\n" \
"INLINE uint_32 div_rem(int_128 * const x, const int s)	// s != 0\n" \
"{\n" \
"	const uint_32 r = (uint_32)(x->l) & ((1u << s) - 1);\n" \
"	x->l = (x->l >> s) | (x->h << (64 - s)); x->h >>= s;\n" \
"	return r;\n" \
"}\n" \
"\n" \
"INLINE RNS_K encode(const pck_type r)\n" \
"{\n" \
"	int_128 t = (int_128)(r);\n" \
"	const uint_32 r0 = div_rem(&t, 31);\n" \
"	const uint_32 r1 = div_rem(&t, 31);\n" \
"	const uint_32 r2 = div_rem(&t, 31);\n" \
"	const int_32 r3 = (int_32)(t.l);\n" \
"\n" \
"	RNS_K x = setK_i32(r3); x = encode31(x, r2); x = encode31(x, r1);\n" \
"	return encode31(x, r0);\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode(big_type * const f, const ulong8 base_const)\n" \
"{\n" \
"	return encode(extract_shift(f, base_const));\n" \
"}\n" \
"\n" \
"INLINE RNS_K extract_encode_last(const big_type f, const ulong8 base_const)\n" \
"{\n" \
"	int_128 r; r.l = f.l[0]; r.h = (BIG_LSIZE == 1) ? f.h : (int_64)(f.l[1]);\n" \
"	return encode((pck_type)(r));\n" \
"}\n" \
"\n" \
"#endif\n" \
"\n" \
"INLINE void carry_2(__global ZP * restrict const zi, const __local big_type * const cl, const pck_type * const r,\n" \
"	const ulong8 base_const, const sz_t lid)\n" \
"{\n" \
"	big_type f = (lid != 0) ? cl[lid - 1] : big_zero();\n" \
"	for (size_t j = 0; j < CARRY_LENGTH - 1; ++j)\n" \
"	{\n" \
"		f = big_add_pck(f, r[j], base_const);\n" \
"		const RNS_K u = extract_encode(&f, base_const);\n" \
"		if (lid > 0) storeRNS_K(&zi[j], u); else storeRNS_K_pck(&zi[j], r[j]);\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, r[CARRY_LENGTH - 1], base_const);\n" \
"	const RNS_K u = extract_encode_last(f, base_const);\n" \
"	storeRNS_K(&zi[CARRY_LENGTH - 1], u);\n" \
"	if (lid > 0) storeRNS_K(&zi[CARRY_LENGTH - 1], u); else storeRNS_K_pck(&zi[CARRY_LENGTH - 1], r[CARRY_LENGTH - 1]);\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void carry_dup(__global ZP * restrict const z, __global big_type * restrict const carry, const ulong8 base_const, const int_32 dup)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const zi = &z[CARRY_LENGTH * id];\n" \
"	__local big_type cl[CARRY_WG_SZ];	// size is CARRY_WG_SZ * PRM_COUNT * 4 bytes. TODO: max size is LN + LBASE\n" \
"	pck_type r[CARRY_LENGTH];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	ZP4 x4[PRM_COUNT]; for (sz_t k = 0; k < PRM_COUNT; ++k) x4[k] = load4g(zi, k * N_SZ / 4);\n" \
"	RNS_K y[4]; for (sz_t k = 0; k < PRM_COUNT; ++k) { y[0].r[k] = x4[k].s0; y[1].r[k] = x4[k].s1; y[2].r[k] = x4[k].s2; y[3].r[k] = x4[k].s3; }\n" \
"\n" \
"	big_type f = big_zero();\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH; ++j)\n" \
"	{\n" \
"		// norm is not converted into Montgomery form such that x[i] * norm is converted out of MF\n" \
"		big_type l = getK_i(mulmodK(y[j], NORM_K()));\n" \
"		if (dup != 0) l = big_add(l, l);\n" \
"		f = big_add(f, l);\n" \
"		r[j] = extract_shift(&f, base_const);\n" \
"	}\n" \
"\n" \
"	const sz_t lid = id % CARRY_WG_SZ;\n" \
"	cl[lid] = f;\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = f;\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	carry_2(zi, cl, r, base_const, lid);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void carry_complete(__global ZP * restrict const z, __global const big_type * restrict const carry, const ulong8 base_const)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const zi = &z[CARRY_LENGTH * CARRY_WG_SZ * id];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	pck_type y[4]; loadRNS_K_pck4(y, zi);\n" \
"\n" \
"	big_type f = carry[((id == 0) ? (N_SZ / CARRY_LENGTH / CARRY_WG_SZ) : id) - 1];\n" \
"	if (id == 0) f = big_neg(f);\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH - 1; ++j)\n" \
"	{\n" \
"		f = big_add_pck(f, y[j], base_const);\n" \
"		storeRNS_K(&zi[j], extract_encode(&f, base_const));\n" \
"	}\n" \
"\n" \
"	f = big_add_pck(f, y[CARRY_LENGTH - 1], base_const);\n" \
"	storeRNS_K(&zi[CARRY_LENGTH - 1], extract_encode_last(f, base_const));\n" \
"}\n" \
"\n" \
"__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))\n" \
"void mul_scalar(__global ZP * restrict const z, __global big_type * restrict const carry, const ulong8 base_const, const uint_32 a)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP * restrict const zi = &z[CARRY_LENGTH * id];\n" \
"	__local big_type cl[CARRY_WG_SZ];\n" \
"	pck_type r[CARRY_LENGTH];\n" \
"\n" \
"	// assert CARRY_LENGTH = 4\n" \
"	ZP4 x4[PRM_COUNT]; for (sz_t k = 0; k < PRM_COUNT; ++k) x4[k] = load4g(zi, k * N_SZ / 4);\n" \
"	RNS_K y[4]; for (sz_t k = 0; k < PRM_COUNT; ++k) { y[0].r[k] = x4[k].s0; y[1].r[k] = x4[k].s1; y[2].r[k] = x4[k].s2; y[3].r[k] = x4[k].s3; }\n" \
"\n" \
"	big_type f = big_zero();\n" \
"	for (sz_t j = 0; j < CARRY_LENGTH; ++j)\n" \
"	{\n" \
"		f = big_add(f, big_mul_u32(getK_i(y[j]), a));\n" \
"		r[j] = extract_shift(&f, base_const);\n" \
"	}\n" \
"\n" \
"	const sz_t lid = id % CARRY_WG_SZ;\n" \
"	cl[lid] = f;\n" \
"	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = f;\n" \
"\n" \
"	barrier(CLK_LOCAL_MEM_FENCE);\n" \
"\n" \
"	carry_2(zi, cl, r, base_const, lid);\n" \
"}\n" \
"\n" \
"// --- misc ---\n" \
"\n" \
"__kernel\n" \
"void set(__global ZP4 * restrict const z, const uint_32 a)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"\n" \
"	for (sz_t k = 0; k < PRM_COUNT; ++k) z[k * N_SZ / 4 + id] = (id == 0) ? (ZP4)(a, 0, 0, 0) : (ZP4)(0, 0, 0, 0);\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void copy(__global ZP4 * restrict const z, const uint_32 reg_y, const uint_32 reg_x)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP4 * restrict const y = &z[reg_y * PRM_COUNT * N_SZ / 4];\n" \
"	__global const ZP4 * restrict const x = &z[reg_x * PRM_COUNT * N_SZ / 4];\n" \
"\n" \
"	y[id] = x[id];\n" \
"}\n" \
"\n" \
"__kernel\n" \
"void copyp(__global const ZP4 * restrict const z, __global ZP4 * restrict const zp, const uint_32 reg_x)\n" \
"{\n" \
"	const sz_t id = (sz_t)get_global_id(0);\n" \
"	__global ZP4 * restrict const y = zp;\n" \
"	__global const ZP4 * restrict const x = &z[reg_x * PRM_COUNT * N_SZ / 4];\n" \
"\n" \
"	y[id] = x[id];\n" \
"}\n" \
"";
