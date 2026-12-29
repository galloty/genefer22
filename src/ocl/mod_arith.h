/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

static const char * const src_ocl_mod_arith = \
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
"typedef uint	sz_t;\n" \
"typedef uint	uint_32;\n" \
"typedef int		int_32;\n" \
"typedef ulong	uint_64;\n" \
"typedef long	int_64;\n" \
"typedef uint2	uint2_32;\n" \
"typedef uint4	uint4_32;\n" \
"\n" \
"typedef uint_32		ZP;\n" \
"typedef uint2_32	ZP2;\n" \
"typedef uint4_32	ZP4;\n" \
"\n" \
"INLINE ZP addmod(const ZP lhs, const ZP rhs, const uint_32 p)\n" \
"{\n" \
"	return lhs + rhs - ((lhs >= p - rhs) ? p : 0);\n" \
"}\n" \
"\n" \
"INLINE ZP submod(const ZP lhs, const ZP rhs, const uint_32 p)\n" \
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
"INLINE ZP muladdmod_const(const ZP lhs, const ZP2 m, const ZP rhs, const uint_32 p)\n" \
"{\n" \
"	return addmod(mulmod_const(lhs, m.s0, m.s1, p), rhs, p);\n" \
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
"	return (ZP2)(mulmod(lhs.s0, rhs.s0, pq), mulmod(lhs.s1, rhs.s1, pq));\n" \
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
"// --- div 64/32\n" \
"\n" \
"// Using notations of Modular SIMD arithmetic in Mathemagix, Joris van der Hoeven, Grégoire Lecerf, Guillaume Quintin, 2014, HAL.\n" \
"// n = 31, alpha = 2^{n-2} = 2^29, s = r - 2, t = n + 1 = 32 => h = 1.\n" \
"// b < 2^31, a < 2^29 b\n" \
"// 2^{r-1} < b <= 2^r then a < 2^{r + 29} = 2^{s + 31} and (a >> s) < 2^31\n" \
"// b_inv = [2^{s + 32} / b]\n" \
"// b_inv < 2^{s + 32} / b < 2^{s + 32} / 2^{r-1} = 2^{s + 32} / 2^{s + 1} < 2^31\n" \
"// Let h be the number of iterations in Barrett's reduction, we have h = [a / b] - [[a / 2^s] b_inv / 2^32].\n" \
"// h = ([a/b] - a/b) + a/2^{s + 32} (2^{s + 32}/b - b_inv) + b_inv/2^32 (a/2^s - [a/2^s]) + ([a/2^s] b_inv / 2^32 - [[a/2^s] b_inv / 2^32])\n" \
"// Then -1 + 0 + 0 + 0 < h < 0 + 1/2 (2^{s + 32}/b - b_inv) + b_inv/2^32 + 1,\n" \
"// 0 <= h < 1 + 1/2 + 1/2 => h = 1.\n" \
"INLINE void udiv32(uint_32 * const q, uint_32 * const r, const uint_64 a, const uint_32 b, const uint_32 b_inv, const int s)\n" \
"{\n" \
"	const uint_32 qe = mul_hi((uint_32)(a >> s), b_inv), re = (uint_32)(a) - qe * b;\n" \
"	const bool o = (re >= b);\n" \
"	*q = qe + (o ? 1 : 0); *r = re - (o ? b : 0);\n" \
"}\n" \
"\n" \
"// 64 bits = 29 + 29 + 6 bits\n" \
"// 29 + 6 = 35 bits: ((2^35 - 1) >> s) < 2^32 => s >= 3 => r >= 5\n" \
"// 2^{r-1} < b => b >= 16\n" \
"INLINE uint_32 udivrem64_32(uint_64 * const x, const uint_32 b, const uint_32 b_inv, const int s)\n" \
"{\n" \
"	const uint_64 h = (*x) >> 29;\n" \
"	uint_32 qh, rh; udiv32(&qh, &rh, h, b, b_inv, s);\n" \
"	const uint_64 l = ((*x) & ((1u << 29) - 1)) | ((uint_64)(rh) << 29);\n" \
"	uint_32 ql, rl; udiv32(&ql, &rl, l, b, b_inv, s);\n" \
"	(*x) = ql | ((uint_64)(qh) << 29);\n" \
"	return rl;\n" \
"}\n" \
"\n" \
"INLINE int_32 divrem64_32(int_64 * const x, const uint_32 b, const uint_32 b_inv, const int s)\n" \
"{\n" \
"	const bool is_neg = ((*x) < 0);\n" \
"	uint_64 u = abs(*x);\n" \
"	const uint_32 ru = udivrem64_32(&u, b, b_inv, s);\n" \
"	(*x) = is_neg ? -(int_64)(u) : (int_64)(u);\n" \
"	return is_neg ? -(int_32)(ru) : (int_32)(ru);\n" \
"}\n" \
"";
