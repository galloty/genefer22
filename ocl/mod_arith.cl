/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#if __OPENCL_VERSION__ >= 120
	#define INLINE	static inline
#else
	#define INLINE
#endif

#if defined(__NV_CL_C_VERSION)
	#define PTX_ASM	1
#endif

typedef uint	sz_t;
typedef uint	uint_32;
typedef int		int_32;
typedef ulong	uint_64;
typedef long	int_64;
typedef uint2	uint2_32;
typedef uint4	uint4_32;

typedef uint_32		ZP;
typedef uint2_32	ZP2;
typedef uint4_32	ZP4;

INLINE ZP addmod(const ZP lhs, const ZP rhs, const uint_32 p)
{
	return lhs + rhs - ((lhs >= p - rhs) ? p : 0);
}

INLINE ZP submod(const ZP lhs, const ZP rhs, const uint_32 p)
{
	return lhs - rhs + ((lhs < rhs) ? p : 0);
}

// Montgomery multiplication by a constant: 1 mul + 2 mul_hi
INLINE ZP mulmod_const(const ZP lhs, const ZP rhs, const ZP rhs_q, const uint_32 p)
{
	return submod(mul_hi(lhs, rhs), mul_hi(lhs * rhs_q, p), p);
}

// Montgomery multiplication: 2 mul + 2 mul_hi
INLINE ZP mulmod(const ZP lhs, const ZP rhs, const uint2_32 pq)
{
	const uint_64 t = lhs * (uint_64)(rhs);
	const uint_32 lo = (uint_32)(t), hi = (uint_32)(t >> 32);
	return submod(hi, mul_hi(lo * pq.s1, pq.s0), pq.s0);
}

INLINE ZP muladdmod_const(const ZP lhs, const ZP2 m, const ZP rhs, const uint_32 p)
{
	return addmod(mulmod_const(lhs, m.s0, m.s1, p), rhs, p);
}

INLINE ZP submulmod(const ZP lhs, const ZP rhs, const ZP m, const uint_32 p, const uint_32 q)
{
	return mulmod_const(submod(lhs, rhs, p), m, m * q, p);
}

INLINE ZP sqrmod(const ZP lhs, const uint2_32 pq) { return mulmod(lhs, lhs, pq); }

INLINE ZP set_i32(const int_32 i, const uint_32 p) { return (uint_32)(i) + ((i < 0) ? p : 0); }

// --- v2

INLINE ZP2 addmod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p)
{
	return (ZP2)(addmod(lhs.s0, rhs.s0, p), addmod(lhs.s1, rhs.s1, p));
}

INLINE ZP2 submod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p)
{
	return (ZP2)(submod(lhs.s0, rhs.s0, p), submod(lhs.s1, rhs.s1, p));
}

INLINE ZP2 mulmod_const2(const ZP2 lhs, const ZP2 rhs, const ZP2 rhs_q, const uint_32 p)
{
	return (ZP2)(mulmod_const(lhs.s0, rhs.s0, rhs_q.s0, p), mulmod_const(lhs.s1, rhs.s1, rhs_q.s1, p));
}

INLINE ZP2 mulmod2(const ZP2 lhs, const ZP2 rhs, const uint2_32 pq)
{
	return (ZP2)(mulmod(lhs.s0, rhs.s0, pq), mulmod(lhs.s1, rhs.s1, pq));
}

// --- v4

INLINE ZP4 addmod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p)
{
	return (ZP4)(addmod2(lhs.s01, rhs.s01, p), addmod2(lhs.s23, rhs.s23, p));
}

INLINE ZP4 submod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p)
{
	return (ZP4)(submod2(lhs.s01, rhs.s01, p), submod2(lhs.s23, rhs.s23, p));
}

INLINE ZP4 mulmod_const4(const ZP4 lhs, const ZP4 rhs, const ZP4 rhs_q, const uint_32 p)
{
	return (ZP4)(mulmod_const2(lhs.s01, rhs.s01, rhs_q.s01, p), mulmod_const2(lhs.s23, rhs.s23, rhs_q.s23, p));
}

INLINE ZP4 mulmod4(const ZP4 lhs, const ZP4 rhs, const uint2_32 pq)
{
	return (ZP4)(mulmod2(lhs.s01, rhs.s01, pq), mulmod2(lhs.s23, rhs.s23, pq));
}

// --- carry-in and carry-out add/sub

INLINE uint_64 addcc(const uint_64 a, const uint_64 b, bool * const carry)
{
	const uint_64 t = a + b;
	const bool c1 = (t < b);
	const uint_64 c = t + ((*carry) ? 1 : 0);
	const bool c2 = (c < (*carry));
	(*carry) = c1 | c2;
	return c;
}

INLINE uint_64 subcc(const uint_64 a, const uint_64 b, bool * const carry)
{
	const uint_64 t = a - b;
	const bool c1 = (a < b);
	const uint_64 c = t - ((*carry)  ? 1 : 0);
	const bool c2 = (t < (*carry));
	(*carry) = c1 | c2;
	return c;
}

// --- div 64/32

// Using notations of Modular SIMD arithmetic in Mathemagix, Joris van der Hoeven, Grégoire Lecerf, Guillaume Quintin, 2014, HAL.
// n = 31, alpha = 2^{n-2} = 2^29, s = r - 2, t = n + 1 = 32 => h = 1.
// b < 2^31, a < 2^29 b
// 2^{r-1} < b <= 2^r then a < 2^{r + 29} = 2^{s + 31} and (a >> s) < 2^31
// b_inv = [2^{s + 32} / b]
// b_inv < 2^{s + 32} / b < 2^{s + 32} / 2^{r-1} = 2^{s + 32} / 2^{s + 1} < 2^31
// Let h be the number of iterations in Barrett's reduction, we have h = [a / b] - [[a / 2^s] b_inv / 2^32].
// h = ([a/b] - a/b) + a/2^{s + 32} (2^{s + 32}/b - b_inv) + b_inv/2^32 (a/2^s - [a/2^s]) + ([a/2^s] b_inv / 2^32 - [[a/2^s] b_inv / 2^32])
// Then -1 + 0 + 0 + 0 < h < 0 + 1/2 (2^{s + 32}/b - b_inv) + b_inv/2^32 + 1,
// 0 <= h < 1 + 1/2 + 1/2 => h = 1.
INLINE void udiv32(uint_32 * const q, uint_32 * const r, const uint_64 a, const uint_32 b, const uint_32 b_inv, const int s)
{
	const uint_32 qe = mul_hi((uint_32)(a >> s), b_inv), re = (uint_32)(a) - qe * b;
	const bool o = (re >= b);
	*q = qe + (o ? 1 : 0); *r = re - (o ? b : 0);
}

// 63 bits = 29 + 29 + 5 bits
// 29 + 5 = 34 bits: ((2^34 - 1) >> s) < 2^32 => s >= 2 => r >= 4
// 2^{r-1} < b => b >= 8
INLINE int_32 int_64_divrem_32(int_64 * const x, const uint_32 b, const uint_32 b_inv, const int s)
{
	const bool is_neg = ((*x) < 0);
	if (is_neg) *x = -(*x);

	const uint_64 h = (*x) >> 29;
	uint_32 qh, rh; udiv32(&qh, &rh, h, b, b_inv, s);
	const uint_64 l = ((*x) & ((1u << 29) - 1)) | ((uint_64)(rh) << 29);
	uint_32 ql, rl; udiv32(&ql, &rl, l, b, b_inv, s);
	*x = ql | ((uint_64)(qh) << 29);

	if (is_neg) *x = -(*x);
	return is_neg ? -(int_32)(rl) : (int_32)(rl);
}

// --- int_96

typedef struct { uint_64 l; int_32 h; } int_96;

INLINE int_96 int_96_zero() { int_96 r; r.l = 0; r.h = 0; return r; }

INLINE int_32 int_96_get_i32(const int_96 x) { return (int_32)(x.l); }
INLINE int_96 int_96_set_i32(const int_32 x) { int_96 r; r.l = (uint_64)(x); r.h = (int_32)((x < 0) ? -1 : 0); return r; }

INLINE int_64 int_96_get_i64(const int_96 x) { return (int_64)(x.l); }
INLINE int_96 int_96_set_i64(const int_64 x) { int_96 r; r.l = (uint_64)(x); r.h = (int_32)((x < 0) ? -1 : 0); return r; }

INLINE int_96 int_96_add(const int_96 x, const int_96 y)
{
	int_96 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.s32 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l[0]), "=r" (r.h)
		: "l" (x.l[0]), "r" (x.h),
		  "l" (y.l[0]), "r" (y.h));
#else
	bool carry = false;
	r.l = addcc(x.l, y.l, &carry);
	r.h = x.h + y.h + (carry ? 1: 0);
#endif
	return r;
}

INLINE int_96 int_96_neg(const int_96 x)
{
	int_96 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"sub.cc.u64 %0, 0, %2;\n\t"
		"subc.s32 %1, 0, %3;\n\t"
		"}"
		: "=l" (r.l[0]), "=r" (r.h)
		: "l" (x.l[0]), "r" (x.h));
#else
	bool carry = false;
	r.l = subcc(0u, x.l, &carry);
	r.h = -x.h - (carry ? 1: 0);
#endif
	return r;
}

INLINE int_96 int_96_mul_u32(const int_96 x, const uint_32 y)
{
	uint_32 carry = 0;
	const uint_32 x0 = (uint_32)(x.l), x1 = (uint_32)(x.l >> 32);
	const uint_64 s0 = x0 * (uint_64)(y) + carry;
	carry = (uint_32)(s0 >> 32);
	const uint_64 s1 = x1 * (uint_64)(y) + carry;
	carry = (uint_32)(s1 >> 32);
	int_96 r;
	r.l = (s1 << 32) | (uint_32)(s0);
	r.h = x.h * (int_32)(y) + (int_32)(carry);
	return r;
}

INLINE int_96 int_96_mad(const int_64 a, const uint_32 b, const uint_32 c)
{
	const uint_32 al = (uint_32)(a); const int_32 ah = (int_32)(a >> 32);

	const uint_64 s00 = al * (uint_64)(b);
	const int_64 s10 = ah * (int_64)(b) + (uint_32)(s00 >> 32);

	int_96 r; r.l = (uint_64)(s10 << 32) | (uint_32)(s00); r.h = (int_32)(s10 >> 32);

#if defined(PTX_ASM)
	const uint_64 c64 = c;
	asm ("{\n\t"
		"add.cc.u64 %0, %0, %2;\n\t"
		"addc.s32 %1, %1, 0;\n\t"
		"}"
		: "+l" (r.l), "+r" (r.h)
		: "l" (c64));
#else
	r.l += c; r.h += (r.l < c) ? 1: 0;
#endif
	return r;
}

// 95 bits = 3*29 + 8 bits
// 29 + 8 = 37 bits: ((2^37 - 1) >> s) < 2^32 => s >= 5 => r >= 7
// 2^{r-1} < b => b >= 64
INLINE int_32 int_96_divrem_32(int_96 * const x, const uint_32 b, const uint_32 b_inv, const int s)
{
	const bool is_neg = (x->h < 0);
	if (is_neg) (*x) = int_96_neg(*x);

	const uint_64 x2 = (x->l >> (2*29)) | (x->h << (64 - 2*29));
	uint_32 q2, r2; udiv32(&q2, &r2, x2, b, b_inv, s);

	const uint_64 x1 = ((x->l >> 29) & ((1u << 29) - 1)) | ((uint_64)(r2) << 29);
	uint_32 q1, r1; udiv32(&q1, &r1, x1, b, b_inv, s);

	const uint_64 x0 = (x->l & ((1u << 29) - 1)) | ((uint_64)(r1) << 29);
	uint_32 q0, r0; udiv32(&q0, &r0, x0, b, b_inv, s);

	x->l = q0 | ((uint_64)(q1) << 29) | ((uint_64)(q2) << (2*29));
	x->h = q2 >> (64 - 2*29);

	if (is_neg) (*x) = int_96_neg(*x);
	return is_neg ? -(int_32)(r0) : (int_32)(r0);
}
