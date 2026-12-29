/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

// --- carry ---

// --- RNS

typedef struct { ZP r[PRM_COUNT]; } RNS_K;

INLINE RNS_K setK_u32(const uint_32 u) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = u; return r; }
INLINE RNS_K setK_i32(const int_32 i) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = set_i32(i, c_pq[k].s0); return r; }

INLINE RNS_K mul_two31_addmodK(const RNS_K lhs, const RNS_K rhs)
{
	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = muladdmod_const(lhs.r[k], c_two31[k], rhs.r[k], c_pq[k].s0); return r;
}

// ---

// carry-in and carry-out addition
INLINE uint_64 _addcc(const uint_64 a, const uint_64 b, bool * const carry)
{
	const uint_64 t = a + b;
	const bool c1 = (t < b);
	const uint_64 c = t + ((*carry) ? 1 : 0);
	const bool c2 = (c < (*carry));
	(*carry) = c1 | c2;
	return c;
}

// carry-in and carry-out subtraction
INLINE uint_64 _subcc(const uint_64 a, const uint_64 b, bool * const carry)
{
	const uint_64 t = a - b;
	const bool c1 = (a < b);
	const uint_64 c = t - ((*carry)  ? 1 : 0);
	const bool c2 = (t < (*carry));
	(*carry) = c1 | c2;
	return c;
}

// Niels Moller and Torbjorn Granlund, Improved division by invariant integers, Algorithm 4
INLINE void _udiv32(uint_32 * const q, uint_32 * const r, const uint_32 u1, const uint_32 u0, const uint_32 d, const uint_32 v)
{
	const uint_64 m = u1 * (uint_64)(v) + (u0 | ((uint_64)(u1) << 32));
	uint_32 q0 = (uint_32)(m), q1 = (uint_32)(m >> 32) + 1;

	uint_32 t = u0 - q1 * d;
	if (t > q0) { t += d; q1 -= 1; }
	if (t >= d) { t -= d; q1 += 1; }	// unlikely condition

	(*r) = t; (*q) = q1;
}

// Niels Moller and Torbjorn Granlund, Improved division by invariant integers, Algorithm 4
INLINE void _udiv64(uint_64 * const q, uint_64 * const r, const uint_64 u1, const uint_64 u0, const uint_64 d, const uint_64 v)
{
	uint_64 q0 = u1 * v, q1 = mad_hi(u1, v, (uint_64)(1));
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %0, %2;\n\t"
		"addc.u64 %1, %1, %3;\n\t"
		"}"
		: "+l" (q0), "+l" (q1)
		: "l" (u0), "l" (u1));
#else
	q0 += u0; q1 += u1 + ((q0 < u0) ? 1 : 0);
#endif

	uint_64 t = u0 - q1 * d;
	if (t > q0) { t += d; q1 -= 1; }
	if (t >= d) { t -= d; q1 += 1; }	// unlikely condition

	(*r) = t; (*q) = q1;
}

INLINE uint_32 _udivrem64_32(uint_64 * const x, const uint_32 ds, const uint_32 dinv, const int shift)
{
	// TODO barrett is faster
	const uint_32 nh = (uint_32)((*x) >> 32), nl = (uint_32)(*x);
	uint_32 r = nh >> (32 - shift);
	const uint_32 nshift = (nh << shift) | (nl >> (32 - shift));
	uint_32 qh; _udiv32(&qh, &r, r, nshift, ds, dinv);
	uint_32 ql; _udiv32(&ql, &r, r, nl << shift, ds, dinv);
	(*x) = ql | ((uint_64)(qh) << 32);
	return r >> shift;
}

INLINE int_32 _divrem64_32(int_64 * const x, const uint_32 ds, const uint_32 dinv, const int shift)
{
	const bool is_neg = ((*x) < 0);
	uint_64 u = abs(*x);
	const uint_32 ru = _udivrem64_32(&u, ds, dinv, shift);
	(*x) = is_neg ? -(int_64)(u) : (int_64)(u);
	return is_neg ? -(int_32)(ru) : (int_32)(ru);
}

#if (PRM_COUNT >= 3)

typedef struct { uint_64 l; uint_32 h; } uint_96;

INLINE uint_96 uint_96_add(const uint_96 a, const uint_96 b)
{
	uint_96 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.u32 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l), "=r" (r.h)
		: "l" (a.l), "r" (a.h),
		  "l" (b.l), "r" (b.h));
#else
	r.l = a.l + b.l; r.h = a.h + b.h + ((r.l < b.l) ? 1: 0);
#endif
	return r;
}

INLINE uint_96 uint_96_sub(const uint_96 a, const uint_96 b)
{
	uint_96 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"sub.cc.u64 %0, %2, %4;\n\t"
		"subc.u32 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l), "=r" (r.h)
		: "l" (a.l), "r" (a.h),
		  "l" (b.l), "r" (b.h));
#else
	r.l = a.l - b.l; r.h = a.h - b.h - ((a.l < b.l) ? 1: 0);
#endif
	return r;
}

INLINE uint_96 uint_96_add32(const uint_96 a, const uint_32 b)
{
	uint_96 b96; b96.l = b; b96.h = 0;
	return uint_96_add(a, b96);
}

INLINE uint_96 uint_96_sub32(const uint_96 a, const uint_32 b)
{
	uint_96 b96; b96.l = b; b96.h = 0;
	return uint_96_sub(a, b96);
}

INLINE void uint_192_add(uint_96 * const yh, uint_96 * const yl, const uint_96 xh, const uint_96 xl)
{
	uint_64 x0 = xl.l, x1 = xl.h | (xh.l << 32), x2 = (xh.l >> 32) | ((uint_64)(xh.h) << 32);
	uint_64 y0 = yl->l, y1 = yl->h | (yh->l << 32), y2 = (yh->l >> 32) | ((uint_64)(yh->h) << 32);
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %0, %3;\n\t"
		"addc.cc.u64 %1, %1, %4;\n\t"
		"addc.u64 %2, %2, %5;\n\t"
		"}"
		: "+l" (y0), "+l" (y1), "+l" (y2)
		: "l" (x0), "l" (x1), "l" (x2));
#else
	bool carry = false;
	y0 = _addcc(y0, x0, &carry);
	y1 = _addcc(y1, x1, &carry);
	y2 += x2 + (carry ? 1: 0);
#endif
	yl->l = y0; yl->h = (uint_32)(y1);
	yh->l = (y1 >> 32) | (y2 << 32); yh->h = (uint_32)(y2 >> 32);
}

INLINE bool uint_96_gt(const uint_96 a, const uint_96 b)
{
	return ((a.h > b.h) || ((a.h == b.h) && (a.l > b.l)));
}

INLINE bool uint_96_gte(const uint_96 a, const uint_96 b)
{
	return ((a.h > b.h) || ((a.h == b.h) && (a.l >= b.l)));
}

INLINE uint_96 uint_96_lshift(const uint_96 a, const int s)	// 0 < s < 32
{
	uint_96 r; r.h = (a.h << s) | (uint_32)(a.l >> (64 - s)); r.l = a.l << s;
	return r; 
}

INLINE uint_96 uint_96_brshift(const uint_96 a, const int s)	// 64 <= s < 96
{
	uint_96 r; r.h = 0; r.l = a.h >> (s - 64);
	return r; 
}

INLINE uint_96 uint_96_or(const uint_96 a, const uint_96 b)
{
	uint_96 r; r.l = a.l | b.l; r.h = a.h | b.h;
	return r; 
}

INLINE uint_96 uint_96_mul(const uint_96 a, const uint_96 b)
{
	const uint_32 a0 = (uint_32)(a.l), a1 = (uint_32)(a.l >> 32), a2 = a.h;
	const uint_32 b0 = (uint_32)(b.l), b1 = (uint_32)(b.l >> 32), b2 = b.h;

	const uint_64 s00 = a0 * (uint_64)(b0);

	const uint_64 s01 = a0 * (uint_64)(b1) + (uint_32)(s00 >> 32);
	const uint_64 s10 = a1 * (uint_64)(b0) + (uint_32)(s01);

	const uint_32 s02 = a0 * b2 + (uint_32)(s01 >> 32);
	const uint_32 s11 = a1 * b1 + (uint_32)(s10 >> 32);
	const uint_32 s20 = a2 * b0 + s02 + s11;
	
	uint_96 r; r.l = (uint_64)(s10 << 32) | (uint_32)(s00); r.h = s20;
	return r;
}

INLINE uint_96 uint_96_mul_wide(const uint_96 a, const uint_96 b, uint_96 * const hi)
{
	const uint_32 a0 = (uint_32)(a.l), a1 = (uint_32)(a.l >> 32), a2 = a.h;
	const uint_32 b0 = (uint_32)(b.l), b1 = (uint_32)(b.l >> 32), b2 = b.h;

	const uint_64 s00 = a0 * (uint_64)(b0);

	const uint_64 s01 = a0 * (uint_64)(b1) + (uint_32)(s00 >> 32);
	const uint_64 s10 = a1 * (uint_64)(b0) + (uint_32)(s01);

	const uint_64 s02 = a0 * (uint_64)(b2) + (uint_32)(s01 >> 32);
	const uint_64 s11 = a1 * (uint_64)(b1) + (uint_32)(s10 >> 32);
	const uint_64 s20 = a2 * (uint_64)(b0) + (uint_32)(s02) + (uint_32)(s11);

	const uint_64 s12 = a1 * (uint_64)(b2) + (uint_32)(s02 >> 32) + (uint_32)(s11 >> 32);
	const uint_64 s21 = a2 * (uint_64)(b1) + (uint_32)(s20 >> 32) + (uint_32)(s12);
	
	const uint_64 s22 = a2 * (uint_64)(b2) + (uint_32)(s12 >> 32) + (uint_32)(s21 >> 32);

	uint_96 lo; lo.l = (uint_64)(s10 << 32) | (uint_32)(s00); lo.h = (uint_32)(s20);
	hi->l = (uint_64)(s22 << 32) | (uint_32)(s21); hi->h = (uint_32)(s22 >> 32);
	return lo;
}

INLINE void _udiv96(uint_96 * const q, uint_96 * const r, const uint_96 u1, const uint_96 u0, const uint_96 d, const uint_96 v)
{
	uint_96 q1, q0 = uint_96_mul_wide(u1, v, &q1);
	uint_192_add(&q1, &q0, u1, u0); q1 = uint_96_add32(q1, 1);

	uint_96 t = uint_96_sub(u0, uint_96_mul(q1, d));
	if (uint_96_gt(t, q0)) { t = uint_96_add(t, d); q1 = uint_96_sub32(q1, 1); }
	if (uint_96_gte(t, d)) { t = uint_96_sub(t, d); q1 = uint_96_add32(q1, 1); }	// unlikely condition

	(*r) = t; (*q) = q1;
}

#endif
#if (PRM_COUNT >= 4)

typedef struct { uint_64 l; uint_64 h; } uint_128;

INLINE uint_128 uint_128_add(const uint_128 x, const uint_128 y, bool * const carry)
{
	uint_128 r;
	r.l = x.l + y.l;
	(*carry) = (r.l < y.l);
	r.h = _addcc(x.h, y.h, carry);
	return r;
}

INLINE uint_128 uint_128_mul(const uint_64 a, const uint_64 b) { uint_128 r; r.l = a * b; r.h = mul_hi(a, b); return r; }

INLINE uint_128 uint_128_mad(const uint_64 a, const uint_64 b, const uint_64 c)
{
	uint_128 r = uint_128_mul(a, b);
	r.l += c; r.h += (r.l < c) ? 1: 0;	// TODO PTX_ASM
	return r;
}

typedef struct { uint_64 l; int_64 h; } int_128;

INLINE int_128 int_128_add_u64(const int_128 x, const uint_64 y)
{
	int_128 r; 
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.s64 %1, %3, 0;\n\t"
		"}"
		: "=l" (r.l), "=l" (r.h)
		: "l" (x.l), "l" (x.h),
		  "l" (y));
#else
	r.l = x.l + y; r.h = x.h + ((r.l < y) ? 1: 0);
#endif
	return r;
}

INLINE int_128 int_128_add_i64(const int_128 x, const int_64 y)
{
	const uint_64 l = (uint_64)(y); const int_64 h = (y < 0) ? -1 : 0;
	int_128 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.s64 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l), "=l" (r.h)
		: "l" (x.l), "l" (x.h),
		  "l" (l), "l" (h));
#else
	r.l = x.l + l; r.h = x.h + h + ((r.l < l) ? 1: 0);
#endif
	return r;
}

INLINE int_128 int_128_mul(const uint_64 a, const int_64 b)
{
	const uint_32 al = (uint_32)(a), ah = (uint_32)(a >> 32);
	const uint_32 bl = (uint_32)(b); const int_32 bh = (int_32)(b >> 32);

	const uint_64 s00 = al * (uint_64)(bl);
	const uint_64 s10 = ah * (uint_64)(bl) + (uint_32)(s00 >> 32);
	const int_64 s01 = al * (int_64)(bh) + (uint_32)(s10);
	const int_64 s11 = ah * (int_64)(bh) + (uint_32)(s10 >> 32) + (int_32)(s01 >> 32);

	int_128 r; r.l = (uint_64)(s01 << 32) | (uint_32)(s00); r.h = s11;
	return r;
}

INLINE int_128 int_128_madu(const uint_64 a, const int_64 b, const uint_64 c)
{
	const int_128 r = int_128_mul(a, b);
	return int_128_add_u64(r, c);
}

INLINE int_128 int_128_madi(const uint_64 a, const int_64 b, const int_64 c)
{
	const int_128 r = int_128_mul(a, b);
	return int_128_add_i64(r, c);
}

#endif

#if (PRM_COUNT >= 8)

typedef struct { uint_128 l; int_128 h; } int_256;

INLINE int_256 int_256_mad(const uint_128 a, const int_128 b, const uint_128 c)
{
	const uint_128 s00 = uint_128_mul(a.l, b.l);
	const uint_128 s10 = uint_128_mad(a.h, b.l, s00.h);
	const int_128 s01 = int_128_madu(a.l, b.h, s10.l);
	const int_128 s11 = int_128_add_i64(int_128_madu(a.h, b.h, s10.h), s01.h);

	int_256 r; r.l.l = s00.l; r.l.h = s01.l; r.h = s11;
	bool carry;	// TODO PTX_ASM
	r.l = uint_128_add(r.l, c, &carry); r.h = int_128_add_i64(r.h, carry ? 1 : 0);
	return r;
}

#endif

#if (PCK_FACTOR == 1)

typedef int_32 pck_type;

INLINE void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x)
{
	__global const ZP4 * const x4 = (__global const ZP4 *)x;
	const ZP4 t = x4[0 * N_LENGTH / 4];
	r[0] = t.s0; r[1] = t.s1; r[2] = t.s2; r[3] = t.s3;
}

INLINE void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r)
{
	for (size_t i = 0; i < 4; ++i) y[i].r[0] = r[i];
}

#elif (PCK_FACTOR == 2)

typedef int_64 pck_type;

INLINE void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x)
{
	__global const ZP4 * const x4 = (__global const ZP4 *)x;
	const ZP4 t0 = x4[0 * N_LENGTH / 4], t1 = x4[1 * N_LENGTH / 4];
	for (size_t i = 0; i < 4; ++i)
	{
		r[0] = t0.s0 | ((int_64)(t1.s0) << 32);
		r[1] = t0.s1 | ((int_64)(t1.s1) << 32);
		r[2] = t0.s2 | ((int_64)(t1.s2) << 32);
		r[3] = t0.s3 | ((int_64)(t1.s3) << 32);
	}
}

INLINE void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r)
{
	for (size_t i = 0; i < 4; ++i)
	{
		y[i].r[0] = (ZP)(r[i]); y[i].r[1] = (ZP)(r[i] >> 32);
	}
}

#elif (PCK_FACTOR == 4)

typedef int_128 pck_type;

INLINE void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x)
{
	__global const ZP4 * const x4 = (__global const ZP4 *)x;
	const ZP4 t0 = x4[0 * N_LENGTH / 4], t1 = x4[1 * N_LENGTH / 4], t2 = x4[2 * N_LENGTH / 4], t3 = x4[3 * N_LENGTH / 4];
	for (size_t i = 0; i < 4; ++i)
	{
		r[0].l = t0.s0 | ((uint_64)(t1.s0) << 32); r[0].h = t2.s0 | ((int_64)(t3.s0) << 32);
		r[1].l = t0.s1 | ((uint_64)(t1.s1) << 32); r[1].h = t2.s1 | ((int_64)(t3.s1) << 32);
		r[2].l = t0.s2 | ((uint_64)(t1.s2) << 32); r[2].h = t2.s2 | ((int_64)(t3.s2) << 32);
		r[3].l = t0.s3 | ((uint_64)(t1.s3) << 32); r[3].h = t2.s3 | ((int_64)(t3.s3) << 32);
	}
}

INLINE void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r)
{
	for (size_t i = 0; i < 4; ++i)
	{
		y[i].r[0] = (ZP)(r[i].l); y[i].r[1] = (ZP)(r[i].l >> 32);
		y[i].r[2] = (ZP)(r[i].h); y[i].r[3] = (ZP)(r[i].h >> 32);
	}
}

#endif

#if (PRM_COUNT == 2)

typedef struct { int_64 l[1]; } big_type;		// 64-bit, size = PRM_COUNT * 32 > LN + 2 * LBASE

INLINE big_type big_zero() { big_type r; r.l[0] = 0; return r; }
INLINE big_type big_add(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] + y.l[0]; return r; }
INLINE big_type big_sub(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] - y.l[0]; return r; }
INLINE big_type big_neg(const big_type x) { big_type r; r.l[0] = -x.l[0]; return r; }
INLINE big_type big_inc(const big_type x) { big_type r; r.l[0] = x.l[0] + 1; return r; }
INLINE big_type big_add_pck(const big_type x, const pck_type y) { big_type r; r.l[0] = x.l[0] + y; return r; }	// PCK_FACTOR = 1
INLINE big_type big_mul_u32(const big_type x, const uint_32 y) { big_type r; r.l[0] = x.l[0] * (int_64)(y); return r; }
INLINE int_32 big_div_rem32_2(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift) { return _divrem64_32(&(x->l[0]), ds, dinv, shift); }

INLINE big_type garner2(const ZP r0, const ZP r1)
{
	// convert to mixed-radix representation, we must have P1 < P0
	const ZP u1 = r1;
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(r0, u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p1 = c_pq[1].s0;
	big_type r; r.l[0] = (int_64)(p1) * i0 + u1;
	return r;
}

INLINE big_type getK_i(const RNS_K r) { return garner2(r.r[0], r.r[1]); }

#else

// size = PRM_COUNT * 32 > LN + 2 * LBASE
#define BIG_LSIZE	((PRM_COUNT - 1) / 2)
#if (PRM_COUNT % 2 == 1)
#define HTYPE	int_32
#else
#define HTYPE	int_64
#endif

#endif

#if (PRM_COUNT >= 3)

typedef struct { uint_64 l; int_32 h; } int_96;

INLINE int_96 uint_96_rshift(const uint_96 a, const int s)	// 0 < s < 32
{
	int_96 r; r.h = (int_32)(a.h >> s); r.l = (a.l >> s) | ((uint_64)(a.h) << (64 - s));
	return r; 
}

INLINE int_96 int_96_neg(const int_96 a)
{
	int_96 r;
#if defined(PTX_ASM)
	asm ("{\n\t"
		"sub.cc.u64 %0, 0, %2;\n\t"
		"subc.s32 %1, 0, %3;\n\t"
		"}"
		: "=l" (r.l), "=r" (r.h)
		: "l" (a.l), "r" (a.h));
#else
	r.l = -a.l; r.h = -a.h - ((0 < a.l) ? 1: 0);
#endif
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

#endif

#if (PRM_COUNT >= 3)

typedef struct { uint_64 l[BIG_LSIZE]; HTYPE h; } big_type;

INLINE big_type big_zero() { big_type r; for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = 0; r.h = 0; return r; }

INLINE big_type big_set_u64(const uint_64 x)
{
	big_type r; r.l[0] = x; for (sz_t i = 1; i < BIG_LSIZE; ++i) r.l[i] = 0; r.h = 0;
	return r;
}

INLINE big_type big_set_i64(const int_64 x)
{
	big_type r; r.l[0] = (uint_64)(x);
	for (sz_t i = 1; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x < 0) ? -1 : 0);
	r.h = (HTYPE)((x < 0) ? -1 : 0);
	return r;
}

INLINE big_type big_set_i96(const int_96 x)
{
	big_type r; r.l[0] = x.l;
	if (BIG_LSIZE == 1) r.h = x.h;
	else
	{
		r.l[1] = (uint_64)(int_64)(x.h);
		for (sz_t i = 2; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h < 0) ? -1 : 0);
		r.h = (HTYPE)((x.h < 0) ? -1 : 0);
	}
	return r;
}

#if (PRM_COUNT >= 4)
INLINE big_type big_set_i128(const int_128 x)
{
	big_type r; r.l[0] = x.l;
	if (BIG_LSIZE == 1) r.h = x.h;
	else
	{
		r.l[1] = (uint_64)(x.h);
		for (sz_t i = 2; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h < 0) ? -1 : 0);
		r.h = (HTYPE)((x.h < 0) ? -1 : 0);
	}
	return r;
}
#endif

#if (PRM_COUNT >= 8)
INLINE big_type big_set_i256(const int_256 x)
{
	big_type r; r.l[0] = x.l.l; r.l[1] = x.l.h; r.l[2] = x.h.l;
	if (BIG_LSIZE == 3) r.h = x.h.h;
	else
	{
		r.l[3] = (uint_64)(x.h.h);
		for (sz_t i = 4; i < BIG_LSIZE; ++i) r.l[i] = (uint_64)((x.h.h < 0) ? -1 : 0);
		r.h = (HTYPE)((x.h.h < 0) ? -1 : 0);
	}
	return r;
}
#endif

INLINE big_type big_add(const big_type x, const big_type y)
{
	big_type r;
#if defined(PTX_ASM)
#if (PRM_COUNT == 3)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.s32 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l[0]), "=r" (r.h)
		: "l" (x.l[0]), "r" (x.h),
		  "l" (y.l[0]), "r" (y.h));
#elif (PRM_COUNT == 4)
	asm ("{\n\t"
		"add.cc.u64 %0, %2, %4;\n\t"
		"addc.s64 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.h)
		: "l" (x.l[0]), "l" (x.h),
		  "l" (y.l[0]), "l" (y.h));
#elif (PRM_COUNT == 5)
	asm ("{\n\t"
		"add.cc.u64 %0, %3, %6;\n\t"
		"addc.cc.u64 %1, %4, %7;\n\t"
		"addc.s32 %2, %5, %8;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.l[1]), "=r" (r.h)
		: "l" (x.l[0]), "l" (x.l[1]), "r" (x.h),
		  "l" (y.l[0]), "l" (y.l[1]), "r" (y.h));
#elif (PRM_COUNT == 6)
	asm ("{\n\t"
		"add.cc.u64 %0, %3, %6;\n\t"
		"addc.cc.u64 %1, %4, %7;\n\t"
		"addc.s64 %2, %5, %8;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.l[1]), "=l" (r.h)
		: "l" (x.l[0]), "l" (x.l[1]), "l" (x.h),
		  "l" (y.l[0]), "l" (y.l[1]), "l" (y.h));
#else
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);
	r.h = x.h + y.h + (carry ? 1: 0);
#endif	// PRM_COUNT
#else	// PTX_ASM
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);
	r.h = x.h + y.h + (carry ? 1: 0);
#endif
	return r;
}

INLINE big_type big_sub(const big_type x, const big_type y)
{
	big_type r;
#if defined(PTX_ASM)
#if (PRM_COUNT == 3)
	asm ("{\n\t"
		"sub.cc.u64 %0, %2, %4;\n\t"
		"subc.s32 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l[0]), "=r" (r.h)
		: "l" (x.l[0]), "r" (x.h),
		  "l" (y.l[0]), "r" (y.h));
#elif (PRM_COUNT == 4)
	asm ("{\n\t"
		"sub.cc.u64 %0, %2, %4;\n\t"
		"subc.s64 %1, %3, %5;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.h)
		: "l" (x.l[0]), "l" (x.h),
		  "l" (y.l[0]), "l" (y.h));
#elif (PRM_COUNT == 5)
	asm ("{\n\t"
		"sub.cc.u64 %0, %3, %6;\n\t"
		"subc.cc.u64 %1, %4, %7;\n\t"
		"subc.s32 %2, %5, %8;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.l[1]), "=r" (r.h)
		: "l" (x.l[0]), "l" (x.l[1]), "r" (x.h),
		  "l" (y.l[0]), "l" (y.l[1]), "r" (y.h));
#elif (PRM_COUNT == 6)
	asm ("{\n\t"
		"sub.cc.u64 %0, %3, %6;\n\t"
		"subc.cc.u64 %1, %4, %7;\n\t"
		"subc.s64 %2, %5, %8;\n\t"
		"}"
		: "=l" (r.l[0]), "=l" (r.l[1]), "=l" (r.h)
		: "l" (x.l[0]), "l" (x.l[1]), "l" (x.h),
		  "l" (y.l[0]), "l" (y.l[1]), "l" (y.h));
#else
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);
	r.h = x.h - y.h - (carry ? 1: 0);
#endif	// PRM_COUNT
#else	// PTX_ASM
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);
	r.h = x.h - y.h - (carry ? 1: 0);
#endif
	return r;
}

INLINE big_type big_neg(const big_type x) { return big_sub(big_zero(), x); }

INLINE big_type big_add_u64(const big_type x, const uint_64 y)
{
	return big_add(x, big_set_u64(y));
}

INLINE big_type big_add_i64(const big_type x, const int_64 y)
{
	return big_add(x, big_set_i64(y));
}

INLINE big_type big_add_u32(const big_type x, const uint_32 y) { return big_add_u64(x, (uint_64)(y)); }

INLINE big_type big_inc(const big_type x) { return big_add_u64(x, 1); }

INLINE big_type big_mul_u32(const big_type x, const uint_32 y)
{
	big_type r;
	uint_32 carry = 0;
	for (sz_t i = 0; i < BIG_LSIZE; ++i)
	{
		const uint_32 x0 = (uint_32)(x.l[i]), x1 = (uint_32)(x.l[i] >> 32);
		const uint_64 s0 = x0 * (uint_64)(y) + carry;
		carry = (uint_32)(s0 >> 32);
		const uint_64 s1 = x1 * (uint_64)(y) + carry;
		carry = (uint_32)(s1 >> 32);
		r.l[i] = (s1 << 32) | (uint_32)(s0);
	}
	r.h = x.h * (HTYPE)(y) + (HTYPE)(carry);
	// r.h = (HTYPE)(x.h * (int_64)(y) + carry);
	return r;
}

#if (PRM_COUNT >= 6)

INLINE big_type big_mul_u64(const big_type x, const uint_64 y)
{
	const uint_32 y0 = (uint_32)(y), y1 = (uint_32)(y >> 32);
	big_type r;
	uint_64 carry = 0;
	for (sz_t i = 0; i < BIG_LSIZE; ++i)
	{
		const uint_32 x0 = (uint_32)(x.l[i]), x1 = (uint_32)(x.l[i] >> 32);
		const uint_64 s00 = x0 * (uint_64)(y0) + (uint_32)(carry);
		const uint_64 s01 = x0 * (uint_64)(y1) + (carry >> 32) + (s00 >> 32);
		const uint_64 s10 = x1 * (uint_64)(y0) + (uint_32)(s01);
		carry = x1 * (uint_64)(y1) + (s01 >> 32) + (s10 >> 32);
		r.l[i] = (s10 << 32) | (uint_32)(s00);
	}
	r.h = x.h * (HTYPE)(y) + (HTYPE)(carry);
	return r;
}

#endif

#if (PCK_FACTOR == 1)

INLINE int_32 big_div_rem32_3(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)
{
	const bool is_neg = (x->h < 0);
	if (is_neg) (*x) = big_neg(*x);

	const uint_32 n2 = (uint_32)(x->h), n1 = (uint_32)(x->l[0] >> 32), n0 = (uint_32)(x->l[0]);
	uint_32 r = n2 >> (32 - shift);
	const uint_32 nshift12 = (n2 << shift) | (n1 >> (32 - shift));
	uint_32 q2; _udiv32(&q2, &r, r, nshift12, ds, dinv);
	const uint_32 nshift01 = (n1 << shift) | (n0 >> (32 - shift));
	uint_32 q1; _udiv32(&q1, &r, r, nshift01, ds, dinv);
	uint_32 q0; _udiv32(&q0, &r, r, n0 << shift, ds, dinv);
	r >>= shift;

	x->h = (int_32)(q2); x->l[0] = q0 | ((uint_64)(q1) << 32);

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? -(int_32)(r) : (int_32)(r);
}

#else

INLINE int_64 big_div_rem64(big_type * const x, const uint_64 ds, const uint_64 dinv, const int shift)
{
	const bool is_neg = (x->h < 0);
	if (is_neg) (*x) = big_neg(*x);

	uint_64 nh = (uint_64)(x->h), nl = x->l[BIG_LSIZE - 1];
	uint_64 r = nh >> (64 - shift);
	const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));
	uint_64 h; _udiv64(&h, &r, r, nshift, ds, dinv); x->h = (int_64)(h);

	for (size_t i = 1; i < BIG_LSIZE; ++i)
	{
		nh = nl; nl = x->l[BIG_LSIZE - 1 - i];
		const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));
		_udiv64(&(x->l[BIG_LSIZE - i]), &r, r, nshift, ds, dinv);
	}
	_udiv64(&(x->l[0]), &r, r, nl << shift, ds, dinv);
	r >>= shift;

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? -(int_64)(r) : (int_64)(r);
}

/*INLINE uint_32 _big_div_rem32u(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)
{
	uint_32 nh = (uint_32)((uint_64)(x->h) >> 32), nl = (uint_32)(x->h);
	uint_32 r = nh >> (32 - shift);
	const uint_32 nshift = (nh << shift) | (nl >> (32 - shift));
	uint_32 h; _udiv32(&h, &r, r, nshift, ds, dinv);

	for (sz_t i = 0; i < BIG_LSIZE; ++i)
	{
		nh = nl; nl = (uint_32)(x->l[BIG_LSIZE - 1 - i] >> 32);
		const uint_32 nshift_h = (nh << shift) | (nl >> (32 - shift));
		uint_32 l; _udiv32(&l, &r, r, nshift_h, ds, dinv);

		const uint_64 hl = ((uint_64)(h) << 32) | l;
		if (i == 0) x->h = (HTYPE)(hl); else x->l[BIG_LSIZE - i] = hl;

		nh = nl; nl = (uint_32)(x->l[BIG_LSIZE - 1 - i]);
		const uint_32 nshift_l = (nh << shift) | (nl >> (32 - shift));
		_udiv32(&h, &r, r, nshift_l, ds, dinv);
	}
	uint_32 l; _udiv32(&l, &r, r, nl << shift, ds, dinv);
	x->l[0] = ((uint_64)(h) << 32) | l;

	return r >> shift;
}

INLINE int_64 big_div_rem32x2(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift)
{
	const bool is_neg = (x->h < 0);
	if (is_neg) (*x) = big_neg(*x);

	const uint_32 r_l = _big_div_rem32u(x, ds, dinv, shift);
	const uint_32 r_h = _big_div_rem32u(x, ds, dinv, shift);
	const uint_32 d = ds >> shift;
	const uint_64 r = r_h * (uint_64)(d) + r_l;

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? -(int_64)(r) : (int_64)(r);
}*/

#endif

#if (PCK_FACTOR == 4) && (PRM_COUNT == 6)

INLINE int_96 big_div_rem96(big_type * const x, const uint_96 ds, const uint_96 dinv, const int shift)
{
	const bool is_neg = (x->h < 0);
	if (is_neg) (*x) = big_neg(*x);

	uint_96 nh; nh.h = (uint_32)(x->h >> 32); nh.l = (uint_64)(x->h << 32) | (uint_32)(x->l[1] >> 32);
	uint_96 nl; nl.h = (uint_32)(x->l[1]); nl.l = x->l[0];
	uint_96 r = uint_96_brshift(nh, 96 - shift);

	const uint_96 nshift = uint_96_or(uint_96_lshift(nh, shift), uint_96_brshift(nl, 96 - shift));
	uint_96 h; _udiv96(&h, &r, r, nshift, ds, dinv);
	uint_96 l; _udiv96(&l, &r, r, uint_96_lshift(nl, shift), ds, dinv);

	x->h = ((uint_64)(h.h) << 32) | (h.l >> 32); x->l[1] = (h.l << 32) | l.h; x->l[0] = l.l;

	const int_96 ri = uint_96_rshift(r, shift);

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? int_96_neg(ri) : ri;
}

#endif

#if (PCK_FACTOR <= 2)

INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add_i64(x, y); }

#elif (PCK_FACTOR == 4)

INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add(x, big_set_i128(y)); }

#endif

#endif	// (PRM_COUNT > 2)

#if (PRM_COUNT == 3)

INLINE big_type garner3(const ZP r0, const ZP r1, const ZP r2)
{
	// convert to mixed-radix representation, we must have P2 < P1 < P0
	const ZP u2 = r2;
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(r1, u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(r0, u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p2 = c_pq[2].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const int_96 i012 = int_96_mad(i01, P2, u2);
	return big_set_i96(i012);
}

INLINE big_type getK_i(const RNS_K r) { return garner3(r.r[0], r.r[1], r.r[2]); }

#elif (PRM_COUNT == 4)

INLINE big_type garner4(const ZP r0, const ZP r1, const ZP r2, const ZP r3)
{
	// convert to mixed-radix representation, we must have P3 < P2 < P1 < P0
	const ZP u3 = r3;
	const ZP p2 = c_pq[2].s0;
	const ZP u2 = submulmod(r2, u3, INVP3_P2, p2, Q2);
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(submulmod(r1, u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(r0, u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p3 = c_pq[3].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3;
	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);
	return big_set_i128(i0123);
}

INLINE big_type getK_i(const RNS_K r) { return garner4(r.r[0], r.r[1], r.r[2], r.r[3]); }

#elif (PRM_COUNT == 5)

INLINE big_type garner5(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4)
{
	// convert to mixed-radix representation, we must have P4 < P3 < P2 < P1 < P0
	const ZP u4 = r4;
	const ZP p3 = c_pq[3].s0;
	const ZP u3 = submulmod(r3, u4, INVP4_P3, p3, Q3);
	const ZP p2 = c_pq[2].s0;
	const ZP u2 = submulmod(submulmod(r2, u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(r1, u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(r0, u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p4 = c_pq[4].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3;
	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);
	return big_add_u32(big_mul_u32(big_set_i128(i0123), p4), u4);
}

INLINE big_type getK_i(const RNS_K r) { return garner5(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4]); }

#elif (PRM_COUNT == 6)

INLINE big_type garner6(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5)
{
	// convert to mixed-radix representation, we must have P5 < P4 < P3 < P2 < P1 < P0
	const ZP u5 = r5;
	const ZP p4 = c_pq[4].s0;
	const ZP u4 = submulmod(r4, u5, INVP5_P4, p4, Q4);
	const ZP p3 = c_pq[3].s0;
	const ZP u3 = submulmod(submulmod(r3, u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = c_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(r2, u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(r1, u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(r0, u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p5 = c_pq[5].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;
	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);
	return big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);
}

INLINE big_type getK_i(const RNS_K r) { return garner6(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5]); }

#elif (PRM_COUNT == 7)

INLINE big_type garner7(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6)
{
	// convert to mixed-radix representation, we must have P6 < P5 < P4 < P3 < P2 < P1 < P0
	const ZP u6 = r6;
	const ZP p5 = c_pq[5].s0;
	const ZP u5 = submulmod(r5, u6, INVP6_P5, p5, Q5);
	const ZP p4 = c_pq[4].s0;
	const ZP u4 = submulmod(submulmod(r4, u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);
	const ZP p3 = c_pq[3].s0;
	const ZP u3 = submulmod(submulmod(submulmod(r3, u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = c_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(submulmod(r2, u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(r1, u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p6 = c_pq[6].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;
	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);
	const big_type i012345 = big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);
	return big_add_u64(big_mul_u32(i012345, p6), u6);
}

INLINE big_type getK_i(const RNS_K r) { return garner7(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6]); }

#elif (PRM_COUNT == 8)

INLINE big_type garner8(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6, const ZP r7)
{
	// convert to mixed-radix representation, we must have P7 < P6 < P5 < P4 < P3 < P2 < P1 < P0
	const ZP u7 = r7;
	const ZP p6 = c_pq[6].s0;
	const ZP u6 = submulmod(r6, u7, INVP7_P6, p6, Q6);
	const ZP p5 = c_pq[5].s0;
	const ZP u5 = submulmod(submulmod(r5, u7, INVP7_P5, p5, Q5), u6, INVP6_P5, p5, Q5);
	const ZP p4 = c_pq[4].s0;
	const ZP u4 = submulmod(submulmod(submulmod(r4, u7, INVP7_P4, p4, Q4), u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);
	const ZP p3 = c_pq[3].s0;
	const ZP u3 = submulmod(submulmod(submulmod(submulmod(r3, u7, INVP7_P3, p3, Q3), u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = c_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(submulmod(submulmod(r2, u7, INVP7_P2, p2, Q2), u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r1, u7, INVP7_P1, p1, Q1), u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u7, INVP7_P0, p0, Q0), u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p7 = c_pq[7].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5, u67 = (uint_64)(p7) * u6 + u7;
	const int_128 i0123 = int_128_madu(P2 * (uint_64)(P3), i01, u23);
	const uint_128 u4567 = uint_128_mad(P6 * (uint_64)(P7), u45, u67);
	uint_128 P4567; P4567.l = P4567_LO; P4567.h = P4567_HI;
	const int_256 i01234567 = int_256_mad(P4567, i0123, u4567);
	return big_set_i256(i01234567);
}

INLINE big_type getK_i(const RNS_K r) { return garner8(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6], r.r[7]); }

#endif

INLINE RNS_K encode31(const RNS_K x, const uint_32 r) { return mul_two31_addmodK(x, setK_u32(r)); }

#if (PCK_FACTOR == 1)

INLINE pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	const int base_shl_32 = (int)(bdiv[0]);
	const uint_32 base_32 = bdiv[1], base_inv_32 = bdiv[2];

#if (PRM_COUNT == 2)
	return (pck_type)(big_div_rem32_2(f, base_32, base_inv_32, base_shl_32));
#else
	return (pck_type)(big_div_rem32_3(f, base_32, base_inv_32, base_shl_32));
#endif
}

INLINE RNS_K encode(const pck_type r)
{
	return setK_i32((int_32)(r));
}

INLINE RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	return encode(extract_shift(f, bdiv));
}

INLINE RNS_K extract_encode_last(const big_type f)
{
	return encode((pck_type)(f.l[0]));
}

#elif (PCK_FACTOR == 2)

INLINE pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	const int base2_shl_64 = (int)(bdiv[3]);
	const uint_64 base2_64 = bdiv[4] | ((uint_64)(bdiv[5]) << 32), base2_inv_64 = bdiv[6] | ((uint_64)(bdiv[7]) << 32);

	return (pck_type)(big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64));

	/* two 32-bit divisions are slower
	const int base_shl_32 = (int)(bdiv[0]);
	const uint_32 base_32 = bdiv[1], base_inv_32 = bdiv[2];

	return (pck_type)(big_div_rem32x2(f, base_32, base_inv_32, base_shl_32));*/
}

INLINE RNS_K encode(const pck_type r)
{
	const uint_32 r0 = (uint_32)(r) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r >> 31);
	return encode31(setK_i32(r1), r0);
}

INLINE RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	return encode(extract_shift(f, bdiv));
}

INLINE RNS_K extract_encode_last(const big_type f)
{
	return encode((pck_type)(f.l[0]));
}

#elif (PCK_FACTOR == 4)

INLINE pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv)
{
#ifdef DIVREM96
	const int base4_shl_96 = (int)(bdiv[8]);
	uint_96 base4_96; base4_96.l = bdiv[9] | ((uint_64)(bdiv[10]) << 32); base4_96.h = bdiv[11];
	uint_96 base4_inv_96; base4_inv_96.l = bdiv[12] | ((uint_64)(bdiv[13]) << 32); base4_inv_96.h = bdiv[14];

	const int_96 r96 = big_div_rem96(f, base4_96, base4_inv_96, base4_shl_96);
	pck_type r; r.l = r96.l; r.h = r96.h;
	return r;
#else
	const int base2_shl_64 = (int)(bdiv[3]);
	const uint_64 base2_64 = bdiv[4] | ((uint_64)(bdiv[5]) << 32), base2_inv_64 = bdiv[6] | ((uint_64)(bdiv[7]) << 32);

	const int_64 r0 = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);
	const int_64 r1 = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);

	const uint_64 base2 = base2_64 >> base2_shl_64;
	return (pck_type)(int_128_madi(base2, r1, r0));
#endif
}

INLINE uint_32 div_rem(int_128 * const x, const int s)	// s != 0
{
	const uint_32 r = (uint_32)(x->l) & ((1u << s) - 1);
	x->l = (x->l >> s) | (x->h << (64 - s)); x->h >>= s;
	return r;
}

INLINE RNS_K encode(const pck_type r)
{
	int_128 t = (int_128)(r);
	const uint_32 r0 = div_rem(&t, 31);
	const uint_32 r1 = div_rem(&t, 31);
	const uint_32 r2 = div_rem(&t, 31);
	const int_32 r3 = (int_32)(t.l);

	RNS_K x = setK_i32(r3); x = encode31(x, r2); x = encode31(x, r1);
	return encode31(x, r0);
}

INLINE RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	return encode(extract_shift(f, bdiv));
}

INLINE RNS_K extract_encode_last(const big_type f)
{
	int_128 r; r.l = f.l[0]; r.h = (BIG_LSIZE == 1) ? f.h : (int_64)(f.l[1]);
	return encode((pck_type)(r));
}

#endif
