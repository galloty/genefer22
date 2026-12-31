/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#if !defined(N_SZ)	// make syntax checking happy
#define INLINE
typedef uint	sz_t;
typedef uint	uint_32;
typedef int		int_32;
typedef long	int_64;
typedef ulong	uint_64;
typedef long	int_96;
typedef uint	ZP;
typedef uint2	ZP2;
typedef uint4	ZP4;
#define N_LENGTH		65540u
#define PRM_COUNT		3
#define P2				5u
#define Q0				2u
#define Q1				2u
#define INVP1_P0		3u
#define INVP2_P0		3u
#define INVP2_P1		3u
typedef struct { ZP r[PRM_COUNT]; } RNS_K;
__constant uint2 c_pq[3] = { (uint2)(3u, 2u), (uint2)(5u, 4u), (uint2)(7u, 6u) };
__constant uint2 c_two31[3] = { (uint2)(1u, 2u), (uint2)(1u, 2u), (uint2)(1u, 2u) };
ZP submulmod(const ZP lhs, const ZP rhs, const ZP m, const uint_32 p, const uint_32 q) { return 0u; }
int_32 int_96_get_i32(const int_96 x) { return 0; }
int_96 int_96_set_i32(const int_32 x) { return 0; }
int_64 int_96_get_i64(const int_96 x) { return 0; }
int_96 int_96_set_i64(const int_64 x) { return 0; }
int_96 int_96_add(const int_96 x, const int_96 y) { return 0; }
int_96 int_96_mad(const int_64 a, const uint_32 b, const uint_32 c) { return 0; }
int_32 int_96_divrem_32(int_96 * const x, const uint_32 ds, const uint_32 dinv, const int shift) { return 0; }
RNS_K setK_i32(const int_32 i) { RNS_K r; return r; }
#endif

typedef int_96 big_type;
typedef int_32 pck_type;	// PCK_FACTOR = 1
typedef int_64 cy_type;

cy_type big_to_cy(const big_type x) { return int_96_get_i64(x); }
big_type cy_to_big(const cy_type x) { return int_96_set_i64(x); }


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

#define big_zero	int_96_zero
#define big_add		int_96_add
#define big_neg		int_96_neg
#define big_mul_u32	int_96_mul_u32

INLINE big_type big_add_pck(const big_type x, const pck_type y)
{
	return int_96_add(x, int_96_set_i32((int_32)(y)));
}

INLINE big_type getK_i(const RNS_K r)
{
	// convert to mixed-radix representation, we must have P2 < P1 < P0
	const ZP u2 = r.r[2];
	const ZP p1 = c_pq[1].s0;
	const ZP u1 = submulmod(r.r[1], u2, INVP2_P1, p1, Q1);
	const ZP p0 = c_pq[0].s0;
	const ZP u0 = submulmod(submulmod(r.r[0], u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p2 = c_pq[2].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	return int_96_mad(i01, P2, u2);
}

INLINE pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv)
{
	const uint_32 b = bdiv[16], b_inv = bdiv[18];
	const int s = (int)(bdiv[17]);

	return (pck_type)int_96_divrem_32(f, b, b_inv, s);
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
	return encode((pck_type)int_96_get_i32(f));
}
