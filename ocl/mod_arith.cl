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

INLINE uint_32 set_i32(const int_32 i, const uint_32 p) { return (uint_32)(i) + ((i < 0) ? p : 0); }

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
