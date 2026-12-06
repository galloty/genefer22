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

#if !defined(N_SZ)
#define LN_SZ			10
#define N_SZ			1024u
#define PRM_COUNT		4
#define PCK_FACTOR		2
#define P0				4194304001u
#define Q0				100663297u
#define RSQ0			232465106u
#define P1				4076863489u
#define Q1				218103809u
#define RSQ1			3444438393u
#define P2				3942645761u
#define Q2				352321537u
#define RSQ2			3810498414u
#define P3				3892314113u
#define Q3				402653185u
#define RSQ3			1703176688u
#define P4				3489660929u
#define Q4				805306369u
#define RSQ4			1961643719u
#define P5				3238002689u
#define Q5				1056964609u
#define RSQ5			1601137523u
#define P6				3221225473u
#define Q6				1073741825u
#define RSQ6			1789569709u
#define P7				2885681153u
#define Q7				1409286145u
#define RSQ7			1727663083u
#define P8				2868903937u
#define Q8				1426063361u
#define RSQ8			2445254707u
#define P9				2717908993u
#define Q9				1577058305u
#define RSQ9			2541023286u
#define P10				2634022913u
#define Q10				1660944385u
#define RSQ10			2593308780u
#define P11				2533359617u
#define Q11				1761607681u
#define RSQ11			2298256381u
#define P12				2483027969u
#define Q12				1811939329u
#define RSQ12			288386743u
#define P13				2281701377u
#define Q13				2013265921u
#define RSQ13			773725730u
#define CNORM			const uint c_norm[4] = { 3670016001u, 3567255553u, 3449815041u, 3405774849u };
#define CTWO31			const uint c_two31[4] = { 116232553u, 3760650941u, 1905249207u, 851588344u };
#define CBASE			const uint c_base[4] = { 3174786139u, 3997810352u, 1461973742u, 212897086u };
#define INVP1_P0		1797558821u
#define INVP2_P0		3075822917u
#define INVP2_P1		4076863457u
#define INVP3_P0		3262236431u
#define INVP3_P1		2223743698u
#define INVP3_P2		2628430422u
#define P4567_LO		6339942388265385985ul
#define P4567_HI		5693904534452617219ul
#define CARRY_LENGTH	4u
#define CARRY_WG_SZ		256u
#define Z_OFFSET		10240u
#define REG0			2
#define REG_XP			1
#define BLK16			8
#define BLK32			8
#define BLK64			8
#define BLK128			4
#define BLK256			2
#define BLK512			1
#define BLK1024 		1
#define BLK2048 		1
#define CHUNK64 		8
#define CHUNK512		4
#endif

typedef uint	sz_t;
typedef uint	uint_32;
typedef int		int_32;
typedef ulong	uint_64;
typedef long	int_64;
typedef uint2	uint2_32;
typedef uint4	uint4_32;

// --- modular arithmetic

typedef uint_32		ZP;
typedef uint2_32	ZP2;
typedef uint4_32	ZP4;

#define	PQ0		(ZP2)(P0, Q0)
#define	PQ1		(ZP2)(P1, Q1)
#define	PQ2		(ZP2)(P2, Q2)
#define	PQ3		(ZP2)(P3, Q3)
#define	PQ4		(ZP2)(P4, Q4)
#define	PQ5		(ZP2)(P5, Q5)
#define	PQ6		(ZP2)(P6, Q6)
#define	PQ7		(ZP2)(P7, Q7)
#define	PQ8		(ZP2)(P8, Q8)
#define	PQ9		(ZP2)(P9, Q9)
#define	PQ10	(ZP2)(P10, Q10)
#define	PQ11	(ZP2)(P11, Q11)
#define	PQ12	(ZP2)(P12, Q12)
#define	PQ13	(ZP2)(P13, Q13)

__constant ZP2 g_pq[14] = { PQ0, PQ1, PQ2, PQ3, PQ4, PQ5, PQ6, PQ7, PQ8, PQ9, PQ10, PQ11, PQ12, PQ13 };
__constant ZP g_rsq[14] = { RSQ0, RSQ1, RSQ2, RSQ3, RSQ4, RSQ5, RSQ6, RSQ7, RSQ8, RSQ9, RSQ10, RSQ11, RSQ12, RSQ13 };

INLINE ZP addmod(const ZP lhs, const ZP rhs, const ZP p)
{
	return lhs + rhs - ((lhs >= p - rhs) ? p : 0);
}

INLINE ZP submod(const ZP lhs, const ZP rhs, const ZP p)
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

INLINE ZP submulmod(const ZP lhs, const ZP rhs, const ZP m, const uint_32 p, const uint_32 q)
{
	return mulmod_const(submod(lhs, rhs, p), m, m * q, p);
}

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
	return (uint2_32)(mulmod(lhs.s0, rhs.s0, pq), mulmod(lhs.s1, rhs.s1, pq));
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

// --- RNS

typedef struct { ZP r[PRM_COUNT]; } RNS_K;

INLINE RNS_K setK_u32(const uint_32 u) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = u; return r; }
INLINE RNS_K setK_i32(const int_32 i) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = set_i32(i, g_pq[k].s0); return r; }

INLINE RNS_K addmodK(const RNS_K lhs, const RNS_K rhs)
{
	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = addmod(lhs.r[k], rhs.r[k], g_pq[k].s0); return r;
}

INLINE RNS_K submodK(const RNS_K lhs, const RNS_K rhs)
{
	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = submod(lhs.r[k], rhs.r[k], g_pq[k].s0); return r;
}

INLINE RNS_K mulmodK(const RNS_K lhs, const RNS_K rhs)
{
	RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = mulmod(lhs.r[k], rhs.r[k], g_pq[k]); return r;
}

INLINE RNS_K NORM_K() { CNORM; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_norm[k]; return r; }
INLINE RNS_K BASE_K() { CBASE; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_base[k]; return r; }
INLINE RNS_K TWO31_K() { CTWO31; RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = c_two31[k]; return r; }

#if (PCK_FACTOR == 1)
typedef struct { int_32 r; } pck_type;
#else
typedef struct { int_64 r[PCK_FACTOR / 2]; } pck_type;
#endif

// --- I/O ---

INLINE void loadg(const sz_t n, ZP * const xl, __global const ZP * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = x[l * s]; }
INLINE void storeg(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP * const xl) { for (sz_t l = 0; l < n; ++l) x[l * s] = xl[l]; }

INLINE void loadg4(const sz_t n, ZP4 * const xl, __global const ZP * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = ((__global const ZP4 *)x)[l * s]; }
INLINE void storeg4(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) ((__global ZP4 *)x)[l * s] = xl[l]; }

// INLINE void loadg4(const sz_t n, ZP4 * const xl, __global const ZP * restrict const x, const sz_t s)
// {
// 	for (sz_t l = 0; l < n; ++l) { ZP4 r; r.s0 = x[4 * l * s + 0]; r.s1 = x[4 * l * s + 1]; r.s2 = x[4 * l * s + 2]; r.s3 = x[4 * l * s + 3]; xl[l] = r; }
// }
// INLINE void storeg4(const sz_t n, __global ZP * restrict const x, const sz_t s, const ZP4 * const xl)
// {
// 	for (sz_t l = 0; l < n; ++l) { const ZP4 r = xl[l]; x[4 * l * s + 0] = r.s0; x[4 * l * s + 1] = r.s1; x[4 * l * s + 2] = r.s2; x[4 * l * s + 3] = r.s3; }
// }

// #define LOADG(m)	ZP xl[8]; loadg(8, xl, x, m);
// #define LOAD4G(m)	ZP4 xl[2]; loadg4(2, xl, x, m);



INLINE void loadg44(const sz_t n, ZP4 * const xl, __global const ZP4 * restrict const x, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = x[l * s]; }
INLINE void storeg44(const sz_t n, __global ZP4 * restrict const x, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) x[l * s] = xl[l]; }

INLINE void loadl(const sz_t n, ZP * const xl, __local const ZP * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = X[l * s]; }
INLINE void storel(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP * const xl) { for (sz_t l = 0; l < n; ++l) X[l * s] = xl[l]; }

// INLINE void loadl4(const sz_t n, ZP4 * const xl, __local const ZP * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = ((__local const ZP4 *)X)[l * s]; }
// INLINE void storel4(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) ((__local ZP4 *)X)[l * s] = xl[l]; }

INLINE void loadl4(const sz_t n, ZP4 * const xl, __local const ZP * restrict const X, const sz_t s)
{
	for (sz_t l = 0; l < n; ++l) { ZP4 r; r.s0 = X[4 * l * s + 0]; r.s1 = X[4 * l * s + 1]; r.s2 = X[4 * l * s + 2]; r.s3 = X[4 * l * s + 3]; xl[l] = r; }
}

INLINE void storel4(const sz_t n, __local ZP * restrict const X, const sz_t s, const ZP4 * const xl)
{
	for (sz_t l = 0; l < n; ++l) { const ZP4 r = xl[l]; X[4 * l * s + 0] = r.s0; X[4 * l * s + 1] = r.s1; X[4 * l * s + 2] = r.s2; X[4 * l * s + 3] = r.s3; }
}

INLINE void loadl44(const sz_t n, ZP4 * const xl, __local const ZP4 * restrict const X, const sz_t s) { for (sz_t l = 0; l < n; ++l) xl[l] = X[l * s]; }
INLINE void storel44(const sz_t n, __local ZP4 * restrict const X, const sz_t s, const ZP4 * const xl) { for (sz_t l = 0; l < n; ++l) X[l * s] = xl[l]; }

INLINE ZP load1g(__global const ZP * restrict const x, const sz_t j) { return x[j]; }
INLINE ZP2 load2g(__global const ZP * restrict const x, const sz_t j) { return ((__global const ZP2 *)x)[j]; }
INLINE ZP4 load4g(__global const ZP * restrict const x, const sz_t j) { return ((__global const ZP4 *)x)[j]; }

INLINE RNS_K loadRNS_K(__global const ZP * restrict const x) { RNS_K r; for (sz_t k = 0; k < PRM_COUNT; ++k) r.r[k] = x[k * Z_OFFSET]; return r; }
INLINE void storeRNS_K(__global ZP * restrict const x, const RNS_K r) { for (sz_t k = 0; k < PRM_COUNT; ++k) x[k * Z_OFFSET] = r.r[k]; }

#if (PCK_FACTOR == 1)

INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r) { x[0 * Z_OFFSET] = r.r; }

INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)
{
	const ZP4 x4 = load4g(x, 0 * Z_OFFSET / 4);
	y[0].r = x4.s0; y[1].r = x4.s1; y[2].r = x4.s2; y[3].r = x4.s3;
}

#else

INLINE void storeRNS_K_pck(__global ZP * restrict const x, const pck_type r)
{
	for (sz_t l = 0; l < PCK_FACTOR / 2; ++l)
	{
		x[(2 * l + 0) * Z_OFFSET] = (ZP)(r.r[l]);
		x[(2 * l + 1) * Z_OFFSET] = (ZP)(r.r[l] >> 32);
	}
}

INLINE void loadRNS_K_pck4(pck_type y[4], __global const ZP * restrict const x)
{
	ZP4 x4[PCK_FACTOR]; for (sz_t l = 0; l < PCK_FACTOR; ++l) x4[l] = load4g(x, l * Z_OFFSET / 4);
	for (sz_t l = 0; l < PCK_FACTOR / 2; ++l)
	{
		y[0].r[l] = x4[2 * l + 0].s0 | ((int_64)(x4[2 * l + 1].s0) << 32);
		y[1].r[l] = x4[2 * l + 0].s1 | ((int_64)(x4[2 * l + 1].s1) << 32);
		y[2].r[l] = x4[2 * l + 0].s2 | ((int_64)(x4[2 * l + 1].s2) << 32);
		y[3].r[l] = x4[2 * l + 0].s3 | ((int_64)(x4[2 * l + 1].s3) << 32);
	}
}

#endif

// --- transform/macro ---

#define FWD2(x0, x1, w) \
{ \
	const ZP t = mulmod(x1, w, pq); \
	x1 = submod(x0, t, pq.s0); x0 = addmod(x0, t, pq.s0); \
}

#define FWD2v4(x0, x1, w) \
{ \
	const ZP4 t = mulmod4(x1, w, pq); \
	x1 = submod4(x0, t, pq.s0); x0 = addmod4(x0, t, pq.s0); \
}

#define FWD2_CONST(x0, x1, w, w_q) \
{ \
	const ZP t = mulmod_const(x1, w, w_q, pq.s0); \
	x1 = submod(x0, t, pq.s0); x0 = addmod(x0, t, pq.s0); \
}

#define FWD2_CONSTv4(x0, x1, w, w_q) \
{ \
	const ZP4 t = mulmod_const4(x1, w, w_q, pq.s0); \
	x1 = submod4(x0, t, pq.s0); x0 = addmod4(x0, t, pq.s0); \
}

#define BCK2(x0, x1, w_i) \
{ \
	const ZP t = submod(x0, x1, pq.s0); x0 = addmod(x0, x1, pq.s0); \
	x1 = mulmod(t, w_i, pq); \
}

#define BCK2v4(x0, x1, w_i) \
{ \
	const ZP4 t = submod4(x0, x1, pq.s0); x0 = addmod4(x0, x1, pq.s0); \
	x1 = mulmod4(t, w_i, pq); \
}

#define BCK2_CONST(x0, x1, w_i, w_i_q) \
{ \
	const ZP t = submod(x0, x1, pq.s0); x0 = addmod(x0, x1, pq.s0); \
	x1 = mulmod_const(t, w_i, w_i_q, pq.s0); \
}

#define BCK2_CONSTv4(x0, x1, w_i, w_i_q) \
{ \
	const ZP4 t = submod4(x0, x1, pq.s0); x0 = addmod4(x0, x1, pq.s0); \
	x1 = mulmod_const4(t, w_i, w_i_q, pq.s0); \
}

#define SQR2(x0, x1, w, w_q) \
{ \
	const ZP t = mulmod_const(mulmod(x1, x1, pq), w, w_q, pq.s0); \
	x1 = mulmod(addmod(x0, x0, pq.s0), x1, pq); \
	x0 = addmod(mulmod(x0, x0, pq), t, pq.s0); \
}

#define SQR2N(x0, x1, w, w_q) \
{ \
	const ZP t = mulmod_const(mulmod(x1, x1, pq), w, w_q, pq.s0); \
	x1 = mulmod(addmod(x0, x0, pq.s0), x1, pq); \
	x0 = submod(mulmod(x0, x0, pq), t, pq.s0); \
}

#define MUL2(x0, x1, xp0, xp1, w, w_q) \
{ \
	const ZP t = mulmod_const(mulmod(x1, xp1, pq), w, w_q, pq.s0); \
	x1 = addmod(mulmod(x0, xp1, pq), mulmod(xp0, x1, pq), pq.s0); \
	x0 = addmod(mulmod(x0, xp0, pq), t, pq.s0); \
}

#define MUL2N(x0, x1, xp0, xp1, w, w_q) \
{ \
	const ZP t = mulmod_const(mulmod(x1, xp1, pq), w, w_q, pq.s0); \
	x1 = addmod(mulmod(x0, xp1, pq), mulmod(xp0, x1, pq), pq.s0); \
	x0 = submod(mulmod(x0, xp0, pq), t, pq.s0); \
}

// --- transform/inline ---

INLINE void _forward8(const ZP2 pq, ZP x[8], const ZP w1, const ZP2 w2, const ZP4 w4)
{
	const ZP w1_q = w1 * pq.s1;
	FWD2_CONST(x[0], x[4], w1, w1_q); FWD2_CONST(x[1], x[5], w1, w1_q);
	FWD2_CONST(x[2], x[6], w1, w1_q); FWD2_CONST(x[3], x[7], w1, w1_q);
	const ZP w20_q = w2.s0 * pq.s1;
	FWD2_CONST(x[0], x[2], w2.s0, w20_q); FWD2_CONST(x[1], x[3], w2.s0, w20_q);
	const ZP w21_q = w2.s1 * pq.s1;
	FWD2_CONST(x[4], x[6], w2.s1, w21_q); FWD2_CONST(x[5], x[7], w2.s1, w21_q);
	FWD2(x[0], x[1], w4.s0); FWD2(x[2], x[3], w4.s1);
	FWD2(x[4], x[5], w4.s2); FWD2(x[6], x[7], w4.s3);
}

INLINE void _forward8v4(const ZP2 pq, ZP4 x[8], const ZP w1, const ZP2 w2, const ZP4 w4)
{
	const ZP w1_q = w1 * pq.s1;
	FWD2_CONSTv4(x[0], x[4], w1, w1_q); FWD2_CONSTv4(x[1], x[5], w1, w1_q);
	FWD2_CONSTv4(x[2], x[6], w1, w1_q); FWD2_CONSTv4(x[3], x[7], w1, w1_q);
	const ZP w20_q = w2.s0 * pq.s1;
	FWD2_CONSTv4(x[0], x[2], w2.s0, w20_q); FWD2_CONSTv4(x[1], x[3], w2.s0, w20_q);
	const ZP w21_q = w2.s1 * pq.s1;
	FWD2_CONSTv4(x[4], x[6], w2.s1, w21_q); FWD2_CONSTv4(x[5], x[7], w2.s1, w21_q);
	FWD2v4(x[0], x[1], w4.s0); FWD2v4(x[2], x[3], w4.s1);
	FWD2v4(x[4], x[5], w4.s2); FWD2v4(x[6], x[7], w4.s3);
}

INLINE void _backward8(const ZP2 pq, ZP x[8], const ZP w1_i, const ZP2 w2_i, const ZP4 w4_i)
{
	BCK2(x[0], x[1], w4_i.s0); BCK2(x[2], x[3], w4_i.s1);
	BCK2(x[4], x[5], w4_i.s2); BCK2(x[6], x[7], w4_i.s3);
	const ZP w20_i_q = w2_i.s0 * pq.s1;
	BCK2_CONST(x[0], x[2], w2_i.s0, w20_i_q); BCK2_CONST(x[1], x[3], w2_i.s0, w20_i_q);
	const ZP w21_i_q = w2_i.s1 * pq.s1;
	BCK2_CONST(x[4], x[6], w2_i.s1, w21_i_q); BCK2_CONST(x[5], x[7], w2_i.s1, w21_i_q);
	const ZP w1_i_q = w1_i * pq.s1;
	BCK2_CONST(x[0], x[4], w1_i, w1_i_q); BCK2_CONST(x[1], x[5], w1_i, w1_i_q);
	BCK2_CONST(x[2], x[6], w1_i, w1_i_q); BCK2_CONST(x[3], x[7], w1_i, w1_i_q);
}

INLINE void _backward8v4(const ZP2 pq, ZP4 x[8], const ZP w1_i, const ZP2 w2_i, const ZP4 w4_i)
{
	BCK2v4(x[0], x[1], w4_i.s0); BCK2v4(x[2], x[3], w4_i.s1);
	BCK2v4(x[4], x[5], w4_i.s2); BCK2v4(x[6], x[7], w4_i.s3);
	const ZP w20_i_q = w2_i.s0 * pq.s1;
	BCK2_CONSTv4(x[0], x[2], w2_i.s0, w20_i_q); BCK2_CONSTv4(x[1], x[3], w2_i.s0, w20_i_q);
	const ZP w21_i_q = w2_i.s1 * pq.s1;
	BCK2_CONSTv4(x[4], x[6], w2_i.s1, w21_i_q); BCK2_CONSTv4(x[5], x[7], w2_i.s1, w21_i_q);
	const ZP w1_i_q = w1_i * pq.s1;
	BCK2_CONSTv4(x[0], x[4], w1_i, w1_i_q); BCK2_CONSTv4(x[1], x[5], w1_i, w1_i_q);
	BCK2_CONSTv4(x[2], x[6], w1_i, w1_i_q); BCK2_CONSTv4(x[3], x[7], w1_i, w1_i_q);
}

INLINE void _forward8_0(const ZP2 pq, ZP x[8], const ZP w1, const ZP2 w2, const ZP4 w4, const ZP rsq)
{
	for (sz_t i = 0; i < 4; ++i) x[i] = mulmod(x[i], rsq, pq);
	_forward8(pq, x, w1, w2, w4);
}

INLINE void _forward8_0v4(const ZP2 pq, ZP4 x[8], const ZP w1, const ZP2 w2, const ZP4 w4, const ZP rsq)
{
	for (sz_t i = 0; i < 4; ++i) x[i] = mulmod4(x[i], rsq, pq);
	_forward8v4(pq, x, w1, w2, w4);
}

INLINE void _square2x4(const ZP2 pq, ZP4 x[2], const ZP2 w2, const ZP2 w2_q)
{
	SQR2(x[0].s0, x[0].s1, w2.s0, w2_q.s0); SQR2N(x[0].s2, x[0].s3, w2.s0, w2_q.s0);
	SQR2(x[1].s0, x[1].s1, w2.s1, w2_q.s1); SQR2N(x[1].s2, x[1].s3, w2.s1, w2_q.s1);
}

INLINE void _square4x2(const ZP2 pq, ZP4 x[2], const ZP2 w2, const ZP2 w2_i)
{
	const ZP2 w2_q = w2 * pq.s1;
	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);
	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);
	_square2x4(pq, x, w2, w2_q);
	const ZP2 w2_i_q = w2_i * pq.s1;
	BCK2_CONST(x[0].s0, x[0].s2, w2_i.s0, w2_i_q.s0); BCK2_CONST(x[0].s1, x[0].s3, w2_i.s0, w2_i_q.s0);
	BCK2_CONST(x[1].s0, x[1].s2, w2_i.s1, w2_i_q.s1); BCK2_CONST(x[1].s1, x[1].s3, w2_i.s1, w2_i_q.s1);
}

INLINE void _square8(const ZP2 pq, ZP4 x[2], const ZP w1, const ZP w1_i, const ZP2 w2, const ZP2 w2_i)
{
	const ZP w1_q = w1 * pq.s1;
	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);
	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);
	_square4x2(pq, x, w2, w2_i);
	const ZP w1_i_q = w1_i * pq.s1;
	BCK2_CONST(x[0].s0, x[1].s0, w1_i, w1_i_q); BCK2_CONST(x[0].s1, x[1].s1, w1_i, w1_i_q);
	BCK2_CONST(x[0].s2, x[1].s2, w1_i, w1_i_q); BCK2_CONST(x[0].s3, x[1].s3, w1_i, w1_i_q);
}

INLINE void _mul2x4(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP2 w2, const ZP2 w2_q)
{
	MUL2(x[0].s0, x[0].s1, xp[0].s0, xp[0].s1, w2.s0, w2_q.s0); MUL2N(x[0].s2, x[0].s3, xp[0].s2, xp[0].s3, w2.s0, w2_q.s0);
	MUL2(x[1].s0, x[1].s1, xp[1].s0, xp[1].s1, w2.s1, w2_q.s1); MUL2N(x[1].s2, x[1].s3, xp[1].s2, xp[1].s3, w2.s1, w2_q.s1);
}

INLINE void _mul4x2(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP2 w2, const ZP2 w2_i)
{
	const ZP2 w2_q = w2 * pq.s1;
	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);
	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);
	_mul2x4(pq, x, xp, w2, w2_q);
	const ZP2 w2_i_q = w2_i * pq.s1;
	BCK2_CONST(x[0].s0, x[0].s2, w2_i.s0, w2_i_q.s0); BCK2_CONST(x[0].s1, x[0].s3, w2_i.s0, w2_i_q.s0);
	BCK2_CONST(x[1].s0, x[1].s2, w2_i.s1, w2_i_q.s1); BCK2_CONST(x[1].s1, x[1].s3, w2_i.s1, w2_i_q.s1);
}

INLINE void _mul8(const ZP2 pq, ZP4 x[2], const ZP4 xp[2], const ZP w1, const ZP w1_i, const ZP2 w2, const ZP2 w2_i)
{
	const ZP w1_q = w1 * pq.s1;
	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);
	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);
	_mul4x2(pq, x, xp, w2, w2_i);
	const ZP w1_i_q = w1_i * pq.s1;
	BCK2_CONST(x[0].s0, x[1].s0, w1_i, w1_i_q); BCK2_CONST(x[0].s1, x[1].s1, w1_i, w1_i_q);
	BCK2_CONST(x[0].s2, x[1].s2, w1_i, w1_i_q); BCK2_CONST(x[0].s3, x[1].s3, w1_i, w1_i_q);
}

INLINE void _fwd4x2(const ZP2 pq, ZP4 x[2], const ZP2 w2)
{
	const ZP2 w2_q = w2 * pq.s1;
	FWD2_CONST(x[0].s0, x[0].s2, w2.s0, w2_q.s0); FWD2_CONST(x[0].s1, x[0].s3, w2.s0, w2_q.s0);
	FWD2_CONST(x[1].s0, x[1].s2, w2.s1, w2_q.s1); FWD2_CONST(x[1].s1, x[1].s3, w2.s1, w2_q.s1);
}

INLINE void _fwd8(const ZP2 pq, ZP4 x[2], const ZP w1, const ZP2 w2)
{
	const ZP w1_q = w1 * pq.s1;
	FWD2_CONST(x[0].s0, x[1].s0, w1, w1_q); FWD2_CONST(x[0].s1, x[1].s1, w1, w1_q);
	FWD2_CONST(x[0].s2, x[1].s2, w1, w1_q); FWD2_CONST(x[0].s3, x[1].s3, w1, w1_q);
	_fwd4x2(pq, x, w2);
}

// ---

#define LOADG(m)	ZP xl[8]; loadg(8, xl, x, m);
#define LOADPG(m)	ZP xpl[8]; loadg(8, xpl, xp, m);
#define STOREG(m)	storeg(8, x, m, xl);

#define LOADL(m)	ZP xl[8]; loadl(8, xl, X, m);
#define STOREL(m)	storel(8, X, m, xl);

#define LOAD4G(m)	ZP4 xl[2]; loadg4(2, xl, x, m);
#define LOAD4PG(m)	ZP4 xpl[2]; loadg4(2, xpl, xp, m);
#define STORE4G(m)	storeg4(2, x, m, xl);

#define LOAD4L(m)	ZP4 xl[2]; loadl4(2, xl, X, m);
#define STORE4L(m)	storel4(2, X, m, xl);

#define LOAD4Lv4(m)	ZP4 xl[2]; xl[0] = X[0]; xl[1] = X[m];
#define STORE4Lv4(m)	X[0] = xl[0]; X[m] = xl[1];

#define LOAD4PGv4(m)	ZP4 xpl[2]; xpl[0] = xp[0]; xpl[1] = xp[m];
#define STORE4Gv4(m)	x[0] = xl[0]; x[m] = xl[1];

#define LOAD42L(m)	ZP4 xl[4]; loadl44(4, xl, X, m / 4);
#define STORE42L(m)	storel44(4, X, m / 4, xl);
#define STORE42G(m)	storeg44(4, x, m / 4, xl);

#define LOAD44G(m)	ZP4 xl[8]; loadg44(8, xl, x, m / 4);
#define STORE44G(m)	storeg44(8, x, m / 4, xl);

#define LOAD44L(m)	ZP4 xl[8]; loadl44(8, xl, X, m / 4);
#define STORE44L(m)	storel44(8, X, m / 4, xl);


#define DECLARE_W124() \
	const ZP w1 = load1g(w, sj); const ZP2 w2 = load2g(w, sj); const ZP4 w4 = load4g(w, sj);

#define DECLARE_WI124() \
	__global const ZP * restrict const w_i = &w[N_SZ / 2]; \
	const ZP w1_i = load1g(w_i, sj); const ZP2 w2_i = load2g(w_i, sj); const ZP4 w4_i = load4g(w_i, sj);

#define DECLARE_W124_0() \
	const ZP w1 = load1g(w, 0); const ZP2 w2 = load2g(w, 1); const ZP4 w4 = load4g(w, 1);

#define DECLARE_W2()	const ZP2 w2 = load2g(w, sj);
#define DECLARE_W12()	const ZP w1 = load1g(w, sj); const ZP2 w2 = load2g(w, sj);

#define DECLARE_W2I2() \
	__global const ZP * restrict const w_i = &w[N_SZ / 2]; \
	const ZP2 w2 = load2g(w, sj), w2_i = load2g(w_i, sj);

#define DECLARE_W12I12() \
	DECLARE_W2I2(); \
	const ZP w1 = load1g(w, sj), w1_i = load1g(w_i, sj);

// ---

INLINE void forward8gv1(const ZP2 pq, const sz_t m, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOADG(m);
	_forward8(pq, xl, w1, w2, w4);
	STOREG(m);
}

INLINE void forward8g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOAD44G(m);
	_forward8v4(pq, xl, w1, w2, w4);
	STORE44G(m);
}

INLINE void forward8i(const ZP2 pq, const sz_t ml, __local ZP * restrict const X, const sz_t mg,
	__global ZP * restrict const x, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOADG(mg);
	_forward8(pq, xl, w1, w2, w4);
	STOREL(ml);
}

INLINE void forward8iv4(const ZP2 pq, const sz_t ml, __local ZP4 * restrict const X, const sz_t mg,
	__global ZP4 * restrict const x, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOAD44G(mg);
	_forward8v4(pq, xl, w1, w2, w4);
	STORE44L(ml);
}

INLINE void forward8l(const ZP2 pq, const sz_t m, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOADL(m);
	_forward8(pq, xl, w1, w2, w4);
	STOREL(m);
}

INLINE void forward8l2(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOAD42L(4);

	ZP xl0[8], xl1[8];
	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }
	_forward8(pq, xl0, w1, w2, w4);
	_forward8(pq, xl1, w1, w2, w4);
	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }

	STORE42L(4);
}

INLINE void forward8lv4(const ZP2 pq, const sz_t m, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOAD44L(m);
	_forward8v4(pq, xl, w1, w2, w4);
	STORE44L(m);
}

INLINE void forward8o(const ZP2 pq, const sz_t mg, __global ZP * restrict const x, const sz_t ml,
	__local ZP * restrict const X, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOADL(ml);
	_forward8(pq, xl, w1, w2, w4);
	STOREG(mg);
}

INLINE void forward8o2(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W124();
	LOAD42L(4);

	ZP xl0[8], xl1[8];
	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }
	_forward8(pq, xl0, w1, w2, w4);
	_forward8(pq, xl1, w1, w2, w4);
	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }

	STORE42G(4);
}

INLINE void backward8g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOAD44G(m);
	_backward8v4(pq, xl, w1_i, w2_i, w4_i);
	STORE44G(m);
}

INLINE void backward8i(const ZP2 pq, const sz_t ml, __local ZP * restrict const X, const sz_t mg,
	__global ZP * restrict const x, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOADG(mg);
	_backward8(pq, xl, w1_i, w2_i, w4_i);
	STOREL(ml);
}

INLINE void backward8l(const ZP2 pq, const sz_t m, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOADL(m);
	_backward8(pq, xl, w1_i, w2_i, w4_i);
	STOREL(m);
}

INLINE void backward8lv4(const ZP2 pq, const sz_t m, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOAD44L(m);
	_backward8v4(pq, xl, w1_i, w2_i, w4_i);
	STORE44L(m);
}

INLINE void backward8l2(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOAD42L(4);

	ZP xl0[8], xl1[8];
	for (sz_t l = 0; l < 4; ++l) { xl0[2 * l + 0] = xl[l].s0; xl1[2 * l + 0] = xl[l].s1; xl0[2 * l + 1] = xl[l].s2; xl1[2 * l + 1] = xl[l].s3; }
	_backward8(pq, xl0, w1_i, w2_i, w4_i);
	_backward8(pq, xl1, w1_i, w2_i, w4_i);
	for (sz_t l = 0; l < 4; ++l) { xl[l].s0 = xl0[2 * l + 0]; xl[l].s1 = xl1[2 * l + 0]; xl[l].s2 = xl0[2 * l + 1]; xl[l].s3 = xl1[2 * l + 1]; }

	STORE42L(4);
}

INLINE void backward8o(const ZP2 pq, const sz_t mg, __global ZP * restrict const x, const sz_t ml,
	__local ZP * restrict const X, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOADL(ml);
	_backward8(pq, xl, w1_i, w2_i, w4_i);
	STOREG(mg);
}

INLINE void backward8ov4(const ZP2 pq, const sz_t mg, __global ZP4 * restrict const x, const sz_t ml,
	__local ZP4 * restrict const X, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_WI124();
	LOAD44L(ml);
	_backward8v4(pq, xl, w1_i, w2_i, w4_i);
	STORE44G(mg);
}

INLINE void forward8_0g(const ZP2 pq, const sz_t m, __global ZP4 * restrict const x,
	__global const ZP * restrict const w, const ZP rsq)
{
	// Montgomery form of MF of I to convert input into MF
	DECLARE_W124_0();
	LOAD44G(m);
	_forward8_0v4(pq, xl, w1, w2, w4, rsq);
	STORE44G(m);
}

INLINE void forward8_0i(const ZP2 pq,const sz_t ml, __local ZP * restrict const X, const sz_t mg,
	__global ZP * restrict const x, __global const ZP * restrict const w, const ZP rsq)
{
	DECLARE_W124_0();
	LOADG(mg);
	_forward8_0(pq, xl, w1, w2, w4, rsq);
	STOREL(ml);
}

INLINE void square2x4gv1(const ZP2 pq, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	// LOAD42G(4);
	LOAD4G(1);
	_square2x4(pq, xl, w2, w2 * pq.s1);
	// STORE42G(4);
	STORE4G(1);
}

INLINE void square2x4l(const ZP2 pq, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4L(1);
	_square2x4(pq, xl, w2, w2 * pq.s1);
	STORE4L(1);
}

INLINE void square2x4lv4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4Lv4(1);
	_square2x4(pq, xl, w2, w2 * pq.s1);
	STORE4Lv4(1);
}

INLINE void square2x4l4v4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) square2x4lv4(pq, &X[2 * i], w, sj + i);
}

INLINE void square4x2gv1(const ZP2 pq, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4G(1);
	_square4x2(pq, xl, w2, w2_i);
	STORE4G(1);
}

INLINE void square4x2l(const ZP2 pq, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4L(1);
	_square4x2(pq, xl, w2, w2_i);
	STORE4L(1);
}

INLINE void square4x2lv4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4Lv4(1);
	_square4x2(pq, xl, w2, w2_i);
	STORE4Lv4(1);
}

INLINE void square4x2l4v4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) square4x2lv4(pq, &X[2 * i], w, sj + i);
}

INLINE void square8gv1(const ZP2 pq, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4G(1);
	_square8(pq, xl, w1, w1_i, w2, w2_i);
	STORE4G(1);
}

INLINE void square8l(const ZP2 pq, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4L(1);
	_square8(pq, xl, w1, w1_i, w2, w2_i);
	STORE4L(1);
}

INLINE void square8lv4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4Lv4(1);
	_square8(pq, xl, w1, w1_i, w2, w2_i);
	STORE4Lv4(1);
}

INLINE void square8l4v4(const ZP2 pq, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) square8lv4(pq, &X[2 * i], w, sj + i);
}

INLINE void mul2x4gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4G(1);
	LOAD4PG(1);
	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);
	STORE4G(1);
}

INLINE void mul2x4l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4L(1);
	LOAD4PG(1);
	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);
	STORE4L(1);
}

INLINE void mul2x4lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4Lv4(1);
	LOAD4PGv4(1);
	_mul2x4(pq, xl, xpl, w2, w2 * pq.s1);
	STORE4Lv4(1);
}

INLINE void mul2x4l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) mul2x4lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);
}

INLINE void mul4x2gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4G(1);
	LOAD4PG(1);
	_mul4x2(pq, xl, xpl, w2, w2_i);
	STORE4G(1);
}

INLINE void mul4x2l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4L(1);
	LOAD4PG(1);
	_mul4x2(pq, xl, xpl, w2, w2_i);
	STORE4L(1);
}

INLINE void mul4x2lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2I2();
	LOAD4Lv4(1);
	LOAD4PGv4(1);
	_mul4x2(pq, xl, xpl, w2, w2_i);
	STORE4Lv4(1);
}

INLINE void mul4x2l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) mul4x2lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);
}

INLINE void mul8gv1(const ZP2 pq, __global ZP * restrict const x, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4G(1);
	LOAD4PG(1);
	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);
	STORE4G(1);
}

INLINE void mul8l(const ZP2 pq, __local ZP * restrict const X, __global const ZP * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4L(1);
	LOAD4PG(1);
	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);
	STORE4L(1);
}

INLINE void mul8lv4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12I12();
	LOAD4Lv4(1);
	LOAD4PGv4(1);
	_mul8(pq, xl, xpl, w1, w1_i, w2, w2_i);
	STORE4Lv4(1);
}

INLINE void mul8l4v4(const ZP2 pq, __local ZP4 * restrict const X, __global const ZP4 * restrict const xp,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) mul8lv4(pq, &X[2 * i], &xp[2 * i], w, sj + i);
}

INLINE void fwd4x2gv1(const ZP2 pq, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4G(1);
	_fwd4x2(pq, xl, w2);
	STORE4G(1);
}

INLINE void fwd4x2o(const ZP2 pq, __global ZP * restrict const x, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4L(1);
	_fwd4x2(pq, xl, w2);
	STORE4G(1);
}

INLINE void fwd4x2ov4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W2();
	LOAD4Lv4(1);
	_fwd4x2(pq, xl, w2);
	STORE4Gv4(1);
}

INLINE void fwd4x2o4v4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) fwd4x2ov4(pq, &x[2 * i], &X[2 * i], w, sj + i);
}

INLINE void fwd8gv1(const ZP2 pq, __global ZP * restrict const x,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12();
	LOAD4G(1);
	_fwd8(pq, xl, w1, w2);
	STORE4G(1);
}

INLINE void fwd8o(const ZP2 pq, __global ZP * restrict const x, __local ZP * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12();
	LOAD4L(1);
	_fwd8(pq, xl, w1, w2);
	STORE4G(1);
}

INLINE void fwd8ov4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12();
	LOAD4Lv4(1);
	_fwd8(pq, xl, w1, w2);
	STORE4Gv4(1);
}

INLINE void fwd8o4v4(const ZP2 pq, __global ZP4 * restrict const x, __local ZP4 * restrict const X,
	__global const ZP * restrict const w, const sz_t sj)
{
	for (sz_t i = 0; i < 4; ++i) fwd8ov4(pq, &x[2 * i], &X[2 * i], w, sj + i);
}

// --- transform/macro ---

#define DECLARE_VAR_REG(REG_X) \
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 8), id = gid % (N_SZ / 8); \
	const ZP2 pq = g_pq[lid]; \
	__global ZP * restrict const reg = &regm[lid * Z_OFFSET]; \
	__global ZP * restrict const x = &reg[REG_X * N_SZ]; \
	__global const ZP * restrict const w = &reg[0 * N_SZ];	// Reg_w = 0

#define DECLARE_VARP_REG(REG_XP)	__global const ZP * restrict const xp = &reg[REG_XP * N_SZ];

#define DECLARE_VAR_REGv4(REG_X) \
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 8 / 4), id = gid % (N_SZ / 8 / 4), id4 = 4 * id; \
	const ZP2 pq = g_pq[lid]; \
	__global ZP * restrict const reg = &regm[lid * Z_OFFSET]; \
	__global ZP * restrict const x = &reg[REG_X * N_SZ]; \
	__global ZP4 * restrict const x4 = (__global ZP4 * restrict const)x; \
	__global const ZP * restrict const w = &reg[0 * N_SZ];	// Reg_w = 0

#define DECLARE_VARP_REGv4(REG_XP)	__global const ZP4 * restrict const xp4 = (__global const ZP4 * restrict const)&reg[REG_XP * N_SZ];


// --- transform without local mem ---

#if (LN_SZ >= 21)
__kernel
void forward8(__global ZP * restrict const regm, const uint_32 reg_x, const int_32 lm, const uint_32 s)
{
	DECLARE_VAR_REGv4(reg_x);
	const sz_t m = 1u << lm, sj = s + (id4 >> lm), k4 = 7 * (id4 & ~(m - 1)) + id4;
	forward8g(pq, m, &x4[k4 / 4], w, sj);
}

__kernel
void backward8(__global ZP * restrict const regm, const int_32 lm, const uint_32 s)
{
	DECLARE_VAR_REGv4(REG0);
	const sz_t m = 1u << lm, sj = s + (id4 >> lm), k4 = 7 * (id4 & ~(m - 1)) + id4;
	backward8g(pq, m, &x4[k4 / 4], w, sj);
}
#endif

#if (LN_SZ <= 12)
__kernel
void forward8_0(__global ZP * restrict const regm, const uint_32 reg_x)
{
	DECLARE_VAR_REGv4(reg_x);
	const sz_t m = N_SZ / 8, k = id;
	forward8_0g(pq, m, &x4[k], w, g_rsq[lid]);
}

__kernel
void backward8_0(__global ZP * restrict const regm)
{
	DECLARE_VAR_REGv4(REG0);
	const sz_t m = N_SZ / 8, sj = 1, k = id;
	backward8g(pq, m, &x4[k], w, sj);
}
#endif

// ---

#if (LN_SZ == 4)
__kernel
void square2x4(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	square2x4gv1(pq, &x[k], w, sj);
}
#endif

#if (LN_SZ == 5)
__kernel
void square4x2(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	square4x2gv1(pq, &x[k], w, sj);
}
#endif

#if (LN_SZ == 6)
__kernel
void square8(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	square8gv1(pq, &x[k], w, sj);
}
#endif

// ---

#if (LN_SZ == 4)
__kernel
void mul2x4(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	DECLARE_VARP_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	mul2x4gv1(pq, &x[k], &xp[k], w, sj);
}
#endif

#if (LN_SZ == 5)
__kernel
void mul4x2(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	DECLARE_VARP_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	mul4x2gv1(pq, &x[k], &xp[k], w, sj);
}
#endif

#if (LN_SZ == 6)
__kernel
void mul8(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG0);
	DECLARE_VARP_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	mul8gv1(pq, &x[k], &xp[k], w, sj);
}
#endif

// ---

#if (LN_SZ == 5)
__kernel
void fwd4x2(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	fwd4x2gv1(pq, &x[k], w, sj);
}
#endif

#if (LN_SZ == 6)
__kernel
void fwd8(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k = 8 * id;
	fwd8gv1(pq, &x[k], w, sj);
}
#endif

#if (LN_SZ == 7)
__kernel
void fwd16(__global ZP * restrict const regm)
{
	DECLARE_VAR_REG(REG_XP);
	const sz_t sj = N_SZ / 8 + id, k2 = 7 * (id & ~(2 - 1)) + id;
	forward8gv1(pq, 2, &x[k2], w, sj / 2);
}
#endif

// --- transform using local mem ---

#define DECLARE_VAR_FB(N, CHUNK_N, REG_X) \
	__local ZP X[N * CHUNK_N]; \
	DECLARE_VAR_REG(REG_X); \
	const size_t chunk_id = id % CHUNK_N, local_id = (id / CHUNK_N) % (N / 8), block_id = id & ~(N / 8 * CHUNK_N - 1); \
	__global ZP * restrict const xt = &x[block_id / (N / 8) + chunk_id]; \
	__local ZP * const Xt = &X[N * chunk_id];

#if (LN_SZ > 12) && (LN_SZ <= 16)

#define DECLARE_VAR_FB64() \
	const sz_t kl0 = local_id, k0 = kl0 * (N_SZ / 64), ml0 = 8, m0 = ml0 * (N_SZ / 64); \
	const sz_t kl8 = local_id * 8, k8 = kl8 * (N_SZ / 64), ml8 = 1, m8 = ml8 * (N_SZ / 64); \
	const sz_t sj8 = 8 + local_id;

__kernel __attribute__((reqd_work_group_size(64 / 8 * CHUNK64, 1, 1)))
void forward64_0(__global ZP * restrict const regm, const uint_32 reg_x)
{
	DECLARE_VAR_FB(64, CHUNK64, reg_x);
	DECLARE_VAR_FB64();

	forward8_0i(pq, ml0, &Xt[kl0], m0, &xt[k0], w, g_rsq[lid]);
	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, m8, &xt[k8], ml8, &Xt[kl8], w, sj8);
}

__kernel __attribute__((reqd_work_group_size(64 / 8 * CHUNK64, 1, 1)))
void backward64_0(__global ZP * restrict const regm)
{
	DECLARE_VAR_FB(64, CHUNK64, REG0);
	DECLARE_VAR_FB64();

	backward8i(pq, ml8, &Xt[kl8], m8, &xt[k8], w, sj8);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, m0, &xt[k0], ml0, &Xt[kl0], w, 1);
}
#endif

#if (LN_SZ > 16)

#define DECLARE_VAR_FB512() \
	const sz_t kl0 = local_id, k0 = kl0 * (N_SZ / 512), ml0 = 64, m0 = ml0 * (N_SZ / 512); \
	const sz_t kl8 = (local_id % 8) + (local_id / 8) * 64, ml8 = 8; \
	const sz_t kl64 = local_id * 8, k64 = kl64 * (N_SZ / 512), ml64 = 1, m64 = ml64 * (N_SZ / 512); \
	const sz_t sj64 = 64 + local_id, sj8 = 8 + (local_id / 8) % 8;

__kernel __attribute__((reqd_work_group_size(512 / 8 * CHUNK512, 1, 1)))
void forward512_0(__global ZP * restrict const regm, const uint_32 reg_x)
{
	DECLARE_VAR_FB(512, CHUNK512, reg_x);
	DECLARE_VAR_FB512();

	forward8_0i(pq, ml0, &Xt[kl0], m0, &xt[k0], w, g_rsq[lid]);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, ml8, &Xt[kl8], w, sj8);
	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, m64, &xt[k64], ml64, &Xt[kl64], w, sj64);
}

__kernel __attribute__((reqd_work_group_size(512 / 8 * CHUNK512, 1, 1)))
void backward512_0(__global ZP * restrict const regm)
{
	DECLARE_VAR_FB(512, CHUNK512, REG0);
	DECLARE_VAR_FB512();

	backward8i(pq, ml64, &Xt[kl64], m64, &xt[k64], w, sj64);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, ml8, &Xt[kl8], w, sj8);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, m0, &xt[k0], ml0, &Xt[kl0], w, 1);
}
#endif

// ---

#define DECLARE_VAR_SQRMUL(N, BLK_N, REG_X) \
	__local ZP X[N * BLK_N]; \
	DECLARE_VAR_REG(REG_X); \
	const sz_t block_id = (id / (N / 8)) % BLK_N; \
	__local ZP * const Xb = &X[N * block_id]; \
	const sz_t s = N_SZ / 8, sj = s + id, k = 8 * id;

#if (LN_SZ == 7)

#define DECLARE_VAR_SQRMUL16(REG_X) \
	DECLARE_VAR_SQRMUL(16, BLK16, REG_X); \
	const sz_t k2 = 7 * (id & ~(2 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(16 / 8 * BLK16, 1, 1)))
void square16(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL16(REG0);

	forward8i(pq, 2, &Xb[k2 % 16], 2, &x[k2], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE);
	square2x4l(pq, &Xb[k % 16], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8o(pq, 2, &x[k2], 2, &Xb[k2 % 16], w, sj / 2);
}

__kernel __attribute__((reqd_work_group_size(16 / 8 * BLK16, 1, 1)))
void mul16(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL16(REG0);
	DECLARE_VARP_REG(REG_XP);

	forward8i(pq, 2, &Xb[k2 % 16], 2, &x[k2], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul2x4l(pq, &Xb[k % 16], &xp[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8o(pq, 2, &x[k2], 2, &Xb[k2 % 16], w, sj / 2);
}
#endif

#define DECLARE_VAR_SQRMULv4(N, BLK_N, REG_X) \
	__local ZP4 X[N  / 4 * BLK_N]; \
	DECLARE_VAR_REGv4(REG_X); \
	const sz_t block_id = (id4 / (N / 8)) % BLK_N; \
	__local ZP4 * const Xb = &X[N / 4 * block_id]; \
	const sz_t s = N_SZ / 8, sj = s + id4, k = 8 * id;

#if (LN_SZ == 8)

#define DECLARE_VAR_SQRMUL32(REG_X) \
	DECLARE_VAR_SQRMULv4(32, BLK32, REG_X); \
	const sz_t k4 = 7 * (id & ~(4 / 4 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))
void square32(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL32(REG0);

	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); 
	square4x2l4v4(pq, &Xb[k % (32 / 4)], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE); 
	backward8ov4(pq, 4, &x4[k4], 4, &Xb[k4 % (32 / 4)], w, sj / 4);
}

__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))
void mul32(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL32(REG0);
	DECLARE_VARP_REGv4(REG_XP);

	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul4x2l4v4(pq, &Xb[k % (32 / 4)], &xp4[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 4, &x4[k4], 4, &Xb[k4 % (32 / 4)], w, sj / 4);
}

__kernel __attribute__((reqd_work_group_size(32 / 8 * BLK32 / 4, 1, 1)))
void fwd32(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL32(REG_XP);

	forward8iv4(pq, 4, &Xb[k4 % (32 / 4)], 4, &x4[k4], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	fwd4x2o4v4(pq, &x4[k], &Xb[k % (32 / 4)], w, sj);
}

#endif

#if (LN_SZ == 9)

#define DECLARE_VAR_SQRMUL64(REG_X) \
	DECLARE_VAR_SQRMULv4(64, BLK64, REG_X); \
	const sz_t k8 = 7 * (id & ~(8 / 4 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))
void square64(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL64(REG0);

	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	square8l4v4(pq, &Xb[k % (64 / 4)], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 8, &x4[k8], 8, &Xb[k8 % (64 / 4)], w, sj / 8);
}

__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))
void mul64(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL64(REG0);
	DECLARE_VARP_REGv4(REG_XP);

	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul8l4v4(pq, &Xb[k % (64 / 4)], &xp4[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 8, &x4[k8], 8, &Xb[k8 % (64 / 4)], w, sj / 8);
}

__kernel __attribute__((reqd_work_group_size(64 / 8 * BLK64 / 4, 1, 1)))
void fwd64(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL64(REG_XP);

	forward8iv4(pq, 8, &Xb[k8 % (64 / 4)], 8, &x4[k8], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	fwd8o4v4(pq, &x4[k], &Xb[k % (64 / 4)], w, sj);
}

#endif

#if (LN_SZ == 10) || (LN_SZ == 13)

#define DECLARE_VAR_SQRMUL128(REG_X) \
	DECLARE_VAR_SQRMULv4(128, BLK128, REG_X); \
	const sz_t k16 = 7 * (id & ~(16 / 4 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))
void square128(__global ZP * restrict const regm)	// TODO 2 radix-4 loops
{
	DECLARE_VAR_SQRMUL128(REG0);

	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (sz_t i = 0; i < 2; ++i) forward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);
	barrier(CLK_LOCAL_MEM_FENCE);
	square2x4l4v4(pq, &Xb[k % (128 / 4)], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (sz_t i = 0; i < 2; ++i) backward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);
	backward8ov4(pq, 16, &x4[k16], 16, &Xb[k16 % (128 / 4)], w, sj / 16);
}

__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))
void mul128(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL128(REG0);
	DECLARE_VARP_REGv4(REG_XP);

	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (sz_t i = 0; i < 2; ++i) forward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul2x4l4v4(pq, &Xb[k % (128 / 4)], &xp4[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (sz_t i = 0; i < 2; ++i) backward8l2(pq, &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);
	backward8ov4(pq, 16, &x4[k16], 16, &Xb[k16 % (128 / 4)], w, sj / 16);
}

__kernel __attribute__((reqd_work_group_size(128 / 8 * BLK128 / 4, 1, 1)))
void fwd128(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL128(REG_XP);

	forward8iv4(pq, 16, &Xb[k16 % (128 / 4)], 16, &x4[k16], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (sz_t i = 0; i < 2; ++i) forward8o2(pq, &x4[8 * id + 4 * i], &Xb[(8 * id + 4 * i) % (128 / 4)], w, sj / 2 + i);
}

#endif

#if (LN_SZ == 11) || (LN_SZ == 14) || (LN_SZ == 17)

#define DECLARE_VAR_SQRMUL256(REG_X) \
	DECLARE_VAR_SQRMULv4(256, BLK256, REG_X); \
	const sz_t k4 = 7 * (id & ~(4 / 4 - 1)) + id, k32 = 7 * (id & ~(32 / 4 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))
void square256(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL256(REG0);

	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	square4x2l4v4(pq, &Xb[k % (256 / 4)], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 32, &x4[k32], 32, &Xb[k32 % (256 / 4)], w, sj / 32);
}

__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))
void mul256(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL256(REG0);
	DECLARE_VARP_REGv4(REG_XP);

	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul4x2l4v4(pq, &Xb[k % (256 / 4)], &xp4[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 32, &x4[k32], 32, &Xb[k32 % (256 / 4)], w, sj / 32);
}

__kernel __attribute__((reqd_work_group_size(256 / 8 * BLK256 / 4, 1, 1)))
void fwd256(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL256(REG_XP);

	forward8iv4(pq, 32, &Xb[k32 % (256 / 4)], 32, &x4[k32], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 4, &Xb[k4 % (256 / 4)], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE);
	fwd4x2o4v4(pq, &x4[k], &Xb[k % (256 / 4)], w, sj);
}

#endif

#if (LN_SZ == 12) || (LN_SZ == 15) || (LN_SZ == 18) || (LN_SZ == 21)

#define DECLARE_VAR_SQRMUL512(REG_X) \
	DECLARE_VAR_SQRMULv4(512, BLK512, REG_X); \
	const sz_t k8 = 7 * (id & ~(8 / 4 - 1)) + id, k64 = 7 * (id & ~(64 / 4 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))
void square512(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL512(REG0);

	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	square8l4v4(pq, &Xb[k % (512 / 4)], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 64, &x4[k64], 64, &Xb[k64 % (512 / 4)], w, sj / 64);
}

__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))
void mul512(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL512(REG0);
	DECLARE_VARP_REGv4(REG_XP);

	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	mul8l4v4(pq, &Xb[k % (512 / 4)], &xp4[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	backward8ov4(pq, 64, &x4[k64], 64, &Xb[k64 % (512 / 4)], w, sj / 64);
}

__kernel __attribute__((reqd_work_group_size(512 / 8 * BLK512 / 4, 1, 1)))
void fwd512(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL512(REG_XP);

	forward8iv4(pq, 64, &Xb[k64 % (512 / 4)], 64, &x4[k64], w, sj / 64);
	barrier(CLK_LOCAL_MEM_FENCE);
	forward8lv4(pq, 8, &Xb[k8 % (512 / 4)], w, sj / 8);
	barrier(CLK_LOCAL_MEM_FENCE);
	fwd8o4v4(pq, &x4[k], &Xb[k % (512 / 4)], w, sj);
}

#endif

#if (LN_SZ == 16) || (LN_SZ == 19) || (LN_SZ == 22)

#define DECLARE_VAR_SQRMUL1024(REG_X) \
	DECLARE_VAR_SQRMUL(1024, BLK1024, REG_X); \
	const sz_t k2 = 7 * (id & ~(2 - 1)) + id, k16 = 7 * (id & ~(16 - 1)) + id, k128 = 7 * (id & ~(128 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))
void square1024(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL1024(REG0);

	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE); square2x4l(pq, &Xb[k % 1024], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 128, &x[k128], 128, &Xb[k128 % 1024], w, sj / 128);
}

__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))
void mul1024(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL1024(REG0);
	DECLARE_VARP_REG(REG_XP);

	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE); mul2x4l(pq, &Xb[k % 1024], &xp[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 2, &Xb[k2 % 1024], w, sj / 2);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 128, &x[k128], 128, &Xb[k128 % 1024], w, sj / 128);
}

__kernel __attribute__((reqd_work_group_size(1024 / 8 * BLK1024, 1, 1)))
void fwd1024(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL1024(REG_XP);

	forward8i(pq, 128, &Xb[k128 % 1024], 128, &x[k128], w, sj / 128);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 16, &Xb[k16 % 1024], w, sj / 16);
	barrier(CLK_LOCAL_MEM_FENCE); forward8o(pq, 2, &x[k2], 2, &Xb[k2 % 1024], w, sj / 2);
}
#endif

#if (LN_SZ == 20) || (LN_SZ == 23)

#define DECLARE_VAR_SQRMUL2048(REG_X) \
	DECLARE_VAR_SQRMUL(2048, BLK2048, REG_X); \
	const sz_t k4 = 7 * (id & ~(4 - 1)) + id, k32 = 7 * (id & ~(32 - 1)) + id, k256 = 7 * (id & ~(256 - 1)) + id;

__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))
void square2048(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL2048(REG0);

	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); square4x2l(pq, &Xb[k % 2048], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 256, &x[k256], 256, &Xb[k256 % 2048], w, sj / 256);
}

__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))
void mul2048(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL2048(REG0);
	DECLARE_VARP_REG(REG_XP);

	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); mul4x2l(pq, &Xb[k % 2048], &xp[k], w, sj);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); backward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE); backward8o(pq, 256, &x[k256], 256, &Xb[k256 % 2048], w, sj / 256);
}

__kernel __attribute__((reqd_work_group_size(2048 / 8 * BLK2048, 1, 1)))
void fwd2048(__global ZP * restrict const regm)
{
	DECLARE_VAR_SQRMUL2048(REG_XP);

	forward8i(pq, 256, &Xb[k256 % 2048], 256, &x[k256], w, sj / 256);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 32, &Xb[k32 % 2048], w, sj / 32);
	barrier(CLK_LOCAL_MEM_FENCE); forward8l(pq, 4, &Xb[k4 % 2048], w, sj / 4);
	barrier(CLK_LOCAL_MEM_FENCE); fwd4x2o(pq, &x[k], &Xb[k % 2048], w, sj);
}
#endif

// --- carry ---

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
	uint_64 q0 = u1 * v, q1 = mul_hi(u1, v);
	q0 += u0; q1 += u1 + ((q0 < u0) ? 1 : 0) + 1;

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

#if (PRM_COUNT == 2)

typedef struct { int_64 l[1]; } big_type;		// 64-bit, size = PRM_COUNT * 32 > LN + 2 * LBASE

INLINE big_type big_zero() { big_type r; r.l[0] = 0; return r; }
INLINE big_type big_add(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] + y.l[0]; return r; }
INLINE big_type big_sub(const big_type x, const big_type y) { big_type r; r.l[0] = x.l[0] - y.l[0]; return r; }
INLINE big_type big_neg(const big_type x) { big_type r; r.l[0] = -x.l[0]; return r; }
INLINE big_type big_inc(const big_type x) { big_type r; r.l[0] = x.l[0] + 1; return r; }
INLINE big_type big_add_pck(const big_type x, const pck_type y) { big_type r; r.l[0] = x.l[0] + y.r; return r; }	// PCK_FACTOR = 1
INLINE big_type big_mul_u32(const big_type x, const uint_32 y) { big_type r; r.l[0] = x.l[0] * (int_64)(y); return r; }
INLINE int_32 big_div_rem32_2(big_type * const x, const uint_32 ds, const uint_32 dinv, const int shift) { return _divrem64_32(&(x->l[0]), ds, dinv, shift); }

INLINE big_type garner2(const ZP r0, const ZP r1)
{
	// convert to mixed-radix representation, we must have P1 < P0
	const uint_32 u1 = r1;
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(r0, u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p1 = g_pq[1].s0;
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

#if (PRM_COUNT > 2)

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
	r.l += c; r.h += (r.l < c) ? 1: 0;
	return r;
}

typedef struct { uint_64 l; int_64 h; } int_128;

INLINE int_128 int_128_mad(const uint_64 a, const int_64 b, const uint_64 c)
{
	const uint_32 al = (uint_32)(a), ah = (uint_32)(a >> 32);
	const uint_32 bl = (uint_32)(b); const int_32 bh = (int_32)(b >> 32);

	const uint_64 s00 = al * (uint_64)(bl);
	const uint_64 s10 = ah * (uint_64)(bl) + (uint_32)(s00 >> 32);
	const int_64 s01 = al * (int_64)(bh) + (uint_32)(s10);
	const int_64 s11 = ah * (int_64)(bh) + (uint_32)(s10 >> 32) + (int_32)(s01 >> 32);

	int_128 r; r.l = (uint_64)(s01 << 32) | (uint_32)(s00); r.h = s11;
	r.l += c; r.h += (r.l < c) ? 1: 0;
	return r;
}

INLINE int_128 int_128_add_i64(const int_128 x, const int_64 y)
{
	const uint_64 l = (uint_64)(y); const int_64 h = (y < 0) ? -1 : 0;
	int_128 r; r.l = x.l + l; r.h = x.h + h + ((r.l < l) ? 1: 0);
	return r;
}

typedef struct { uint_128 l; int_128 h; } int_256;

INLINE int_256 int_256_mad(const uint_128 a, const int_128 b, const uint_128 c)
{
	const uint_128 s00 = uint_128_mul(a.l, b.l);
	const uint_128 s10 = uint_128_mad(a.h, b.l, s00.h);
	const int_128 s01 = int_128_mad(a.l, b.h, s10.l);
	const int_128 s11 = int_128_add_i64(int_128_mad(a.h, b.h, s10.h), s01.h);

	int_256 r; r.l.l = s00.l; r.l.h = s01.l; r.h = s11;
	bool carry;
	r.l = uint_128_add(r.l, c, &carry); r.h = int_128_add_i64(r.h, carry ? 1 : 0);
	return r;
}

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
// #if defined(PTX_ASM)
// 	asm volatile ("add.cc.u64 %0, %1, %2;" : "=r" (r.s0) : "r" (x.s0), "r" (y.s0));
// 	asm volatile ("addc.s64 %0, %1, %2;" : "=r" (r.s1) : "r" (x.s1), "r" (y.s1));
// #else
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _addcc(x.l[i], y.l[i], &carry);
	r.h = x.h + y.h + (carry ? 1: 0);
// #endif
	return r;
}

INLINE big_type big_sub(const big_type x, const big_type y)
{
	big_type r;
	bool carry = false;
	for (sz_t i = 0; i < BIG_LSIZE; ++i) r.l[i] = _subcc(x.l[i], y.l[i], &carry);
	r.h = x.h - y.h - (carry ? 1: 0);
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
	const big_type u = is_neg ? big_neg(*x) : (*x);

	const uint_32 n2 = (uint_32)(u.h), n1 = (uint_32)(u.l[0] >> 32), n0 = (uint_32)(u.l[0]);
	uint_32 q2, q1, q0;
	uint_32 r = n2 >> (32 - shift);
	const uint_32 nshift12 = (n2 << shift) | (n1 >> (32 - shift));
	_udiv32(&q2, &r, r, nshift12, ds, dinv);
	const uint_32 nshift01 = (n1 << shift) | (n0 >> (32 - shift));
	_udiv32(&q1, &r, r, nshift01, ds, dinv);
	_udiv32(&q0, &r, r, n0 << shift, ds, dinv);
	r >>= shift;

	x->h = (int_32)(q2); x->l[0] = q0 | ((uint_64)(q1) << 32);

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? -(int_32)(r) : (int_32)(r);
}

#else

INLINE int_64 big_div_rem64(big_type * const x, const uint_64 ds, const uint_64 dinv, const int shift)
{
	const bool is_neg = (x->h < 0);
	big_type xu = is_neg ? big_neg(*x) : (*x);

	uint_64 nh = (uint_64)(xu.h), nl = xu.l[BIG_LSIZE - 1];
	uint_64 r = nh >> (64 - shift);
	const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));
	uint_64 h; _udiv64(&h, &r, r, nshift, ds, dinv); x->h = (int_64)(h);

	for (size_t i = 1; i < BIG_LSIZE; ++i)
	{
		nh = nl; nl = xu.l[BIG_LSIZE - 1 - i];
		const uint_64 nshift = (nh << shift) | (nl >> (64 - shift));
		_udiv64(&(x->l[BIG_LSIZE - i]), &r, r, nshift, ds, dinv);
	}
	_udiv64(&(x->l[0]), &r, r, nl << shift, ds, dinv);
	r >>= shift;

	if (is_neg) (*x) = big_neg(*x);
	return is_neg ? -(int_64)(r) : (int_64)(r);
}

#endif

#if (PCK_FACTOR == 1)

INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add_i64(x, y.r); }

#elif (PCK_FACTOR == 2)

INLINE big_type big_add_pck(const big_type x, const pck_type y) { return big_add_i64(x, y.r[0]); }

#elif (PCK_FACTOR == 4)

INLINE big_type big_add_pck(const big_type x, const pck_type y)
{
	const uint_64 r01 = y.r[0] + ((uint_64)(BASE) * y.r[1]);
	const uint_64 r23 = y.r[2] + ((uint_64)(BASE) * y.r[3]);
	big_type t;
	// t.l[0] = (r23 << 2*LBASE) | r01;		// TODO
	// t.l[1] = r23 >> (64 - 2*LBASE);
	for (sz_t i = 2; i < BIG_LSIZE; ++i) t.l[i] = 0;
	t.h = 0;
	return big_add(x, t);
}

#endif

#endif	// (PRM_COUNT > 2)

#if (PRM_COUNT == 3)

INLINE big_type garner3(const ZP r0, const ZP r1, const ZP r2)
{
	// convert to mixed-radix representation, we must have P2 < P1 < P0
	const uint_32 u2 = r2;
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(r1, u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(r0, u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p2 = g_pq[2].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	return big_add_u32(big_mul_u32(big_set_i64(i01), P2), u2);
}

INLINE big_type getK_i(const RNS_K r) { return garner3(r.r[0], r.r[1], r.r[2]); }

#elif (PRM_COUNT == 4)

INLINE big_type garner4(const ZP r0, const ZP r1, const ZP r2, const ZP r3)
{
	// convert to mixed-radix representation, we must have P3 < P2 < P1 < P0
	const uint_32 u3 = r3;
	const ZP p2 = g_pq[2].s0;
	const ZP u2 = submulmod(r2, u3, INVP3_P2, p2, Q2);
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(submulmod(r1, u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(r0, u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p3 = g_pq[3].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3;
	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);
	return big_set_i128(i0123);
}

INLINE big_type getK_i(const RNS_K r) { return garner4(r.r[0], r.r[1], r.r[2], r.r[3]); }

#elif (PRM_COUNT == 5)

INLINE big_type garner5(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4)
{
	// convert to mixed-radix representation, we must have P4 < P3 < P2 < P1 < P0
	const uint_32 u4 = r4;
	const ZP p3 = g_pq[3].s0;
	const ZP u3 = submulmod(r3, u4, INVP4_P3, p3, Q3);
	const ZP p2 = g_pq[2].s0;
	const ZP u2 = submulmod(submulmod(r2, u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(r1, u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(r0, u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p4 = g_pq[4].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3;
	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);
	return big_add_u32(big_mul_u32(big_set_i128(i0123), p4), u4);
}

INLINE big_type getK_i(const RNS_K r) { return garner5(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4]); }

#elif (PRM_COUNT == 6)

INLINE big_type garner6(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5)
{
	// convert to mixed-radix representation, we must have P5 < P4 < P3 < P2 < P1 < P0
	const uint_32 u5 = r5;
	const ZP p4 = g_pq[4].s0;
	const ZP u4 = submulmod(r4, u5, INVP5_P4, p4, Q4);
	const ZP p3 = g_pq[3].s0;
	const ZP u3 = submulmod(submulmod(r3, u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = g_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(r2, u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(r1, u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(r0, u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p5 = g_pq[5].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;
	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);
	return big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);
}

INLINE big_type getK_i(const RNS_K r) { return garner6(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5]); }

#elif (PRM_COUNT == 7)

INLINE big_type garner7(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6)
{
	// convert to mixed-radix representation, we must have P6 < P5 < P4 < P3 < P2 < P1 < P0
	const uint_32 u6 = r6;
	const ZP p5 = g_pq[5].s0;
	const ZP u5 = submulmod(r5, u6, INVP6_P5, p5, Q5);
	const ZP p4 = g_pq[4].s0;
	const ZP u4 = submulmod(submulmod(r4, u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);
	const ZP p3 = g_pq[3].s0;
	const ZP u3 = submulmod(submulmod(submulmod(r3, u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = g_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(submulmod(r2, u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(r1, u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p6 = g_pq[6].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5;
	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);
	const big_type i012345 = big_add_u64(big_mul_u64(big_set_i128(i0123), P4 * (uint_64)(P5)), u45);
	return big_add_u64(big_mul_u32(i012345, p6), u6);
}

INLINE big_type getK_i(const RNS_K r) { return garner7(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6]); }

#elif (PRM_COUNT == 8)

INLINE big_type garner8(const ZP r0, const ZP r1, const ZP r2, const ZP r3, const ZP r4, const ZP r5, const ZP r6, const ZP r7)
{
	// convert to mixed-radix representation, we must have P7 < P6 < P5 < P4 < P3 < P2 < P1 < P0
	const uint_32 u7 = r7;
	const ZP p6 = g_pq[6].s0;
	const ZP u6 = submulmod(r6, u7, INVP7_P6, p6, Q6);
	const ZP p5 = g_pq[5].s0;
	const ZP u5 = submulmod(submulmod(r5, u7, INVP7_P5, p5, Q5), u6, INVP6_P5, p5, Q5);
	const ZP p4 = g_pq[4].s0;
	const ZP u4 = submulmod(submulmod(submulmod(r4, u7, INVP7_P4, p4, Q4), u6, INVP6_P4, p4, Q4), u5, INVP5_P4, p4, Q4);
	const ZP p3 = g_pq[3].s0;
	const ZP u3 = submulmod(submulmod(submulmod(submulmod(r3, u7, INVP7_P3, p3, Q3), u6, INVP6_P3, p3, Q3), u5, INVP5_P3, p3, Q3), u4, INVP4_P3, p3, Q3);
	const ZP p2 = g_pq[2].s0;
	const ZP u2 = submulmod(submulmod(submulmod(submulmod(submulmod(r2, u7, INVP7_P2, p2, Q2), u6, INVP6_P2, p2, Q2), u5, INVP5_P2, p2, Q2), u4, INVP4_P2, p2, Q2), u3, INVP3_P2, p2, Q2);
	const ZP p1 = g_pq[1].s0;
	const ZP u1 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r1, u7, INVP7_P1, p1, Q1), u6, INVP6_P1, p1, Q1), u5, INVP5_P1, p1, Q1), u4, INVP4_P1, p1, Q1), u3, INVP3_P1, p1, Q1), u2, INVP2_P1, p1, Q1);
	const ZP p0 = g_pq[0].s0;
	const ZP u0 = submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(submulmod(r0, u7, INVP7_P0, p0, Q0), u6, INVP6_P0, p0, Q0), u5, INVP5_P0, p0, Q0), u4, INVP4_P0, p0, Q0), u3, INVP3_P0, p0, Q0), u2, INVP2_P0, p0, Q0), u1, INVP1_P0, p0, Q0);
	const int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);

	const ZP p7 = g_pq[7].s0;
	const int_64 i01 = (int_64)(p1) * i0 + u1;
	const uint_64 u23 = (uint_64)(p3) * u2 + u3, u45 = (uint_64)(p5) * u4 + u5, u67 = (uint_64)(p7) * u6 + u7;
	const int_128 i0123 = int_128_mad(P2 * (uint_64)(P3), i01, u23);
	const uint_128 u4567 = uint_128_mad(P6 * (uint_64)(P7), u45, u67);
	uint_128 P4567; P4567.l = P4567_LO; P4567.h = P4567_HI;
	const int_256 i01234567 = int_256_mad(P4567, i0123, u4567);
	return big_set_i256(i01234567);
}

INLINE big_type getK_i(const RNS_K r) { return garner8(r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6], r.r[7]); }

#endif

INLINE RNS_K encode(const RNS_K x, const int_32 r) { return addmodK(mulmodK(x, BASE_K()), setK_i32(r)); }
INLINE RNS_K encode31(const RNS_K x, const uint_32 r) { return addmodK(mulmodK(x, TWO31_K()), setK_u32(r)); }

#if (PCK_FACTOR == 1)

INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)
{
	const int base_shl_32 = (int)(base_const.s2 >> 32);
	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);

	pck_type r;
#if (PRM_COUNT == 2)
	r.r = big_div_rem32_2(f, base_32, base_inv_32, base_shl_32);
#else
	r.r = big_div_rem32_3(f, base_32, base_inv_32, base_shl_32);
#endif
	return r;
}

INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)
{
	const pck_type r = extract_shift(f, base_const);
	return setK_i32(r.r);
}

INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)
{
	return setK_i32((int_32)(f.l[0]));
}

#elif (PCK_FACTOR == 2)

INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)
{
	const int base2_shl_64 = (int)(base_const.s2);
	const uint_64 base2_64 = (uint_64)(base_const.s0), base2_inv_64 = (uint_64)(base_const.s1);

	pck_type r; r.r[0] = big_div_rem64(f, base2_64, base2_inv_64, base2_shl_64);
	return r;
}

INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)
{
	const int base_shl_32 = (int)(base_const.s2 >> 32);
	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);

	const pck_type r = extract_shift(f, base_const);
	const uint_32 r0 = (uint_32)(r.r[0]) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r.r[0] >> 31);
	const RNS_K x = setK_i32(r1);
	return encode31(x, r0);
}

INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)
{
	const int base_shl_32 = (int)(base_const.s2 >> 32);
	const uint_32 base_32 = (uint_32)(base_const.s3), base_inv_32 = (uint_32)(base_const.s3 >> 32);

	const int_64 r = (int_64)(f.l[0]);
	const uint_32 r0 = (uint_32)(r) & ((1u << 31) - 1); const int_32 r1 = (int_32)(r >> 31);
	const RNS_K x = setK_i32(r1);
	return encode31(x, r0);
}

#elif (PCK_FACTOR == 4)

INLINE pck_type extract_shift(big_type * const f, const ulong4 base_const)
{
	const uint_64 r01 = (*f).l[0] & (BASE2 - 1);
	pck_type r; r.r[0] = (uint_32)(r01) & (BASE - 1); r.r[1] = (uint_32)(r01 >> LBASE);
	(*f) = big_rshift((*f), 2 * LBASE);
	const uint_64 r23 = (*f).l[0] & (BASE2 - 1);
	r.r[2] = (uint_32)(r23) & (BASE - 1); r.r[3] = (uint_32)(r23 >> LBASE);
	(*f) = big_rshift((*f), 2 * LBASE);
	return r;
}

INLINE RNS_K extract_encode(big_type * const f, const ulong4 base_const)
{
	const pck_type r = extract_shift(f, base_const);
	int_32 r3 = (int_32)(r.r[3]);
	if (r3 >= (int_32)(BASE / 2)) { r3 -= (int_32)(BASE); (*f) = big_inc((*f)); }	// balanced
	RNS_K x = setK_i32(r3); x = encode(x, r.r[2]); x = encode(x, r.r[1]);
	return encode(x, r.r[0]);
}

INLINE RNS_K extract_encode_last(const big_type f, const ulong4 base_const)
{
	const uint_64 r01 = f.l[0] & (BASE2 - 1);
	const uint_32 r0 = (uint_32)(r01) & (BASE - 1), r1 = (uint_32)(r01 >> LBASE);
	const big_type f23 = big_rshift(f, 2 * LBASE);
	const int_64 r23 = (int_64)(f23.l[0]);
	const uint_32 r2 = (uint_32)(r23) & (BASE - 1); const int_32 r3 = (int_32)(r23 >> LBASE);
	RNS_K x = setK_i32(r3); x = encode(x, r2); x = encode(x, r1);
	return encode(x, r0);
}

#endif

__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))
void carry_mul(__global ZP * restrict const reg, __global big_type * restrict const carry, const ulong4 base_const, const uint_32 a)
{
	const sz_t id = (sz_t)get_global_id(0);
	__global ZP * restrict const xi = &reg[REG0 * N_SZ + CARRY_LENGTH * id];
	__local big_type cl[CARRY_WG_SZ];	// size is CARRY_WG_SZ * PRM_COUNT * 4 bytes. TODO: max size is LN + LBASE
	pck_type r[CARRY_LENGTH];

	// assert CARRY_LENGTH = 4
	ZP4 x4[PRM_COUNT]; for (sz_t k = 0; k < PRM_COUNT; ++k) x4[k] = load4g(xi, k * Z_OFFSET / 4);
	RNS_K y[4]; for (sz_t k = 0; k < PRM_COUNT; ++k) { y[0].r[k] = x4[k].s0; y[1].r[k] = x4[k].s1; y[2].r[k] = x4[k].s2; y[3].r[k] = x4[k].s3; }

	big_type f = big_zero();
	for (sz_t j = 0; j < CARRY_LENGTH; ++j)
	{
		// norm is not converted into Montgomery form such that x[i] * norm is converted out of MF
		f = big_add(f, big_mul_u32(getK_i(mulmodK(y[j], NORM_K())), a));
		r[j] = extract_shift(&f, base_const);
	}

	const sz_t lid = id % CARRY_WG_SZ;
	cl[lid] = f;
	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = f;

	barrier(CLK_LOCAL_MEM_FENCE);

	f = (lid != 0) ? cl[lid - 1] : big_zero();
	for (size_t j = 0; j < CARRY_LENGTH - 1; ++j)
	{
		f = big_add_pck(f, r[j]);
		const RNS_K u = extract_encode(&f, base_const);
		if (lid > 0) storeRNS_K(&xi[j], u); else storeRNS_K_pck(&xi[j], r[j]);
	}

	f = big_add_pck(f, r[CARRY_LENGTH - 1]);
	const RNS_K u = extract_encode_last(f, base_const);
	storeRNS_K(&xi[CARRY_LENGTH - 1], u);
	if (lid > 0) storeRNS_K(&xi[CARRY_LENGTH - 1], u); else storeRNS_K_pck(&xi[CARRY_LENGTH - 1], r[CARRY_LENGTH - 1]);
}

__kernel
void carry_complete(__global ZP * restrict const reg, __global const big_type * restrict const carry, const ulong4 base_const)
{
	const sz_t id = (sz_t)get_global_id(0);
	__global ZP * restrict const xi = &reg[REG0 * N_SZ + CARRY_LENGTH * CARRY_WG_SZ * id];

	// assert CARRY_LENGTH = 4
	pck_type y[4]; loadRNS_K_pck4(y, xi);

	big_type f = carry[((id == 0) ? (N_SZ / CARRY_LENGTH / CARRY_WG_SZ) : id) - 1];
	if (id == 0) f = big_neg(f);
	for (sz_t j = 0; j < CARRY_LENGTH - 1; ++j)
	{
		f = big_add_pck(f, y[j]);
		storeRNS_K(&xi[j], extract_encode(&f, base_const));
	}

	f = big_add_pck(f, y[CARRY_LENGTH - 1]);
	storeRNS_K(&xi[CARRY_LENGTH - 1], extract_encode_last(f, base_const));
}

// --- misc ---

__kernel
void set(__global ZP4 * restrict const reg, const uint_32 a)
{
	const sz_t id = (sz_t)get_global_id(0);
	__global ZP4 * restrict const x = &reg[REG0 * N_SZ / 4];

	for (sz_t k = 0; k < PRM_COUNT; ++k) x[k * Z_OFFSET / 4 + id] = (id == 0) ? (ZP4)(a, 0, 0, 0) : (ZP4)(0, 0, 0, 0);
}

__kernel
void copy(__global ZP4 * restrict const reg, const uint_32 reg_y, const uint_32 reg_x)
{
	const sz_t id = (sz_t)get_global_id(0);
	__global ZP4 * restrict const y = &reg[reg_y * N_SZ / 4];
	__global const ZP4 * restrict const x = &reg[reg_x * N_SZ / 4];

	for (sz_t k = 0; k < PRM_COUNT; ++k) y[k * Z_OFFSET / 4 + id] = x[k * Z_OFFSET / 4 + id];
}
