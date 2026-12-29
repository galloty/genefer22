/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#if !defined(N_SZ)	// make syntax checking happy
#define INLINE
typedef uint	sz_t;
typedef uint	uint_32;
typedef uint	ZP;
typedef uint2	ZP2;
typedef uint4	ZP4;
typedef uint2	uint2_32;
#define LN_SZ			16
#define N_SZ			65536u
#define N_LENGTH		655440u
#define VSIZE			4
#define LVSIZE			2
__constant uint2 c_pq[3] = { (uint2)(3u, 2u), (uint2)(5u, 4u), (uint2)(7u, 6u) };
__constant uint c_im[3] = { 1u, 2u, 3u };
__constant uint4 c_rsq[3] = { (uint4)(1u, 2u, 3u, 4u), (uint4)(1u, 2u, 3u, 4u), (uint4)(1u, 2u, 3u, 4u) };
__constant uint4 c_norm[3] = { (uint4)(1u, 2u, 3u, 4u), (uint4)(1u, 2u, 3u, 4u), (uint4)(1u, 2u, 3u, 4u) };
#define W_SHFT			65536u
#define BLK32			32
#define BLK64			16
#define BLK128			8
#define BLK256			4
#define BLK512			2
#define BLK1024 		1
#define CHUNK64 		4
#define CHUNK256		4
#define CHUNK1024		1
ZP addmod(const ZP lhs, const ZP rhs, const uint_32 p) { return (ZP)(0); }
ZP submod(const ZP lhs, const ZP rhs, const uint_32 p) { return (ZP)(0); }
ZP mulmod_const(const ZP lhs, const ZP rhs, const ZP rhs_q, const uint_32 p) { return (ZP)(0); }
ZP mulmod(const ZP lhs, const ZP rhs, const uint2_32 pq) { return (ZP)(0); }
ZP sqrmod(const ZP lhs, const uint2_32 pq) { return (ZP)(0); }
ZP2 addmod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p) { return (ZP2)(0, 0); }
ZP2 submod2(const ZP2 lhs, const ZP2 rhs, const uint_32 p) { return (ZP2)(0, 0); }
ZP2 mulmod_const2(const ZP2 lhs, const ZP2 rhs, const ZP2 rhs_q, const uint_32 p) { return (ZP2)(0, 0); }
ZP2 mulmod2(const ZP2 lhs, const ZP2 rhs, const uint2_32 pq) { return (ZP2)(0, 0); }
ZP4 addmod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p) { return (ZP4)(0, 0, 0, 0); }
ZP4 submod4(const ZP4 lhs, const ZP4 rhs, const uint_32 p) { return (ZP4)(0, 0, 0, 0); }
ZP4 mulmod_const4(const ZP4 lhs, const ZP4 rhs, const ZP4 rhs_q, const uint_32 p) { return (ZP4)(0, 0, 0, 0); }
ZP4 mulmod4(const ZP4 lhs, const ZP4 rhs, const uint2_32 pq) { return (ZP4)(0, 0, 0, 0); }
#endif

// --- I/O ---

INLINE void _loadg1(const sz_t n, ZP * const zl, __global const ZP * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }
INLINE void _loadl1(const sz_t n, ZP * const zl, __local const ZP * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }
INLINE void _storeg1(const sz_t n, __global ZP * restrict const z, const sz_t s, const ZP * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }
INLINE void _storel1(const sz_t n, __local ZP * restrict const Z, const sz_t s, const ZP * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }

INLINE void _loadg2(const sz_t n, ZP2 * const zl, __global const ZP2 * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }
INLINE void _loadl2(const sz_t n, ZP2 * const zl, __local const ZP2 * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }
INLINE void _storeg2(const sz_t n, __global ZP2 * restrict const z, const sz_t s, const ZP2 * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }
INLINE void _storel2(const sz_t n, __local ZP2 * restrict const Z, const sz_t s, const ZP2 * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }

INLINE void _loadg4(const sz_t n, ZP4 * const zl, __global const ZP4 * restrict const z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = z[l * s]; }
INLINE void _loadl4(const sz_t n, ZP4 * const zl, __local const ZP4 * restrict const Z, const sz_t s) { for (sz_t l = 0; l < n; ++l) zl[l] = Z[l * s]; }
INLINE void _storeg4(const sz_t n, __global ZP4 * restrict const z, const sz_t s, const ZP4 * const zl) { for (sz_t l = 0; l < n; ++l) z[l * s] = zl[l]; }
INLINE void _storel4(const sz_t n, __local ZP4 * restrict const Z, const sz_t s, const ZP4 * const zl) { for (sz_t l = 0; l < n; ++l) Z[l * s] = zl[l]; }

// --- transform/macro ---

#define FWD2(z0, z1, w) \
{ \
	const ZP t = mulmod(z1, w, pq); \
	z1 = submod(z0, t, pq.s0); z0 = addmod(z0, t, pq.s0); \
}

#define FWD2C(z0, z1, w) \
{ \
	const ZP t = mulmod_const(z1, w[0], w[1], pq.s0); \
	z1 = submod(z0, t, pq.s0); z0 = addmod(z0, t, pq.s0); \
}

#define BCK2(z0, z1, win) \
{ \
	const ZP t = submod(z1, z0, pq.s0); z0 = addmod(z0, z1, pq.s0); \
	z1 = mulmod(t, win, pq); \
}

#define BCK2C(z0, z1, win) \
{ \
	const ZP t = submod(z1, z0, pq.s0); z0 = addmod(z0, z1, pq.s0); \
	z1 = mulmod_const(t, win[0], win[1], pq.s0); \
}

#define SQR2(z0, z1, w) \
{ \
	const ZP t = mulmod_const(sqrmod(z1, pq), w[0], w[1], pq.s0); \
	z1 = mulmod(addmod(z0, z0, pq.s0), z1, pq); \
	z0 = addmod(sqrmod(z0, pq), t, pq.s0); \
}

#define SQR2N(z0, z1, w) \
{ \
	const ZP t = mulmod_const(sqrmod(z1, pq), w[0], w[1], pq.s0); \
	z1 = mulmod(addmod(z0, z0, pq.s0), z1, pq); \
	z0 = submod(sqrmod(z0, pq), t, pq.s0); \
}

#define MUL2(z0, z1, zp0, zp1, w) \
{ \
	const ZP t = mulmod_const(mulmod(z1, zp1, pq), w[0], w[1], pq.s0); \
	z1 = addmod(mulmod(z0, zp1, pq), mulmod(zp0, z1, pq), pq.s0); \
	z0 = addmod(mulmod(z0, zp0, pq), t, pq.s0); \
}

#define MUL2N(z0, z1, zp0, zp1, w) \
{ \
	const ZP t = mulmod_const(mulmod(z1, zp1, pq), w[0], w[1], pq.s0); \
	z1 = addmod(mulmod(z0, zp1, pq), mulmod(zp0, z1, pq), pq.s0); \
	z0 = submod(mulmod(z0, zp0, pq), t, pq.s0); \
}

#define SQR4(z0, z1, z2, z3, w) \
{ \
	const ZP wz3 = mulmod_const(z3, w[0], w[1], pq.s0); \
	const ZP z0x2 = addmod(z0, z0, pq.s0); \
	const ZP wz3x2 = addmod(wz3, wz3, pq.s0); \
	const ZP wz2sq = mulmod_const(sqrmod(z2, pq), w[0], w[1], pq.s0); \
	ZP z0p = addmod(sqrmod(z0, pq), addmod(wz2sq, mulmod(z1, wz3x2, pq), pq.s0), pq.s0); \
	ZP z1p = addmod(mulmod(z0x2, z1, pq), mulmod(z2, wz3x2, pq), pq.s0); \
	ZP z2p = addmod(addmod(mulmod(z0x2, z2, pq), mulmod(z3, wz3, pq), pq.s0), sqrmod(z1, pq), pq.s0); \
	ZP z3p = addmod(mulmod(z0x2, z3, pq), mulmod(addmod(z1, z1, pq.s0), z2, pq), pq.s0); \
	z0 = z0p; z1 = z1p; z2 = z2p; z3 = z3p; \
}

#define SQR4N(z0, z1, z2, z3, w) \
{ \
	const ZP wz3 = mulmod_const(z3, w[0], w[1], pq.s0); \
	const ZP z0x2 = addmod(z0, z0, pq.s0); \
	const ZP wz3x2 = addmod(wz3, wz3, pq.s0); \
	const ZP wz2sq = mulmod_const(sqrmod(z2, pq), w[0], w[1], pq.s0); \
	ZP z0p = submod(sqrmod(z0, pq), addmod(wz2sq, mulmod(z1, wz3x2, pq), pq.s0), pq.s0); \
	ZP z1p = submod(mulmod(z0x2, z1, pq), mulmod(z2, wz3x2, pq), pq.s0); \
	ZP z2p = addmod(submod(mulmod(z0x2, z2, pq), mulmod(z3, wz3, pq), pq.s0), sqrmod(z1, pq), pq.s0); \
	ZP z3p = addmod(mulmod(z0x2, z3, pq), mulmod(addmod(z1, z1, pq.s0), z2, pq), pq.s0); \
	z0 = z0p; z1 = z1p; z2 = z2p; z3 = z3p; \
}

#define MUL4(z0, z1, z2, z3, zp0, zp1, zp2, zp3, w) \
{ \
	const ZP wz3 = mulmod_const(z3, w[0], w[1], pq.s0); \
	const ZP wzp3 = mulmod_const(zp3, w[0], w[1], pq.s0); \
	const ZP wz2 = mulmod_const(z2, w[0], w[1], pq.s0); \
	ZP z0p = mulmod(z0, zp0, pq); \
	z0p = addmod(z0p, mulmod(z1, wzp3, pq), pq.s0); \
	z0p = addmod(z0p, mulmod(wz2, zp2, pq), pq.s0); \
	z0p = addmod(z0p, mulmod(wz3, zp1, pq), pq.s0); \
	ZP z1p = mulmod(z0, zp1, pq); \
	z1p = addmod(z1p, mulmod(z1, zp0, pq), pq.s0); \
	z1p = addmod(z1p, mulmod(z2, wzp3, pq), pq.s0); \
	z1p = addmod(z1p, mulmod(wz3, zp2, pq), pq.s0); \
	ZP z2p = mulmod(z0, zp2, pq); \
	z2p = addmod(z2p, mulmod(z1, zp1, pq), pq.s0); \
	z2p = addmod(z2p, mulmod(z2, zp0, pq), pq.s0); \
	z2p = addmod(z2p, mulmod(z3, wzp3, pq), pq.s0); \
	ZP z3p = mulmod(z0, zp3, pq); \
	z3p = addmod(z3p, mulmod(z1, zp2, pq), pq.s0); \
	z3p = addmod(z3p, mulmod(z2, zp1, pq), pq.s0); \
	z3p = addmod(z3p, mulmod(z3, zp0, pq), pq.s0); \
	z0 = z0p; z1 = z1p; z2 = z2p; z3 = z3p; \
}

#define MUL4N(z0, z1, z2, z3, zp0, zp1, zp2, zp3, w) \
{ \
	const ZP wz3 = mulmod_const(z3, w[0], w[1], pq.s0); \
	const ZP wzp3 = mulmod_const(zp3, w[0], w[1], pq.s0); \
	const ZP wz2 = mulmod_const(z2, w[0], w[1], pq.s0); \
	ZP z0p = mulmod(z0, zp0, pq); \
	z0p = submod(z0p, mulmod(z1, wzp3, pq), pq.s0); \
	z0p = submod(z0p, mulmod(wz2, zp2, pq), pq.s0); \
	z0p = submod(z0p, mulmod(wz3, zp1, pq), pq.s0); \
	ZP z1p = mulmod(z0, zp1, pq); \
	z1p = addmod(z1p, mulmod(z1, zp0, pq), pq.s0); \
	z1p = submod(z1p, mulmod(z2, wzp3, pq), pq.s0); \
	z1p = submod(z1p, mulmod(wz3, zp2, pq), pq.s0); \
	ZP z2p = mulmod(z0, zp2, pq); \
	z2p = addmod(z2p, mulmod(z1, zp1, pq), pq.s0); \
	z2p = addmod(z2p, mulmod(z2, zp0, pq), pq.s0); \
	z2p = submod(z2p, mulmod(z3, wzp3, pq), pq.s0); \
	ZP z3p = mulmod(z0, zp3, pq); \
	z3p = addmod(z3p, mulmod(z1, zp2, pq), pq.s0); \
	z3p = addmod(z3p, mulmod(z2, zp1, pq), pq.s0); \
	z3p = addmod(z3p, mulmod(z3, zp0, pq), pq.s0); \
	z0 = z0p; z1 = z1p; z2 = z2p; z3 = z3p; \
}

#define FWD2Cv2(z0, z1, w) \
{ \
	const ZP2 t = mulmod_const2(z1, w[0], w[1], pq.s0); \
	z1 = submod2(z0, t, pq.s0); z0 = addmod2(z0, t, pq.s0); \
}

#define FWD2v2(z0, z1, w) \
{ \
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1; \
	FWD2Cv2(z0, z1, wc); \
}

#define BCK2Cv2(z0, z1, win) \
{ \
	const ZP2 t = submod2(z1, z0, pq.s0); z0 = addmod2(z0, z1, pq.s0); \
	z1 = mulmod_const2(t, win[0], win[1], pq.s0); \
}

#define BCK2v2(z0, z1, win) \
{ \
	ZP winc[2]; winc[0] = win; winc[1] = win * pq.s1; \
	BCK2Cv2(z0, z1, winc); \
}

#define FWD2Cv4(z0, z1, w) \
{ \
	const ZP4 t = mulmod_const4(z1, w[0], w[1], pq.s0); \
	z1 = submod4(z0, t, pq.s0); z0 = addmod4(z0, t, pq.s0); \
}

#define FWD2v4(z0, z1, w) \
{ \
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1; \
	FWD2Cv4(z0, z1, wc); \
}

#define BCK2Cv4(z0, z1, win) \
{ \
	const ZP4 t = submod4(z1, z0, pq.s0); z0 = addmod4(z0, z1, pq.s0); \
	z1 = mulmod_const4(t, win[0], win[1], pq.s0); \
}

#define BCK2v4(z0, z1, win) \
{ \
	ZP winc[2]; winc[0] = win; winc[1] = win * pq.s1; \
	BCK2Cv4(z0, z1, winc); \
}

// --- transform/inline ---

INLINE void _forward4x1(const uint2_32 pq, ZP z[4], const ZP w1[2], const ZP w2[2])
{
	FWD2C(z[0], z[2], w1); FWD2C(z[1], z[3], w1);
	FWD2(z[0], z[1], w2[0]); FWD2(z[2], z[3], w2[1]);
}

INLINE void _backward4x1(const uint2_32 pq, ZP z[4], const ZP win1[2], const ZP win2[2])
{
	BCK2(z[0], z[1], win2[0]); BCK2(z[2], z[3], win2[1]);
	BCK2C(z[0], z[2], win1); BCK2C(z[1], z[3], win1);
}

INLINE void _forward4x1_0(const uint2_32 pq, const sz_t lid, ZP z[4])
{
	const ZP4 rsq = c_rsq[lid];
	z[0] = mulmod(z[0], rsq[0], pq);
	FWD2(z[0], z[2], rsq[1]); FWD2(z[1], z[3], c_im[lid]);
	FWD2(z[0], z[1], rsq[2]); FWD2(z[2], z[3], rsq[3]);
}

INLINE void _backward4x1_0(const uint2_32 pq, const sz_t lid, ZP z[4])
{
	const ZP t0 = addmod(z[1], z[0], pq.s0), t1 = submod(z[1], z[0], pq.s0);
	BCK2(z[2], z[3], c_im[lid]);
	const ZP z0 = addmod(z[2], t0, pq.s0), z2 = submod(z[2], t0, pq.s0);
	const ZP z1 = submod(t1, z[3], pq.s0), z3 = addmod(t1, z[3], pq.s0);
	const ZP4 norm = c_norm[lid];
	z[0] = mulmod(z0, norm[0], pq); z[1] = mulmod(z1, norm[1], pq);
	z[2] = mulmod(z2, norm[2], pq); z[3] = mulmod(z3, norm[3], pq);
}

INLINE void _square2x2(const uint2_32 pq, ZP z[4], const ZP w)
{
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1;
	SQR2(z[0], z[1], wc); SQR2N(z[2], z[3], wc);
}

INLINE void _square4(const uint2_32 pq, ZP z[4], const ZP w)
{
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1;
	SQR4(z[0], z[1], z[2], z[3], wc);
}

INLINE void _mul2x2(const uint2_32 pq, ZP z[4], const ZP zp[4], const ZP w)
{
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1;
	MUL2(z[0], z[1], zp[0], zp[1], wc); MUL2N(z[2], z[3], zp[2], zp[3], wc);
}

INLINE void _mul4(const uint2_32 pq, ZP z[4], const ZP zp[4], const ZP w)
{
	ZP wc[2]; wc[0] = w; wc[1] = w * pq.s1;
	MUL4(z[0], z[1], z[2], z[3], zp[0], zp[1], zp[2], zp[3], wc);
}

// --- v2

INLINE void _forward4x2(const uint2_32 pq, ZP2 z[4], const ZP w1[2], const ZP w2[2])
{
	FWD2Cv2(z[0], z[2], w1); FWD2Cv2(z[1], z[3], w1);
	FWD2v2(z[0], z[1], w2[0]); FWD2v2(z[2], z[3], w2[1]);
}

INLINE void _backward4x2(const uint2_32 pq, ZP2 z[4], const ZP win1[2], const ZP win2[2])
{
	BCK2v2(z[0], z[1], win2[0]); BCK2v2(z[2], z[3], win2[1]);
	BCK2Cv2(z[0], z[2], win1); BCK2Cv2(z[1], z[3], win1);
}

INLINE void _forward4x2_0(const uint2_32 pq, const sz_t lid, ZP2 z[4])
{
	const ZP4 rsq = c_rsq[lid];
	z[0] = mulmod2(z[0], rsq[0], pq);
	FWD2v2(z[0], z[2], rsq[1]); FWD2v2(z[1], z[3], c_im[lid]);
	FWD2v2(z[0], z[1], rsq[2]); FWD2v2(z[2], z[3], rsq[3]);
}

INLINE void _backward4x2_0(const uint2_32 pq, const sz_t lid, ZP2 z[4])
{
	const ZP2 t0 = addmod2(z[1], z[0], pq.s0), t1 = submod2(z[1], z[0], pq.s0);
	BCK2v2(z[2], z[3], c_im[lid]);
	const ZP2 z0 = addmod2(z[2], t0, pq.s0), z2 = submod2(z[2], t0, pq.s0);
	const ZP2 z1 = submod2(t1, z[3], pq.s0), z3 = addmod2(t1, z[3], pq.s0);
	const ZP4 norm = c_norm[lid];
	z[0] = mulmod2(z0, norm[0], pq); z[1] = mulmod2(z1, norm[1], pq);
	z[2] = mulmod2(z2, norm[2], pq); z[3] = mulmod2(z3, norm[3], pq);
}

INLINE void _square4x2(const uint2_32 pq, ZP2 z[4], const ZP w[2])
{
	SQR4(z[0].s0, z[0].s1, z[1].s0, z[1].s1, w);
	SQR4N(z[2].s0, z[2].s1, z[3].s0, z[3].s1, w);
}

INLINE void _square8(const uint2_32 pq, ZP2 z[4], const ZP w[2], const ZP win[2])
{
	FWD2Cv2(z[0], z[2], w); FWD2Cv2(z[1], z[3], w);
	_square4x2(pq, z, w);
	BCK2Cv2(z[0], z[2], win); BCK2Cv2(z[1], z[3], win);
}

INLINE void _fwd8(const uint2_32 pq, ZP2 z[4], const ZP w[2])
{
	FWD2Cv2(z[0], z[2], w); FWD2Cv2(z[1], z[3], w);
}

INLINE void _mul4x2(const uint2_32 pq, ZP2 z[4], const ZP2 zp[4], const ZP w[2])
{
	MUL4(z[0].s0, z[0].s1, z[1].s0, z[1].s1, zp[0].s0, zp[0].s1, zp[1].s0, zp[1].s1, w);
	MUL4N(z[2].s0, z[2].s1, z[3].s0, z[3].s1, zp[2].s0, zp[2].s1, zp[3].s0, zp[3].s1, w);
}

INLINE void _mul8(const uint2_32 pq, ZP2 z[4], const ZP2 zp[4], const ZP w[2], const ZP win[2])
{
	FWD2Cv2(z[0], z[2], w); FWD2Cv2(z[1], z[3], w);
	_mul4x2(pq, z, zp, w);
	BCK2Cv2(z[0], z[2], win); BCK2Cv2(z[1], z[3], win);
}

// --- v4

INLINE void _forward4x4(const uint2_32 pq, ZP4 z[4], const ZP w1[2], const ZP w2[2])
{
	FWD2Cv4(z[0], z[2], w1); FWD2Cv4(z[1], z[3], w1);
	FWD2v4(z[0], z[1], w2[0]); FWD2v4(z[2], z[3], w2[1]);
}

INLINE void _backward4x4(const uint2_32 pq, ZP4 z[4], const ZP win1[2], const ZP win2[2])
{
	BCK2v4(z[0], z[1], win2[0]); BCK2v4(z[2], z[3], win2[1]);
	BCK2Cv4(z[0], z[2], win1); BCK2Cv4(z[1], z[3], win1);
}

INLINE void _forward4x4_0(const uint2_32 pq, const sz_t lid, ZP4 z[4])
{
	const ZP4 rsq = c_rsq[lid];
	z[0] = mulmod4(z[0], rsq[0], pq);
	FWD2v4(z[0], z[2], rsq[1]); FWD2v4(z[1], z[3], c_im[lid]);
	FWD2v4(z[0], z[1], rsq[2]); FWD2v4(z[2], z[3], rsq[3]);
}

INLINE void _backward4x4_0(const uint2_32 pq, const sz_t lid, ZP4 z[4])
{
	const ZP4 t0 = addmod4(z[1], z[0], pq.s0), t1 = submod4(z[1], z[0], pq.s0);
	BCK2v4(z[2], z[3], c_im[lid]);
	const ZP4 z0 = addmod4(z[2], t0, pq.s0), z2 = submod4(z[2], t0, pq.s0);
	const ZP4 z1 = submod4(t1, z[3], pq.s0), z3 = addmod4(t1, z[3], pq.s0);
	const ZP4 norm = c_norm[lid];
	z[0] = mulmod4(z0, norm[0], pq); z[1] = mulmod4(z1, norm[1], pq);
	z[2] = mulmod4(z2, norm[2], pq); z[3] = mulmod4(z3, norm[3], pq);
}

INLINE void _square4x2v4(const uint2_32 pq, ZP4 z[2], const ZP w[2])
{
	SQR4(z[0].s0, z[0].s1, z[0].s2, z[0].s3, w);
	SQR4N(z[1].s0, z[1].s1, z[1].s2, z[1].s3, w);
}

INLINE void _square8v4(const uint2_32 pq, ZP4 z[2], const ZP w[2], const ZP win[2])
{
	FWD2Cv4(z[0], z[1], w);
	_square4x2v4(pq, z, w);
	BCK2Cv4(z[0], z[1], win);
}

INLINE void _fwd8v4(const uint2_32 pq, ZP4 z[2], const ZP w[2])
{
	FWD2Cv4(z[0], z[1], w);
}

INLINE void _mul4x2v4(const uint2_32 pq, ZP4 z[2], const ZP4 zp[2], const ZP w[2])
{
	MUL4(z[0].s0, z[0].s1, z[0].s2, z[0].s3, zp[0].s0, zp[0].s1, zp[0].s2, zp[0].s3, w);
	MUL4N(z[1].s0, z[1].s1, z[1].s2, z[1].s3, zp[1].s0, zp[1].s1, zp[1].s2, zp[1].s3, w);
}

INLINE void _mul8v4(const uint2_32 pq, ZP4 z[2], const ZP4 zp[2], const ZP w[2], const ZP win[2])
{
	FWD2Cv4(z[0], z[1], w);
	_mul4x2v4(pq, z, zp, w);
	BCK2Cv4(z[0], z[1], win);
}

#define DECLARE_W1(sj) \
	ZP w1[2]; w1[0] = w[sj]; w1[1] = w[sj] * pq.s1;

#define DECLARE_W12(sj) \
	DECLARE_W1(sj); \
	ZP w2[2]; { const ZP2 t = ((__global const ZP2 *)w)[sj]; w2[0] = t.s0; w2[1] = t.s1; }

#define DECLARE_W1_2(sj) \
	ZP wc0[2], wc1[2]; \
	{ \
		const ZP2 t = ((__global const ZP2 *)w)[sj]; \
		wc0[0] = t.s0; wc0[1] = t.s0 * pq.s1; \
		wc1[0] = t.s1; wc1[1] = t.s1 * pq.s1; \
 	}

// --- inverse of roots is w[2 * s - j - 1] ---

#define DECLARE_WIN1(sj) \
	ZP win1[2]; win1[0] = w[sji]; win1[1] = w[sji] * pq.s1;

#define DECLARE_WIN12(sj) \
	DECLARE_WIN1(sj); \
	ZP win2[2]; { const ZP2 t = ((__global const ZP2 *)w)[sji]; win2[0] = t.s1; win2[1] = t.s0; }

#define DECLARE_WIN1_2(sji) \
	ZP winc0[2], winc1[2]; \
	{ \
		const ZP2 t = ((__global const ZP2 *)w)[sji]; \
		winc0[0] = t.s1; winc0[1] = t.s1 * pq.s1; \
		winc1[0] = t.s0; winc1[1] = t.s0 * pq.s1; \
	}


// --- vector size (1, 2 or 4) ---

#if VSIZE == 4
#define VTYPE				ZP4
#define _loadg				_loadg4
#define _loadl				_loadl4
#define _storeg				_storeg4
#define _storel				_storel4
#define _forward4			_forward4x4
#define _backward4			_backward4x4
#define _forward4_0			_forward4x4_0
#define _backward4_0		_backward4x4_0
#elif VSIZE == 2
#define VTYPE				ZP2
#define _loadg				_loadg2
#define _loadl				_loadl2
#define _storeg				_storeg2
#define _storel				_storel2
#define _forward4			_forward4x2
#define _backward4			_backward4x2
#define _forward4_0			_forward4x2_0
#define _backward4_0		_backward4x2_0
#else
#define VTYPE				ZP
#define _loadg				_loadg1
#define _loadl				_loadl1
#define _storeg				_storeg1
#define _storel				_storel1
#define _forward4			_forward4x1
#define _backward4			_backward4x1
#define _forward4_0			_forward4x1_0
#define _backward4_0		_backward4x1_0
#endif

// --- transform/inline global mem ---

#if defined(SHORT_FUNC)

// --- v1

INLINE void square4x1io(const uint2_32 pq, __global ZP * restrict const z, const ZP w)
{
	ZP zl[4]; _loadg1(4, zl, z, 1);
	_square4(pq, zl, w);
	_storeg1(4, z, 1, zl);
}

INLINE void mul4x1io(const uint2_32 pq, __global ZP * restrict const z, const __global ZP * restrict const zp, const ZP w)
{
	ZP zl[4]; _loadg1(4, zl, z, 1);
	ZP zpl[4]; _loadg1(4, zpl, zp, 1);
	_mul4(pq, zl, zpl, w);
	_storeg1(4, z, 1, zl);
}

// --- v2

INLINE void square4x2io(const uint2_32 pq, __global ZP2 * restrict const z, const ZP w1[2])
{
	ZP2 zl[4]; _loadg2(4, zl, z, 1);
	_square4x2(pq, zl, w1);
	_storeg2(4, z, 1, zl);
}

INLINE void square8x1io(const uint2_32 pq, __global ZP2 * restrict const z,
	const ZP w1[2], const ZP win1[2])
{
	ZP2 zl[4]; _loadg2(4, zl, z, 1);
	_square8(pq, zl, w1, win1);
	_storeg2(4, z, 1, zl);
}

INLINE void fwd8x1io(const uint2_32 pq, __global ZP2 * restrict const z, const ZP w1[2])
{
	ZP2 zl[4]; _loadg2(4, zl, z, 1);
	_fwd8(pq, zl, w1);
	_storeg2(4, z, 1, zl);
}

INLINE void mul4x2io(const uint2_32 pq, __global ZP2 * restrict const z, const __global ZP2 * restrict const zp,
	const ZP w1[2])
{
	ZP2 zl[4]; _loadg2(4, zl, z, 1);
	ZP2 zpl[4]; _loadg2(4, zpl, zp, 1);
	_mul4x2(pq, zl, zpl, w1);
	_storeg2(4, z, 1, zl);
}

INLINE void mul8x1io(const uint2_32 pq, __global ZP2 * restrict const z, const __global ZP2 * restrict const zp,
	const ZP w1[2], const ZP win1[2])
{
	ZP2 zl[4]; _loadg2(4, zl, z, 1);
	ZP2 zpl[4]; _loadg2(4, zpl, zp, 1);
	_mul8(pq, zl, zpl, w1, win1);
	_storeg2(4, z, 1, zl);
}

// --- v4

INLINE void square4x4io(const uint2_32 pq, __global ZP4 * restrict const z, const ZP wc0[2], const ZP wc1[2])
{
	ZP4 zl[4]; _loadg4(4, zl, z, 1);
	_square4x2v4(pq, &zl[0], wc0);
	_square4x2v4(pq, &zl[2], wc1);
	_storeg4(4, z, 1, zl);
}

INLINE void square8x2io(const uint2_32 pq, __global ZP4 * restrict const z,
	const ZP wc0[2], const ZP wc1[2], const ZP winc0[2], const ZP winc1[2])
{
	ZP4 zl[4]; _loadg4(4, zl, z, 1);
	_square8v4(pq, &zl[0], wc0, winc0);
	_square8v4(pq, &zl[2], wc1, winc1);
	_storeg4(4, z, 1, zl);
}

INLINE void fwd8x2io(const uint2_32 pq, __global ZP4 * restrict const z, const ZP wc0[2], const ZP wc1[2])
{
	ZP4 zl[4]; _loadg4(4, zl, z, 1);
	_fwd8v4(pq, &zl[0], wc0);
	_fwd8v4(pq, &zl[2], wc1);
	_storeg4(4, z, 1, zl);
}

INLINE void mul4x4io(const uint2_32 pq, __global ZP4 * restrict const z, const __global ZP4 * restrict const zp,
	const ZP wc0[2], const ZP wc1[2])
{
	ZP4 zl[4]; _loadg4(4, zl, z, 1);
	ZP4 zpl[4]; _loadg4(4, zpl, zp, 1);
	_mul4x2v4(pq, &zl[0], &zpl[0], wc0);
	_mul4x2v4(pq, &zl[2], &zpl[2], wc1);
	_storeg4(4, z, 1, zl);
}

INLINE void mul8x2io(const uint2_32 pq, __global ZP4 * restrict const z, const __global ZP4 * restrict const zp,
	const ZP wc0[2], const ZP wc1[2], const ZP winc0[2], const ZP winc1[2])
{
	ZP4 zl[4]; _loadg4(4, zl, z, 1);
	ZP4 zpl[4]; _loadg4(4, zpl, zp, 1);
	_mul8v4(pq, &zl[0], &zpl[0], wc0, winc0);
	_mul8v4(pq, &zl[2], &zpl[2], wc1, winc1);
	_storeg4(4, z, 1, zl);
}

#else	// SHORT_FUNC

// --- transform/inline local & global mem ---

INLINE void forward_4(const uint2_32 pq, const sz_t m, __local VTYPE * restrict const Z, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, m);
	_forward4(pq, zl, w1, w2);
	_storel(4, Z, m, zl);
}

INLINE void forward_4i(const uint2_32 pq, const sz_t ml, __local VTYPE * restrict const Z, const sz_t mg,
	__global const VTYPE * restrict const z, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12(sj);
	VTYPE zl[4]; _loadg(4, zl, z, mg);
	_forward4(pq, zl, w1, w2);
	_storel(4, Z, ml, zl);
}

INLINE void forward_4i_0(const uint2_32 pq, const sz_t lid, const sz_t ml, __local VTYPE * restrict const Z,
	const sz_t mg, __global const VTYPE * restrict const z)
{
	VTYPE zl[4]; _loadg(4, zl, z, mg);
	_forward4_0(pq, lid, zl);
	_storel(4, Z, ml, zl);
}

INLINE void forward_4o(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z, const sz_t ml,
	__local const VTYPE * restrict const Z, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W12(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, ml);
	_forward4(pq, zl, w1, w2);
	_storeg(4, z, mg, zl);
}

INLINE void backward_4(const uint2_32 pq, const sz_t m, __local VTYPE * restrict const Z, __global const ZP * restrict const w, const sz_t sji)
{
	DECLARE_WIN12(sji);
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, m);
	_backward4(pq, zl, win1, win2);
	_storel(4, Z, m, zl);
}

INLINE void backward_4i(const uint2_32 pq, const sz_t ml, __local VTYPE * restrict const Z, const sz_t mg,
	__global const VTYPE * restrict const z, __global const ZP * restrict const w, const sz_t sji)
{
	DECLARE_WIN12(sji);
	VTYPE zl[4]; _loadg(4, zl, z, mg);
	_backward4(pq, zl, win1, win2);
	_storel(4, Z, ml, zl);
}

INLINE void backward_4o(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z, const sz_t ml,
	__local const VTYPE * restrict const Z, __global const ZP * restrict const w, const sz_t sji)
{
	DECLARE_WIN12(sji);
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, ml);
	_backward4(pq, zl, win1, win2);
	_storeg(4, z, mg, zl);
}

INLINE void backward_4o_0(const uint2_32 pq, const sz_t lid, const sz_t mg, __global VTYPE * restrict const z,
	const sz_t ml, __local const VTYPE * restrict const Z)
{
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, ml);
	_backward4_0(pq, lid, zl);
	_storeg(4, z, mg, zl);
}

// --- v1

INLINE void square_2x2(const uint2_32 pq, __local ZP * restrict const Z, const ZP w)
{
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP zl[4]; _loadl1(4, zl, Z, 1);
	_square2x2(pq, zl, w);
	_storel1(4, Z, 1, zl);
}

INLINE void square_4x1(const uint2_32 pq, __local ZP * restrict const Z, const ZP w)
{
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP zl[4]; _loadl1(4, zl, Z, 1);
	_square4(pq, zl, w);
	_storel1(4, Z, 1, zl);
}

INLINE void write_4(const sz_t mg, __global VTYPE * restrict const z, __local const VTYPE * restrict const Z)
{
	barrier(CLK_LOCAL_MEM_FENCE);
	VTYPE zl[4]; _loadl(4, zl, Z, 1);
	_storeg(4, z, mg, zl);
}

INLINE void mul_2x2(const uint2_32 pq, __local ZP * restrict const Z, const sz_t mg,
	__global const ZP * restrict const zp, const ZP w)
{
	ZP zpl[4]; _loadg1(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP zl[4]; _loadl1(4, zl, Z, 1);
	_mul2x2(pq, zl, zpl, w);
	_storel1(4, Z, 1, zl);
}

INLINE void mul_4x1(const uint2_32 pq, __local ZP * restrict const Z, const sz_t mg,
	__global const ZP * restrict const zp, const ZP w)
{
	ZP zpl[4]; _loadg1(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP zl[4]; _loadl1(4, zl, Z, 1);
	_mul4(pq, zl, zpl, w);
	_storel1(4, Z, 1, zl);
}

// --- v2

INLINE void square_4x2(const uint2_32 pq, __local ZP2 * restrict const Z, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W1(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP2 zl[4]; _loadl2(4, zl, Z, 1);
	_square4x2(pq, zl, w1);
	_storel2(4, Z, 1, zl);
}

INLINE void square_8x1(const uint2_32 pq, __local ZP2 * restrict const Z, __global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1(sj);
	DECLARE_WIN1(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP2 zl[4]; _loadl2(4, zl, Z, 1);
	_square8(pq, zl, w1, win1);
	_storel2(4, Z, 1, zl);
}

INLINE void fwd8x1_write(const uint2_32 pq, const sz_t mg, __global ZP2 * restrict const z,
	__local const ZP2 * restrict const Z, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W1(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP2 zl[4]; _loadl2(4, zl, Z, 1);
	_fwd8(pq, zl, w1);
	_storeg2(4, z, mg, zl);
}

INLINE void mul_4x2(const uint2_32 pq, __local ZP2 * restrict const Z, const sz_t mg,
	const __global ZP2 * restrict const zp, __global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W1(sj);
	ZP2 zpl[4]; _loadg2(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP2 zl[4]; _loadl2(4, zl, Z, 1);
	_mul4x2(pq, zl, zpl, w1);
	_storel2(4, Z, 1, zl);
}

INLINE void mul_8x1(const uint2_32 pq, __local ZP2 * restrict const Z, const sz_t mg, const __global ZP2 * restrict const zp,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1(sj);
	DECLARE_WIN1(sj);
	ZP2 zpl[4]; _loadg2(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP2 zl[4]; _loadl2(4, zl, Z, 1);
	_mul8(pq, zl, zpl, w1, win1);
	_storel2(4, Z, 1, zl);
}

// --- v4

INLINE void square_4x4(const uint2_32 pq, __local ZP4 * restrict const Z, __global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1_2(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP4 zl[4]; _loadl4(4, zl, Z, 1);
	_square4x2v4(pq, &zl[0], wc0);
	_square4x2v4(pq, &zl[2], wc1);
	_storel4(4, Z, 1, zl);
}

INLINE void square_8x2(const uint2_32 pq, __local ZP4 * restrict const Z, __global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1_2(sj);
	DECLARE_WIN1_2(sji);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP4 zl[4]; _loadl4(4, zl, Z, 1);
	_square8v4(pq, &zl[0], wc0, winc0);
	_square8v4(pq, &zl[2], wc1, winc1);
	_storel4(4, Z, 1, zl);
}

INLINE void fwd8x2_write(const uint2_32 pq, const sz_t mg, __global ZP4 * restrict const z, __local const ZP4 * restrict const Z,
	__global const ZP * restrict const w, const sz_t sj)
{
	DECLARE_W1_2(sj);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP4 zl[4]; _loadl4(4, zl, Z, 1);
	_fwd8v4(pq, &zl[0], wc0);
	_fwd8v4(pq, &zl[2], wc1);
	_storeg4(4, z, mg, zl);
}

INLINE void mul_4x4(const uint2_32 pq, __local ZP4 * restrict const Z, const sz_t mg, const __global ZP4 * restrict const zp,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1_2(sj);
	ZP4 zpl[4]; _loadg4(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP4 zl[4]; _loadl4(4, zl, Z, 1);
	_mul4x2v4(pq, &zl[0], &zpl[0], wc0);
	_mul4x2v4(pq, &zl[2], &zpl[2], wc1);
	_storel4(4, Z, 1, zl);
}

INLINE void mul_8x2(const uint2_32 pq, __local ZP4 * restrict const Z, const sz_t mg, const __global ZP4 * restrict const zp,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
	DECLARE_W1_2(sj);
	DECLARE_WIN1_2(sji);
	ZP4 zpl[4]; _loadg4(4, zpl, zp, mg);
	barrier(CLK_LOCAL_MEM_FENCE);
	ZP4 zl[4]; _loadl4(4, zl, Z, 1);
	_mul8v4(pq, &zl[0], &zpl[0], wc0, winc0);
	_mul8v4(pq, &zl[2], &zpl[2], wc1, winc1);
	_storel4(4, Z, 1, zl);
}

// --- v1, v2, v4 -- no barrier

INLINE void square_4(const uint2_32 pq, __local VTYPE * restrict const Z,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
#if VSIZE == 4
	square_4x4(pq, Z, w, sj, sji);
#elif VSIZE == 2
	square_4x2(pq, Z, w, sj);
#else
	square_4x1(pq, Z, (sj % 2 == 0) ? w[sj / 2] : pq.s0 - w[sj / 2]);
#endif
}

INLINE void mul_4(const uint2_32 pq, __local VTYPE * restrict const Z, const sz_t mg, const __global VTYPE * restrict const zp,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
#if VSIZE == 4
	mul_4x4(pq, Z, mg, zp, w, sj, sji);
#elif VSIZE == 2
	mul_4x2(pq, Z, mg, zp, w, sj);
#else
	mul_4x1(pq, Z, mg, zp, (sj % 2 == 0) ? w[sj / 2] : pq.s0 - w[sj / 2]);
#endif
}

// --- v2, v4 -- no barrier

INLINE void square_8(const uint2_32 pq, __local VTYPE * restrict const Z,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
#if VSIZE == 4
	square_8x2(pq, Z, w, sj, sji);
#elif VSIZE == 2
	square_8x1(pq, Z, w, sj, sji);
#endif
}

INLINE void fwd8_write(const uint2_32 pq, const sz_t mg, __global VTYPE * restrict const z,
	__local const VTYPE * restrict const Z, __global const ZP * restrict const w, const sz_t sj)
{
#if VSIZE == 4
	fwd8x2_write(pq, mg, z, Z, w, sj);
#elif VSIZE == 2
	fwd8x1_write(pq, mg, z, Z, w, sj);
#endif
}

INLINE void mul_8(const uint2_32 pq, __local VTYPE * restrict const Z, const sz_t mg, const __global VTYPE * restrict const zp,
	__global const ZP * restrict const w, const sz_t sj, const sz_t sji)
{
#if VSIZE == 4
	mul_8x2(pq, Z, mg, zp, w, sj, sji);
#elif VSIZE == 2
	mul_8x1(pq, Z, mg, zp, w, sj, sji);
#endif
}

#endif	// SHORT_FUNC

// --- transform/macro ---

#define DECLARE_VAR_REGV(SIZE, TYPE) \
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4 / SIZE), id = gid % (N_SZ / 4 / SIZE); \
	const uint2_32 pq = c_pq[lid]; \
	__global TYPE * restrict const z = &zg[lid * (N_LENGTH / SIZE)]; \
	__global const ZP * restrict const w = &wg[lid * W_SHFT];

#define DECLARE_VAR_REG()	DECLARE_VAR_REGV(VSIZE, VTYPE)
#define DECLARE_VAR_REGv1()	DECLARE_VAR_REGV(1, ZP)

#define DECLARE_VARP_REG()	__global const VTYPE * restrict const zp = &zpg[lid * (N_LENGTH / VSIZE)];
#define DECLARE_VARP_REGv1()	__global const ZP * restrict const zp = &zpg[lid * (N_LENGTH / 1)];

// --- transform without local mem ---

#if defined(SHORT_FUNC)

__kernel
void forward4(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
{
	DECLARE_VAR_REG();
	const sz_t m = (sz_t)(1) << lm, j = id >> lm, sj = s + j, k = 3 * (id & ~(m - 1)) + id;

	DECLARE_W12(sj);
	VTYPE zl[4]; _loadg(4, zl, &z[k], m);
	_forward4(pq, zl, w1, w2);
	_storeg(4, &z[k], m, zl);
}

__kernel
void backward4(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
{
	DECLARE_VAR_REG();
	const sz_t m = (sz_t)(1) << lm, j = id >> lm, sji = 2 * s - j - 1, k = 3 * (id & ~(m - 1)) + id;

	DECLARE_WIN12(sji);
	VTYPE zl[4]; _loadg(4, zl, &z[k], m);
	_backward4(pq, zl, win1, win2);
	_storeg(4, &z[k], m, zl);
}

__kernel
void forward4_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	const sz_t m = N_SZ / 4 / VSIZE, k = id;

	VTYPE zl[4]; _loadg(4, zl, &z[k], m);
	_forward4_0(pq, lid, zl);
	_storeg(4, &z[k], m, zl);
}

__kernel
void backward4_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	const sz_t m = N_SZ / 4 / VSIZE, k = id;

	VTYPE zl[4]; _loadg(4, zl, &z[k], m);
	_backward4_0(pq, lid, zl);
	_storeg(4, &z[k], m, zl);
}

__kernel
void square4(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j;

#if VSIZE == 4
	DECLARE_W1_2(sj);
	square4x4io(pq, &z[k], wc0, wc1);
#elif VSIZE == 2
	DECLARE_W1(sj);
	square4x2io(pq, &z[k], w1);
#else
	square4x1io(pq, &z[k], (sj % 2 == 0) ? w[sj / 2] : pq.s0 - w[sj / 2]);
#endif
}

__kernel
void mul4(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	DECLARE_VARP_REG();
	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j;

#if VSIZE == 4
	DECLARE_W1_2(sj);
	mul4x4io(pq, &z[k], &zp[k], wc0, wc1);
#elif VSIZE == 2
	DECLARE_W1(sj);
	mul4x2io(pq, &z[k], &zp[k], w1);
#else
	mul4x1io(pq, &z[k], &zp[k], (sj % 2 == 0) ? w[sj / 2] : pq.s0 - w[sj / 2]);
#endif
}

// --- v1

__kernel
void square2x2(__global ZP * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REGv1();
	const sz_t j = id, sj = N_SZ / 4 + j, k = 4 * id;

	ZP zl[4]; _loadg1(4, zl, &z[k], 1);
	_square2x2(pq, zl, w[sj]);
	_storeg1(4, &z[k], 1, zl);
}

__kernel
void mul2x2(__global ZP * restrict const zg, __global const ZP * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REGv1();
	DECLARE_VARP_REGv1();
	const sz_t j = id, sj = N_SZ / 4 + j, k = 4 * id;

	ZP zpl[4]; _loadg1(4, zpl, &zp[k], 1);
	ZP zl[4]; _loadg1(4, zl, &z[k], 1);
	_mul2x2(pq, zl, zpl, w[sj]);
	_storeg1(4, &z[k], 1, zl);
}

// --- v2, v4

__kernel
void square8(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1;

#if VSIZE == 4
	DECLARE_W1_2(sj);
	DECLARE_WIN1_2(sji);
	square8x2io(pq, &z[k], wc0, wc1, winc0, winc1);
#elif VSIZE == 2
	DECLARE_W1(sj);
	DECLARE_WIN1(sji);
	square8x1io(pq, &z[k], w1, win1);
#endif
}

__kernel
void fwd8p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j;

#if VSIZE == 4
	DECLARE_W1_2(sj);
	fwd8x2io(pq, &z[k], wc0, wc1);
#elif VSIZE == 2
	DECLARE_W1(sj);
	fwd8x1io(pq, &z[k], w1);
#endif
}

__kernel
void mul8(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_REG();
	DECLARE_VARP_REG();
	const sz_t j = id, k = 4 * id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1;

#if VSIZE == 4
	DECLARE_W1_2(sj);
	DECLARE_WIN1_2(sji);
	mul8x2io(pq, &z[k], &zp[k], wc0, wc1, winc0, winc1);
#elif VSIZE == 2
	DECLARE_W1(sj);
	DECLARE_WIN1(sji);
	mul8x1io(pq, &z[k], &zp[k], w1, win1);
#endif
}

#else // SHORT_FUNC

// --- transform ---

#define DECLARE_VAR(B_N, CHUNK_N) \
	/* threadIdx < B_N */ \
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (B_N * CHUNK_N), group_id = id / (B_N * CHUNK_N); \
	const sz_t i = local_id, chunk_idx = i % CHUNK_N, threadIdx = i / CHUNK_N, blockIdx = group_id * CHUNK_N + chunk_idx; \
	__local VTYPE * const Zi = &Z[chunk_idx]; \
	\
	const sz_t blockIdx_m = blockIdx >> lm, idx_m = blockIdx_m * B_N + threadIdx; \
	const sz_t blockIdx_mm = blockIdx_m << lm, idx_mm = idx_m << lm; \
	\
	const sz_t ki = blockIdx + blockIdx_mm * (B_N * 3 - 1) + idx_mm, ko = blockIdx - blockIdx_mm + idx_mm * 4; \
	\
	const sz_t sj = s + idx_m, sji = 2 * s - idx_m - 1;

#define DECLARE_VAR_FORWARD() \
	__global VTYPE * restrict const zi = &z[ki]; \
	__global VTYPE * restrict const zo = &z[ko];

#define DECLARE_VAR_BACKWARD() \
	__global VTYPE * restrict const zi = &z[ko]; \
	__global VTYPE * restrict const zo = &z[ki];

#define FORWARD_I(B_N, CHUNK_N) \
	DECLARE_VAR(B_N, CHUNK_N); \
	DECLARE_VAR_FORWARD(); \
	\
	forward_4i(pq, B_N * CHUNK_N, &Z[i], B_N << lm, zi, w, sj / B_N);

#define FORWARD_I_0(B_N, CHUNK_N) \
	DECLARE_VAR(B_N, CHUNK_N); \
	DECLARE_VAR_FORWARD(); \
	\
	forward_4i_0(pq, lid, B_N * CHUNK_N, &Z[i], B_N << lm, zi);

#define BACKWARD_I(B_N, CHUNK_N) \
	DECLARE_VAR(B_N, CHUNK_N); \
	DECLARE_VAR_BACKWARD(); \
	\
	backward_4i(pq, 1 * CHUNK_N, &Zi[CHUNK_N * 4 * threadIdx], (sz_t)1 << lm, zi, w, sji / 1);

// -----------------

#define B_64	(64 / 4)

#define ATTR_FB64()	__attribute__((reqd_work_group_size(B_64 * CHUNK64, 1, 1)))

#define FORWARD_64() \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	forward_4(pq, 4 * CHUNK64, &Zi[CHUNK64 * k4], w, sj / 4); \
	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK64, &Zi[CHUNK64 * 4 * threadIdx], w, sj / 1);

// __kernel
// ATTR_FB64()
// void forward64(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	__local VTYPE Z[4 * B_64 * CHUNK64];
// 	FORWARD_I(B_64, CHUNK64);
// 	FORWARD_64();
// }

__kernel
ATTR_FB64()
void forward64_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 6; const unsigned int s = 64 / 4;
	__local VTYPE Z[4 * B_64 * CHUNK64];
	FORWARD_I_0(B_64, CHUNK64);
	FORWARD_64();
}

__kernel
ATTR_FB64()
void forward64_11(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = 11 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;
	__local VTYPE Z[4 * B_64 * CHUNK64];
	FORWARD_I(B_64, CHUNK64);
	FORWARD_64();
}

#define BACKWARD_64() \
	__local VTYPE Z[4 * B_64 * CHUNK64]; \
	BACKWARD_I(B_64, CHUNK64); \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	backward_4(pq, 4 * CHUNK64, &Zi[CHUNK64 * k4], w, sji / 4);

// __kernel
// ATTR_FB64()
// void backward64(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	BACKWARD_64();
// 	backward_4o(pq, B_64 << lm, zo, B_64 * CHUNK64, &Z[i], w, sji / B_64);
// }

__kernel
ATTR_FB64()
void backward64_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 6; const unsigned int s = 64 / 4;
	BACKWARD_64();
	backward_4o_0(pq, lid, B_64 << lm, zo, B_64 * CHUNK64, &Z[i]);
}

__kernel
ATTR_FB64()
void backward64_11(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = 11 - LVSIZE; const unsigned int s = N_SZ / (4 * VSIZE) >> lm;
	BACKWARD_64();
	backward_4o(pq, B_64 << lm, zo, B_64 * CHUNK64, &Z[i], w, sji / B_64);
}

// -----------------

#define B_256	(256 / 4)

#define ATTR_FB256()	__attribute__((reqd_work_group_size(B_256 * CHUNK256, 1, 1)))

#define FORWARD_256() \
	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \
	forward_4(pq, 16 * CHUNK256, &Zi[CHUNK256 * k16], w, sj / 16); \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	forward_4(pq, 4 * CHUNK256, &Zi[CHUNK256 * k4], w, sj / 4); \
	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK256, &Zi[CHUNK256 * 4 * threadIdx], w, sj / 1);

// __kernel
// ATTR_FB256()
// void forward256(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	__local VTYPE Z[4 * B_256 * CHUNK256];
// 	FORWARD_I(B_256, CHUNK256);
// 	FORWARD_256();
// }

__kernel
ATTR_FB256()
void forward256_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 8; const unsigned int s = 256 / 4;
	__local VTYPE Z[4 * B_256 * CHUNK256];
	FORWARD_I_0(B_256, CHUNK256);
	FORWARD_256();
}

#define BACKWARD_256() \
	__local VTYPE Z[4 * B_256 * CHUNK256]; \
	BACKWARD_I(B_256, CHUNK256); \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	backward_4(pq, 4 * CHUNK256, &Zi[CHUNK256 * k4], w, sji / 4); \
	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \
	backward_4(pq, 16 * CHUNK256, &Zi[CHUNK256 * k16], w, sji / 16);

// __kernel
// ATTR_FB256()
// void backward256(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	BACKWARD_256();
// 	backward_4o(pq, B_256 << lm, zo, B_256 * CHUNK256, &Z[i], w, sji / B_256);
// }

__kernel
ATTR_FB256()
void backward256_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 8; const unsigned int s = 256 / 4;
	BACKWARD_256();
	backward_4o_0(pq, lid, B_256 << lm, zo, B_256 * CHUNK256, &Z[i]);
}

// -----------------

#define B_1024	(1024 / 4)

#define ATTR_FB1024()	__attribute__((reqd_work_group_size(B_1024 * CHUNK1024, 1, 1)))

#define FORWARD_1024() \
	const sz_t k64 = ((4 * threadIdx) & ~(4 * 64 - 1)) + (threadIdx % 64); \
	forward_4(pq, 64 * CHUNK1024, &Zi[CHUNK1024 * k64], w, sj / 64); \
	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \
	forward_4(pq, 16 * CHUNK1024, &Zi[CHUNK1024 * k16], w, sj / 16); \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	forward_4(pq, 4 * CHUNK1024, &Zi[CHUNK1024 * k4], w, sj / 4); \
	forward_4o(pq, (sz_t)1 << lm, zo, 1 * CHUNK1024, &Zi[CHUNK1024 * 4 * threadIdx], w, sj / 1);

// __kernel
// ATTR_FB1024()
// void forward1024(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	__local VTYPE Z[4 * B_1024 * CHUNK1024];
// 	FORWARD_I(B_1024, CHUNK1024);
// 	FORWARD_1024();
// }

__kernel
ATTR_FB1024()
void forward1024_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 10; const unsigned int s = 1024 / 4;
	__local VTYPE Z[4 * B_1024 * CHUNK1024];
	FORWARD_I_0(B_1024, CHUNK1024);
	FORWARD_1024();
}

#define BACKWARD_1024() \
	__local VTYPE Z[4 * B_1024 * CHUNK1024]; \
	BACKWARD_I(B_1024, CHUNK1024); \
	const sz_t k4 = ((4 * threadIdx) & ~(4 * 4 - 1)) + (threadIdx % 4); \
	backward_4(pq, 4 * CHUNK1024, &Zi[CHUNK1024 * k4], w, sji / 4); \
	const sz_t k16 = ((4 * threadIdx) & ~(4 * 16 - 1)) + (threadIdx % 16); \
	backward_4(pq, 16 * CHUNK1024, &Zi[CHUNK1024 * k16], w, sji / 16); \
	const sz_t k64 = ((4 * threadIdx) & ~(4 * 64 - 1)) + (threadIdx % 64); \
	backward_4(pq, 64 * CHUNK1024, &Zi[CHUNK1024 * k64], w, sji / 64);

// __kernel
// ATTR_FB1024()
// void backward1024(__global VTYPE * restrict const zg, __global const ZP * restrict const wg, const int lm, const unsigned int s)
// {
// 	BACKWARD_1024();
// 	backward_4o(pq, B_1024 << lm, zo, B_1024 * CHUNK1024, &Z[i], w, sji / B_1024);
// }

__kernel
ATTR_FB1024()
void backward1024_0(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	const int lm = LN_SZ - LVSIZE - 10; const unsigned int s = 1024 / 4;
	BACKWARD_1024();
	backward_4o_0(pq, lid, B_1024 << lm, zo, B_1024 * CHUNK1024, &Z[i]);
}

// -----------------

#define L32S	(32 / VSIZE)

#define ATTR_32()	__attribute__((reqd_work_group_size(L32S / 4 * BLK32, 1, 1)))

#define DECLARE_VAR_32() \
	__local VTYPE Z[L32S * BLK32]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L32S / 4 * BLK32), group_id = id / (L32S / 4 * BLK32); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i32 = (local_id & ~(L32S / 4 - 1)) * 4, i8 = local_id % (L32S / 4); \
	const sz_t k32 = group_id * L32S * BLK32 + i32 + i8; \
	\
	__global VTYPE * restrict const zk = &z[k32]; \
	__local VTYPE * const Z32 = &Z[i32]; \
	__local VTYPE * const Zi8 = &Z32[i8]; \
	const sz_t i2 = ((4 * i8) & ~(4 * 2 - 1)) + (i8 % 2); \
	__local VTYPE * const Zi2 = &Z32[i2]; \
	__local VTYPE * const Z4 = &Z32[4 * i8];

__kernel
ATTR_32()
void square32(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_32();

	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	square_2x2(pq, Z4, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	square_8(pq, Z4, w, sj, sji);
#endif
	backward_4o(pq, L32S / 4, zk, L32S / 4, Zi8, w, sji / (L32S / 4));
}

#define L64S	(64 / VSIZE)

#define ATTR_64()	__attribute__((reqd_work_group_size(L64S / 4 * BLK64, 1, 1)))

#define DECLARE_VAR_64() \
	__local VTYPE Z[L64S * BLK64]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L64S / 4 * BLK64), group_id = id / (L64S / 4 * BLK64); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i64 = (local_id & ~(L64S / 4 - 1)) * 4, i16 = local_id % (L64S / 4); \
	const sz_t k64 = group_id * L64S * BLK64 + i64 + i16; \
	\
	__global VTYPE * restrict const zk = &z[k64]; \
	__local VTYPE * const Z64 = &Z[i64]; \
	__local VTYPE * const Zi16 = &Z64[i16]; \
	const sz_t i4 = ((4 * i16) & ~(4 * (L64S / 16) - 1)) + (i16 % (L64S / 16)); \
	__local VTYPE * const Zi4 = &Z64[i4]; \
	__local VTYPE * const Z4 = &Z64[4 * i16];

__kernel
ATTR_64()
void square64(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_64();

	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));
	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));
	square_4(pq, Z4, w, sj, sji);
	backward_4(pq, L64S / 16, Zi4, w, sji / (L64S / 16));
	backward_4o(pq, L64S / 4, zk, L64S / 4, Zi16, w, sji / (L64S / 4));
}

#define L128S	(128 / VSIZE)

#define ATTR_128()	__attribute__((reqd_work_group_size(L128S / 4 * BLK128, 1, 1)))

#define DECLARE_VAR_128() \
	__local VTYPE Z[L128S * BLK128]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L128S / 4 * BLK128), group_id = id / (L128S / 4 * BLK128); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i128 = (local_id & ~(L128S / 4 - 1)) * 4, i32 = local_id % (L128S / 4); \
	const sz_t k128 = group_id * L128S * BLK128 + i128 + i32; \
	\
	__global VTYPE * restrict const zk = &z[k128]; \
	__local VTYPE * const Z128 = &Z[i128]; \
	__local VTYPE * const Zi32 = &Z128[i32]; \
	const sz_t i8 = ((4 * i32) & ~(4 * (L128S / 16) - 1)) + (i32 % (L128S / 16)); \
	__local VTYPE * const Zi8 = &Z128[i8]; \
	const sz_t i2 = ((4 * i32) & ~(4 * 2 - 1)) + (i32 % 2); \
	__local VTYPE * const Zi2 = &Z128[i2]; \
	__local VTYPE * const Z4 = &Z128[4 * i32];

__kernel
ATTR_128()
void square128(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_128();

	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));
	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	square_2x2(pq, Z4, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	square_8(pq, Z4, w, sj, sji);
#endif
	backward_4(pq, L128S / 16, Zi8, w, sji / (L128S / 16));
	backward_4o(pq, L128S / 4, zk, L128S / 4, Zi32, w, sji / (L128S / 4));
}

#define L256S	(256 / VSIZE)

#define ATTR_256()	__attribute__((reqd_work_group_size(L256S / 4 * BLK256, 1, 1)))

#define DECLARE_VAR_256() \
	__local VTYPE Z[L256S * BLK256]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L256S / 4 * BLK256), group_id = id / (L256S / 4 * BLK256); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i256 = (local_id & ~(L256S / 4 - 1)) * 4, i64 = local_id % (L256S / 4); \
	const sz_t k256 = group_id * L256S * BLK256 + i256 + i64; \
	\
	__global VTYPE * restrict const zk = &z[k256]; \
	__local VTYPE * const Z256 = &Z[i256]; \
	__local VTYPE * const Zi64 = &Z256[i64]; \
	const sz_t i16 = ((4 * i64) & ~(4 * (L256S / 16) - 1)) + (i64 % (L256S / 16)); \
	__local VTYPE * const Zi16 = &Z256[i16]; \
	const sz_t i4 = ((4 * i64) & ~(4 * (L256S / 64) - 1)) + (i64 % (L256S / 64)); \
	__local VTYPE * const Zi4 = &Z256[i4]; \
	__local VTYPE * const Z4 = &Z256[4 * i64];

__kernel
ATTR_256()
void square256(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_256();

	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));
	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));
	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));
	square_4(pq, Z4, w, sj, sji);
	backward_4(pq, L256S / 64, Zi4, w, sji / (L256S / 64));
	backward_4(pq, L256S / 16, Zi16, w, sji / (L256S / 16));
	backward_4o(pq, L256S / 4, zk, L256S / 4, Zi64, w, sji / (L256S / 4));
}

#define L512S	(512 / VSIZE)

#define ATTR_512()	__attribute__((reqd_work_group_size(L512S / 4 * BLK512, 1, 1)))

#define DECLARE_VAR_512() \
	__local VTYPE Z[L512S * BLK512]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L512S / 4 * BLK512), group_id = id / (L512S / 4 * BLK512); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i512 = (local_id & ~(L512S / 4 - 1)) * 4, i128 = local_id % (L512S / 4); \
	const sz_t k512 = group_id * L512S * BLK512 + i512 + i128; \
	\
	__global VTYPE * restrict const zk = &z[k512]; \
	__local VTYPE * const Z512 = &Z[i512]; \
	__local VTYPE * const Zi128 = &Z512[i128]; \
	const sz_t i32 = ((4 * i128) & ~(4 * (L512S / 16) - 1)) + (i128 % (L512S / 16)); \
	__local VTYPE * const Zi32 = &Z512[i32]; \
	const sz_t i8 = ((4 * i128) & ~(4 * (L512S / 64) - 1)) + (i128 % (L512S / 64)); \
	__local VTYPE * const Zi8 = &Z512[i8]; \
	const sz_t i2 = ((4 * i128) & ~(4 * 2 - 1)) + (i128 % 2); \
	__local VTYPE * const Zi2 = &Z512[i2]; \
	__local VTYPE * const Z4 = &Z512[4 * i128];

__kernel
ATTR_512()
void square512(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_512();

	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));
	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));
	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	square_2x2(pq, Z4, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	square_8(pq, Z4, w, sj, sji);
#endif
	backward_4(pq, L512S / 64, Zi8, w, sji / (L512S / 64));
	backward_4(pq, L512S / 16, Zi32, w, sji / (L512S / 16));
	backward_4o(pq, L512S / 4, zk, L512S / 4, Zi128, w, sji / (L512S / 4));
}

#define L1024S	(1024 / VSIZE)

#define ATTR_1024()	__attribute__((reqd_work_group_size(L1024S / 4 * BLK1024, 1, 1)))

// if BLK1024 != 1 then const sz_t i1024 = (local_id & ~(L1024S / 4 - 1)) * 4, i256 = local_id % (L1024S / 4);
// if BLK1024 = 1 then const sz_t i1024 = 0, i256 = local_id;
#define DECLARE_VAR_1024() \
	__local VTYPE Z[L1024S * BLK1024]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L1024S / 4 * BLK1024), group_id = id / (L1024S / 4 * BLK1024); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i1024 = 0, i256 = local_id; \
	const sz_t k1024 = group_id * L1024S * BLK1024 + i1024 + i256; \
	\
	__global VTYPE * restrict const zk = &z[k1024]; \
	__local VTYPE * const Z1024 = &Z[i1024]; \
	__local VTYPE * const Zi256 = &Z1024[i256]; \
	const sz_t i64 = ((4 * i256) & ~(4 * (L1024S / 16) - 1)) + (i256 % (L1024S / 16)); \
	__local VTYPE * const Zi64 = &Z1024[i64]; \
	const sz_t i16 = ((4 * i256) & ~(4 * (L1024S / 64) - 1)) + (i256 % (L1024S / 64)); \
	__local VTYPE * const Zi16 = &Z1024[i16]; \
	const sz_t i4 = ((4 * i256) & ~(4 * (L1024S / 256) - 1)) + (i256 % (L1024S / 256)); \
	__local VTYPE * const Zi4 = &Z1024[i4]; \
	__local VTYPE * const Z4 = &Z1024[4 * i256];

__kernel
ATTR_1024()
void square1024(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_1024();

	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));
	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));
	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));
	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));
	square_4(pq, Z4, w, sj, sji);
	backward_4(pq, L1024S / 256, Zi4, w, sji / (L1024S / 256));
	backward_4(pq, L1024S / 64, Zi16, w, sji / (L1024S / 64));
	backward_4(pq, L1024S / 16, Zi64, w, sji / (L1024S / 16));
	backward_4o(pq, L1024S / 4, zk, L1024S / 4, Zi256, w, sji / (L1024S / 4));
}

#define L2048S	(2048 / VSIZE)

#define ATTR_2048()	__attribute__((reqd_work_group_size(L2048S / 4, 1, 1)))

#define DECLARE_VAR_2048() \
	__local VTYPE Z[L2048S]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L2048S / 4), group_id = id / (L2048S / 4); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i512 = local_id, k2048 = group_id * L2048S + i512; \
	\
	__global VTYPE * restrict const zk = &z[k2048]; \
	__local VTYPE * const Zi512 = &Z[i512]; \
	const sz_t i128 = ((4 * i512) & ~(4 * (L2048S / 16) - 1)) + (i512 % (L2048S / 16)); \
	__local VTYPE * const Zi128 = &Z[i128]; \
	const sz_t i32 = ((4 * i512) & ~(4 * (L2048S / 64) - 1)) + (i512 % (L2048S / 64)); \
	__local VTYPE * const Zi32 = &Z[i32]; \
	const sz_t i8 = ((4 * i512) & ~(4 * (L2048S / 256) - 1)) + (i512 % (L2048S / 256)); \
	__local VTYPE * const Zi8 = &Z[i8]; \
	const sz_t i2 = ((4 * i512) & ~(4 * 2 - 1)) + (i512 % 2); \
	__local VTYPE * const Zi2 = &Z[i2]; \
	__local VTYPE * const Z4 = &Z[4 * i512];

__kernel
ATTR_2048()
void square2048(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_2048();

	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));
	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));
	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));
	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	square_2x2(pq, Z4, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	square_8(pq, Z4, w, sj, sji);
#endif
	backward_4(pq, L2048S / 256, Zi8, w, sji / (L2048S / 256));
	backward_4(pq, L2048S / 64, Zi32, w, sji / (L2048S / 64));
	backward_4(pq, L2048S / 16, Zi128, w, sji / (L2048S / 16));
	backward_4o(pq, L2048S / 4, zk, L2048S / 4, Zi512, w, sji / (L2048S / 4));
}

#define L4096S	(4096 / VSIZE)

#define ATTR_4096()	__attribute__((reqd_work_group_size(L4096S / 4, 1, 1)))

#define DECLARE_VAR_4096() \
	__local VTYPE Z[L4096S]; \
	\
	DECLARE_VAR_REG(); \
	const sz_t local_id = id % (L4096S / 4), group_id = id / (L4096S / 4); \
	const sz_t j = id, sj = N_SZ / 4 / VSIZE + j, sji = 2 * (N_SZ / 4 / VSIZE) - j - 1; \
	\
	const sz_t i1024 = local_id, k4096 = group_id * L4096S + i1024; \
	\
	__global VTYPE * restrict const zk = &z[k4096]; \
	__local VTYPE * const Zi1024 = &Z[i1024]; \
	const sz_t i256 = ((4 * i1024) & ~(4 * (L4096S / 16) - 1)) + (i1024 % (L4096S / 16)); \
	__local VTYPE * const Zi256 = &Z[i256]; \
	const sz_t i64 = ((4 * i1024) & ~(4 * (L4096S / 64) - 1)) + (i1024 % (L4096S / 64)); \
	__local VTYPE * const Zi64 = &Z[i64]; \
	const sz_t i16 = ((4 * i1024) & ~(4 * (L4096S / 256) - 1)) + (i1024 % (L4096S / 256)); \
	__local VTYPE * const Zi16 = &Z[i16]; \
	const sz_t i4 = ((4 * i1024) & ~(4 * (L4096S / 1024) - 1)) + (i1024 % (L4096S / 1024)); \
	__local VTYPE * const Zi4 = &Z[i4]; \
	__local VTYPE * const Z4 = &Z[4 * i1024];

__kernel
ATTR_4096()
void square4096(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_4096();

	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));
	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));
	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));
	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));
	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));
	square_4(pq, Z4, w, sj, sji);
	backward_4(pq, L4096S / 1024, Zi4, w, sji / (L4096S / 1024));
	backward_4(pq, L4096S / 256, Zi16, w, sji / (L4096S / 256));
	backward_4(pq, L4096S / 64, Zi64, w, sji / (L4096S / 64));
	backward_4(pq, L4096S / 16, Zi256, w, sji / (L4096S / 16));
	backward_4o(pq, L4096S / 4, zk, L4096S / 4, Zi1024, w, sji / (L4096S / 4));
}

// -----------------

__kernel
ATTR_32()
void mul32(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_32();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k32];

	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	mul_2x2(pq, Z4, 8, zpk, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	mul_8(pq, Z4, L32S / 4, zpk, w, sj, sji);
#endif
	backward_4o(pq, L32S / 4, zk, L32S / 4, Zi8, w, sji / (L32S / 4));
}

__kernel
ATTR_64()
void mul64(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_64();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k64];

	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));
	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));
	mul_4(pq, Z4, L64S / 4, zpk, w, sj, sji);
	backward_4(pq, L64S / 16, Zi4, w, sji / (L64S / 16));
	backward_4o(pq, L64S / 4, zk, L64S / 4, Zi16, w, sji / (L64S / 4));
}

__kernel
ATTR_128()
void mul128(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_128();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k128];

	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));
	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	mul_2x2(pq, Z4, 32, zpk, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	mul_8(pq, Z4, L128S / 4, zpk, w, sj, sji);
#endif
	backward_4(pq, L128S / 16, Zi8, w, sji / (L128S / 16));
	backward_4o(pq, L128S / 4, zk, L128S / 4, Zi32, w, sji / (L128S / 4));
}

__kernel
ATTR_256()
void mul256(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_256();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k256];

	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));
	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));
	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));
	mul_4(pq, Z4, L256S / 4, zpk, w, sj, sji);
	backward_4(pq, L256S / 64, Zi4, w, sji / (L256S / 64));
	backward_4(pq, L256S / 16, Zi16, w, sji / (L256S / 16));
	backward_4o(pq, L256S / 4, zk, L256S / 4, Zi64, w, sji / (L256S / 4));
}

__kernel
ATTR_512()
void mul512(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_512();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k512];

	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));
	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));
	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	mul_2x2(pq, Z4, 128, zpk, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	mul_8(pq, Z4, L512S / 4, zpk, w, sj, sji);
#endif
	backward_4(pq, L512S / 64, Zi8, w, sji / (L512S / 64));
	backward_4(pq, L512S / 16, Zi32, w, sji / (L512S / 16));
	backward_4o(pq, L512S / 4, zk, L512S / 4, Zi128, w, sji / (L512S / 4));
}

__kernel
ATTR_1024()
void mul1024(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_1024();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k1024];

	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));
	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));
	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));
	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));
	mul_4(pq, Z4, L1024S / 4, zpk, w, sj, sji);
	backward_4(pq, L1024S / 256, Zi4, w, sji / (L1024S / 256));
	backward_4(pq, L1024S / 64, Zi16, w, sji / (L1024S / 64));
	backward_4(pq, L1024S / 16, Zi64, w, sji / (L1024S / 16));
	backward_4o(pq, L1024S / 4, zk, L1024S / 4, Zi256, w, sji / (L1024S / 4));
}

__kernel
ATTR_2048()
void mul2048(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_2048();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k2048];

	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));
	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));
	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));
	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	mul_2x2(pq, Z4, 512, zpk, w[sj]);
	backward_4(pq, 2, Zi2, w, sji / 2);
#else
	mul_8(pq, Z4, L2048S / 4, zpk, w, sj, sji);
#endif
	backward_4(pq, L2048S / 256, Zi8, w, sji / (L2048S / 256));
	backward_4(pq, L2048S / 64, Zi32, w, sji / (L2048S / 64));
	backward_4(pq, L2048S / 16, Zi128, w, sji / (L2048S / 16));
	backward_4o(pq, L2048S / 4, zk, L2048S / 4, Zi512, w, sji / (L2048S / 4));
}

__kernel
ATTR_4096()
void mul4096(__global VTYPE * restrict const zg, __global const VTYPE * restrict const zpg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_4096();
	DECLARE_VARP_REG();
	__global const VTYPE * restrict const zpk = &zp[k4096];

	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));
	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));
	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));
	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));
	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));
	mul_4(pq, Z4, L4096S / 4, zpk, w, sj, sji);
	backward_4(pq, L4096S / 1024, Zi4, w, sji / (L4096S / 1024));
	backward_4(pq, L4096S / 256, Zi16, w, sji / (L4096S / 256));
	backward_4(pq, L4096S / 64, Zi64, w, sji / (L4096S / 64));
	backward_4(pq, L4096S / 16, Zi256, w, sji / (L4096S / 16));
	backward_4o(pq, L4096S / 4, zk, L4096S / 4, Zi1024, w, sji / (L4096S / 4));
}

// -----------------

__kernel
ATTR_32()
void fwd32p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_32();

	forward_4i(pq, L32S / 4, Zi8, L32S / 4, zk, w, sj / (L32S / 4));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	write_4(8, zk, Z4);
#else
	fwd8_write(pq, L32S / 4, zk, Z4, w, sj);
#endif
}

__kernel
ATTR_64()
void fwd64p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_64();

	forward_4i(pq, L64S / 4, Zi16, L64S / 4, zk, w, sj / (L64S / 4));
	forward_4(pq, L64S / 16, Zi4, w, sj / (L64S / 16));
	write_4(L64S / 4, zk, Z4);
}

__kernel
ATTR_128()
void fwd128p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_128();

	forward_4i(pq, L128S / 4, Zi32, L128S / 4, zk, w, sj / (L128S / 4));
	forward_4(pq, L128S / 16, Zi8, w, sj / (L128S / 16));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	write_4(32, zk, Z4);
#else
	fwd8_write(pq, L128S / 4, zk, Z4, w, sj);
#endif
}

__kernel
ATTR_256()
void fwd256p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_256();

	forward_4i(pq, L256S / 4, Zi64, L256S / 4, zk, w, sj / (L256S / 4));
	forward_4(pq, L256S / 16, Zi16, w, sj / (L256S / 16));
	forward_4(pq, L256S / 64, Zi4, w, sj / (L256S / 64));
	write_4(L256S / 4, zk, Z4);
}

__kernel
ATTR_512()
void fwd512p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_512();

	forward_4i(pq, L512S / 4, Zi128, L512S / 4, zk, w, sj / (L512S / 4));
	forward_4(pq, L512S / 16, Zi32, w, sj / (L512S / 16));
	forward_4(pq, L512S / 64, Zi8, w, sj / (L512S / 64));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	write_4(128, zk, Z4);
#else
	fwd8_write(pq, L512S / 4, zk, Z4, w, sj);
#endif
}

__kernel
ATTR_1024()
void fwd1024p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_1024();

	forward_4i(pq, L1024S / 4, Zi256, L1024S / 4, zk, w, sj / (L1024S / 4));
	forward_4(pq, L1024S / 16, Zi64, w, sj / (L1024S / 16));
	forward_4(pq, L1024S / 64, Zi16, w, sj / (L1024S / 64));
	forward_4(pq, L1024S / 256, Zi4, w, sj / (L1024S / 256));
	write_4(L1024S / 4, zk, Z4);
}

__kernel
ATTR_2048()
void fwd2048p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_2048();

	forward_4i(pq, L2048S / 4, Zi512, L2048S / 4, zk, w, sj / (L2048S / 4));
	forward_4(pq, L2048S / 16, Zi128, w, sj / (L2048S / 16));
	forward_4(pq, L2048S / 64, Zi32, w, sj / (L2048S / 64));
	forward_4(pq, L2048S / 256, Zi8, w, sj / (L2048S / 256));
#if VSIZE == 1
	forward_4(pq, 2, Zi2, w, sj / 2);
	write_4(512, zk, Z4);
#else
	fwd8_write(pq, L2048S / 4, zk, Z4, w, sj);
#endif
}

__kernel
ATTR_4096()
void fwd4096p(__global VTYPE * restrict const zg, __global const ZP * restrict const wg)
{
	DECLARE_VAR_4096();

	forward_4i(pq, L4096S / 4, Zi1024, L4096S / 4, zk, w, sj / (L4096S / 4));
	forward_4(pq, L4096S / 16, Zi256, w, sj / (L4096S / 16));
	forward_4(pq, L4096S / 64, Zi64, w, sj / (L4096S / 64));
	forward_4(pq, L4096S / 256, Zi16, w, sj / (L4096S / 256));
	forward_4(pq, L4096S / 1024, Zi4, w, sj / (L4096S / 1024));
	write_4(L4096S / 4, zk, Z4);
}

#endif	// SHORT_FUNC
