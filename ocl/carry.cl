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
typedef uint4	ZP4;
#define N_SZ			65536u
#define N_LENGTH		655440u
#define PRM_COUNT		3
#define CARRY_LENGTH	4u
#define CARRY_WG_SZ		256u
typedef struct { ZP r[PRM_COUNT]; } RNS_K;
typedef long big_type;
typedef int pck_type;
big_type big_zero() { return (big_type)(0); }
big_type big_add(const big_type x, const big_type y) { return (big_type)(0); }
big_type big_neg(const big_type x) { return (big_type)(0); }
big_type big_mul_u32(const big_type x, const uint_32 y) { return (big_type)(0); }
big_type big_add_pck(const big_type x, const pck_type y) { return (big_type)(0); }
big_type getK_i(const RNS_K r) { return (big_type)(0); }
pck_type extract_shift(big_type * const f, __global const uint_32 * restrict const bdiv) { return (pck_type)(0); }
RNS_K encode(const pck_type t) { RNS_K r; return r; }
RNS_K extract_encode(big_type * const f, __global const uint_32 * restrict const bdiv) { RNS_K r; return r; }
RNS_K extract_encode_last(const big_type f) { RNS_K r; return r; }
void loadRNS_K_pck4(pck_type r[4], __global const ZP * restrict const x) {}
void copy_pck_to_RNS_K4(RNS_K y[4], const pck_type * const r) {}
#endif

INLINE void loadRNS_K4(RNS_K r[4], __global const ZP * restrict const x)
{
	__global const ZP4 * const x4 = (__global const ZP4 *)x;
	for (sz_t k = 0; k < PRM_COUNT; ++k)
	{
		const ZP4 t = x4[k * N_LENGTH / 4];
		r[0].r[k] = t.s0; r[1].r[k] = t.s1; r[2].r[k] = t.s2; r[3].r[k] = t.s3;
	}
}

INLINE void storeRNS_K4(__global ZP * restrict const x, const RNS_K r[4])
{
	__global ZP4 * const x4 = (__global ZP4 *)x;
	for (sz_t k = 0; k < PRM_COUNT; ++k)
	{
		ZP4 t; t.s0 = r[0].r[k]; t.s1 = r[1].r[k]; t.s2 = r[2].r[k]; t.s3 = r[3].r[k];
		x4[k * N_LENGTH / 4] = t;
	}
}

INLINE void carry_1(__global const ZP * restrict const z, __local big_type * const cl, pck_type * const r,
	__global const uint_32 * restrict const bdiv, const sz_t lid, const bool dup, const uint_32 a)
{
	// assert CARRY_LENGTH = 4
	RNS_K y[4]; loadRNS_K4(y, z);

	big_type f = big_zero();
	for (sz_t j = 0; j < CARRY_LENGTH; ++j)
	{
		big_type l = getK_i(y[j]);
		if (dup) l = big_add(l, l);
		if (a != 1) l = big_mul_u32(l, a);
		f = big_add(f, l);
		r[j] = extract_shift(&f, bdiv);
	}

	cl[lid] = f;
}

INLINE void carry_2(__global ZP * restrict const z, const __local big_type * const cl, const pck_type * const r,
	__global const uint_32 * restrict const bdiv, const sz_t lid)
{
	// assert CARRY_LENGTH = 4
	RNS_K y[4];

	big_type f = (lid != 0) ? cl[lid - 1] : big_zero();
	for (size_t j = 0; j < 2; ++j)
	{
		// j = 0: |f| < 2 * N * (B - 1) + (B - 1) < B^2, j = 1: |f| < B + (B - 1), j = 2: |f| <= 1
		f = big_add_pck(f, r[j]);
		y[j] = extract_encode(&f, bdiv);
	}

	f = big_add_pck(f, r[2]);
	y[2] = extract_encode_last(f);

	for (size_t j = 3; j < CARRY_LENGTH; ++j) y[j] = encode(r[j]);

	if (lid == 0) copy_pck_to_RNS_K4(y, r);

	storeRNS_K4(z, y);
}

// size of cl is CARRY_WG_SZ * PRM_COUNT * 4 bytes. TODO: max size is LN + LBASE
#define DECLARE_VAR_CARRY() \
	const sz_t id = (sz_t)get_global_id(0), lid = id % CARRY_WG_SZ; \
	__global ZP * restrict const z = &zg[CARRY_LENGTH * id]; \
	__local big_type cl[CARRY_WG_SZ]; \
	pck_type r[CARRY_LENGTH];

__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))
void carry(__global ZP * restrict const zg, __global big_type * restrict const carry,
	__global const uint_32 * restrict const bdiv)
{
	DECLARE_VAR_CARRY();

	carry_1(z, cl, r, bdiv, lid, false, 1);

	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];

	barrier(CLK_LOCAL_MEM_FENCE);

	carry_2(z, cl, r, bdiv, lid);
}

__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))
void carry_dup(__global ZP * restrict const zg, __global big_type * restrict const carry,
	__global const uint_32 * restrict const bdiv)
{
	DECLARE_VAR_CARRY();

	carry_1(z, cl, r, bdiv, lid, true, 1);

	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];

	barrier(CLK_LOCAL_MEM_FENCE);

	carry_2(z, cl, r, bdiv, lid);
}

__kernel
void carry_complete(__global ZP * restrict const zg, __global const big_type * restrict const carry,
	__global const uint_32 * restrict const bdiv)
{
	const sz_t id = (sz_t)get_global_id(0);
	__global ZP * restrict const z = &zg[CARRY_LENGTH * CARRY_WG_SZ * id];

	// assert CARRY_LENGTH = 4
	pck_type r[4]; loadRNS_K_pck4(r, z);
	RNS_K y[4];

	big_type f = carry[((id == 0) ? (N_SZ / CARRY_LENGTH / CARRY_WG_SZ) : id) - 1];
	if (id == 0) f = big_neg(f);
	for (sz_t j = 0; j < 2; ++j)
	{
		f = big_add_pck(f, r[j]);
		y[j] = extract_encode(&f, bdiv);
	}

	f = big_add_pck(f, r[2]);
	y[2] = extract_encode_last(f);

	for (size_t j = 3; j < CARRY_LENGTH; ++j) y[j] = encode(r[j]);

	storeRNS_K4(z, y);
}

__kernel __attribute__((reqd_work_group_size(CARRY_WG_SZ, 1, 1)))
void mul_scalar(__global ZP * restrict const zg, __global big_type * restrict const carry,
	__global const uint_32 * restrict const bdiv, const uint_32 a)
{
	DECLARE_VAR_CARRY();

	carry_1(z, cl, r, bdiv, lid, false, a);

	if (lid == CARRY_WG_SZ - 1) carry[id / CARRY_WG_SZ] = cl[lid];

	barrier(CLK_LOCAL_MEM_FENCE);

	carry_2(z, cl, r, bdiv, lid);
}

// --- misc ---

__kernel
void set(__global ZP4 * restrict const zg, const uint_32 a)
{
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);
	__global ZP4 * restrict const z = &zg[(0 * PRM_COUNT + lid) * N_LENGTH / 4];

	const uint_32 u = (id == 0) ? a : 0;
	z[id] = (ZP4)(u, 0, 0, 0);
}

__kernel
void copy(__global ZP4 * restrict const zg, const uint_32 reg_y, const uint_32 reg_x)
{
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);
	__global ZP4 * restrict const zy = &zg[(reg_y * PRM_COUNT + lid) * N_LENGTH / 4];
	__global const ZP4 * restrict const zx = &zg[(reg_x * PRM_COUNT + lid) * N_LENGTH / 4];

	zy[id] = zx[id];
}

__kernel
void copyp(__global const ZP4 * restrict const zg, __global ZP4 * restrict const zpg, const uint_32 reg)
{
	const sz_t gid = (sz_t)get_global_id(0), lid = gid / (N_SZ / 4), id = gid % (N_SZ / 4);
	__global const ZP4 * restrict const z = &zg[(reg * PRM_COUNT + lid) * N_LENGTH / 4];
	__global ZP4 * restrict const zp = &zpg[lid * N_LENGTH / 4];

	zp[id] = z[id];
}

// __kernel
// void latency(__global ZP * restrict const z)
// {
// 	const sz_t id = (sz_t)get_global_id(0);

// 	uint t[4]; const sz_t size = 4;
// 	for (sz_t j = 0; j < size; ++j) t[j] = z[id + j];
// 	const ZP c = z[id + size + 1];
// 	for (uint i = 0; i < (1u << 28) / size; ++i)
// 	{
// 		for (sz_t j = 0; j < size; ++j) t[j] = t[j] * t[j] + c;
// 	}
// 	for (sz_t j = 0; j < size; ++j) z[id + j] = t[j];
// }
