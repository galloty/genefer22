/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

#include "engine.h"
#include "transform.h"

#include "ocl/mod_arith.h"
#include "ocl/ntt.h"
#include "ocl/rns_k.h"
#include "ocl/rns2.h"
#include "ocl/rns3_1.h"
#include "ocl/kernel.h"
#include "ocl/carry.h"

#define finline	__attribute__((always_inline))

// p * q = 1 (mod 2^32) (Newton's method)
static constexpr uint_32 _invert(const uint_32 p)
{
	uint_32 q = 1, prev = 0;
	while (q != prev) { prev = q; q *= 2 - p * q; }
	return q;
}

// 2^32 mod p = Montgomery form of 1
static constexpr uint_32 _one(const uint_32 p) { return (uint_32)(((uint_64)(1) << 32) % p); }

// (2^32)^2 mod p
static constexpr uint_32 _rsq(const uint_32 one, const uint_32 p) { return (uint_32)((one * (uint_64)(one)) % p); }

static constexpr size_t _bitrev(const size_t i, const size_t n)
{
	size_t r = 0;
	for (size_t k = n, j = i; k > 1; k /= 2, j /= 2) r = (2 * r) | (j % 2);
	return r;
}

// The prime finite field Z/PZ
class Mod
{
public:
	finline static uint_32 _add(const uint_32 lhs, const uint_32 rhs, const uint_32 p) { return lhs + rhs - ((lhs >= p - rhs) ? p : 0); }
	finline static uint_32 _sub(const uint_32 lhs, const uint_32 rhs, const uint_32 p) { return lhs - rhs + ((lhs < rhs) ? p : 0); }

	// Montgomery multiplication
	finline static uint_32 _mul(const uint_32 lhs, const uint_32 rhs, const uint_32 p, const uint_32 q)
	{
		const uint_64 t = lhs * (uint_64)(rhs);
		const uint_32 lo = (uint_32)(t), hi = (uint_32)(t >> 32);
		return _sub(hi, mul_hi(lo * q, p), p);
	}

	static ZP _pow(const ZP & lhs, const uint_32 e, const size_t k)
	{
		if (e == 0) return ZP(one[k]);
		const uint_32 p = P[k], q = Q[k];
		uint_32 r = one[k], y = lhs;
		for (uint_32 i = e; i > 1; i /= 2)
		{
			if (i % 2 != 0) r = _mul(r, y, p, q);
			y = _mul(y, y, p, q);
		}
		r = _mul(r, y, p, q);
		return ZP(r);
	}

	static ZP _primroot_n(const uint32_t n, const size_t k) { return ZP(_pow(toMonty(primroot[k], k), (P[k] - 1) / n, k)); }

public:
	static const size_t PSIZE = 14;
	static constexpr uint_32 P[PSIZE] = { // 2^32 > P0 > P1 > ... > P13 > 2^31
		(125u << 25) + 1, (243u << 24) + 1, (235u << 24) + 1, (29u << 27) + 1,
		(13u << 28) + 1, (193u << 24) + 1, (3u << 30) + 1, (43u << 26) + 1,
		(171u << 24) + 1, (81u << 25) + 1, (157u << 24) + 1, (151u << 24) + 1, 
		(37u << 26) + 1, (17u << 27) + 1 };
	static constexpr uint_32 Q[PSIZE] = {
		_invert(P[0]), _invert(P[1]), _invert(P[2]), _invert(P[3]),
		_invert(P[4]), _invert(P[5]), _invert(P[6]), _invert(P[7]),
		_invert(P[8]), _invert(P[9]), _invert(P[10]), _invert(P[11]),
		_invert(P[12]), _invert(P[13]) };
	static constexpr uint_32 primroot[PSIZE] = { 3, 7, 3, 3, 3, 3, 5, 3, 35, 5, 3, 3, 3, 3 };
	static constexpr uint_32 one[PSIZE] = {
		_one(P[0]), _one(P[1]), _one(P[2]), _one(P[3]),
		_one(P[4]), _one(P[5]), _one(P[6]), _one(P[7]),
		_one(P[8]), _one(P[9]), _one(P[10]), _one(P[11]),
		_one(P[12]), _one(P[13]) };
	static constexpr uint_32 rsq[PSIZE] = {
		_rsq(one[0], P[0]), _rsq(one[1], P[1]), _rsq(one[2], P[2]), _rsq(one[3], P[3]),
		_rsq(one[4], P[4]), _rsq(one[5], P[5]), _rsq(one[6], P[6]), _rsq(one[7], P[7]),
		_rsq(one[8], P[8]), _rsq(one[9], P[9]), _rsq(one[10], P[10]), _rsq(one[11], P[11]),
		_rsq(one[12], P[12]), _rsq(one[13], P[13]) };

	static int_32 get_i32(const ZP & u, const size_t k) { return int_32(u - ((u >= P[k] / 2) ? P[k] : 0)); }
	static ZP set_i32(const int_32 & i, const size_t k) { return ZP(i) + ZP((i < 0) ? P[k] : 0); }

	static ZP add(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_add(lhs, rhs, P[k])); }
	static ZP sub(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_sub(lhs, rhs, P[k])); }
	static ZP mul(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_mul(lhs, rhs, P[k], Q[k])); }

	static ZP submul(const ZP & lhs, const ZP & rhs, const ZP & m, const size_t k) { return ZP(mul(sub(lhs, rhs, k), m, k)); }

	// Conversion into / out of Montgomery form
	static ZP toMonty(const ZP & lhs, const size_t k) { return ZP(mul(lhs, rsq[k], k)); }
	// static ZP fromMonty(const ZP & lhs, const size_t k) { return ZP(mul(lhs, 1, k)); }

	static ZP invert(const ZP & lhs, const size_t k) { return _pow(lhs, P[k] - 2, k); }
	static ZP norm(const int ln, const size_t k) { return ZP(P[k] - ((P[k] - 1) >> ln)); }

	static ZP sqrtn(const uint32_t n, const size_t k) { return _pow(toMonty(primroot[k], k), (P[k] - 1) / n, k); }

	static void set_roots(ZP * const w, const int ln, const size_t k)
	{
		const size_t n = size_t(1) << ln;

		ZP sr_2s = _primroot_n(uint32_t(n), k);
		// w[n / 2] - w[n - 1] is free
		for (size_t s = n / 4; s >= 1; s /= 2)
		{
			ZP sr_s = mul(sr_2s, sr_2s, k);

			ZP t_j = sr_2s;
			for (size_t j = 0; j < s; ++j)
			{
				w[s + _bitrev(j, s)] = t_j;
				t_j = mul(t_j, sr_s, k);
			}

			sr_2s = sr_s;
		}
	}
};

template<size_t SIZE>
class RNS
{
protected:
	ZP _r[SIZE];

	RNS & _add(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::add(_r[k], rhs._r[k], k); return *this; }
	RNS & _sub(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::sub(_r[k], rhs._r[k], k); return *this; }
	RNS & _mul(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::mul(_r[k], rhs._r[k], k); return *this; }

	RNS & _toMonty() { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::toMonty(_r[k], k); return *this; }

public:
	RNS() {}
	explicit RNS(const uint_32 n) { for (size_t k = 0; k < SIZE; ++k) _r[k] = ZP(n); }
	explicit RNS(const uint_32 * const n) { for (size_t k = 0; k < SIZE; ++k) _r[k] = ZP(n[k]); }

	const ZP & get_r(const size_t k) const { return _r[k]; }

	RNS & set_i(const int_32 i) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::set_i32(i, k); return *this; }
};

class RNS1 : public RNS<1>
{
public:
	typedef int_32 big_type;

private:
	// Chinese remainder theorem
	finline int_32 garner1() const { return Mod::get_i32(_r[0], 0); }

public:
	explicit RNS1(const ZP n) : RNS(n) {}
	explicit RNS1(const ZP * const n) : RNS(n) {}

	big_type getS_i() const { return garner1(); }
};

class RNS2 : public RNS<2>
{
public:
	typedef int_64 big_type;

private:
	// Chinese remainder theorem
	finline int_64 garner2() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1];
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);	// P2 < P1

		// convert to mixed-radix representation
		const uint_32 u1 = _r[1];
		const uint_32 u0 = Mod::submul(_r[0], u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		return (int_64)(P1) * i0 + u1;
	}

public:
	explicit RNS2() {}
	explicit RNS2(const ZP n) : RNS(n) {}
	explicit RNS2(const ZP * const n) : RNS(n) {}

	big_type getS_i() const { return garner2(); }
};

class RNS4 : public RNS<4>
{
public:
	typedef int_128 big_type;

private:
	finline int_128 garner4() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1], P2 = Mod::P[2], P3 = Mod::P[3];
		static const uint_64 P23 = P2 * (uint_64)(P3);
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);
		static const ZP INVP2_P0 = Mod::invert(Mod::toMonty(P2, 0), 0);
		static const ZP INVP3_P0 = Mod::invert(Mod::toMonty(P3, 0), 0);
		static const ZP INVP2_P1 = Mod::invert(Mod::toMonty(P2, 1), 1);
		static const ZP INVP3_P1 = Mod::invert(Mod::toMonty(P3, 1), 1);
		static const ZP INVP3_P2 = Mod::invert(Mod::toMonty(P3, 2), 2);

		// convert to mixed-radix representation, we must have P3 < P2 < P1 < P0
		const uint_32 u3 = _r[3];
		const uint_32 u2 = Mod::submul(_r[2], u3, INVP3_P2, 2);
		const uint_32 u1 = Mod::submul(Mod::submul(_r[1], u3, INVP3_P1, 1), u2, INVP2_P1, 1);
		const uint_32 u0 = Mod::submul(Mod::submul(Mod::submul(_r[0], u3, INVP3_P0, 0), u2, INVP2_P0, 0), u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		const int_64 i01 = (int_64)(P1) * i0 + u1;
		const uint_64 u23 = (uint_64)(P3) * u2 + u3;
		return int_128::mad(P23, i01, u23);
	}

public:
	RNS4() {}
	explicit RNS4(const uint_32 n) : RNS(n) {}
	explicit RNS4(const uint_32 * const n) : RNS(n) {}

	RNS4 toMonty() const { RNS4 r = *this; r._toMonty(); return r; }
	void encode(const int32_t rhs, const RNS4 & base) { _mul(base); RNS4 t; t.set_i(rhs); _add(t); }

	big_type getS_i() const { return garner4(); }
};

class RNS8 : public RNS<8>
{
public:
	typedef int_256 big_type;

private:
	finline big_type garner8() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1], P2 = Mod::P[2], P3 = Mod::P[3], P4 = Mod::P[4], P5 = Mod::P[5], P6 = Mod::P[6], P7 = Mod::P[7];
		static const uint_64 P23 = P2 * (uint_64)(P3), P45 = P4 * (uint_64)(P5), P67 = P6 * (uint_64)(P7);
		static const uint_128 P4567 = uint_128::mul(P45, P67);
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);
		static const ZP INVP2_P0 = Mod::invert(Mod::toMonty(P2, 0), 0);
		static const ZP INVP3_P0 = Mod::invert(Mod::toMonty(P3, 0), 0);
		static const ZP INVP4_P0 = Mod::invert(Mod::toMonty(P4, 0), 0);
		static const ZP INVP5_P0 = Mod::invert(Mod::toMonty(P5, 0), 0);
		static const ZP INVP6_P0 = Mod::invert(Mod::toMonty(P6, 0), 0);
		static const ZP INVP7_P0 = Mod::invert(Mod::toMonty(P7, 0), 0);
		static const ZP INVP2_P1 = Mod::invert(Mod::toMonty(P2, 1), 1);
		static const ZP INVP3_P1 = Mod::invert(Mod::toMonty(P3, 1), 1);
		static const ZP INVP4_P1 = Mod::invert(Mod::toMonty(P4, 1), 1);
		static const ZP INVP5_P1 = Mod::invert(Mod::toMonty(P5, 1), 1);
		static const ZP INVP6_P1 = Mod::invert(Mod::toMonty(P6, 1), 1);
		static const ZP INVP7_P1 = Mod::invert(Mod::toMonty(P7, 1), 1);
		static const ZP INVP3_P2 = Mod::invert(Mod::toMonty(P3, 2), 2);
		static const ZP INVP4_P2 = Mod::invert(Mod::toMonty(P4, 2), 2);
		static const ZP INVP5_P2 = Mod::invert(Mod::toMonty(P5, 2), 2);
		static const ZP INVP6_P2 = Mod::invert(Mod::toMonty(P6, 2), 2);
		static const ZP INVP7_P2 = Mod::invert(Mod::toMonty(P7, 2), 2);
		static const ZP INVP4_P3 = Mod::invert(Mod::toMonty(P4, 3), 3);
		static const ZP INVP5_P3 = Mod::invert(Mod::toMonty(P5, 3), 3);
		static const ZP INVP6_P3 = Mod::invert(Mod::toMonty(P6, 3), 3);
		static const ZP INVP7_P3 = Mod::invert(Mod::toMonty(P7, 3), 3);
		static const ZP INVP5_P4 = Mod::invert(Mod::toMonty(P5, 4), 4);
		static const ZP INVP6_P4 = Mod::invert(Mod::toMonty(P6, 4), 4);
		static const ZP INVP7_P4 = Mod::invert(Mod::toMonty(P7, 4), 4);
		static const ZP INVP6_P5 = Mod::invert(Mod::toMonty(P6, 5), 5);
		static const ZP INVP7_P5 = Mod::invert(Mod::toMonty(P7, 5), 5);
		static const ZP INVP7_P6 = Mod::invert(Mod::toMonty(P7, 6), 6);

		// convert to mixed-radix representation, we must have P7 < P6 < P5 < P4 < P3 < P2 < P1 < P0
		const uint_32 u7 = _r[7];
		const ZP u6 = Mod::submul(_r[6], u7, INVP7_P6, 6);
		const ZP u5 = Mod::submul(Mod::submul(_r[5], u7, INVP7_P5, 5), u6, INVP6_P5, 5);
		const ZP u4 = Mod::submul(Mod::submul(Mod::submul(_r[4], u7, INVP7_P4, 4), u6, INVP6_P4, 4), u5, INVP5_P4, 4);
		const ZP u3 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[3], u7, INVP7_P3, 3), u6, INVP6_P3, 3), u5, INVP5_P3, 3), u4, INVP4_P3, 3);
		const ZP u2 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[2], u7, INVP7_P2, 2), u6, INVP6_P2, 2), u5, INVP5_P2, 2), u4, INVP4_P2, 2), u3, INVP3_P2, 2);
		const ZP u1 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[1], u7, INVP7_P1, 1), u6, INVP6_P1, 1), u5, INVP5_P1, 1), u4, INVP4_P1, 1), u3, INVP3_P1, 1), u2, INVP2_P1, 1);
		const ZP u0 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[0], u7, INVP7_P0, 0), u6, INVP6_P0, 0), u5, INVP5_P0, 0), u4, INVP4_P0, 0), u3, INVP3_P0, 0), u2, INVP2_P0, 0), u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		const int_64 i01 = (int_64)(P1) * i0 + u1;
		const uint_64 u23 = (uint_64)(P3) * u2 + u3, u45 = (uint_64)(P5) * u4 + u5, u67 = (uint_64)(P7) * u6 + u7;
		const int_128 i0123 = int_128::mad(P23, i01, u23);
		const uint_128 u4567 = uint_128::mad(P67, u45, u67);
		return int_256::mad(P4567, i0123, u4567);
	}

public:
	RNS8() {}
	explicit RNS8(const uint_32 n) : RNS(n) {}
	explicit RNS8(const uint_32 * const n) : RNS(n) {}

	RNS8 toMonty() const { RNS8 r = *this; r._toMonty(); return r; }
	void encode(const int32_t rhs, const RNS8 & base) { _mul(base); RNS8 t; t.set_i(rhs); _add(t); }

	big_type getS_i() const { return garner8(); }
};

#define CLASS_RNS(K) \
class RNS##K : public RNS<K> \
{ \
public: \
	RNS##K() {} \
	explicit RNS##K(const uint_32 n) : RNS(n) {} \
 \
	RNS##K toMonty() const { RNS##K r = *this; r._toMonty(); return r; } \
	void encode(const int32_t rhs, const RNS##K & base) { _mul(base); RNS##K t; t.set_i(rhs); _add(t); } \
};

CLASS_RNS(3);
CLASS_RNS(5);
CLASS_RNS(6);
CLASS_RNS(7);

#define ENCODE_BUF(K) \
const RNS##K rbase = RNS##K(base).toMonty(); \
for (size_t i = 0; i < n; ++i) \
{ \
	size_t l = pck_factor - 1; \
	RNS##K r; r.set_i(zi[pck_factor * i + l]); while (l > 0) {--l; r.encode(zi[pck_factor * i + l], rbase); } \
	for (size_t k = 0; k < K; ++k) buf[k * length + i] = r.get_r(k); \
}


template<int LN>
class transformGPU : public transform
{
private:
	const size_t _prm_count, _pck_factor, _reg_count;
	const uint32_t _base;
	ZP * const _buf = nullptr;
	engine<LN> * _p_engine = nullptr;

private:
	// Niels Moller and Torbjorn Granlund, Improved division by invariant integers, Algorithm 4
	static void set_base_divisors(uint_32 * const bdiv, const uint32_t base, const bool divrem96)
	{
		const int base_shl_32 = __builtin_clz(base);
		const uint32_t base_32 = base << base_shl_32;	// 2^32/2 <= base_32 < 2^32
		// base_inv_32 = ((2^32)^2 - 1) / base_32 − (2^32)
		const uint32_t base_inv_32 = uint32_t((uint32_t(-1) | (uint64_t(~base_32) << 32)) / base_32);

		bdiv[0] = uint_32(base_shl_32); bdiv[1] = uint_32(base_32); bdiv[2] = uint_32(base_inv_32);

		const uint64_t base2 = base * uint64_t(base);
		const int base2_shl_64 = __builtin_clzll(base2);
		const uint64_t base2_64 = base2 << base2_shl_64;	// 2^64/2 <= base2_64 < 2^64
		// base2_inv_64 = ((2^64)^2 - 1) / base2_64 − (2^64)
		const uint64_t base2_inv_64 = uint64_t((uint64_t(-1) | (__uint128_t(~base2_64) << 64)) / base2_64);

		bdiv[3] = uint_32(base2_shl_64);
		bdiv[4] = uint_32(base2_64); bdiv[5] = uint_32(base2_64 >> 32);
		bdiv[6] = uint_32(base2_inv_64); bdiv[7] = uint_32(base2_inv_64 >> 32);

		if (divrem96)
		{
			const __uint128_t base4 = base2 * __uint128_t(base2);	// 95-bit
			const uint64_t base4_h = uint64_t(base4 >> 64);
			const int base4_shl_96 = __builtin_clz(uint32_t(base4_h));
			const __uint128_t base4_96 = base4 << base4_shl_96;	// 2^96/2 <= base4_96 < 2^96

			// base4_inv_96 = ((2^96)^2 - 1) / base4_96 − (2^96)
			mpz_t beta, ds, v; mpz_inits(beta, ds, v, nullptr);
			mpz_set_ui(beta, 1); mpz_mul_2exp(beta, beta, 96);
			mpz_set_ui(ds, uint_32(base4_96 >> 64));
			mpz_mul_2exp(ds, ds, 32); mpz_add_ui(ds, ds, uint_32(base4_96 >> 32));
			mpz_mul_2exp(ds, ds, 32); mpz_add_ui(ds, ds, uint_32(base4_96));
			mpz_set(v, beta); mpz_mul(v, v, v); mpz_sub_ui(v, v, 1); mpz_fdiv_q(v, v, ds); mpz_sub(v, v, beta);

			bdiv[8] = uint_32(base4_shl_96);
			bdiv[9] = uint_32(base4_96); bdiv[10] = uint_32(base4_96 >> 32); bdiv[11] = uint_32(base4_96 >> 64);
			bdiv[12] = uint_32(mpz_get_ui(v));
			mpz_div_2exp(v, v, 32); bdiv[13] = uint_32(mpz_get_ui(v));
			mpz_div_2exp(v, v, 32); bdiv[14] = uint_32(mpz_get_ui(v));

			mpz_clears(beta, ds, v, nullptr);
		}

		const int b_s_32 = int(31 - __builtin_clz(base) - 1);
		const uint_32 b_inv_32 = uint_32((uint_64(1) << (b_s_32 + 32)) / base);
		bdiv[16] = uint_32(base); bdiv[17] = uint_32(b_s_32); bdiv[18] = b_inv_32;
	}

public:
	transformGPU(const uint32_t b, const uint32_t ln, const size_t prm_count, const size_t pck_factor,
				 const bool isBoinc, const size_t device, const size_t num_regs,
				 const cl_platform_id boinc_platform_id, const cl_device_id boinc_device_id, const bool verbose)
		: transform(size_t(1) << ln, ln, b, EKind::NTTpck), _prm_count(prm_count), _pck_factor(pck_factor), _reg_count(num_regs),
		_base(b), _buf(new ZP[(prm_count << LN) + prm_count * ZOFFSET])
	{
		const size_t n = size_t(1) << LN;
		const size_t reg_count = _reg_count;

		const bool is_boinc_platform = isBoinc && (boinc_device_id != 0) && (boinc_platform_id != 0);
		const platform eng_platform = is_boinc_platform ? platform(boinc_platform_id, boinc_device_id) : platform();

		_p_engine = new engine<LN>(eng_platform, is_boinc_platform ? 0 : device, prm_count, pck_factor, b, verbose);

		std::ostringstream src;

		src << "#define LN_SZ\t" << LN << std::endl;
		src << "#define N_SZ\t" << n << "u" << std::endl;
		src << "#define N_LENGTH\t" << n + ZOFFSET << "u" << std::endl;
		src << "#define VSIZE\t" << VSIZE << std::endl;
		src << "#define LVSIZE\t" << LVSIZE << std::endl;
		src << "#define PRM_COUNT\t" << prm_count << std::endl;
		src << "#define PCK_FACTOR\t" << pck_factor << std::endl;

		for (size_t k = 0; k < prm_count; ++k)
		{
			src << "#define P" << k << "\t" << Mod::P[k] << "u" << std::endl;
			src << "#define Q" << k << "\t" << Mod::Q[k] << "u" << std::endl;
		}

		src << "__constant uint2 c_pq[" << prm_count << "] = { (uint2)(P0, Q0)";
		for (size_t k = 1; k < prm_count; ++k) src << ", (uint2)(P" << k << ", Q" << k << ")";
		src << " };" << std::endl;

		src << "__constant uint c_im[" << prm_count << "] = { " << Mod::sqrtn(4, 0);
		for (size_t k = 1; k < prm_count; ++k) src << "u, " << Mod::sqrtn(4, k);
		src << "u };" << std::endl;

		// Convert into Montgomery form and forward4_0 step
		src << "__constant uint4 c_rsq[" << prm_count << "] = { ";
		const ZP rsq_0 = Mod::rsq[0], sqrti_0 = Mod::sqrtn(8, 0), i_0 = Mod::mul(sqrti_0, sqrti_0, 0), isqrti_0 = Mod::mul(i_0, sqrti_0, 0);
		src << "(uint4)(" << rsq_0 << "u, " << Mod::mul(rsq_0, i_0, 0) << "u, " << Mod::mul(rsq_0, sqrti_0, 0) << "u, " << Mod::mul(rsq_0, isqrti_0, 0) << "u)";
		for (size_t k = 1; k < prm_count; ++k)
		{
			const ZP rsq_k = Mod::rsq[k], sqrti_k = Mod::sqrtn(8, k), i_k = Mod::mul(sqrti_k, sqrti_k, k), isqrti_k = Mod::mul(i_k, sqrti_k, k);
			src << ", (uint4)(" << rsq_k << "u, " << Mod::mul(rsq_k, i_k, k) << "u, " << Mod::mul(rsq_k, sqrti_k, k) << "u, " << Mod::mul(rsq_k, isqrti_k, k) << "u)";
		}
		src << " };" << std::endl;

		const int lnorm = ((VSIZE == 1) && (LN % 2 == 1)) ? LN - 1 : LN - 2;
		// Not converted into Montgomery form such that output is converted out of MF
		src << "__constant uint4 c_norm[" << prm_count << "] = { ";
		const ZP norm_0 = Mod::norm(lnorm, 0);
		src << "(uint4)(" << norm_0 << "u, " << Mod::mul(norm_0, isqrti_0, 0) << "u, " << Mod::mul(norm_0, i_0, 0) << "u, " << Mod::mul(norm_0, sqrti_0, 0) << "u)";
		for (size_t k = 1; k < prm_count; ++k)
		{
			const ZP norm_k = Mod::norm(lnorm, k), sqrti_k = Mod::sqrtn(8, k), i_k = Mod::mul(sqrti_k, sqrti_k, k), isqrti_k = Mod::mul(i_k, sqrti_k, k);
			src << ", (uint4)(" << norm_k << "u, " << Mod::mul(norm_k, isqrti_k, k) << "u, " << Mod::mul(norm_k, i_k, k) << "u, " << Mod::mul(norm_k, sqrti_k, k) << "u)";
		}
		src << " };" << std::endl;

		const ZP two31 = 1u << 31;
		const ZP two31_0 = Mod::toMonty(two31, 0);
		src << "__constant uint2 c_two31[" << prm_count << "] = { (uint2)(" << two31_0 << "u, " << two31_0 * Mod::Q[0] << "u)";
		for (size_t k = 1; k < prm_count; ++k)
		{
			const ZP two31_k = Mod::toMonty(two31, k);
			src << ", (uint2)(" << two31_k << "u, " << two31_k * Mod::Q[k] << "u)";
		}
		src << " };" << std::endl;

		for (size_t i = 1; i < prm_count; ++i)
		{
			for (size_t j = 0; j < i; ++j)
			{
				src << "#define INVP" << i << "_P" << j << "\t" << Mod::invert(Mod::toMonty(Mod::P[i], j), j) << "u" << std::endl;
			}
		}

		const uint_128 P4567 = uint_128::mul(Mod::P[4] * uint_64(Mod::P[5]), Mod::P[6] * uint_64(Mod::P[7]));
		src << "#define P4567_LO\t" << P4567.lo() << "ul"  << std::endl;
		src << "#define P4567_HI\t" << P4567.hi() << "ul"  << std::endl;

		src << "#define CARRY_LENGTH\t" << CARRY_LENGTH << "u"  << std::endl;
		src << "#define CARRY_WG_SZ\t" << _p_engine->get_carry_workgroup_size() << "u" << std::endl;

		src << "#define W_SHFT\t" << n << "u" << std::endl;

		src << "#define BLK32\t" << _p_engine->get_blk32() << std::endl;
		src << "#define BLK64\t" << _p_engine->get_blk64() << std::endl;
		src << "#define BLK128\t" << _p_engine->get_blk128() << std::endl;
		src << "#define BLK256\t" << _p_engine->get_blk256() << std::endl;
		src << "#define BLK512\t" << _p_engine->get_blk512() << std::endl;
		src << "#define BLK1024\t" << _p_engine->get_blk1024() << std::endl;

		src << "#define CHUNK64\t" << _p_engine->get_chunk64() << std::endl;
		src << "#define CHUNK256\t" << _p_engine->get_chunk256() << std::endl;
		src << "#define CHUNK1024\t" << _p_engine->get_chunk1024() << std::endl;

		const bool divrem96 = (prm_count == 6) && (pck_factor == 4) && (b >= 65536) && (b <= 14107900); // b^4 must be a 64-95-bit integer
		if (divrem96) src << "#define DIVREM96\t1" << std::endl;

#if defined(SHORT_FUNC)
		src << "#define SHORT_FUNC\t" << 1 << std::endl;
#endif

		if (!_p_engine->readOpenCL("ocl/mod_arith.cl", "src/ocl/mod_arith.h", "src_ocl_mod_arith", src)) src << src_ocl_mod_arith;
		if (!_p_engine->readOpenCL("ocl/ntt.cl", "src/ocl/ntt.h", "src_ocl_ntt", src)) src << src_ocl_ntt;
		if (!_p_engine->readOpenCL("ocl/rns_k.cl", "src/ocl/rns_k.h", "src_ocl_rns_k", src)) src << src_ocl_rns_k;
		if (prm_count == 2) { if (!_p_engine->readOpenCL("ocl/rns2.cl", "src/ocl/rns2.h", "src_ocl_rns2", src)) src << src_ocl_rns2; }
		else if (prm_count == 3)
		{
			if (pck_factor == 1) { if (!_p_engine->readOpenCL("ocl/rns3_1.cl", "src/ocl/rns3_1.h", "src_ocl_rns3_1", src)) src << src_ocl_rns3_1; }
			else { if (!_p_engine->readOpenCL("ocl/kernel.cl", "src/ocl/kernel.h", "src_ocl_kernel", src)) src << src_ocl_kernel; }
		}
		else { if (!_p_engine->readOpenCL("ocl/kernel.cl", "src/ocl/kernel.h", "src_ocl_kernel", src)) src << src_ocl_kernel; }
		if (!_p_engine->readOpenCL("ocl/carry.cl", "src/ocl/carry.h", "src_ocl_carry", src)) src << src_ocl_carry;

		_p_engine->loadProgram(src.str());
		_p_engine->alloc_memory(reg_count);
		_p_engine->create_kernels();
		// _p_engine->create_command_buffers();

		ZP * const buf = _buf;
		for (size_t k = 0; k < prm_count; ++k)
		{
			Mod::set_roots(buf, LN, k);
			_p_engine->write_memory_w(buf, k);
		}

		uint_32 bdiv[32];	// TODO 16?
		set_base_divisors(bdiv, b, divrem96);
		_p_engine->write_memory_bdiv(bdiv);

		// pio::display("\nmad ");
		// _p_engine->check_latency(); exit(0);
	}

	virtual ~transformGPU()
	{
		// _p_engine->release_command_buffers();
		_p_engine->release_kernels();
		_p_engine->release_memory();
		_p_engine->clearProgram();
		delete _p_engine;

		delete[] _buf;
	}

	size_t getMemSize() const override { return _p_engine->get_data_size(); }
	size_t getCacheSize() const override { return _p_engine->get_cache_size(); }

protected:
	void getZi(int32_t * const zi) const override
	{
		const size_t n = size_t(1) << LN, length = n + ZOFFSET;
		const int_32 base = int_32(_base);
		const size_t pck_factor = _pck_factor;
		ZP * const buf = _buf;

		_p_engine->read_memory(buf, 0, pck_factor);

		if (pck_factor == 1)
		{
			RNS1::big_type f = RNS1::big_type(0);
			for (size_t i = 0; i < n; ++i)
			{
				f += RNS1(buf[i]).getS_i();
				zi[i] = int_32(f % base);
				f /= base;
			}
			if (f != 0) zi[0] -= int32_t(f);
		}
		else if (pck_factor == 2)
		{
			RNS2::big_type f = RNS2::big_type(0);
			for (size_t i = 0; i < n; ++i)
			{
				ZP u[2]; for (size_t l = 0; l < pck_factor; ++l) u[l] = buf[l * length + i];
				f += RNS2(u).getS_i();
				for (size_t l = 0; l < pck_factor; ++l)
				{
					zi[pck_factor * i + l] = int_32(f % base); f /= base;
				}
			}
			if (f != 0) zi[0] -= int32_t(f);
		}
		else if (pck_factor == 4)
		{
			RNS4::big_type f = RNS4::big_type(0);
			for (size_t i = 0; i < n; ++i)
			{
				ZP u[4]; for (size_t l = 0; l < pck_factor; ++l) u[l] = buf[l * length + i];
				f += RNS4(u).getS_i();
				for (size_t l = 0; l < pck_factor; ++l)
				{
					zi[pck_factor * i + l] = f.div_rem(base);
				}
			}
			if (f != 0) zi[0] -= int32_t(f.lo());
		}
		else {}	// TODO
	}

	void setZi(const int32_t * const zi) override
	{
		const size_t n = size_t(1) << LN, length = n + ZOFFSET;
		const uint_32 base = _base;
		const size_t prm_count = _prm_count, pck_factor = _pck_factor;
		ZP * const buf = _buf;

		if (prm_count == 2)
		{
			for (size_t i = 0; i < n; ++i)
			{
				RNS2 r; r.set_i(zi[i]);
				for (size_t k = 0; k < 2; ++k) buf[k * length + i] = r.get_r(k);
			}
		}
		else if (prm_count == 3) { ENCODE_BUF(3); }
		else if (prm_count == 4) { ENCODE_BUF(4); }
		else if (prm_count == 5) { ENCODE_BUF(5); }
		else if (prm_count == 6) { ENCODE_BUF(6); }
		else if (prm_count == 7) { ENCODE_BUF(7); }
		else if (prm_count == 8) { ENCODE_BUF(8); }
		else {}	// TODO

		_p_engine->write_memory(buf, 0, prm_count);
	}

public:
	bool readContext(file & cfile, const size_t nregs) override
	{
		const size_t n = size_t(1) << LN, length = n + ZOFFSET;
		const size_t prm_count = _prm_count, reg_count = _reg_count;
		const size_t num_regs = (nregs != 0) ? nregs : reg_count;
		ZP * const buf = _buf;

		int kind = 0; if (!cfile.read(reinterpret_cast<char *>(&kind), sizeof(kind))) return false;
		if (kind != static_cast<int>(getKind())) return false;
		uint32_t prm_cnt = 0; if (!cfile.read(reinterpret_cast<char *>(&prm_cnt), sizeof(prm_cnt))) return false;
		if (prm_cnt != prm_count) return false;
		uint32_t pck_factor = 0; if (!cfile.read(reinterpret_cast<char *>(&pck_factor), sizeof(pck_factor))) return false;
		if (pck_factor != _pck_factor) return false;
		uint32_t n32; if (!cfile.read(reinterpret_cast<char *>(&n32), sizeof(n32))) return false;
		if (n32 != n) return false;

		for (size_t i = 0; i < num_regs; ++i)
		{
			if (!cfile.read(reinterpret_cast<char *>(buf), prm_count * length * sizeof(ZP))) return false;
			_p_engine->write_memory(buf, i * prm_count, prm_count);
		}

		return true;
	}

	void saveContext(file & cfile, const size_t nregs) const override
	{
		const size_t n = size_t(1) << LN, length = n + ZOFFSET;
		const size_t prm_count = _prm_count, reg_count = _reg_count;
		const size_t num_regs = (nregs != 0) ? nregs : reg_count;
		ZP * const buf = _buf;

		const int kind = static_cast<int>(getKind());
		if (!cfile.write(reinterpret_cast<const char *>(&kind), sizeof(kind))) return;
		const uint32_t prm_cnt = uint32_t(prm_count);
		if (!cfile.write(reinterpret_cast<const char *>(&prm_cnt), sizeof(prm_cnt))) return;
		const uint32_t pck_factor = uint32_t(_pck_factor);
		if (!cfile.write(reinterpret_cast<const char *>(&pck_factor), sizeof(pck_factor))) return;
		const uint32_t n32 = uint32_t(n);
		if (!cfile.write(reinterpret_cast<const char *>(&n32), sizeof(n32))) return;

		for (size_t i = 0; i < num_regs; ++i)
		{
			_p_engine->read_memory(buf, i * prm_count, prm_count);
			if (!cfile.write(reinterpret_cast<const char *>(buf), prm_count * length * sizeof(ZP))) return;
		}
	}

	void set(const uint32_t a) override
	{
		_p_engine->set(uint_32(a));
	}

	void squareDup(const bool dup) override
	{
		_p_engine->square();
		_p_engine->carry_dup(dup);
	}

	void squareMul(const int32_t a) override
	{
		if (a <= 2) squareDup(a == 2);
		else
		{
			_p_engine->square();
			_p_engine->carry_mul(uint_32(a));
		}
	}

	void initMultiplicand(const size_t src) override
	{
		_p_engine->init_multiplicand(src);
	}

	void mul() override
	{
		_p_engine->mul();
		_p_engine->carry_dup(false);
	}

	void copy(const size_t dst, const size_t src) const override
	{
		_p_engine->copy(dst, src);
	}
};
