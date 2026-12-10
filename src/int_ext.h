/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>

typedef cl_uint		uint_32;
typedef cl_int		int_32;
typedef cl_ulong	uint_64;
typedef cl_long		int_64;

static constexpr uint_32 mul_hi(const uint_32 x, const uint_32 y) { return uint_32((x * uint_64(y)) >> 32); }

/* // implementation using 64-bit types
class uint_128
{
private:
	uint_64 _l, _h;

public:
	uint_128() {}
	explicit uint_128(const unsigned int u) : _l(u), _h(0) {}
	explicit uint_128(const uint_64 & lo, const uint_64 & hi) : _l(lo), _h(hi) {}

	uint_64 lo() const { return _l; }
	uint_64 hi() const { return _h; }

	bool operator<(const uint_128 & rhs) const { return ((_h < rhs._h) || ((_h == rhs._h) && (_l < rhs._l))); }

	uint_128 & operator+=(const uint_128 & rhs) { _l += rhs._l; _h += rhs._h + (_l < rhs._l ? 1: 0); return *this; }

	uint_128 operator>>(const int s) const
	{
		uint_128 r;
		if (s < 64)
		{
			r._l = (_l >> s) | (_h << (64 - s)); r._h = _h >> s;
		}
		else
		{
			r._l = _h >> (s - 64); r._h = 0;
		}
		return r;
	}
	uint_128 operator|(const uint_128 & rhs) const { uint_128 r; r._l = _l | rhs._l; r._h = _h | rhs._h; return r; }

	static uint_128 mul(const uint_64 & a, const uint_64 & b)
	{
		const uint_32 al = uint_32(a), ah = uint_32(a >> 32);
		const uint_32 bl = uint_32(b); const uint_32 bh = uint_32(b >> 32);

		const uint_64 s00 = al * uint_64(bl);
		const uint_64 s10 = ah * uint_64(bl) + uint_32(s00 >> 32);
		const uint_64 s01 = al * uint_64(bh) + uint_32(s10);
		const uint_64 s11 = ah * uint_64(bh) + uint_32(s10 >> 32) + (uint_32)(s01 >> 32);

		uint_128 r; r._l = (s01 << 32) | uint_32(s00); r._h = s11;
		return r;
	}

	static uint_128 mad(const uint_64 & a, const uint_64 & b, const uint_64 & c)
	{
		uint_128 r = mul(a, b); r._l += c; r._h += (r._l < c ? 1: 0);
		return r;
	}
};

class int_128
{
private:
	uint_64 _l; int_64 _h;

public:
	int_128() {}
	explicit int_128(const unsigned int u) : _l(u), _h(0) {}
	explicit int_128(const uint_64 & rhs) : _l(rhs), _h(0) {}

	uint_64 lo() const { return _l; }
	int_64 hi() const { return _h; }

	explicit operator long() const { return long(lo()); }
	explicit operator uint_64() const { return lo(); }
	explicit operator uint_128() const { return uint_128(lo(), uint_64(hi())); }

	int_128 & operator+=(const int_128 & rhs) { _l += rhs._l; _h += rhs._h + (_l < rhs._l ? 1: 0); return *this; }
	int_128 & operator>>=(const int s)
	{
		if (s < 64)
		{
			_l = (_l >> s) | (uint_64)(_h << (64 - s)); _h >>= s;
		}
		else
		{
			_l = (uint_64)(_h >> (s - 64)); _h = 0;
		}
		return *this;
	}

	int_128 operator+(const int_128 & rhs) const { int_128 r; r._l = _l + rhs._l; r._h = _h + rhs._h + ((r._l < rhs._l) ? 1 : 0); return r; }
	int_128 operator+(const int_64 & rhs) const { int_128 r; r._l = uint_64(rhs); r._h = int_64((rhs < 0) ? -1 : 0); r += *this; return r; }

	int_128 operator<<(const int s) const
	{
		int_128 r;
		if (s < 64) { r._l = _l << s; r._h = (_h << s) | int_64(_l >> (64 - s)); }
		else { r._l = 0; r._h = int_64(_l << (s - 64)); }
		return r;
	}

	static int_128 mul(const uint_64 & a, const int_64 & b)
	{
		const uint_32 al = uint_32(a), ah = uint_32(a >> 32);
		const uint_32 bl = uint_32(b); const int_32 bh = int_32(b >> 32);

		const uint_64 s00 = al * uint_64(bl);
		const uint_64 s10 = ah * uint_64(bl) + uint_32(s00 >> 32);
		const int_64 s01 = al * int_64(bh) + uint_32(s10);
		const int_64 s11 = ah * int_64(bh) + uint_32(s10 >> 32) + int_32(s01 >> 32);

		int_128 r; r._l = uint_64(s01 << 32) | uint_32(s00); r._h = s11;
		return r;
	}

	static int_128 mad(const uint_64 & a, const int_64 & b, const uint_64 & c)
	{
		int_128 r = mul(a, b); r += int_128(c);
		return r;
	}
};*/

class uint_128
{
private:
	__uint128_t _n;

public:
	uint_128() {}
	explicit uint_128(const unsigned int u) : _n(u) {}
	explicit uint_128(const uint_64 & lo, const uint_64 & hi) : _n(lo | (__uint128_t(hi) << 64)) {}

	uint_64 lo() const { return uint_64(_n); }
	uint_64 hi() const { return uint_64(_n >> 64); }

	bool operator<(const uint_128 & rhs) const { return (_n < rhs._n); }

	uint_128 & operator+=(const uint_128 & rhs) { _n += rhs._n; return *this; }

	uint_128 operator>>(const int s) const { uint_128 r; r._n = _n >> s; return r; }
	uint_128 operator|(const uint_128 & rhs) const { uint_128 r; r._n = _n | rhs._n; return r; }

	static uint_128 mul(const uint_64 & a, const uint_64 & b) { uint_128 r; r._n = a * __uint128_t(b); return r; }
	static uint_128 mad(const uint_64 & a, const uint_64 & b, const uint_64 & c) { uint_128 r = mul(a, b); r._n += c; return r; }
};

class int_128
{
private:
	__int128_t _n;

public:
	int_128() {}
	explicit int_128(const unsigned int u) : _n(u) {}

	uint_64 lo() const { return uint_64(_n); }
	int_64 hi() const { return int_64(_n >> 64); }

	operator uint_64() const { return lo(); }
	operator uint_128() const { return uint_128(lo(), uint_64(hi())); }

	int_128 & operator+=(const int_128 & rhs) { _n += rhs._n; return *this; }
	int_128 & operator>>=(const int s) { _n >>= s; return *this; }

	int_128 operator+(const int_128 & rhs) const { int_128 r; r._n = _n + rhs._n; return r; }
	int_128 operator+(const int_64 & rhs) const { int_128 r; r._n = rhs; r += *this; return r; }
	int_128 operator<<(const int s) const { int_128 r; r._n = _n << s; return r; }

	int_32 div_rem(const int_32 base) { const int_32 r = int_32(_n % base); _n /= base; return r; }

	static int_128 mul(const uint_64 & a, const int_64 & b) { int_128 r; r._n = a * __int128_t(b); return r; }
	static int_128 mad(const uint_64 & a, const int_64 & b, const uint_64 & c) { int_128 r = mul(a, b); r._n += c; return r; }
};

class int_256
{
private:
	uint_128 _l; int_128 _h;

public:
	int_256() {}
	explicit int_256(const unsigned int l) : _l(l), _h(0u) {}
	explicit int_256(const uint_128 & rhs) : _l(rhs), _h(0u) {}

	operator uint_64() const { return _l.lo(); }

	int_256 & operator+=(const int_256 & rhs)
	{
		_l += rhs._l; _h += rhs._h + int_128((_l < rhs._l) ? 1u: 0u);
		return *this;
	}

	int_256 & operator>>=(const int s)
	{
		_l = (_l >> s) | (uint_128)(_h << (128 - s)); _h >>= s;
		return *this;
	}

	static int_256 mul(const uint_128 & a, const int_128 & b)
	{
		const uint_64 al = a.lo(), ah = a.hi();
		const uint_64 bl = b.lo(); const int_64 bh = b.hi();

		const uint_128 s00 = uint_128::mul(al, bl);
		const uint_128 s10 = uint_128::mad(ah, bl, s00.hi());
		const int_128 s01 = int_128::mad(al, bh, s10.lo());
		const int_128 s11 = int_128::mad(ah, bh, s10.hi()) + s01.hi();

		int_256 r; r._l = uint_128(s00.lo(), s01.lo()); r._h = s11;
		return r;
	}

	static int_256 mad(const uint_128 & a, const int_128 & b, const uint_128 & c)
	{
		int_256 r = mul(a, b); r += int_256(c);
		return r;
	}
};
