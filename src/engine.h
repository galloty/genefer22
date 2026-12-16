/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>
#include <vector>

#include <gmp.h>

#include "ocl.h"
#include "int_ext.h"

typedef uint_32		ZP;

#define	CARRY_LENGTH	4u
#define VSIZE	4
// #define USE_WI	1

// VALID must be set if CHECK_xx is set
// #define VALID	1
// #define CHECK_ALL_FUNCTIONS		1
// #define CHECK_RADIX4_FUNCTIONS	1
// #define CHECK_FUNC_1		1	// GFN-12&13&14: square4, square32, square64, forward4_0, forward64, forward256_0, forward256
// #define CHECK_FUNC_2		1	// GFN-11&12&13: square8, square128, forward4, forward64_0, forward1024_0
// #define CHECK_FUNC_3		1	// GFN-12&13&14: square256, square512, forward1024
// #define CHECK_FUNC_4		1	// GFN-12&13&14: square1024, square2048, square4096

#if VSIZE == 4
#define LVSIZE	2
#elif VSIZE == 2
#define LVSIZE	1
#else
#define LVSIZE	0
#endif

#define CREATE_KERNEL(name) _##name = create_kernel(#name);
#define CREATE_TRANSFORM_KERNEL(name) _##name = create_transform_kernel(#name);
#define CREATE_TRANSFORM_KERNELP(name) _##name = create_transform_kernel(#name, false);
#define CREATE_MUL_KERNEL(name) _##name = create_mul_kernel(#name);

#define DEFINE_FORWARD(u) void forward##u(const int lm) { ek_fb(_forward##u, lm - LVSIZE, u / 4 * get_chunk##u(), 4 * VSIZE); }
#define DEFINE_BACKWARD(u) void backward##u(const int lm) { ek_fb(_backward##u, lm - LVSIZE, u / 4 * get_chunk##u(), 4 * VSIZE); }
#define DEFINE_FORWARDn(u, v) void forward##u##_##v() { ek(_forward##u##_##v, u / 4 * get_chunk##u(), 4 * VSIZE); }
#define DEFINE_BACKWARDn(u, v) void backward##u##_##v() { ek(_backward##u##_##v, u / 4 * get_chunk##u(), 4 * VSIZE); }

#define DEFINE_SQUARE(u) void square##u() { ek(_square##u, (u * get_blk##u()) / (4 * VSIZE), 4 * VSIZE); }
#define DEFINE_FWDP(u) void fwd##u##p() { ek(_fwd##u##p, (u * get_blk##u()) / (4 * VSIZE), 4 * VSIZE); }
#define DEFINE_MUL(u) void mul##u() { ek(_mul##u, (u * get_blk##u()) / (4 * VSIZE), 4 * VSIZE); }

#define DEFINE_FORWARDP(u) \
	void forward##u##p(const int lm) { setTransformArgs(_forward##u, false); forward##u(lm); setTransformArgs(_forward##u);	}
#define DEFINE_FORWARDPn(u, v) \
	void forward##u##p_##v() { setTransformArgs(_forward##u##_##v, false); forward##u##_##v(); setTransformArgs(_forward##u##_##v);	}

#define CREATE_KERNEL_CARRY(name) _##name = create_kernel_carry(#name);

template<int LN>
class engine : public device
{
private:
	const size_t _prm_count, _pck_factor;
	const uint32_t _base;

	cl_mem _z = nullptr, _zp = nullptr, _w = nullptr, _carry = nullptr;

#if defined(VALID)
	cl_kernel _forward4 = nullptr, _backward4 = nullptr, _forward4_0 = nullptr, _backward4_0 = nullptr;
	cl_kernel _square2x2 = nullptr, _square4 = nullptr, _square8 = nullptr;
	cl_kernel _fwd4p = nullptr, _fwd8p = nullptr;
	cl_kernel _mul2x2 = nullptr, _mul4 = nullptr, _mul8 = nullptr;
#endif
	cl_kernel _forward64_0 = nullptr, _forward256_0 = nullptr, _forward1024_0 = nullptr;
	cl_kernel _backward64_0 = nullptr, _backward256_0 = nullptr, _backward1024_0 = nullptr;
	cl_kernel _forward64_11 = nullptr, _backward64_11 = nullptr;
#if defined(VALID)
	cl_kernel _forward64 = nullptr, _forward256 = nullptr, _forward1024 = nullptr;
	cl_kernel _backward64 = nullptr, _backward256 = nullptr, _backward1024 = nullptr;
#endif
	cl_kernel _square32 = nullptr, _square64 = nullptr, _square128 = nullptr, _square256 = nullptr;
	cl_kernel _square512 = nullptr, _square1024 = nullptr, _square2048 = nullptr, _square4096 = nullptr;
	cl_kernel _fwd32p = nullptr, _fwd64p = nullptr, _fwd128p = nullptr, _fwd256p = nullptr;
	cl_kernel _fwd512p = nullptr, _fwd1024p = nullptr, _fwd2048p = nullptr, _fwd4096p = nullptr;
	cl_kernel _mul32 = nullptr, _mul64 = nullptr, _mul128 = nullptr, _mul256 = nullptr;
	cl_kernel _mul512 = nullptr, _mul1024 = nullptr, _mul2048 = nullptr, _mul4096 = nullptr;

	cl_kernel _carry_dup = nullptr, _carry_complete = nullptr, _mul_scalar = nullptr;
	cl_kernel _set = nullptr, _copy = nullptr, _copyp = nullptr;

	std::vector<cl_kernel> _kernels;

	size_t _data_size, _cache_size;

	//                                        0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
	static constexpr int _carry_shift[24] = { 0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 8, 8, 8, 8 };

public:
	engine(const platform & platform, const size_t d, const size_t prm_count, const size_t pck_factor, const uint32_t b, const bool verbose)
		: device(platform, d, verbose), _prm_count(prm_count), _pck_factor(pck_factor), _base(b) {}
	virtual ~engine() {}

	// Warning: DECLARE_VAR_xx in kernel.cl must be modified if BLKxx = 1 or != 1.
	// BLKxx: local size = xx * BLKxx, workgroup size = xx / VSIZE / 4 * BLKxx
	size_t get_blk32() const { return 32; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk64() const { return 16; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk128() const { return 8; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk256() const { return 4; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk512() const { return 2; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk1024() const { return 1; }	// local size =  4KB, workgroup size =  256 / VSIZE
	size_t get_blk2048() const { return 1; }	// local size =  8KB, workgroup size =  512 / VSIZE
	size_t get_blk4096() const { return 1; }	// local size = 16KB, workgroup size = 1024 / VSIZE

	// CHUNKxx: local size = VSIZE * xx * CHUNKxx, workgroup size = xx / 4 * CHUNKxx
	size_t get_chunk64() const { return 4; }	// local size = VSIZE * 1KB, workgroup size = 64
	size_t get_chunk256() const { return 4; }	// local size = VSIZE * 4KB, workgroup size = 256
	size_t get_chunk1024() const { return 1; }	// local size = VSIZE * 4KB, workgroup size = 256

	int get_carry_shift() const { return _carry_shift[LN]; }
	size_t get_carry_workgroup_size() const { return (size_t(1) << _carry_shift[LN]); }

	size_t get_data_size() const { return _data_size; }
	size_t get_cache_size() const { return _cache_size; }

///////////////////////////////

public:
	void alloc_memory(const size_t reg_count)
	{
#if defined(ocl_debug)
		std::cout << "Alloc gpu memory." << std::endl;
#endif
		const size_t n = size_t(1) << LN;
		const size_t size = _prm_count * n * sizeof(ZP);
		const size_t reg_size = reg_count * size;
		const size_t carry_max_size = n * _pck_factor * sizeof(int_32), carry_size = carry_max_size / CARRY_LENGTH;

		_z = _createBuffer(CL_MEM_READ_WRITE, reg_size);
		_zp = _createBuffer(CL_MEM_READ_WRITE, size);
		_w = _createBuffer(CL_MEM_READ_ONLY, size);
		_carry = _createBuffer(CL_MEM_READ_WRITE, carry_max_size);

		_data_size = reg_size + 2 * size + carry_size;
		_cache_size = 2 * size;	// z, w/wi for 1 <= s <= n / 4, carry
	}

	void release_memory()
	{
#if defined(ocl_debug)
		std::cout << "Free gpu memory." << std::endl;
#endif
		_releaseBuffer(_z); _releaseBuffer(_zp);
		_releaseBuffer(_w); _releaseBuffer(_carry);
	}

///////////////////////////////

private:
	cl_kernel create_kernel(const char * const kernel_name)
	{
		cl_kernel kernel = _createKernel(kernel_name);
		_setKernelArg(kernel, 0, sizeof(cl_mem), &_z);
		_kernels.push_back(kernel);
		return kernel;
	}

	cl_kernel create_transform_kernel(const char * const kernelName, const bool isMultiplier = true)
	{
		cl_kernel kernel = _createKernel(kernelName);
		_setKernelArg(kernel, 0, sizeof(cl_mem), isMultiplier ? &_z : &_zp);
		_setKernelArg(kernel, 1, sizeof(cl_mem), &_w);
		_kernels.push_back(kernel);
		return kernel;
	}

	cl_kernel create_mul_kernel(const char * const kernelName)
	{
		cl_kernel kernel = _createKernel(kernelName);
		_setKernelArg(kernel, 0, sizeof(cl_mem), &_z);
		_setKernelArg(kernel, 1, sizeof(cl_mem), &_zp);
		_setKernelArg(kernel, 2, sizeof(cl_mem), &_w);
		_kernels.push_back(kernel);
		return kernel;
	}

	cl_kernel create_kernel_carry(const char * const kernel_name)
	{
		cl_kernel kernel = _createKernel(kernel_name);
		_setKernelArg(kernel, 0, sizeof(cl_mem), &_z);
		_setKernelArg(kernel, 1, sizeof(cl_mem), &_carry);

		const uint32_t base = _base; const uint64_t base2 = base * uint64_t(base);
		const int base_shl_32 = __builtin_clz(base);
		const uint32_t base_32 = base << base_shl_32;	// 2^32/2 <= base_32 < 2^32
		const uint32_t base_inv_32 = uint32_t((uint32_t(-1) | (uint64_t(~base_32) << 32)) / base_32);

		const int base2_shl_64 = __builtin_clzll(base2);
		const uint64_t base2_64 = base2 << base2_shl_64;	// 2^64/2 <= base2_64 < 2^64
		const uint64_t base2_inv_64 = uint64_t((uint64_t(-1) | (__uint128_t(~base2_64) << 64)) / base2_64);

		cl_ulong8 base_const{};
		base_const.s[0] = base2_64;
		base_const.s[1] = base2_inv_64;
		base_const.s[2] = uint32_t(base2_shl_64) | (uint64_t(base_shl_32) << 32);
		base_const.s[3] = uint32_t(base_32) | (uint64_t(base_inv_32) << 32);

		const __uint128_t base4 = base2 * __uint128_t(base2);	// 95-bit
		const uint64_t base4_h = uint64_t(base4 >> 64);
		if ((_prm_count == 6) && (_pck_factor == 4) && (base4_h > 0) && (base4_h < (1u << 31)))
		{
			const int base4_shl_96 = __builtin_clz(uint32_t(base4_h));
			const __uint128_t base4_96 = base4 << base4_shl_96;	// 2^96/2 <= base4_96 < 2^96

			mpz_t beta, ds, t; mpz_inits(beta, ds, t, nullptr);
			mpz_set_ui(beta, 1); mpz_mul_2exp(beta, beta, 96);
			mpz_set_ui(ds, uint_32(base4_96 >> 64));
			mpz_mul_2exp(ds, ds, 32); mpz_add_ui(ds, ds, uint_32(base4_96 >> 32));
			mpz_mul_2exp(ds, ds, 32); mpz_add_ui(ds, ds, uint_32(base4_96));
			mpz_set(t, beta); mpz_mul(t, t, t); mpz_sub_ui(t, t, 1); mpz_fdiv_q(t, t, ds); mpz_sub(t, t, beta);

			base_const.s[4] = uint32_t(base4_96 >> 64) | (uint64_t(base4_shl_96) << 32);
			base_const.s[5] = uint64_t(base4_96);
			base_const.s[6] = uint32_t(t->_mp_d[1]);
			base_const.s[7] = uint64_t(t->_mp_d[0]);

			mpz_clears(beta, ds, t, nullptr);
		}

		_setKernelArg(kernel, 2, sizeof(cl_ulong8), &base_const);

		_kernels.push_back(kernel);
		return kernel;
	}

public:
	void create_kernels()
	{
#if defined(ocl_debug)
		std::cout << "Create ocl kernels." << std::endl;
#endif
#if defined(VALID)
		CREATE_TRANSFORM_KERNEL(forward4);
		CREATE_TRANSFORM_KERNEL(backward4);
		CREATE_TRANSFORM_KERNEL(forward4_0);
		CREATE_TRANSFORM_KERNEL(backward4_0);

		CREATE_TRANSFORM_KERNEL(square2x2);
		CREATE_TRANSFORM_KERNEL(square4);
		CREATE_TRANSFORM_KERNEL(square8);

		CREATE_TRANSFORM_KERNELP(fwd4p);
		CREATE_TRANSFORM_KERNELP(fwd8p);

		CREATE_MUL_KERNEL(mul2x2);
		CREATE_MUL_KERNEL(mul4);
		CREATE_MUL_KERNEL(mul8);
#endif

#if !defined(CHECK_RADIX4_FUNCTIONS)
		CREATE_TRANSFORM_KERNEL(forward64_0);
		CREATE_TRANSFORM_KERNEL(backward64_0);
		CREATE_TRANSFORM_KERNEL(forward256_0);
		CREATE_TRANSFORM_KERNEL(backward256_0);
		CREATE_TRANSFORM_KERNEL(forward1024_0);
		CREATE_TRANSFORM_KERNEL(backward1024_0);
		CREATE_TRANSFORM_KERNEL(forward64_11);
		CREATE_TRANSFORM_KERNEL(backward64_11);
#if defined(VALID)
		CREATE_TRANSFORM_KERNEL(forward64);
		CREATE_TRANSFORM_KERNEL(backward64);
		CREATE_TRANSFORM_KERNEL(forward256);
		CREATE_TRANSFORM_KERNEL(backward256);
		CREATE_TRANSFORM_KERNEL(forward1024);
		CREATE_TRANSFORM_KERNEL(backward1024);
#endif
		CREATE_TRANSFORM_KERNEL(square32);
		CREATE_TRANSFORM_KERNEL(square64);
		CREATE_TRANSFORM_KERNEL(square128);
		CREATE_TRANSFORM_KERNEL(square256);
		CREATE_TRANSFORM_KERNEL(square512);
		CREATE_TRANSFORM_KERNEL(square1024);
		CREATE_TRANSFORM_KERNEL(square2048);
		CREATE_TRANSFORM_KERNEL(square4096);

		CREATE_TRANSFORM_KERNELP(fwd32p);
		CREATE_TRANSFORM_KERNELP(fwd64p);
		CREATE_TRANSFORM_KERNELP(fwd128p);
		CREATE_TRANSFORM_KERNELP(fwd256p);
		CREATE_TRANSFORM_KERNELP(fwd512p);
		CREATE_TRANSFORM_KERNELP(fwd1024p);
		CREATE_TRANSFORM_KERNELP(fwd2048p);
		CREATE_TRANSFORM_KERNELP(fwd4096p);

		CREATE_MUL_KERNEL(mul32);
		CREATE_MUL_KERNEL(mul64);
		CREATE_MUL_KERNEL(mul128);
		CREATE_MUL_KERNEL(mul256);
		CREATE_MUL_KERNEL(mul512);
		CREATE_MUL_KERNEL(mul1024);
		CREATE_MUL_KERNEL(mul2048);
		CREATE_MUL_KERNEL(mul4096);
#endif
		CREATE_KERNEL_CARRY(carry_dup);
		CREATE_KERNEL_CARRY(carry_complete);
		CREATE_KERNEL_CARRY(mul_scalar);

		CREATE_KERNEL(set);
		CREATE_KERNEL(copy);
		CREATE_KERNEL(copyp);
		_setKernelArg(_copyp, 1, sizeof(cl_mem), &_zp);
	}

	void release_kernels()
	{
#if defined(ocl_debug)
		std::cout << "Release ocl kernels." << std::endl;
#endif
		for (cl_kernel & kernel : _kernels) _releaseKernel(kernel);
		_kernels.clear();
	}

///////////////////////////////

public:
	void read_memory(ZP * const ptr, const size_t offset, const size_t count = 1)
	{
		const size_t n = size_t(1) << LN;
		const size_t size = n * sizeof(ZP);
		_readBuffer(_z, ptr, count * size, offset * size);
	}

	void write_memory(const ZP * const ptr, const size_t offset, const size_t count = 1)
	{
		const size_t n = size_t(1) << LN;
		const size_t size = n * sizeof(ZP);
		_writeBuffer(_z, ptr, count * size, offset * size);
	}

	void write_memory_w(const ZP * const ptr, const size_t offset)
	{
		const size_t n = size_t(1) << LN;
		const size_t size = n * sizeof(ZP);
		_writeBuffer(_w, ptr, size, offset * size);
	}

///////////////////////////////

private:
	void ek(cl_kernel & kernel, const size_t localWorkSize, const size_t step)
	{
		const size_t n_s = (1u << LN) / step;
		_executeKernel(kernel, _prm_count * n_s, localWorkSize);
	}

	void ek_fb(cl_kernel & kernel, const int lm, const size_t localWorkSize, const size_t step)
	{
		const size_t n_s = (1u << LN) / step;
		const int_32 ilm = static_cast<int_32>(lm);
		const uint_32 is = static_cast<uint_32>(n_s >> lm);
		_setKernelArg(kernel, 2, sizeof(int_32), &ilm);
		_setKernelArg(kernel, 3, sizeof(uint_32), &is);
		_executeKernel(kernel, _prm_count * n_s, localWorkSize);
	}

#if defined(VALID)
	void forward4(const int lm) { ek_fb(_forward4, lm - LVSIZE, 0, 4 * VSIZE); }
	void backward4(const int lm) { ek_fb(_backward4, lm - LVSIZE, 0, 4 * VSIZE); }
	void forward4_0() { ek(_forward4_0, 0, 4 * VSIZE); }
	void backward4_0() { ek(_backward4_0, 0, 4 * VSIZE); }

	void square4() { ek(_square4, 0, 4 * VSIZE); }
	void fwd4p() { ek(_fwd4p, 0, 4 * VSIZE); }
	void mul4() { ek(_mul4, 0, 4 * VSIZE); }
	
#if VSIZE == 1
	void square8() { forward4(1); ek(_square2x2, 0, 4); backward4(1); }
	void fwd8p() { forward4p(1); }
	void mul8() { forward4(1); ek(_mul2x2, 0, 4); backward4(1); }
#else
	void square8() { ek(_square8, 0, 4 * VSIZE); }
	void fwd8p() { ek(_fwd8p, 0, 4 * VSIZE); }
	void mul8() { ek(_mul8, 0, 4 * VSIZE); }
#endif
#endif

	DEFINE_FORWARDn(64, 0);
	DEFINE_BACKWARDn(64, 0);
	DEFINE_FORWARDn(256, 0);
	DEFINE_BACKWARDn(256, 0);
	DEFINE_FORWARDn(1024, 0);
	DEFINE_BACKWARDn(1024, 0);
	DEFINE_FORWARDn(64, 11);
	DEFINE_BACKWARDn(64, 11);
#if defined(VALID)
	DEFINE_FORWARD(64);
	DEFINE_BACKWARD(64);
	DEFINE_FORWARD(256);
	DEFINE_BACKWARD(256);
	DEFINE_FORWARD(1024);
	DEFINE_BACKWARD(1024);
#endif
	DEFINE_SQUARE(32);
	DEFINE_SQUARE(64);
	DEFINE_SQUARE(128);
	DEFINE_SQUARE(256);
	DEFINE_SQUARE(512);
	DEFINE_SQUARE(1024);
	DEFINE_SQUARE(2048);
	DEFINE_SQUARE(4096);

	DEFINE_FWDP(32);
	DEFINE_FWDP(64);
	DEFINE_FWDP(128);
	DEFINE_FWDP(256);
	DEFINE_FWDP(512);
	DEFINE_FWDP(1024);
	DEFINE_FWDP(2048);
	DEFINE_FWDP(4096);

	DEFINE_MUL(32);
	DEFINE_MUL(64);
	DEFINE_MUL(128);
	DEFINE_MUL(256);
	DEFINE_MUL(512);
	DEFINE_MUL(1024);
	DEFINE_MUL(2048);
	DEFINE_MUL(4096);

	void setTransformArgs(cl_kernel & kernel, const bool isMultiplier = true)
	{
		_setKernelArg(kernel, 0, sizeof(cl_mem), isMultiplier ? &_z : &_zp);
	}

#if defined(VALID)
	DEFINE_FORWARDP(4);
	DEFINE_FORWARDPn(4, 0);
#endif
	DEFINE_FORWARDPn(64, 0);
	DEFINE_FORWARDPn(256, 0);
	DEFINE_FORWARDPn(1024, 0);
	DEFINE_FORWARDPn(64, 11);
#if defined(VALID)
	DEFINE_FORWARDP(64);
	DEFINE_FORWARDP(256);
	DEFINE_FORWARDP(1024);
#endif

#if defined(VALID)
	void _mul(const bool is_square)
	{
#if defined(CHECK_FUNC_1)
		if (_ln == 12) { forward4_0(); forward256(12 - 10); if (is_square) square4(); else mul4(); backward256(12 - 10); backward4_0(); return; }
		if (_ln == 13) { forward4_0(); forward64(13 - 8); if (is_square) { square32(); } else mul32(); backward64(13 - 8); backward4_0(); return; }
		if (_ln == 14) { forward256_0(); if (is_square) square64(); else mul64(); backward256_0(); return; }
#endif
#if defined(CHECK_FUNC_2)
		if (_ln == 11) { forward4_0(); forward4(11 - 4); if (is_square) square128(); else mul128(); backward4(11 - 4); backward4_0(); return; }
		if (_ln == 12) { forward64_0(); if (is_square) square64(); else mul64(); backward64_0(); return; }
		if (_ln == 13) { forward1024_0(); if (is_square) square8(); else mul8(); backward1024_0(); return; }
#endif
#if defined(CHECK_FUNC_3)
		if (_ln == 12) { forward4_0(); forward4(12 - 4); if (is_square) square256(); else mul256(); backward4(12 - 4); backward4_0(); return; }
		if (_ln == 13) { forward4_0(); forward4(13 - 4); if (is_square) square512(); else mul512(); backward4(13 - 4); backward4_0(); return; }
		if (_ln == 14) { forward4_0(); forward1024(14 - 12); if (is_square) square4(); else mul4(); backward1024(14 - 12); backward4_0(); return; }
#endif
#if defined(CHECK_FUNC_4)
		if (_ln == 12) { forward4_0(); if (is_square) square1024(); else mul1024(); backward4_0(); return; }
		if (_ln == 13) { forward4_0(); if (is_square) square2048(); else mul2048(); backward4_0(); return; }
		if (_ln == 14) { forward4_0(); if (is_square) square4096(); else mul4096(); backward4_0(); return; }
#endif

#if defined(CHECK_RADIX4_FUNCTIONS)
		int lm = LN;
		lm -= 2; forward4_0();
		while (lm > 3) { lm -= 2; forward4(lm); }
		if (is_square) { if (lm == 3) square8(); else square4(); } else { if (lm == 3) mul8(); else mul4(); }
		while (lm < LN - 2) { backward4(lm); lm += 2; }
		backward4_0(); lm += 2;
#endif
	}
#endif	// VALID

public:
	void square()
	{
#if defined(VALID)
		_mul(true);
#else
		if      (LN == 11) { forward64_0(); square32(); backward64_0(); }
		else if (LN == 12) { forward64_0(); square64(); backward64_0(); }
		else if (LN == 13) { forward64_0(); square128(); backward64_0(); }
		else if (LN == 14) { forward64_0(); square256(); backward64_0(); }
		else if (LN == 15) { forward64_0(); square512(); backward64_0(); }
		else if (LN == 16) { forward64_0(); square1024(); backward64_0(); }
		else if (LN == 17) { forward64_0(); square2048(); backward64_0(); }
		else if (LN == 18) { forward256_0(); square1024(); backward256_0(); }
		else if (LN == 19) { forward256_0(); square2048(); backward256_0(); }
		else if (LN == 20) { forward256_0(); square4096(); backward256_0(); }
		else if (LN == 21) { forward1024_0(); square2048(); backward1024_0(); }
		else if (LN == 22) { forward1024_0(); square4096(); backward1024_0(); }
		else if (LN == 23) { forward64_0(); forward64_11(); square2048(); backward64_11(); backward64_0(); }
#endif
	}

	void mul()
	{
#if defined(VALID)
		_mul(false);
#else
		if      (LN == 11) { forward64_0(); mul32(); backward64_0(); }
		else if (LN == 12) { forward64_0(); mul64(); backward64_0(); }
		else if (LN == 13) { forward64_0(); mul128(); backward64_0(); }
		else if (LN == 14) { forward64_0(); mul256(); backward64_0(); }
		else if (LN == 15) { forward64_0(); mul512(); backward64_0(); }
		else if (LN == 16) { forward64_0(); mul1024(); backward64_0(); }
		else if (LN == 17) { forward64_0(); mul2048(); backward64_0(); }
		else if (LN == 18) { forward256_0(); mul1024(); backward256_0(); }
		else if (LN == 19) { forward256_0(); mul2048(); backward256_0(); }
		else if (LN == 20) { forward256_0(); mul4096(); backward256_0(); }
		else if (LN == 21) { forward1024_0(); mul2048(); backward1024_0(); }
		else if (LN == 22) { forward1024_0(); mul4096(); backward1024_0(); }
		else if (LN == 23) { forward64_0(); forward64_11(); mul2048(); backward64_11(); backward64_0(); }
#endif
	}

	void init_multiplicand(const size_t reg_x)
	{
		const uint_32 rx = uint_32(reg_x);
		_setKernelArg(_copyp, 2, sizeof(uint_32), &rx);
		_executeKernel(_copyp, _prm_count << (LN - 2));

#if defined(CHECK_FUNC_1)
		if (_ln == 12) { forward4p_0(); forward256p(12 - 10); fwd4p(); return; }
		if (_ln == 13) { forward4p_0(); forward64p(13 - 8); fwd32p(); return; }
		if (_ln == 14) { forward256p_0(); fwd64p(); return; }
#endif
#if defined(CHECK_FUNC_2)
		if (_ln == 11) { forward4p_0(); forward4p(11 - 4); fwd128p(); return; }
		if (_ln == 12) { forward64p_0(); fwd64p(); return; }
		if (_ln == 13) { forward1024p_0(); fwd8p(); return; }
#endif
#if defined(CHECK_FUNC_3)
		if (_ln == 12) { forward4p_0(); forward4p(12 - 4); fwd256p(); return; }
		if (_ln == 13) { forward4p_0(); forward4p(13 - 4); fwd512p(); return; }
		if (_ln == 14) { forward4p_0(); forward1024p(14 - 12); fwd4p(); return; }
#endif
#if defined(CHECK_FUNC_4)
		if (_ln == 12) { forward4p_0(); fwd1024p(); return; }
		if (_ln == 13) { forward4p_0(); fwd2048p(); return; }
		if (_ln == 14) { forward4p_0(); fwd4096p(); return; }
#endif

#if defined(CHECK_RADIX4_FUNCTIONS)
		int lm = LN;
		lm -= 2; forward4p_0();
		while (lm > 3) { lm -= 2; forward4p(lm); }
		if (lm == 3) fwd8p(); else fwd4p();
		return;
#else
		if      (LN == 11) { forward64p_0(); fwd32p(); }
		else if (LN == 12) { forward64p_0(); fwd64p(); }
		else if (LN == 13) { forward64p_0(); fwd128p(); }
		else if (LN == 14) { forward64p_0(); fwd256p(); }
		else if (LN == 15) { forward64p_0(); fwd512p(); }
		else if (LN == 16) { forward64p_0(); fwd1024p(); }
		else if (LN == 17) { forward64p_0(); fwd2048p(); }
		else if (LN == 18) { forward256p_0(); fwd1024p(); }
		else if (LN == 19) { forward256p_0(); fwd2048p(); }
		else if (LN == 20) { forward256p_0(); fwd4096p(); }
		else if (LN == 21) { forward1024p_0(); fwd2048p(); }
		else if (LN == 22) { forward1024p_0(); fwd4096p(); }
		else if (LN == 23) { forward64p_0(); forward64p_11(); fwd2048p(); }
#endif
	}

	void carry_dup(const bool dup)
	{
		const int_32 idup = dup ? 1 : 0;
		_setKernelArg(_carry_dup, 3, sizeof(int_32), &idup);
		_executeKernel(_carry_dup, (1u << LN) / CARRY_LENGTH, 1u << _carry_shift[LN]);
		_executeKernel(_carry_complete, ((1u << LN) / CARRY_LENGTH) >> _carry_shift[LN]);
	}

	void carry_mul(const uint_32 a)
	{
		carry_dup(false);

		_setKernelArg(_mul_scalar, 3, sizeof(uint_32), &a);
		_executeKernel(_mul_scalar, (1u << LN) / CARRY_LENGTH, 1u << _carry_shift[LN]);
		_executeKernel(_carry_complete, ((1u << LN) / CARRY_LENGTH) >> _carry_shift[LN]);
	}

	void set(const uint_32 a)
	{
		_setKernelArg(_set, 1, sizeof(uint_32), &a);
		_executeKernel(_set, 1u << (LN - 2));
	}

	void copy(const size_t reg_y, const size_t reg_x)
	{
		if (reg_x == reg_y) return;
		const uint_32 ry = uint_32(reg_y), rx = uint_32(reg_x);
		_setKernelArg(_copy, 1, sizeof(uint_32), &ry);
		_setKernelArg(_copy, 2, sizeof(uint_32), &rx);
		_executeKernel(_copy, _prm_count << (LN - 2));
	}
};
