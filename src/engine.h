/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>
#include <vector>

#include "ocl.h"
#include "int_ext.h"

typedef uint_32		ZP;

#define	CARRY_LENGTH	4u

#define BLK16		8	// local size = 16 * BLK16 * sizeof(ZP) = 512, workgroup size = 16 / 8 * BLK16 = 16
#define BLK32		8	// local size = 32 * BLK32 * sizeof(ZP) = 1KB, workgroup size = 32 / 8 * BLK32 / 4 = 8
#define BLK64		8	// local size = 64 * BLK64 * sizeof(ZP) = 2KB, workgroup size = 64 / 8 * BLK64 / 4 = 16
#define BLK128		8	// local size = 128 * BLK128 * sizeof(ZP) = 4KB, workgroup size = 128 / 8 * BLK128 / 4 = 32
#define BLK256		8	// local size = 256 * BLK256 * sizeof(ZP) = 8KB, workgroup size = 256 / 8 * BLK256 / 4 = 64
#define BLK512		4
#define BLK1024		1	// local size = 1024 * BLK1024 * sizeof(ZP) = 4KB, workgroup size = 1024 / 8 * BLK1024 = 128
#define BLK2048		1	// local size = 2048 * BLK2048 * sizeof(ZP) = 8KB, workgroup size = 2048 / 8 * BLK2048 = 256

#define CHUNK64		8	// local size = 64 * CHUNK64 * sizeof(ZP) = 2KB, workgroup size = 64 / 8 * CHUNK64 = 64
#define CHUNK512	4	// local size = 512 * CHUNK512 * sizeof(ZP) = 8KB, workgroup size = 512 / 8 * CHUNK512 = 256

#define CREATE_KERNEL(name) _##name = create_kernel(#name);
#define CREATE_KERNEL_CARRY(name) _##name = create_kernel_carry(#name);

template<int LN>
class engine : public device
{
private:
	const size_t _prm_count, _pck_factor;
	const uint32_t _base;

	cl_mem _reg, _carry;

	cl_kernel _forward8 = nullptr, _backward8 = nullptr, _forward8_0 = nullptr, _backward8_0 = nullptr;
	cl_kernel _forward64_0 = nullptr, _backward64_0 = nullptr, _forward512_0 = nullptr, _backward512_0 = nullptr;
	cl_kernel _square2x4 = nullptr, _square4x2 = nullptr, _square8 = nullptr;
	cl_kernel _square16 = nullptr, _square32 = nullptr, _square64 = nullptr, _square128 = nullptr;
	cl_kernel _square256 = nullptr, _square512 = nullptr, _square1024 = nullptr, _square2048 = nullptr;
	cl_kernel _mul2x4 = nullptr, _mul4x2 = nullptr, _mul8 = nullptr;
	cl_kernel _mul16 = nullptr, _mul32 = nullptr, _mul64 = nullptr, _mul128 = nullptr;
	cl_kernel _mul256 = nullptr, _mul512 = nullptr, _mul1024 = nullptr, _mul2048 = nullptr;
	cl_kernel _fwd4x2 = nullptr, _fwd8 = nullptr;
	cl_kernel _fwd16 = nullptr, _fwd32 = nullptr, _fwd64 = nullptr, _fwd128 = nullptr;
	cl_kernel _fwd256 = nullptr, _fwd512 = nullptr, _fwd1024 = nullptr, _fwd2048 = nullptr;
	cl_kernel _carry_mul = nullptr, _carry_complete = nullptr;
	cl_kernel _set = nullptr, _copy = nullptr;

	std::vector<cl_kernel> _kernels;

	size_t _data_size, _cache_size;

	// _carry_shift[LN] = ilog2_32(uint32_t(std::min((size_t(1) << LN) / CARRY_LENGTH, size_t(256))))
	static constexpr int _carry_shift[24] = { 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };

public:
	engine(const platform & platform, const size_t d, const size_t prm_count, const size_t pck_factor, const uint32_t b, const bool verbose)
		: device(platform, d, verbose), _prm_count(prm_count), _pck_factor(pck_factor), _base(b) {}
	virtual ~engine() {}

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
		const size_t carry_size = n / CARRY_LENGTH * _pck_factor * sizeof(int_64);
		_reg = _createBuffer(CL_MEM_READ_WRITE, reg_size);
		_carry = _createBuffer(CL_MEM_READ_WRITE, carry_size);

		_data_size = reg_size + carry_size;
		_cache_size = 2 * size;	// R0 and w + wi, 1 <= s <= n / 4
	}

	void release_memory()
	{
#if defined(ocl_debug)
		std::cout << "Free gpu memory." << std::endl;
#endif
		_releaseBuffer(_reg);
		_releaseBuffer(_carry);
	}

///////////////////////////////

private:
	cl_kernel create_kernel(const char * const kernel_name)
	{
		cl_kernel kernel = _createKernel(kernel_name);
		_setKernelArg(kernel, 0, sizeof(cl_mem), &_reg);
		_kernels.push_back(kernel);
		return kernel;
	}

	cl_kernel create_kernel_carry(const char * const kernel_name)
	{
		cl_kernel kernel = create_kernel(kernel_name);
		_setKernelArg(kernel, 1, sizeof(cl_mem), &_carry);

		const uint32_t base = _base; const uint64_t base2 = base * uint64_t(base);
		const int base_shl_32 = __builtin_clzl(base);
		const uint32_t base_32 = base << base_shl_32;	// 2^32/2 <= base_32 < 2^32
		const uint32_t base_inv_32 = uint32_t((uint32_t(-1) | (uint64_t(~base_32) << 32)) / base_32);

		const int base2_shl_64 = __builtin_clzll(base2);
		const uint64_t base2_64 = base2 << base2_shl_64;	// 2^64/2 <= base2_64 < 2^64
		const uint64_t base2_inv_64 = uint64_t((uint64_t(-1) | (__uint128_t(~base2_64) << 64)) / base2_64);

		cl_ulong4 base_const;
		base_const.s[0] = base2_64;
		base_const.s[1] = base2_inv_64;
		base_const.s[2] = uint32_t(base2_shl_64) | (uint64_t(base_shl_32) << 32);
		base_const.s[3] = uint32_t(base_32) | (uint64_t(base_inv_32) << 32);

		_setKernelArg(kernel, 2, sizeof(cl_ulong4), &base_const);

		return kernel;
	}

public:
	void create_kernels()
	{
#if defined(ocl_debug)
		std::cout << "Create ocl kernels." << std::endl;
#endif
		if (LN >= 21)
		{
			CREATE_KERNEL(forward8);
			CREATE_KERNEL(backward8);
		}
		if (LN <= 12)
		{
			CREATE_KERNEL(forward8_0);
			CREATE_KERNEL(backward8_0);
		}
		if ((LN > 12) && (LN <= 16))
		{
			CREATE_KERNEL(forward64_0);
			CREATE_KERNEL(backward64_0);
		}
		if (LN > 16)
		{
			CREATE_KERNEL(forward512_0);
			CREATE_KERNEL(backward512_0);
		}

		if (LN == 4)
		{
			CREATE_KERNEL(square2x4);
			CREATE_KERNEL(mul2x4);
		}
		else if (LN == 5)
		{
			CREATE_KERNEL(square4x2);
			CREATE_KERNEL(mul4x2);
			CREATE_KERNEL(fwd4x2);
		}
		else if (LN == 6)
		{
			CREATE_KERNEL(square8);
			CREATE_KERNEL(mul8);
			CREATE_KERNEL(fwd8);
		}
		else if (LN == 7)
		{
			CREATE_KERNEL(square16);
			CREATE_KERNEL(mul16);
			CREATE_KERNEL(fwd16);
		}
		else if (LN == 8)
		{
			CREATE_KERNEL(square32);
			CREATE_KERNEL(mul32);
			CREATE_KERNEL(fwd32);
		}
		else if (LN == 9)
		{
			CREATE_KERNEL(square64);
			CREATE_KERNEL(mul64);
			CREATE_KERNEL(fwd64);
		}
		else if ((LN == 10) || (LN == 13))
		{
			CREATE_KERNEL(square128);
			CREATE_KERNEL(mul128);
			CREATE_KERNEL(fwd128);
		}
		else if ((LN == 11) || (LN == 14) || (LN == 17))
		{
			CREATE_KERNEL(square256);
			CREATE_KERNEL(mul256);
			CREATE_KERNEL(fwd256);
		}
		else if ((LN == 12) || (LN == 15) || (LN == 18) || (LN == 21))
		{
			CREATE_KERNEL(square512);
			CREATE_KERNEL(mul512);
			CREATE_KERNEL(fwd512);
		}
		else if ((LN == 16) || (LN == 19) || (LN == 22))
		{
			CREATE_KERNEL(square1024);
			CREATE_KERNEL(mul1024);
			CREATE_KERNEL(fwd1024);
		}
		else if ((LN == 20) || (LN == 23))
		{
			CREATE_KERNEL(square2048);
			CREATE_KERNEL(mul2048);
			CREATE_KERNEL(fwd2048);
		}

		CREATE_KERNEL_CARRY(carry_mul);
		CREATE_KERNEL_CARRY(carry_complete);

		CREATE_KERNEL(set);
		CREATE_KERNEL(copy);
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
	void read_memory(const size_t reg_i, ZP * const ptr, const size_t count = 1)
	{
		const size_t n = size_t(1) << LN;
		const size_t size = n * sizeof(ZP);
		_readBuffer(_reg, ptr, count * size, reg_i * size);
	}

	void write_memory(const size_t reg_i, const ZP * const ptr, const size_t count = 1)
	{
		const size_t n = size_t(1) << LN;
		const size_t size = n * sizeof(ZP);
		_writeBuffer(_reg, ptr, count * size, reg_i * size);
	}

///////////////////////////////

private:
	void execute_kernel(cl_kernel & kernel, const size_t wg_size = 0)
	{
		_executeKernel(kernel, _prm_count << (LN - 3), wg_size);
	}

	void execute_kernel_v4(cl_kernel & kernel, const size_t wg_size = 0)
	{
		if (LN >= 5) _executeKernel(kernel, _prm_count << (LN - 5), wg_size);
	}

	void execute_kernel_reg(cl_kernel & kernel, const size_t reg_x, const size_t wg_size = 0)
	{
		const uint_32 rx = uint_32(reg_x);
		_setKernelArg(kernel, 1, sizeof(uint_32), &rx);
		execute_kernel(kernel, wg_size);
	}

	void execute_kernel_reg_v4(cl_kernel & kernel, const size_t reg_x, const size_t wg_size = 0)
	{
		const uint_32 rx = uint_32(reg_x);
		_setKernelArg(kernel, 1, sizeof(uint_32), &rx);
		execute_kernel_v4(kernel, wg_size);
	}

public:
	void forward8(const size_t reg_x, const int lm, const size_t s)
	{
		const uint_32 rx = uint_32(reg_x), s32 = uint_32(s);
		const int_32 lm32 = int_32(lm);
		_setKernelArg(_forward8, 1, sizeof(uint_32), &rx);
		_setKernelArg(_forward8, 2, sizeof(int_32), &lm32);
		_setKernelArg(_forward8, 3, sizeof(uint_32), &s32);
		execute_kernel_v4(_forward8);
	}

	void backward8(const int lm, const size_t s)
	{
		const int_32 lm32 = int_32(lm); const uint_32 s32 = uint_32(s);
		_setKernelArg(_backward8, 1, sizeof(int_32), &lm32);
		_setKernelArg(_backward8, 2, sizeof(uint_32), &s32);
		execute_kernel_v4(_backward8);
	}

	void forward8_0(const size_t reg_x) { execute_kernel_reg_v4(_forward8_0, reg_x); }
	void backward8_0() { execute_kernel_v4(_backward8_0); }
	void forward64_0(const size_t reg_x) { execute_kernel_reg(_forward64_0, reg_x, 64 / 8 * CHUNK64); }
	void backward64_0() { execute_kernel(_backward64_0, 64 / 8 * CHUNK64); }
	void forward512_0(const size_t reg_x) { execute_kernel_reg(_forward512_0, reg_x, 512 / 8 * CHUNK512); }
	void backward512_0() { execute_kernel(_backward512_0, 512 / 8 * CHUNK512); }

	void square()
	{
		if      (LN == 4) execute_kernel(_square2x4);
		else if (LN == 5) execute_kernel(_square4x2);
		else if (LN == 6) execute_kernel(_square8);
		else if (LN == 7) execute_kernel(_square16, 16 / 8 * BLK16);
		else if (LN == 8) execute_kernel_v4(_square32, 32 / 8 * BLK32 / 4);	// TODO move / 4 to execute_kernel_v4
		else if (LN == 9) execute_kernel_v4(_square64, 64 / 8 * BLK64 / 4);
		else if ((LN == 10) || (LN == 13)) execute_kernel_v4(_square128, 128 / 8 * BLK128 / 4);	// 1 and 8 workgroups
		else if ((LN == 11) || (LN == 14) || (LN == 17)) execute_kernel_v4(_square256, 256 / 8 * BLK256 / 4);	// 1, 8 and 64 workgroups
		else if ((LN == 12) || (LN == 15) || (LN == 18) || (LN == 21)) execute_kernel_v4(_square512, 512 / 8 * BLK512 / 4);	// 2, 16, 128 and 1024 workgroups
		else if ((LN == 16) || (LN == 19) || (LN == 22)) execute_kernel(_square1024, 1024 / 8 * BLK1024);
		else if ((LN == 20) || (LN == 23)) execute_kernel(_square2048, 2048 / 8 * BLK2048);
	}

	void mul()
	{
		if      (LN == 4) execute_kernel(_mul2x4);
		else if (LN == 5) execute_kernel(_mul4x2);
		else if (LN == 6) execute_kernel(_mul8);
		else if (LN == 7) execute_kernel(_mul16, 16 / 8 * BLK16);
		else if (LN == 8) execute_kernel_v4(_mul32, 32 / 8 * BLK32 / 4);
		else if (LN == 9) execute_kernel_v4(_mul64, 64 / 8 * BLK64 / 4);
		else if ((LN == 10) || (LN == 13)) execute_kernel_v4(_mul128, 128 / 8 * BLK128 / 4);
		else if ((LN == 11) || (LN == 14) || (LN == 17)) execute_kernel_v4(_mul256, 256 / 8 * BLK256 / 4);
		else if ((LN == 12) || (LN == 15) || (LN == 18) || (LN == 21)) execute_kernel_v4(_mul512, 512 / 8 * BLK512 / 4);
		else if ((LN == 16) || (LN == 19) || (LN == 22)) execute_kernel(_mul1024, 1024 / 8 * BLK1024);
		else if ((LN == 20) || (LN == 23)) execute_kernel(_mul2048, 2048 / 8 * BLK2048);
	}

	void fwd()
	{
		if      (LN == 4) {} // 2x4
		else if (LN == 5) execute_kernel(_fwd4x2);
		else if (LN == 6) execute_kernel(_fwd8);
		else if (LN == 7) execute_kernel(_fwd16);
		else if (LN == 8) execute_kernel_v4(_fwd32, 32 / 8 * BLK32 / 4);
		else if (LN == 9) execute_kernel_v4(_fwd64, 64 / 8 * BLK64 / 4);
		else if ((LN == 10) || (LN == 13)) execute_kernel_v4(_fwd128, 128 / 8 * BLK128 / 4);
		else if ((LN == 11) || (LN == 14) || (LN == 17)) execute_kernel_v4(_fwd256, 256 / 8 * BLK256 / 4);
		else if ((LN == 12) || (LN == 15) || (LN == 18) || (LN == 21)) execute_kernel_v4(_fwd512, 512 / 8 * BLK512 / 4);
		else if ((LN == 16) || (LN == 19) || (LN == 22)) execute_kernel(_fwd1024, 1024 / 8 * BLK1024);
		else if ((LN == 20) || (LN == 23)) execute_kernel(_fwd2048, 2048 / 8 * BLK2048);
	}

	void carry_mul(const uint_32 a)
	{
		_setKernelArg(_carry_mul, 3, sizeof(uint_32), &a);
		_executeKernel(_carry_mul, (1u << LN) / CARRY_LENGTH, 1u << _carry_shift[LN]);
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
		_executeKernel(_copy, 1u << (LN - 2)); // TODO prm_count << (LN - 2)
	}
};
