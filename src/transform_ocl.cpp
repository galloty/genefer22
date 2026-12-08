/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#include <stdexcept>
#include <cmath>

// #define PCK	true

#if defined(PCK)
#include "transformGPUpck.h"
#else
#include "transformGPU.h"
#endif

#if defined(PCK)

inline uint_32 get_base_max(const uint32_t m, const size_t pck_factor, const double P_2)
{
	// const int 2^n = 2^m / pck_factor;
	const size_t N = (1u << m) / pck_factor;

	// N * base_pck^2 < P_2
	const double base_pck = std::sqrt(P_2 / N);

	// base_pck = base^pck_factor
	const double base = std::pow(base_pck, 1.0 / pck_factor);
	return (base > 2000000000) ? 2000000000 : uint_32(base);
}

inline int get_ls_max(const size_t K)
{
	int s = -1; for (size_t k = K - 1; k != 0; k /= 2) ++s;
	return s;
}

inline void get_best_param_set(const uint32_t b, const uint32_t m, size_t & prm_count, int & lpck_factor)
{
	uint64_t c_min = uint64_t(-1); size_t K_min = 0; int ls_min = 0;

	double p_2 = double(Mod::P[0]) / 2;
	for (size_t K = 2; K <= 4; ++K)	// Mod::PSIZE
	{
		p_2 *= double(Mod::P[K - 1]);

		for (int ls = 0; ls <= get_ls_max(K); ++ls)
		{
			const int ln = int(m) - ls;
			const uint_32 base_max = get_base_max(m, 1u << ls, p_2);
			// std::cout << K << ", " << (1u << ls) << ", " << base_max;
			if (base_max >= b)
			{
				const uint64_t c = (K * uint64_t(ln) + K * K) * uint64_t(1u << ln);	// TODO weight NTT/CRT complexity
				if (c < c_min) { c_min = c; K_min = K; ls_min = ls; }
				// std::cout << ", " << c;
			}
			// std::cout << std::endl;
		}
	}

	prm_count = K_min; lpck_factor = ls_min;
}

#else

// inline uint64_t bt12(const double pp_2N)
// {
// 	uint64_t b = static_cast<uint64_t>(sqrt(pp_2N));
// 	if (b % 2 == 1) --b;
// 	if ((b * double(b) >= pp_2N) || ((b + 2) * double(b + 2) < pp_2N)) std::cout << "ERROR! ";
// 	return b;
// }

#endif

transform * transform::create_ocl(const uint32_t b, const uint32_t m, const bool isBoinc, const size_t device, const size_t num_regs,
								  const cl_platform_id boinc_platform_id, const cl_device_id boinc_device_id, const bool verbose)
{
#if defined(PCK)

	// static const uint_32 b_max[8] = { 630000000, 520000000, 100000000, 30000000, 8000000, 2800000, 700000, 200000 };
	// for (uint32_t m = 16; m <= 23; ++m)
	// {
	// 	size_t prm_count; int lpck_factor; get_best_param_set(b_max[m - 16], m, prm_count, lpck_factor);
	// 	std::cout << m << ": " << prm_count << ", " << (1u << lpck_factor) << std::endl;
	// }
	// exit(0);

	// const int lpck_factor = 1;
	// const size_t prm_count = 3;

	// double p_2 = double(Mod::P[0]) / 2; for (size_t K = 2, K_max = prm_count; K <= K_max; ++K) p_2 *= double(Mod::P[K - 1]);
	// std::cout << prm_count << ", " << pck_factor << ": " << get_base_max(m, pck_factor, p_2) << std::endl;

	size_t prm_count; int lpck_factor; get_best_param_set(b, m, prm_count, lpck_factor);
	// std::cout << prm_count << ", " << (1u << lpck_factor) << ": " << std::endl;

	const size_t pck_factor = 1u << lpck_factor;
	const int ln = int(m) - lpck_factor;

	transform * p_transform = nullptr;
	if      (ln ==  4) p_transform = new transformGPU<4>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  5) p_transform = new transformGPU<5>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  6) p_transform = new transformGPU<6>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  7) p_transform = new transformGPU<7>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  8) p_transform = new transformGPU<8>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  9) p_transform = new transformGPU<9>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 10) p_transform = new transformGPU<10>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 11) p_transform = new transformGPU<11>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 12) p_transform = new transformGPU<12>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 13) p_transform = new transformGPU<13>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 14) p_transform = new transformGPU<14>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 15) p_transform = new transformGPU<15>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 16) p_transform = new transformGPU<16>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 17) p_transform = new transformGPU<17>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 18) p_transform = new transformGPU<18>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 19) p_transform = new transformGPU<19>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 20) p_transform = new transformGPU<20>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 21) p_transform = new transformGPU<21>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 22) p_transform = new transformGPU<22>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 23) p_transform = new transformGPU<23>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	return p_transform;

#else

	// NTT limits
	// for (int m = 11; m <= 23; ++m)
	// {
	// 	std::cout << m << ": ";
	// 	std::cout << bt12(P1S * double(P2S) / 2 / (1 << m));
	// 	std::cout << ", " << bt12(P1U * double(P2U) / 2 / (1 << m));
	// 	std::cout << ", " << std::min(bt12(P1S * double(P2S) * P3S / 2 / (1 << m)), uint64_t(P3S / 2));
	// 	std::cout << ", " << std::min(bt12(P1U * double(P2U) * P3U / 2 / (1 << m)), uint64_t(P3U / 2));
	// 	std::cout << "." << std::endl;
	// }

	transform * pTransform = nullptr;
	if (b * static_cast<uint64_t>(b) < (P1S * static_cast<uint64_t>(P2S) / 2) / (size_t(1) << m))
	{
		pTransform = new transformGPUs<2, false>(b, m, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	}
	else if (b * static_cast<uint64_t>(b) < (P1U * static_cast<uint64_t>(P2U) / 2) / (size_t(1) << m))
	{
		pTransform = new transformGPUs<2, true>(b, m, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	}
	else if (b <= 1000000000)
	{
		pTransform = new transformGPUs<3, false>(b, m, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	}
	else
	{
		pTransform = new transformGPUs<3, true>(b, m, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	}
	return pTransform;
#endif
}
