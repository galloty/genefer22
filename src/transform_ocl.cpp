/*
Copyright 2022, Yves Gallot

genefer is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#include <stdexcept>
#include <cmath>

#include "transformGPU.h"

inline void get_base_min_max(uint_32 & base_min, uint_32 & base_max, const size_t K, const uint32_t m, const size_t pck_factor, const double P_2)
{
	// const int 2^n = 2^m / pck_factor;
	const size_t N = (1u << m) / pck_factor;

	// Let K be the number of primes, B = base^pck_factor,
	// l be the output of the CRT and f be the sum including duplication and carry. We have the conditions:
	//  - l <= N * (B - 1)^2 < P_2
	//  - f = 2 * l + f / B < {(2^32)^K} / 2
	// If l <= N * (B - 1)^2 then f <= 2 * N * (B - 1)^2 / (1 - 1 / B) = 2 * N * (B - 1) * B.
	// The second condition is
	// - 2 * N * (B - 1) * B < {(2^32)^K} / 2
	// We must have:
	// - B < sqrt(P_2 / N) + 1
	// - B < sqrt({(2^32)^K} / {4*N})
	// The max remainder at the end of the first carry stage is r = f / B <= 2 * N * (B - 1).
	// If r + B - 1 < B^2 then the next remainders satisfie the conditions r' < B, r" < 2.
	// If 2 * N <= B then r <= 2 * N * (B - 1) => r <= B^2 - B.

	const double B_cond1 = std::sqrt(P_2 / N) + 1, B_cond2 = std::sqrt(std::pow(2.0, 32 * K) / (4 * N));
	const double B_max = std::min(B_cond1, B_cond2);
	const double B_min = 2.0 * N;

	const double b_max = std::pow(B_max, 1.0 / pck_factor), b_min = std::pow(B_min, 1.0 / pck_factor);
	base_max = (b_max >= 2000000000u) ? 2000000000u : uint_32(b_max);
	base_min = (b_min <= 2u) ? 2u : uint_32(b_min);
}

inline int get_ls_max(const size_t K)
{
	int s = -1; for (size_t k = K - 1; k != 0; k /= 2) ++s;
	return s;
}

inline void get_best_param_set(const uint32_t b, const uint32_t m, size_t & prm_count, int & lpck_factor, const bool verbose = false)
{
	struct S { size_t K; int ls; uint_32 base_min; uint_32 base_max; uint64_t c_ntt, c_crt; };
	std::vector<S> vec;

	double p_2 = double(Mod::P[0]) / 2;
	for (size_t K = 2; K <= 7; ++K)	// Mod::PSIZE
	{
		p_2 *= double(Mod::P[K - 1]);

		for (int ls = 0; ls <= get_ls_max(K); ++ls)
		{
			const int ln = int(m) - ls;
#if defined(SHORT_FUNC)
			if ((ln < 4) || (ln > 23)) continue;
#else
			if ((ln < 11) || (ln > 23)) continue;
#endif
			uint_32 base_min, base_max; get_base_min_max(base_min, base_max, K, m, 1u << ls, p_2);
			if ((base_min <= b) && (b <= base_max))
			{
				const uint64_t c_ntt = K * uint64_t(ln) * uint64_t(1u << ln);
				const uint64_t c_crt = 2 * K * K * uint64_t(1u << ln);	// TODO weight NTT/CRT complexity
				S s; s.K = K; s.ls = ls; s.base_min = base_min; s.base_max = base_max; s.c_ntt = c_ntt; s.c_crt = c_crt; vec.push_back(s);
			}
		}
	}

	std::sort(vec.begin(), vec.end(), [](const S & a, const S & b) { return a.c_ntt + a.c_crt < b.c_ntt + b.c_crt; });

	if (verbose)
	{
		for (const S & s : vec)
		{
			std::cout << s.K << "\t" << (1u << s.ls) << "\t" << s.base_min << "\t" << s.base_max << "\t" << s.c_ntt << "\t" << s.c_crt
				<< "\t" << std::lrint(s.c_crt * 100.0 / (s.c_ntt + s.c_crt)) << "%" << std::endl;
			if ((s.K == 3) && (s.ls == 0)) break;
		}
	}

	prm_count = vec[0].K; lpck_factor = vec[0].ls;
}

transform * transform::create_ocl(const uint32_t b, const uint32_t m, const bool isBoinc, const size_t device, const size_t num_regs,
								  const cl_platform_id boinc_platform_id, const cl_device_id boinc_device_id, const bool verbose)
{
	// static const uint_32 b_max[13] = { 1024, 1024, 1024, 1024, 630000000, 520000000, 100000000, 30000000, 8000000, 2800000, 700000, 200000, 100000 };
	// for (uint32_t m = 12; m <= 24; ++m)
	// {
	// 	std::cout << m << std::endl;
	// 	size_t prm_count; int lpck_factor; get_best_param_set(b_max[m - 12], m, prm_count, lpck_factor, true);
	// 	std::cout << std::endl;
	// }
	// exit(0);

	// size_t prm_count; int lpck_factor; get_best_param_set(4500, 12, prm_count, lpck_factor, true); exit(0);

	// const int lpck_factor = 2;
	// const size_t prm_count = 6;

	// double p_2 = double(Mod::P[0]) / 2; for (size_t K = 2; K <= prm_count; ++K) p_2 *= double(Mod::P[K - 1]);
	// for (uint32_t m = 14; m <= 23; ++m)
	// {
	// 	uint_32 base_min, base_max; get_base_min_max(base_min, base_max, prm_count, m, 1u << lpck_factor, p_2);
	// 	std::cout << m << ": " << base_min << ", " << base_max << std::endl;
	// }
	// exit(0);

	size_t prm_count; int lpck_factor; get_best_param_set(b, m, prm_count, lpck_factor);
	// std::cout << prm_count << ", " << (1u << lpck_factor) << ": " << std::endl;

	const size_t pck_factor = 1u << lpck_factor;
	const int ln = int(m) - lpck_factor;

	transform * p_transform = nullptr;
#if defined(SHORT_FUNC)
	if      (ln ==  4) p_transform = new transformGPU<4>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  5) p_transform = new transformGPU<5>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  6) p_transform = new transformGPU<6>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  7) p_transform = new transformGPU<7>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  8) p_transform = new transformGPU<8>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln ==  9) p_transform = new transformGPU<9>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
	else if (ln == 10) p_transform = new transformGPU<10>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
#endif
	if      (ln == 11) p_transform = new transformGPU<11>(b, m, prm_count, pck_factor, isBoinc, device, num_regs, boinc_platform_id, boinc_device_id, verbose);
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
}
