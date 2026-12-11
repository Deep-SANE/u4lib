// protection against multiple header file inclusion
#ifndef U4LIB_U4_U9COEFFS_H
#define U4LIB_U4_U9COEFFS_H

#include <cmath>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

#ifdef TIME_U4U9
#include <chrono>
#endif

#include <Eigen/Dense>

#include "U4decomposition.h"
#include "U4_U6Z6Coeffs.h"
#include "U4basis.h"
#include "internal/U4analytical.h"

#include <U3_U9Coeffs.h>
#include <ND.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Racah.h>

namespace u4
{
  namespace detail
  {
    // Fetch a U(4) U6 coefficient (cached or direct depending on build flags).
    inline U4U6<coeffs_t>
    fetch_u4u6(const u4::irrep& A, const u4::irrep& B, const u4::irrep& ABC,
               const u4::irrep& C, const u4::irrep& AB, int eAB, int eAB_C,
               const u4::irrep& BC, int eBC, int eA_BC)
    {
#if defined(U4LIB_ENABLE_U4U6_CACHE) && defined(U4LIB_ENABLE_U4Z6_CACHE)
      return u4::u4u6db().get_U4U6(A, B, ABC, C, AB, eAB, eAB_C, BC, eBC,
                                   eA_BC);
#else
      auto gA = u4::gelfandBasis(A), gB = u4::gelfandBasis(B),
           gABC = u4::gelfandBasis(ABC), gC = u4::gelfandBasis(C),
           gAB = u4::gelfandBasis(AB), gBC = u4::gelfandBasis(BC);
      return u4::U6(A, gA, B, gB, ABC, gABC, C, gC, AB, gAB, eAB, eAB_C, BC,
                    gBC, eBC, eA_BC);
#endif
    }

    // Fetch a U(4) Z6 coefficient (cached or direct depending on build flags).
    inline U4Z6<coeffs_t>
    fetch_u4z6(const u4::irrep& B, const u4::irrep& A, const u4::irrep& ABC,
               const u4::irrep& C, const u4::irrep& AB, int eAB, int eAB_C,
               const u4::irrep& AC, int eAC, int eAC_B)
    {
#if defined(U4LIB_ENABLE_U4U6_CACHE) && defined(U4LIB_ENABLE_U4Z6_CACHE)
      return u4::u4z6db().get_U4Z6(B, A, ABC, C, AB, eAB, eAB_C, AC, eAC,
                                   eAC_B);
#else
      auto gB = u4::gelfandBasis(B), gA = u4::gelfandBasis(A),
           gABC = u4::gelfandBasis(ABC), gC = u4::gelfandBasis(C),
           gAB = u4::gelfandBasis(AB), gAC = u4::gelfandBasis(AC);
      return u4::Z6(B, gB, A, gA, ABC, gABC, C, gC, AB, gAB, eAB, eAB_C, AC,
                    gAC, eAC, eAC_B);
#endif
    }

    // Fetch the m x m interchange matrix Phi(X, Y; Z) = Z6(X, 0, Z, Y; X, Y).
    inline U4Z6<coeffs_t>
    fetch_u4phi(const u4::irrep& X, const u4::irrep& Y, const u4::irrep& Z,
                int m)
    {
      if (m == 1)
      {
        U4Z6<coeffs_t> p(1, 1, 1, 1);
        p[0] = phi4(X, Y, Z);
        return p;
      }
      const u4::irrep z4(0, 0, 0);
      return fetch_u4z6(X, z4, Z, Y, X, 1, m, Y, 1, m);
    }

    // Fill an m x m identity block into a U4U9 buffer (zero-initialized).
    inline void fill_u4u9_identity_pair(
        U4U9<coeffs_t>& U, int eAC, int eBD, int eAB_CD, int eAB, int eCD,
        int eAC_BD, int mode)
    {
      if (mode == 0)
      {
        for (int i = 0; i < eAC; ++i) U(i, 0, i, 0, 0, 0) = 1.0;
      }
      else if (mode == 1)
      {
        for (int i = 0; i < eBD; ++i) U(0, i, i, 0, 0, 0) = 1.0;
      }
      else if (mode == 2)
      {
        for (int i = 0; i < eCD; ++i) U(0, 0, 0, 0, i, i) = 1.0;
      }
      else if (mode == 3)
      {
        for (int i = 0; i < eAB; ++i) U(0, 0, 0, i, 0, i) = 1.0;
      }
      else
      {
        for (int i = 0; i < eAB_CD; ++i) U(0, 0, i, 0, 0, i) = 1.0;
      }
    }

    // Check if any of the 9 irreps is SU(4)-scalar and compute U9 in O(1)
    // 6-irrep calls without summing over intermediate irreps (all m >= 1).
    inline bool
    try_u4u9_zero(const u4::irrep& A, const u4::irrep& B, const u4::irrep& C,
                  const u4::irrep& D, const u4::irrep& AB, const u4::irrep& CD,
                  const u4::irrep& AC, const u4::irrep& BD,
                  const u4::irrep& ABCD, int eAB, int eCD, int eAB_CD, int eAC,
                  int eBD, int eAC_BD, U4U9<coeffs_t>& U)
    {
      const bool zA = is_scalar(A), zB = is_scalar(B), zC = is_scalar(C),
                 zD = is_scalar(D);
      const bool zAB = is_scalar(AB), zCD = is_scalar(CD), zAC = is_scalar(AC),
                 zBD = is_scalar(BD), zABCD = is_scalar(ABCD);
      if (!(zA || zB || zC || zD || zAB || zCD || zAC || zBD || zABCD))
        return false;

      // Two-zero pairs of {A, B, C, D} (all multiplicities):
      if (zB && zD) { fill_u4u9_identity_pair(U, eAC, eBD, eAB_CD, eAB, eCD, eAC_BD, 0); return true; }
      if (zA && zC) { fill_u4u9_identity_pair(U, eAC, eBD, eAB_CD, eAB, eCD, eAC_BD, 1); return true; }
      if (zA && zB) { fill_u4u9_identity_pair(U, eAC, eBD, eAB_CD, eAB, eCD, eAC_BD, 2); return true; }
      if (zC && zD) { fill_u4u9_identity_pair(U, eAC, eBD, eAB_CD, eAB, eCD, eAC_BD, 3); return true; }
      if (zB && zC) { fill_u4u9_identity_pair(U, eAC, eBD, eAB_CD, eAB, eCD, eAC_BD, 4); return true; }
      if (zA && zD)
      {
        const auto phi = fetch_u4phi(B, C, ABCD, eAB_CD);
        for (int ic = 0; ic < eAB_CD; ++ic)
          for (int iff = 0; iff < eAC_BD; ++iff)
            U(0, 0, ic, 0, 0, iff) = phi(0, ic, 0, iff);
        return true;
      }

      // Single-zero reductions (all 9 positions, all multiplicities):
      if (zD)
      {
        const auto z6 = fetch_u4z6(B, A, ABCD, C, AB, eAB, eAB_CD, AC, eAC, eAC_BD);
        for (int d = 0; d < eAC; ++d)
          for (int c = 0; c < eAB_CD; ++c)
            for (int a = 0; a < eAB; ++a)
              for (int f = 0; f < eAC_BD; ++f)
                U(d, 0, c, a, 0, f) = z6(a, c, d, f);
        return true;
      }
      if (zB)
      {
        const auto u6 = fetch_u4u6(A, C, ABCD, D, AC, eAC, eAC_BD, CD, eCD, eAB_CD);
        for (int d = 0; d < eAC; ++d)
          for (int c = 0; c < eAB_CD; ++c)
            for (int b = 0; b < eCD; ++b)
              for (int f = 0; f < eAC_BD; ++f)
                U(d, 0, c, 0, b, f) = u6(d, f, b, c);
        return true;
      }
      if (zC)
      {
        const auto u6 = fetch_u4u6(A, B, ABCD, D, AB, eAB, eAB_CD, BD, eBD, eAC_BD);
        for (int e = 0; e < eBD; ++e)
          for (int c = 0; c < eAB_CD; ++c)
            for (int a = 0; a < eAB; ++a)
              for (int f = 0; f < eAC_BD; ++f)
                U(0, e, c, a, 0, f) = u6(a, c, e, f);
        return true;
      }
      if (zA)
      {
        const auto z6_core = fetch_u4z6(C, D, ABCD, B, CD, eCD, eAB_CD, BD, eBD, eAC_BD);
        if (eCD == 1 && eAB_CD == 1 && eBD == 1 && eAC_BD == 1)
        {
          U(0, 0, 0, 0, 0, 0) =
              phi4(C, D, CD) * phi4(B, CD, ABCD) * phi4(D, B, BD) *
              phi4(BD, C, ABCD) * z6_core(0, 0, 0, 0);
          return true;
        }
        const auto pCD = fetch_u4phi(C, D, CD, eCD);
        const auto pBCD = fetch_u4phi(B, CD, ABCD, eAB_CD);
        const auto pDB = fetch_u4phi(D, B, BD, eBD);
        const auto pBDC = fetch_u4phi(BD, C, ABCD, eAC_BD);
        for (int e = 0; e < eBD; ++e)
          for (int c = 0; c < eAB_CD; ++c)
            for (int b = 0; b < eCD; ++b)
              for (int f = 0; f < eAC_BD; ++f)
              {
                double val = 0.0;
                for (int bp = 0; bp < eCD; ++bp)
                  for (int cp = 0; cp < eAB_CD; ++cp)
                    for (int ep = 0; ep < eBD; ++ep)
                      for (int fp = 0; fp < eAC_BD; ++fp)
                        val += pCD(0, b, 0, bp) * pBCD(0, c, 0, cp) *
                               z6_core(bp, cp, ep, fp) *
                               pDB(0, ep, 0, e) * pBDC(0, fp, 0, f);
                U(0, e, c, 0, b, f) = val;
              }
        return true;
      }
      const u4::irrep z4(0, 0, 0);
      if (zAB)
      {
        const int eAC_B = u4::Eta(AC, B, C);
        const auto z6 = fetch_u4z6(B, A, C, C, z4, 1, 1, AC, eAC, eAC_B);
        const auto u6 = fetch_u4u6(AC, B, CD, D, C, eAC_B, eCD, BD, eBD, eAC_BD);
        for (int d = 0; d < eAC; ++d)
          for (int e = 0; e < eBD; ++e)
            for (int b = 0; b < eCD; ++b)
              for (int f = 0; f < eAC_BD; ++f)
              {
                double val = 0.0;
                for (int x = 0; x < eAC_B; ++x)
                  val += z6(0, 0, d, x) * u6(x, b, e, f);
                U(d, e, 0, 0, b, f) = val;
              }
        return true;
      }
      if (zAC)
      {
        const int eAB_C = u4::Eta(AB, C, B);
        const auto z6 = fetch_u4z6(C, A, B, B, z4, 1, 1, AB, eAB, eAB_C);
        const auto u6 = fetch_u4u6(AB, C, BD, D, B, eAB_C, eBD, CD, eCD, eAB_CD);
        for (int e = 0; e < eBD; ++e)
          for (int c = 0; c < eAB_CD; ++c)
            for (int a = 0; a < eAB; ++a)
              for (int b = 0; b < eCD; ++b)
              {
                double val = 0.0;
                for (int x = 0; x < eAB_C; ++x)
                  val += z6(0, 0, a, x) * u6(x, e, b, c);
                U(0, e, c, a, b, 0) = val;
              }
        return true;
      }
      if (zCD)
      {
        const int eAC_D = u4::Eta(AC, D, A);
        const auto z6 = fetch_u4z6(D, C, A, A, z4, 1, 1, AC, eAC, eAC_D);
        const auto u6 = fetch_u4u6(AC, D, AB, B, A, eAC_D, eAB, BD, eBD, eAC_BD);
        const auto pCA = fetch_u4phi(C, A, AC, eAC);
        const auto pDB = fetch_u4phi(D, B, BD, eBD);
        for (int d = 0; d < eAC; ++d)
          for (int e = 0; e < eBD; ++e)
            for (int a = 0; a < eAB; ++a)
              for (int f = 0; f < eAC_BD; ++f)
              {
                double val = 0.0;
                for (int dp = 0; dp < eAC; ++dp)
                  for (int ep = 0; ep < eBD; ++ep)
                  {
                    double u_ab0 = 0.0;
                    for (int x = 0; x < eAC_D; ++x)
                      u_ab0 += z6(0, 0, dp, x) * u6(x, a, ep, f);
                    val += pCA(0, dp, 0, d) * pDB(0, ep, 0, e) * u_ab0;
                  }
                U(d, e, 0, a, 0, f) = val;
              }
        return true;
      }
      if (zBD)
      {
        const int eAB_D = u4::Eta(AB, D, A);
        const auto z6 = fetch_u4z6(D, B, A, A, z4, 1, 1, AB, eAB, eAB_D);
        const auto u6 = fetch_u4u6(AB, D, AC, C, A, eAB_D, eAC, CD, eCD, eAB_CD);
        const auto pBA = fetch_u4phi(B, A, AB, eAB);
        const auto pDC = fetch_u4phi(D, C, CD, eCD);
        for (int d = 0; d < eAC; ++d)
          for (int c = 0; c < eAB_CD; ++c)
            for (int a = 0; a < eAB; ++a)
              for (int b = 0; b < eCD; ++b)
              {
                double val = 0.0;
                for (int ap = 0; ap < eAB; ++ap)
                  for (int bp = 0; bp < eCD; ++bp)
                  {
                    double u_ab0 = 0.0;
                    for (int x = 0; x < eAB_D; ++x)
                      u_ab0 += z6(0, 0, ap, x) * u6(x, d, bp, c);
                    val += pBA(0, ap, 0, a) * pDC(0, bp, 0, b) * u_ab0;
                  }
                U(d, 0, c, a, b, 0) = val;
              }
        return true;
      }
      // ABCD = 0 -> unique intermediate ABC = D*
      {
        const u4::irrep ABC = D.conjugate();
        const int x_max = u4::Eta(AC, B, ABC);
        const int y_max = u4::Eta(AB, C, ABC);
        const auto u6_1 = fetch_u4u6(AC, B, z4, D, ABC, x_max, 1, BD, eBD, 1);
        const auto u6_2 = fetch_u4u6(AB, C, z4, D, ABC, y_max, 1, CD, eCD, 1);
        const auto z6 = fetch_u4z6(B, A, ABC, C, AB, eAB, y_max, AC, eAC, x_max);
        for (int d = 0; d < eAC; ++d)
          for (int e = 0; e < eBD; ++e)
            for (int a = 0; a < eAB; ++a)
              for (int b = 0; b < eCD; ++b)
              {
                double val = 0.0;
                for (int x = 0; x < x_max; ++x)
                  for (int y = 0; y < y_max; ++y)
                    val += z6(a, y, d, x) * u6_1(x, 0, e, 0) * u6_2(y, 0, b, 0);
                U(d, e, 0, a, b, 0) = val;
              }
        return true;
      }
    }
  } // namespace detail

  // input by users: u4a, u4b, u4c, u4d, u4ab, u4cd, u4ac, u4bd, u4abcd
  // all normalized
  inline auto
  U9(const u4::irrep& u4A, const std::vector<u4::gelfand>& gArrA,
     const u4::irrep& u4B, const std::vector<u4::gelfand>& gArrB,
     const u4::irrep& u4C, const std::vector<u4::gelfand>& gArrC,
     const u4::irrep& u4D, const std::vector<u4::gelfand>& gArrD,
     const u4::irrep& u4AB, const std::vector<u4::gelfand>& gArrAB,
     const u4::irrep& u4CD, const std::vector<u4::gelfand>& gArrCD,
     const u4::irrep& u4AC, const std::vector<u4::gelfand>& gArrAC,
     const u4::irrep& u4BD, const std::vector<u4::gelfand>& gArrBD,
     const u4::irrep& u4ABCD, const std::vector<u4::gelfand>& gArrABCD,
     int etaABmax, int etaCDmax, int etaAB_CDmax, int etaACmax, int etaBDmax,
     int etaAC_BDmax)
  {
#ifdef TIME_U4U9
    static std::chrono::duration<double> u4u9_time(0);
    static double u4u9_last_print = 0.0;
    auto start = std::chrono::high_resolution_clock::now();
#endif

    auto& u4u6db = u4::u4u6db();
    auto& u4z6db = u4::u4z6db();
/*
    std::vector<double> U(etaACmax * etaBDmax * etaAB_CDmax * etaABmax *
                              etaCDmax * etaAC_BDmax,
                          0.0);
*/
    U4U9<coeffs_t> U(etaACmax, etaBDmax, etaAB_CDmax,
                     etaABmax, etaCDmax, etaAC_BDmax);

    // Fast path for any two-zero or single-zero irrep (O(1) 6-irrep calls,
    // zero intermediate-irrep loop, valid for all multiplicities).
    if (detail::try_u4u9_zero(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD,
                              u4ABCD, etaABmax, etaCDmax, etaAB_CDmax,
                              etaACmax, etaBDmax, etaAC_BDmax, U))
    {
      for (size_t i = 0; i < U.size(); ++i)
        if (std::fabs(U[i]) < 1e-14) U[i] = 0.0;
      return U;
    }

    // Reuse the identical 2-GEMM dynamic-order contractor from u3lib.
    u3::detail::U9Contractor contractor(etaABmax, etaCDmax, etaAB_CDmax,
                                        etaACmax, etaBDmax, etaAC_BDmax);

    // Enumerate intermediate ABC irreps using whichever of the three channels
    // (AB x C, AC x B, ABCD x D*) has the smallest factor dimension.
    const int d1 = std::min(u4AB.dim(), u4C.dim());
    const int d2 = std::min(u4AC.dim(), u4B.dim());
    const int d3 = std::min(u4ABCD.dim(), u4D.dim());

    u4::irreps u4AB_C;
    std::vector<int> mult_cand;
    int cand_mode = 0;
    if (d3 <= d1 && d3 <= d2)
    {
      auto [irr, mult] = u4::decomposition(u4ABCD, u4D.conjugate());
      u4AB_C = std::move(irr);
      mult_cand = std::move(mult);
      cand_mode = 2;
    }
    else if (d2 < d1)
    {
      auto [irr, mult] = u4::decomposition(u4AC, u4B);
      u4AB_C = std::move(irr);
      mult_cand = std::move(mult);
      cand_mode = 1;
    }
    else
    {
      auto [irr, mult] = u4::decomposition(u4AB, u4C);
      u4AB_C = std::move(irr);
      mult_cand = std::move(mult);
      cand_mode = 0;
    }

    for (size_t i = 0; i < u4AB_C.size(); i++)
    {
      const int etamaxAC_B =
          (cand_mode == 1) ? mult_cand[i] : u4::Eta(u4AC, u4B, u4AB_C[i]);
      if (etamaxAC_B == 0) continue;

      const int etamaxAB_C =
          (cand_mode == 0) ? mult_cand[i] : u4::Eta(u4AB, u4C, u4AB_C[i]);
      if (etamaxAB_C == 0) continue;

      const int etaABC_Dmax =
          (cand_mode == 2) ? mult_cand[i] : u4::Eta(u4AB_C[i], u4D, u4ABCD);
      if (etaABC_Dmax == 0) continue;

#if defined(U4LIB_ENABLE_U4U6_CACHE) && defined(U4LIB_ENABLE_U4Z6_CACHE)
      const auto U6_1 = u4u6db.get_U4U6(u4AC, u4B, u4ABCD, u4D,
                                        u4AB_C[i], etamaxAC_B, etaABC_Dmax,
                                        u4BD, etaBDmax, etaAC_BDmax);
      if (U6_1.empty()) continue;

      const auto U6_2 = u4u6db.get_U4U6(u4AB, u4C, u4ABCD, u4D,
                                        u4AB_C[i], etamaxAB_C, etaABC_Dmax,
                                        u4CD, etaCDmax, etaAB_CDmax);
      if (U6_2.empty()) continue;

      const auto Z6 = u4z6db.get_U4Z6(u4B, u4A, u4AB_C[i], u4C, 
                                      u4AB, etaABmax, etamaxAB_C,
                                      u4AC, etaACmax, etamaxAC_B);
      if (Z6.empty()) continue;
#else
      u4::gelfands gArrABC = u4::gelfandBasis(u4AB_C[i]);

      const auto U6_1 =
          u4::U6(u4AC, gArrAC, u4B, gArrB, u4ABCD, gArrABCD, u4D, gArrD,
                 u4AB_C[i], gArrABC, etamaxAC_B, etaABC_Dmax, u4BD, gArrBD,
                 etaBDmax, etaAC_BDmax);

      const auto U6_2 =
          u4::U6(u4AB, gArrAB, u4C, gArrC, u4ABCD, gArrABCD, u4D, gArrD,
                 u4AB_C[i], gArrABC, etamaxAB_C, etaABC_Dmax, u4CD, gArrCD,
                 etaCDmax, etaAB_CDmax);

      const auto Z6 =
          u4::Z6(u4B, gArrB, u4A, gArrA, u4AB_C[i], gArrABC, u4C, gArrC, u4AB,
                 gArrAB, etaABmax, etamaxAB_C, u4AC, gArrAC, etaACmax,
                 etamaxAC_B);
#endif

      contractor.accumulate(Z6.data().data(), U6_1.data().data(),
                            U6_2.data().data(), etamaxAC_B, etamaxAB_C,
                            etaABC_Dmax);
    }

    contractor.finalize(U);

    for (int i = 0; i < U.size(); i++)
      if (std::fabs(U[i]) < 1e-14) U[i] = 0.0;

#ifdef TIME_U4U9
    auto end = std::chrono::high_resolution_clock::now();
    u4u9_time += end - start;  // duration in seconds

    // Print occasionally 
    if (u4u9_time.count() - u4u9_last_print >= 1.0) 
    {
        std::cout << "Accumulated U4U9 time: " << u4u9_time.count() << " s\n";
        u4u9_last_print = u4u9_time.count();
    }
#endif

    return U;
  }

  // Database of U9 coefficients
  class U4U9_db
  {
    // using key_type = std::array<uint8_t, 27>;
    using key_type = std::tuple<uint64_t, uint64_t, uint64_t, uint32_t>;
    using value_type = coeffs_t;

#ifdef U4LIB_ENABLE_U4U9_CACHE
    utils::Cache<key_type, value_type> cache_;
    using return_type = std::span<const double>;
#else
    using return_type = std::vector<double>;
#endif

    inline static value_type* p_result_ = nullptr;
#pragma omp threadprivate(p_result_)

  public:
    static void initialize()
    {
      assert(p_result_ == nullptr);
      p_result_ = new value_type;
    }

    static void finalize()
    {
      assert(p_result_ != nullptr);
      delete p_result_;
      p_result_ = nullptr;
    }

    static void initialize_thread()
    {
#ifdef USE_OPENMP
      if (omp_get_thread_num() == 0)
      {
        assert(p_result_ != nullptr);
      }
      else
      {
        assert(p_result_ == nullptr);
        p_result_ = new value_type;
      }
#endif
    }

    static void finalize_thread()
    {
#ifdef USE_OPENMP
      if (omp_get_thread_num() != 0)
      {
        assert(p_result_ != nullptr);
        delete p_result_;
        p_result_ = nullptr;
      }
#endif
    }

  private:
    // This class is a singleton, and cannot be instantiated directly:
    U4U9_db() = default;
    U4U9_db(const U4U9_db&) = delete;
    U4U9_db& operator=(const U4U9_db&) = delete;

    static value_type compute(
      const u4::irrep& u4A, const u4::irrep& u4B,
      const u4::irrep& u4C, const u4::irrep& u4D,
      const u4::irrep& u4AB, const u4::irrep& u4CD,
      const u4::irrep& u4AC, const u4::irrep& u4BD,
      const u4::irrep& u4ABCD, 
      int etaABmax, int etaCDmax, int etaABCDmax, 
      int etaACmax, int etaBDmax, int etaACBDmax)
    {
#if defined(U4LIB_ENABLE_U4U6_CACHE) && defined(U4LIB_ENABLE_U4Z6_CACHE)
      // When U6/Z6 caches are enabled, U9 fetches cached U6/Z6 tables directly
      // and never reads the Gelfand bases.
      static const std::vector<u4::gelfand> empty_g;
      return U9(u4A, empty_g, u4B, empty_g, u4C, empty_g, u4D, empty_g,
                u4AB, empty_g, u4CD, empty_g, u4AC, empty_g, u4BD, empty_g,
                u4ABCD, empty_g, etaABmax, etaCDmax, etaABCDmax, etaACmax,
                etaBDmax, etaACBDmax).data();
#else
      std::vector<u4::gelfand> gArrA = u4::gelfandBasis(u4A),
                               gArrB = u4::gelfandBasis(u4B),
                               gArrC = u4::gelfandBasis(u4C),
                               gArrD = u4::gelfandBasis(u4D),
                               gArrAB = u4::gelfandBasis(u4AB),
                               gArrCD = u4::gelfandBasis(u4CD),
                               gArrAC = u4::gelfandBasis(u4AC),
                               gArrBD = u4::gelfandBasis(u4BD),
                               gArrABCD = u4::gelfandBasis(u4ABCD);

      return U9(u4A, gArrA, u4B, gArrB, u4C, gArrC, u4D, gArrD, u4AB, gArrAB,
                u4CD, gArrCD, u4AC, gArrAC, u4BD, gArrBD, u4ABCD, gArrABCD,
                etaABmax, etaCDmax, etaABCDmax, etaACmax, etaBDmax,
                etaACBDmax).data();
#endif
    }

  public:
    // pass by references to avoid copies
    U4U9<return_type> get_U4U9(
      const u4::irrep& u4A, const u4::irrep& u4B,
      const u4::irrep& u4C, const u4::irrep& u4D,
      const u4::irrep& u4AB, const u4::irrep& u4CD,
      const u4::irrep& u4AC, const u4::irrep& u4BD, 
      const u4::irrep& u4ABCD,
      int etaACmax, int etaBDmax, int etaABCDmax,
      int etaABmax, int etaCDmax, int etaACBDmax)
    {
      auto coeffs =
          get(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD, u4ABCD, etaABmax,
              etaCDmax, etaABCDmax, etaACmax, etaBDmax, etaACBDmax);

      return {std::move(coeffs),
              static_cast<size_t>(etaACmax),
              static_cast<size_t>(etaBDmax),
              static_cast<size_t>(etaABCDmax),
              static_cast<size_t>(etaABmax),
              static_cast<size_t>(etaCDmax),
              static_cast<size_t>(etaACBDmax)};
    }

    // pass by values to normalize irreps
    return_type get(u4::irrep u4A, u4::irrep u4B, u4::irrep u4C, u4::irrep u4D,
                    u4::irrep u4AB, u4::irrep u4CD, u4::irrep u4AC,
                    u4::irrep u4BD, u4::irrep u4ABCD, int etaABmax,
                    int etaCDmax, int etaABCDmax, int etaACmax, int etaBDmax,
                    int etaACBDmax)
    {
      if ((etaACmax == 0) || (etaBDmax == 0) || (etaABCDmax == 0) ||
          (etaABmax == 0) || (etaCDmax == 0) || (etaACBDmax == 0))
        return {};

      u4A.normalize();
      u4B.normalize();
      u4C.normalize();
      u4D.normalize();
      u4AB.normalize();
      u4CD.normalize();
      u4AC.normalize();
      u4BD.normalize();
      u4ABCD.normalize();

      assert(etaABmax == Eta(u4A, u4B, u4AB));
      assert(etaCDmax == Eta(u4C, u4D, u4CD));
      assert(etaABCDmax == Eta(u4AB, u4CD, u4ABCD));
      assert(etaACmax == Eta(u4A, u4C, u4AC));
      assert(etaBDmax == Eta(u4B, u4D, u4BD));
      assert(etaACBDmax == Eta(u4AC, u4BD, u4ABCD));

      // Bypass cache for O(m) two-zero identity / scalar-interchange cases.
      const bool zA = detail::is_scalar(u4A), zB = detail::is_scalar(u4B),
                 zC = detail::is_scalar(u4C), zD = detail::is_scalar(u4D);
      if ((zB && zD) || (zA && zC) || (zA && zB) || (zC && zD) || (zB && zC) ||
          (zA && zD && etaABCDmax == 1))
      {
        const size_t total = static_cast<size_t>(etaACmax) * etaBDmax *
                             etaABCDmax * etaABmax * etaCDmax * etaACBDmax;
        p_result_->assign(total, 0.0);
        if (zA && zD)
        {
          (*p_result_)[0] = detail::phi4(u4B, u4C, u4ABCD);
        }
        else
        {
          U4U9<std::span<double>> view(*p_result_, etaACmax, etaBDmax,
                                       etaABCDmax, etaABmax, etaCDmax,
                                       etaACBDmax);
          int mode = (zB && zD) ? 0 : (zA && zC) ? 1 : (zA && zB) ? 2 : (zC && zD) ? 3 : 4;
          if (mode == 0) for (int i = 0; i < etaACmax; ++i) view(i, 0, i, 0, 0, 0) = 1.0;
          else if (mode == 1) for (int i = 0; i < etaBDmax; ++i) view(0, i, i, 0, 0, 0) = 1.0;
          else if (mode == 2) for (int i = 0; i < etaCDmax; ++i) view(0, 0, 0, 0, i, i) = 1.0;
          else if (mode == 3) for (int i = 0; i < etaABmax; ++i) view(0, 0, 0, i, 0, i) = 1.0;
          else for (int i = 0; i < etaABCDmax; ++i) view(0, 0, i, 0, 0, i) = 1.0;
        }
        return *p_result_;
      }

#ifdef U4LIB_ENABLE_U4U9_CACHE
      auto make_key = [](const u4::irrep& A, const u4::irrep& B,
                         const u4::irrep& C, const u4::irrep& D,
                         const u4::irrep& AB, const u4::irrep& CD,
                         const u4::irrep& AC, const u4::irrep& BD,
                         const u4::irrep& ABCD) -> key_type
      {
        std::array<utils::UInt8, 27> sk = {
            A.n14(),    A.n24(),    A.n34(),    B.n14(),    B.n24(),
            B.n34(),    C.n14(),    C.n24(),    C.n34(),    D.n14(),
            D.n24(),    D.n34(),    AB.n14(),   AB.n24(),   AB.n34(),
            CD.n14(),   CD.n24(),   CD.n34(),   AC.n14(),   AC.n24(),
            AC.n34(),   BD.n14(),   BD.n24(),   BD.n34(),   ABCD.n14(),
            ABCD.n24(), ABCD.n34()};
        uint64_t k1 =
            (uint64_t(sk[0]) << 56) | (uint64_t(sk[1]) << 48) |
            (uint64_t(sk[2]) << 40) | (uint64_t(sk[3]) << 32) |
            (uint64_t(sk[4]) << 24) | (uint64_t(sk[5]) << 16) |
            (uint64_t(sk[6]) << 8) | uint64_t(sk[7]);
        uint64_t k2 =
            (uint64_t(sk[8]) << 56) | (uint64_t(sk[9]) << 48) |
            (uint64_t(sk[10]) << 40) | (uint64_t(sk[11]) << 32) |
            (uint64_t(sk[12]) << 24) | (uint64_t(sk[13]) << 16) |
            (uint64_t(sk[14]) << 8) | uint64_t(sk[15]);
        uint64_t k3 =
            (uint64_t(sk[16]) << 56) | (uint64_t(sk[17]) << 48) |
            (uint64_t(sk[18]) << 40) | (uint64_t(sk[19]) << 32) |
            (uint64_t(sk[20]) << 24) | (uint64_t(sk[21]) << 16) |
            (uint64_t(sk[22]) << 8) | uint64_t(sk[23]);
        uint32_t k4 =
            (uint32_t(sk[24]) << 24) | (uint32_t(sk[25]) << 16) |
            (uint32_t(sk[26]) << 8);
        return {k1, k2, k3, k4};
      };

      const bool any_zero = zA || zB || zC || zD ||
                            detail::is_scalar(u4AB) || detail::is_scalar(u4CD) ||
                            detail::is_scalar(u4AC) || detail::is_scalar(u4BD) ||
                            detail::is_scalar(u4ABCD);

      if (!any_zero)
      {
        // Exact transpose symmetry (B, AB, CD) <-> (C, AC, BD) holds for ALL m
        // and preserves the small-operator / large-ABCD orientation of U9.
        const std::array<uint32_t, 3> cur_side = {
            detail::pack_su4(u4B), detail::pack_su4(u4AB), detail::pack_su4(u4CD)};
        const std::array<uint32_t, 3> tr_side = {
            detail::pack_su4(u4C), detail::pack_su4(u4AC), detail::pack_su4(u4BD)};
        if (tr_side < cur_side)
        {
          const key_type key = make_key(u4A, u4C, u4B, u4D, u4AC, u4BD, u4AB,
                                        u4CD, u4ABCD);
          auto producer = [&u4A, &u4B, &u4C, &u4D, &u4AB, &u4CD, &u4AC, &u4BD,
                           &u4ABCD, etaABmax, etaCDmax, etaABCDmax, etaACmax,
                           etaBDmax, etaACBDmax](key_type)
          {
            return compute(u4A, u4C, u4B, u4D, u4AC, u4BD, u4AB, u4CD, u4ABCD,
                           etaACmax, etaBDmax, etaACBDmax, etaABmax, etaCDmax,
                           etaABCDmax);
          };
          auto accessor = [etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax,
                           etaACBDmax](const auto& element)
          {
            const auto& src = element.second;
            p_result_->resize(src.size());
            const U4U9<std::span<const double>> s(
                src, etaABmax, etaCDmax, etaACBDmax, etaACmax, etaBDmax,
                etaABCDmax);
            U4U9<std::span<double>> dst(
                *p_result_, etaACmax, etaBDmax, etaABCDmax, etaABmax, etaCDmax,
                etaACBDmax);
            for (int d = 0; d < etaACmax; ++d)
              for (int e = 0; e < etaBDmax; ++e)
                for (int c = 0; c < etaABCDmax; ++c)
                  for (int a = 0; a < etaABmax; ++a)
                    for (int b = 0; b < etaCDmax; ++b)
                      for (int f = 0; f < etaACBDmax; ++f)
                        dst(d, e, c, a, b, f) = s(a, b, f, d, e, c);
          };
          cache_.visit(key, producer, accessor);
        }
        else
        {
          const key_type key = make_key(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC,
                                        u4BD, u4ABCD);
          auto producer = [&u4A, &u4B, &u4C, &u4D, &u4AB, &u4CD, &u4AC, &u4BD,
                           &u4ABCD, etaABmax, etaCDmax, etaABCDmax, etaACmax,
                           etaBDmax, etaACBDmax](key_type)
          {
            return compute(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD, u4ABCD,
                           etaABmax, etaCDmax, etaABCDmax, etaACmax, etaBDmax,
                           etaACBDmax);
          };
          auto accessor = [](const auto& element) { *p_result_ = element.second; };
          cache_.visit(key, producer, accessor);
        }
      }
      else
      {
        const key_type key = make_key(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC,
                                      u4BD, u4ABCD);
        auto producer = [&u4A, &u4B, &u4C, &u4D, &u4AB, &u4CD, &u4AC, &u4BD,
                         &u4ABCD, etaABmax, etaCDmax, etaABCDmax, etaACmax,
                         etaBDmax, etaACBDmax](key_type)
        {
          return compute(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD, u4ABCD,
                         etaABmax, etaCDmax, etaABCDmax, etaACmax, etaBDmax,
                         etaACBDmax);
        };
        auto accessor = [](const auto& element) { *p_result_ = element.second; };
        cache_.visit(key, producer, accessor);
      }
#else
      *p_result_ = compute(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD, u4ABCD,
                           etaABmax, etaCDmax, etaABCDmax,
                           etaACmax, etaBDmax, etaACBDmax);
#endif

      return *p_result_;
    }

    // TO BE REMOVED IN THE FUTURE:
    value_type get(
      int n14a, int n24a, int n34a, int n44a, int n14b, int n24b,
      int n34b, int n44b, int n14c, int n24c, int n34c, int n44c,
      int n14d, int n24d, int n34d, int n44d, int n14ab, int n24ab,
      int n34ab, int n44ab, int n14cd, int n24cd, int n34cd, int n44cd,
      int n14ac, int n24ac, int n34ac, int n44ac, int n14bd, int n24bd,
      int n34bd, int n44bd, int n14abcd, int n24abcd, int n34abcd, int n44abcd)
    {
      u4::irrep u4A(n14a - n44a, n24a - n44a, n34a - n44a, 0), 
                u4B(n14b - n44b, n24b - n44b, n34b - n44b, 0), 
                u4C(n14c - n44c, n24c - n44c, n34c - n44c, 0), 
                u4D(n14d - n44d, n24d - n44d, n34d - n44d, 0), 
                u4AB(n14ab - n44ab, n24ab - n44ab, n34ab - n44ab, 0), 
                u4CD(n14cd - n44cd, n24cd - n44cd, n34cd - n44cd, 0), 
                u4AC(n14ac - n44ac, n24ac - n44ac, n34ac - n44ac, 0),
                u4BD(n14bd - n44bd, n24bd - n44bd, n34bd - n44bd, 0),
                u4ABCD(n14abcd - n44abcd, n24abcd - n44abcd, n34abcd - n44abcd, 0);

      int etaABmax = Eta(u4A,u4B,u4AB), etaCDmax = Eta(u4C,u4D,u4CD),
          etaACmax = Eta(u4A,u4C,u4AC), etaBDmax = Eta(u4B,u4D,u4BD),
          etaABCDmax = Eta(u4AB,u4CD,u4ABCD), 
          etaACBDmax = Eta(u4AC,u4BD,u4ABCD);

      auto res = get(u4A, u4B, u4C, u4D, u4AB, u4CD, u4AC, u4BD, u4ABCD,
                     etaABmax, etaCDmax, etaABCDmax, etaACmax, etaBDmax,
                     etaACBDmax);
      return value_type(res.begin(), res.end());
    }

    friend U4U9_db& u4u9db();

#ifdef U4LIB_ENABLE_U4U9_CACHE
    void clear() { cache_.clear(); }
#endif
  };

  inline U4U9_db& u4u9db()
  {
    static U4U9_db u4u9db;

    return u4u9db;
  }

} // namespace u4

#endif
