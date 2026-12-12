#ifndef U4LIB_GENERATORSRME_H
#define U4LIB_GENERATORSRME_H

#include <cmath>
#include <iostream>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "U4basis.h"
#include "U4SU2SU2_to_U4U3U2U1.h"

namespace u4
{

  inline Eigen::MatrixXd
  RME_S(u4::physicalvector& bra, u4::physicalvector& ket,
        std::vector<int>& bra_zeta, std::vector<int>& ket_zeta)
  {

    Eigen::MatrixXd RME(bra.zeta(), ket.zeta());
    RME.setZero();

    // running through the multiplicity labels
    for (int i = 0; i < bra.zeta(); i++)
      bra_zeta.push_back(i);
    for (int j = 0; j < ket.zeta(); j++)
      ket_zeta.push_back(j);

    if (bra.irr() != ket.irr() || bra.SS() != ket.SS() || bra.TT() != ket.TT())
      return RME;

    // Note that my convention for reduced matrix elements follows a
    // standard convention, which involves an extra factor of
    // sqrt((2S+1)(2T+1))
    const double val = std::sqrt(bra.SS() / 2.0 * (bra.SS() / 2.0 + 1.0) *
                                 (bra.SS() + 1.0) * (bra.TT() + 1.0));
    for (int i = 0; i < RME.rows(); i++)
      RME(i, i) = val;

    return RME;
  }

  inline Eigen::MatrixXd
  RME_T(u4::physicalvector& bra, u4::physicalvector& ket,
        std::vector<int>& bra_zeta, std::vector<int>& ket_zeta)
  {

    Eigen::MatrixXd RME(bra.zeta(), ket.zeta());
    RME.setZero();

    // running through the multiplicity labels
    for (int i = 0; i < bra.zeta(); i++)
      bra_zeta.push_back(i);
    for (int j = 0; j < ket.zeta(); j++)
      ket_zeta.push_back(j);

    if (bra.irr() != ket.irr() || bra.SS() != ket.SS() || bra.TT() != ket.TT())
      return RME;

    // Note that my convention for reduced matrix elements follows a
    // standard convention, which involves an extra factor of
    // sqrt((2S+1)(2T+1))
    const double val = std::sqrt(bra.TT() / 2.0 * (bra.TT() / 2.0 + 1.0) *
                                 (bra.TT() + 1.0) * (bra.SS() + 1.0));
    for (int i = 0; i < RME.rows(); i++)
      RME(i, i) = val;

    return RME;
  }

  inline Eigen::MatrixXd
  RME_U(u4::physicalvector& bra, u4::physicalvector& ket,
        std::vector<int>& bra_zeta, std::vector<int>& ket_zeta)
  {

    Eigen::MatrixXd RME(bra.zeta(), ket.zeta());
    RME.setZero();

    // getting the tensor components of U
    int ss = bra.SS() - ket.SS();
    int tt = bra.TT() - ket.TT();
    int bz = bra.zeta();
    int kz = ket.zeta();

    // running through the multiplicity labels
    for (int i = 0; i < bz; i++)
      bra_zeta.push_back(i);

    for (int j = 0; j < kz; j++)
      ket_zeta.push_back(j);

    // SU(4) generator selection rules: same irrep, non-empty multiplicities,
    // and rank-(1, 1) triangle rules |S' - S| <= 1 <= S' + S, |T' - T| <= 1 <= T' + T.
    if (bra.irr() != ket.irr() || bz == 0 || kz == 0 ||
        std::abs(ss) > 2 || std::abs(tt) > 2 ||
        bra.SS() + ket.SS() < 2 || bra.TT() + ket.TT() < 2)
      return RME;

    // compute non-zero RME's
    if (ss == 2 && tt == 2)
    {
      // Implementation here is based on Eq. (72) in F. Pan et al, Eur. Phys. J.
      // Plus 138, 662 (2023) Note that my convention for reduced matrix
      // elements follows a more standard convention, which involves an extra
      // factor of sqrt((2S'+1)(2T'+1))

      // Expanding in canonical basis
      std::vector<u4::gelfand> bra_gArr = u4::gelfandBasis(bra.irr());
      auto [bra_indices, bra_coeffs] =
        u4::phys_to_cano(bra, bra.SS(), bra.TT(), bra_gArr);

      std::vector<u4::gelfand> ket_gArr = u4::gelfandBasis(ket.irr());
      auto [ket_indices, ket_coeffs] =
        u4::phys_to_cano(ket, ket.SS(), ket.TT(), ket_gArr);

      double c = std::sqrt((bra.SS() + 1.0) * (bra.TT() + 1.0));

      // running through the gelfand states
      for (int k = 0; k < ket_indices.size(); k++)
      {
        const auto& ket_g = ket_gArr[ket_indices[k]];

        for (int b = 0; b < bra_indices.size(); b++)
        {
          const auto& bra_g = bra_gArr[bra_indices[b]];

          if (u4::E14_13_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_13_12();
          }
          else if (u4::E14_13_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_13_22();
          }
          else if (u4::E14_23_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_23_12();
          }
          else if (u4::E14_23_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_23_22();
          }
          else if (u4::E14_33_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_33_12();
          }
          else if (u4::E14_33_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e14_33_22();
          }
        }
      }
    }

    else if (ss == 2 && tt == 0)
    {
      // Implementation here is based on Eq. (73) in F. Pan et al, Eur. Phys. J.
      // Plus 138, 662 (2023) Note that my convention for reduced matrix
      // elements follows a more standard convention, which involves an extra
      // factor of sqrt((2S'+1)(2T'+1))

      // Expanding in canonical basis
      std::vector<u4::gelfand> bra_gArr = u4::gelfandBasis(bra.irr());
      auto [bra_indices, bra_coeffs] =
        u4::phys_to_cano(bra, bra.SS(), bra.TT(), bra_gArr);

      std::vector<u4::gelfand> ket_gArr = u4::gelfandBasis(ket.irr());
      auto [ket_indices, ket_coeffs] =
        u4::phys_to_cano(ket, ket.SS(), ket.TT(), ket_gArr);

      double c = std::sqrt((bra.SS() + 1.0) * (bra.TT() + 1.0) *
                           (ket.TT() / 2.0 + 1.0) / ket.TT());

      // running through the gelfand states
      for (int k = 0; k < ket_indices.size(); k++)
      {
        const auto& ket_g = ket_gArr[ket_indices[k]];

        for (int b = 0; b < bra_indices.size(); b++)
        {
          const auto& bra_g = bra_gArr[bra_indices[b]];
          // E24
          if (u4::E24_13_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_13_12();
          }
          else if (u4::E24_13_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_13_22();
          }
          else if (u4::E24_23_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_23_12();
          }
          else if (u4::E24_23_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_23_22();
          }
          else if (u4::E24_33_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_33_12();
          }
          else if (u4::E24_33_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e24_33_22();
          }

          //-E13
          else if (u4::E13_12(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) -= c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e13_12();
          }
          else if (u4::E13_22(ket_g, bra_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) -= c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e13_22();
          }
        }
      }
    }

    else if (ss == 0 && tt == 0)
    {

      // Implementation here is based on Eq. (74) in F. Pan et al, Eur. Phys. J.
      // Plus 138, 662 (2023) Note that my convention for reduced matrix
      // elements follows a more standard convention, which involves an extra
      // factor of sqrt((2S'+1)(2T'+1))

      // Expanding in canonical basis
      std::vector<u4::gelfand> ket_gArr = u4::gelfandBasis(ket.irr());
      auto [ket_indices, ket_coeffs] =
        u4::phys_to_cano(ket, ket.SS(), ket.TT(), ket_gArr);

      // 1 / (S * T) = 4 / (SS * TT), so sqrt(1 / (SS * TT)) already absorbs
      // the 1/2 from U_{0,0} = (1/2)(E11 - E22 - E33 + E44).
      double c =
          std::sqrt((bra.SS() + 1.0) * (bra.TT() + 1.0) * (ket.SS() / 2.0 + 1.0) *
                    (ket.TT() / 2.0 + 1.0) / ket.SS() / ket.TT());

      // running through the gelfand states
      for (int k = 0; k < ket_indices.size(); k++)
      {
        const auto& g = ket_gArr[ket_indices[k]];

        // running through the multiplicity labels
        for (int i = 0; i < kz; i++)
          for (int j = 0; j < kz; j++)
            RME(i, j) += c * ket_coeffs(k, i) * ket_coeffs(k, j) *
                         (g.e11() - g.e22() - g.e33() + g.e44());
      }
    }

    else if (ss == -2 && tt == 2)
    {
      // Implementation here is based on Eq. (75) in F. Pan et al, Eur. Phys. J.
      // Plus 138, 662 (2023) Note that my convention for reduced matrix
      // elements follows a more standard convention, which involves an extra
      // factor of sqrt((2S'+1)(2T'+1))

      // Expanding in canonical basis
      std::vector<u4::gelfand> bra_gArr = u4::gelfandBasis(bra.irr());
      auto [bra_indices, bra_coeffs] =
        u4::phys_to_cano(bra, bra.SS(), bra.TT(), bra_gArr);

      std::vector<u4::gelfand> ket_gArr = u4::gelfandBasis(ket.irr());
      auto [ket_indices, ket_coeffs] =
        u4::phys_to_cano(ket, ket.SS(), ket.TT(), ket_gArr);

      double c = -std::sqrt((bra.SS() + 1.0) * (bra.TT() + 1.0) * (ket.SS() + 1.0) /
                            (ket.SS() - 1.0));

      // running through the gelfand states
      for (int k = 0; k < ket_indices.size(); k++)
      {
        const auto& ket_g = ket_gArr[ket_indices[k]];

        for (int b = 0; b < bra_indices.size(); b++)
        {
          const auto& bra_g = bra_gArr[bra_indices[b]];

          // E32
          if (u4::E23_12(bra_g,ket_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e32_12();
          }
          else if (u4::E23_22(bra_g,ket_g))
          {
            // running through the multiplicity labels
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e32_22();
          }
        }
      }
    }

    else if (ss == 0 && tt == 2)
    {
      // Direct evaluation from U_{0,+1} = (E34 - E12) / sqrt(2) at MS=S, MT=T+1
      // (avoids swapping SS <-> TT, which rotates the multiplicity basis zeta > 1).
      std::vector<u4::gelfand> bra_gArr = u4::gelfandBasis(bra.irr());
      auto [bra_indices, bra_coeffs] =
        u4::phys_to_cano(bra, bra.SS(), bra.TT(), bra_gArr);

      std::vector<u4::gelfand> ket_gArr = u4::gelfandBasis(ket.irr());
      auto [ket_indices, ket_coeffs] =
        u4::phys_to_cano(ket, ket.SS(), ket.TT(), ket_gArr);

      double c = std::sqrt((bra.SS() + 1.0) * (bra.TT() + 1.0) *
                           (ket.SS() / 2.0 + 1.0) / ket.SS());

      for (int k = 0; k < ket_indices.size(); k++)
      {
        const auto& ket_g = ket_gArr[ket_indices[k]];

        for (int b = 0; b < bra_indices.size(); b++)
        {
          const auto& bra_g = bra_gArr[bra_indices[b]];
          // E34
          if (u4::E34_13(ket_g, bra_g))
          {
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e34_13();
          }
          else if (u4::E34_23(ket_g, bra_g))
          {
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e34_23();
          }
          else if (u4::E34_33(ket_g, bra_g))
          {
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) += c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e34_33();
          }
          // -E12
          else if (u4::E12(ket_g, bra_g))
          {
            for (int i = 0; i < bz; i++)
              for (int j = 0; j < kz; j++)
                RME(i, j) -= c * bra_coeffs(b, i) * ket_coeffs(k, j) *
                             ket_g.e12();
          }
        }
      }
    }

    else if ((ss == 2 && tt == -2) || (ss == 0 && tt == -2) ||
             (ss == -2 && tt == 0) || (ss == -2 && tt == -2))
    {

      std::vector<int> new_bra_zeta, new_ket_zeta;

      RME = RME_U(ket, bra, new_ket_zeta, new_bra_zeta);
      int phase = (((ss + tt) / 2) % 2 == 0) ? 1 : -1;

      // running through the multiplicity labels
      for (int i = 0; i < RME.rows(); i++)
        for (int j = 0; j < RME.cols(); j++)
          RME(i, j) *= phase;
      RME.transposeInPlace();
      bra_zeta = new_bra_zeta;
      ket_zeta = new_ket_zeta;
    }

    return RME;
  }

} // namespace u4

#endif
