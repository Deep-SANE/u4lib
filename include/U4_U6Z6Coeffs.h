// protection against multiple header file inclusion
#ifndef U4LIB_U4_U6Z6COEFFS_H
#define U4LIB_U4_U6Z6COEFFS_H

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#ifdef TIME_U4U6Z6
#include <chrono>
#endif

#include <Eigen/Dense>

#include "U4basis.h"
#include "U4U3xU4U3.h"
#include "internal/U4analytical.h"

#include <SharedCoeffs.h>
#include <so3Coeffs/SO3_CGC.h>
#include <so3Coeffs/SO3_Racah.h>

#include <U3_U6Z6Coeffs.h>

namespace u4
{
  namespace detail
  {
    // Solve A X = B for the multiplicity part of a 6-recoupling coefficient.
    // A holds every row of the multiplicity-resolved coupling coefficients
    // that the loops visit (not just the first mult of them): any mult rows
    // can be linearly dependent, and then a square solve returns noise. The
    // full system is overdetermined but consistent, so column-pivoting QR
    // solves it exactly; stop if A is rank-deficient or the residual is not
    // at round-off level.
    inline Eigen::MatrixXd solve_all_rows(const Eigen::MatrixXd& A,
                                          const Eigen::MatrixXd& B, int mult,
                                          const char* what)
    {
      Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(A);
      qr.setThreshold(1e-10);
      if (qr.rank() < mult)
        throw std::runtime_error(std::string(what) +
            ": the coupling coefficients have rank " +
            std::to_string(qr.rank()) + " < multiplicity " +
            std::to_string(mult));
      Eigen::MatrixXd X = qr.solve(B);
      double residual = (A * X - B).cwiseAbs().maxCoeff();
      if (residual > 1e-9 * std::max(1.0, B.cwiseAbs().maxCoeff()))
        throw std::runtime_error(std::string(what) +
            ": inconsistent system, residual " + std::to_string(residual));
      return X;
    }

    // make room for row r in A and B (new rows of B start at zero)
    inline void reserve_row(Eigen::MatrixXd& A, Eigen::MatrixXd& B, int r)
    {
      if (r < A.rows()) return;
      const auto old_rows = B.rows();
      const auto rows = std::max<Eigen::Index>(2 * old_rows, r + 1);
      A.conservativeResize(rows, A.cols());
      B.conservativeResize(rows, B.cols());
      B.bottomRows(rows - old_rows).setZero();
    }

    using RowMatXd =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using RowMatMap = Eigen::Map<RowMatXd>;
    using ConstRowMatMap = Eigen::Map<const RowMatXd>;

    // Contract the two inner C-dependent modes (rBC and rAB_C) of a U(3) 6-irrep
    // block U3_6(rAB, rAB_C, rBC, n_rows) into m_ab(rAB, eAB_C, eBC, n_rows).
    // Works identically for u4::U6 (with accBC, eBC) and u4::Z6 (with accAC, eAC).
    inline void u4_tucker_accum_c(
        const double* u3_6,
        const WigU4U3_coeffs::BlockView& accAB_C,
        const WigU4U3_coeffs::BlockView& accPair,
        size_t rAB, size_t n_rows,
        std::vector<double>& p1_buf,
        std::vector<double>& m_ab_buf)
    {
      const size_t rAB_C = static_cast<size_t>(accAB_C.rows());
      const size_t eAB_C = static_cast<size_t>(accAB_C.cols());
      const size_t rPair = static_cast<size_t>(accPair.rows());
      const size_t ePair = static_cast<size_t>(accPair.cols());
      const size_t ePair_nr = ePair * n_rows;

      // Mode 1: contract rPair -> P1(rAB, rAB_C, ePair, n_rows)
      p1_buf.resize(rAB * rAB_C * ePair_nr);
      const size_t rPair_nr = rPair * n_rows;
      for (size_t ir = 0; ir < rAB * rAB_C; ++ir)
      {
        RowMatMap(p1_buf.data() + ir * ePair_nr, ePair, n_rows).noalias() =
            accPair.transpose() *
            ConstRowMatMap(u3_6 + ir * rPair_nr, rPair, n_rows);
      }

      // Mode 2: contract rAB_C -> m_ab(rAB, eAB_C, ePair, n_rows) += ...
      const size_t dst_stride = eAB_C * ePair_nr;
      const size_t src_stride = rAB_C * ePair_nr;
      for (size_t iAB = 0; iAB < rAB; ++iAB)
      {
        RowMatMap(m_ab_buf.data() + iAB * dst_stride, eAB_C, ePair_nr)
            .noalias() +=
            accAB_C.transpose() *
            ConstRowMatMap(p1_buf.data() + iAB * src_stride, rAB_C, ePair_nr);
      }
    }

    // Mode 3: contract rAB outside the C loop into B.middleRows(r0, n_rows).
    // T3 is row-major (n_cols x n_rows), which has the exact same memory layout
    // as column-major (n_rows x n_cols) for direct addition into Eigen::MatrixXd B.
    inline void u4_tucker_finish_ab(
        const WigU4U3_coeffs::BlockView& accAB,
        const std::vector<double>& m_ab_buf,
        size_t eAB_C, size_t ePair, size_t n_rows,
        std::vector<double>& t3_buf,
        Eigen::MatrixXd& B, int r0)
    {
      const size_t rAB = static_cast<size_t>(accAB.rows());
      const size_t eAB = static_cast<size_t>(accAB.cols());
      const size_t inner = eAB_C * ePair * n_rows;
      const size_t n_cols = eAB * eAB_C * ePair;

      t3_buf.resize(n_cols * n_rows);
      RowMatMap(t3_buf.data(), eAB, inner).noalias() =
          accAB.transpose() * ConstRowMatMap(m_ab_buf.data(), rAB, inner);

      B.middleRows(r0, static_cast<Eigen::Index>(n_rows)).noalias() +=
          Eigen::Map<const Eigen::MatrixXd>(
              t3_buf.data(), static_cast<Eigen::Index>(n_rows),
              static_cast<Eigen::Index>(n_cols));
    }

    // Closed-form U(4) U6 when one of the six irreps is SU(4)-scalar:
    //   A=0, B=0, C=0            -> +I_m (all m)
    //   AB=0 (m=1)               -> Phi_4(A*, C; BC) * sqrt(dim(BC)/(dim(A)*dim(C)))
    //   BC=0 (m=1)               -> Phi_4(A, B; AB)  * sqrt(dim(AB)/(dim(A)*dim(B)))
    //   ABC=0 (m=1)              -> +1
    inline bool
    try_u4u6_zero(const u4::irrep& A, const u4::irrep& B, const u4::irrep& ABC,
                  const u4::irrep& C, const u4::irrep& AB, int eAB, int eAB_C,
                  const u4::irrep& BC, int eBC, int eA_BC, U4U6<coeffs_t>& U)
    {
      if (is_scalar(A))
      {
        for (int r = 0; r < eAB_C; ++r) U(0, r, r, 0) = 1.0;
        return true;
      }
      if (is_scalar(B))
      {
        for (int r = 0; r < eAB_C; ++r) U(0, r, 0, r) = 1.0;
        return true;
      }
      if (is_scalar(C))
      {
        for (int r = 0; r < eAB; ++r) U(r, 0, 0, r) = 1.0;
        return true;
      }
      if (eAB == 1 && eAB_C == 1 && eBC == 1 && eA_BC == 1)
      {
        if (is_scalar(AB))
        {
          U[0] = phi4(A.conjugate(), C, BC) *
                 std::sqrt(static_cast<double>(BC.dim()) /
                           (static_cast<double>(A.dim()) *
                            static_cast<double>(C.dim())));
          return true;
        }
        if (is_scalar(BC))
        {
          U[0] = phi4(A, B, AB) *
                 std::sqrt(static_cast<double>(AB.dim()) /
                           (static_cast<double>(A.dim()) *
                            static_cast<double>(B.dim())));
          return true;
        }
        if (is_scalar(ABC))
        {
          U[0] = 1.0;
          return true;
        }
      }
      return false;
    }

    // Closed-form U(4) Z6 when one of the six irreps is SU(4)-scalar:
    //   B=0, C=0                 -> +I_m (all m)
    //   A=0 (m=1)                -> Phi_4(B, C; ABC)
    //   AB=0 (m=1)               -> +sqrt(dim(AC)/(dim(A)*dim(C)))
    //   AC=0 (m=1)               -> +sqrt(dim(AB)/(dim(A)*dim(B)))
    //   ABC=0 (m=1)              -> (-1)^(P1_B + P3_B) * Phi_4(A, B; AB)
    // Note: A=0 with m > 1 is the interchange matrix Phi(B, C; ABC) itself.
    inline bool
    try_u4z6_zero(const u4::irrep& B, const u4::irrep& A, const u4::irrep& ABC,
                  const u4::irrep& C, const u4::irrep& AB, int eAB, int eAB_C,
                  const u4::irrep& AC, int eAC, int eAC_B, U4Z6<coeffs_t>& Z)
    {
      if (is_scalar(B))
      {
        for (int r = 0; r < eAB_C; ++r) Z(0, r, r, 0) = 1.0;
        return true;
      }
      if (is_scalar(C))
      {
        for (int r = 0; r < eAB; ++r) Z(r, 0, 0, r) = 1.0;
        return true;
      }
      if (eAB == 1 && eAB_C == 1 && eAC == 1 && eAC_B == 1)
      {
        if (is_scalar(A))
        {
          Z[0] = phi4(B, C, ABC);
          return true;
        }
        if (is_scalar(AB))
        {
          Z[0] = std::sqrt(static_cast<double>(AC.dim()) /
                           (static_cast<double>(A.dim()) *
                            static_cast<double>(C.dim())));
          return true;
        }
        if (is_scalar(AC))
        {
          Z[0] = std::sqrt(static_cast<double>(AB.dim()) /
                           (static_cast<double>(A.dim()) *
                            static_cast<double>(B.dim())));
          return true;
        }
        if (is_scalar(ABC))
        {
          Z[0] = fs4(B) * phi4(A, B, AB);
          return true;
        }
      }
      return false;
    }
  } // namespace detail

  // input by users: u4a, u4b, u4abc, u4c, u4ab, u4bc, all normalized
  inline auto
  U6(const u4::irrep& u4A, const std::vector<u4::gelfand>& gArrA,
     const u4::irrep& u4B, const std::vector<u4::gelfand>& gArrB,
     const u4::irrep& u4ABC, const std::vector<u4::gelfand>& gArrABC,
     const u4::irrep& u4C, const std::vector<u4::gelfand>& gArrC,
     const u4::irrep& u4AB, const std::vector<u4::gelfand>& gArrAB,
     int etaABmax, int etaAB_Cmax, const u4::irrep& u4BC,
     const std::vector<u4::gelfand>& gArrBC, int etaBCmax, int etaA_BCmax)
  {
#ifdef TIME_U4U6Z6
    static std::chrono::duration<double> u4u6_time(0);
    static double u4u6_last_print = 0.0;
    auto start = std::chrono::high_resolution_clock::now();
#endif

    auto& wigU4U3db = u4::wigU4U3db();
    auto& u3u6db = u3::u3u6db();

    {
      U4U6<coeffs_t> U_zero(etaABmax, etaAB_Cmax, etaBCmax, etaA_BCmax);
      if (detail::try_u4u6_zero(u4A, u4B, u4ABC, u4C, u4AB, etaABmax,
                                etaAB_Cmax, u4BC, etaBCmax, etaA_BCmax, U_zero))
        return U_zero;
    }

    // The four U4U3 tables used below are keyed by U(4) irrep triples only:
    // fetch each once (one concurrent-map visit apiece) and resolve U(3)
    // blocks locally in the loop nest.
    auto cA_BC = wigU4U3db.get_coeffs(u4A, u4BC, u4ABC);
    auto cAB   = wigU4U3db.get_coeffs(u4A, u4B, u4AB);
    auto cAB_C = wigU4U3db.get_coeffs(u4AB, u4C, u4ABC);
    auto cBC   = wigU4U3db.get_coeffs(u4B, u4C, u4BC);
    assert(cA_BC && cAB && cAB_C && cBC);   // etamaxes > 0 per preconditions

    Eigen::MatrixXd A(etaA_BCmax, etaA_BCmax);
    Eigen::MatrixXd B(etaA_BCmax, etaABmax * etaAB_Cmax * etaBCmax);
    B.setZero();

    std::vector<double> p1_buf, m_ab_buf, t3_buf;

    int r = 0;
    for (int n13A = u4A.n14(); n13A >= u4A.n24(); n13A--)
    {
      for (int n23A = u4A.n24(); n23A >= u4A.n34(); n23A--)
      {
        for (int n33A = u4A.n34(); n33A >= u4A.n44(); n33A--)
        {
          auto accA_BC = cA_BC->find_block(
              u3::irrep(n13A - u4A.n44(), n23A - u4A.n44(), n33A - u4A.n44()),
              u3::irrep(u4BC.n14() - u4BC.n44(), u4BC.n24() - u4BC.n44(),
                        u4BC.n34() - u4BC.n44()),
              u3::irrep(u4ABC.n14() - u4ABC.n44(), u4ABC.n24() - u4ABC.n44(),
                        u4ABC.n34() - u4ABC.n44()));
          if (accA_BC.size() == 0) continue;
          
          u3::irrep u3a(n13A - n33A, n23A - n33A, 0),
            u3bc(u4BC.n14() - u4BC.n34(), u4BC.n24() - u4BC.n34(), 0),
            u3abc(u4ABC.n14() - u4ABC.n34(), u4ABC.n24() - u4ABC.n34(), 0);

          // Process all n_rows = accA_BC.rows() rows together in a single pass
          // over (B, AB, C) instead of repeating find_block and U3U6 lookups
          // once per rA_BC.
          const int r0 = r;
          const int n_rows = static_cast<int>(accA_BC.rows());
          detail::reserve_row(A, B, r0 + n_rows - 1);
          A.middleRows(r0, n_rows) = accA_BC;
          r += n_rows;

          for (int n13B = u4B.n14(); n13B >= u4B.n24(); n13B--)
          {
            for (int n23B = u4B.n24(); n23B >= u4B.n34(); n23B--)
            {
              for (int n33B = u4B.n34(); n33B >= u4B.n44(); n33B--)
              {
                for (int n13AB = u4AB.n14(); n13AB >= u4AB.n24(); n13AB--)
                {
                  for (int n23AB = u4AB.n24(); n23AB >= u4AB.n34(); n23AB--)
                  {
                    for (int n33AB = u4AB.n34(); n33AB >= u4AB.n44(); n33AB--)
                    {
                      auto accAB = cAB->find_block(
                        u3::irrep(n13A - u4A.n44(), n23A - u4A.n44(),
                                  n33A - u4A.n44()),
                        u3::irrep(n13B - u4B.n44(), n23B - u4B.n44(),
                                  n33B - u4B.n44()),
                        u3::irrep(n13AB - u4AB.n44(), n23AB - u4AB.n44(),
                                  n33AB - u4AB.n44()));
                      if (accAB.size() == 0) continue;
                        
                      u3::irrep u3b(n13B - n33B, n23B - n33B, 0),
                            u3ab(n13AB - n33AB, n23AB - n33AB, 0);

                      const size_t rAB = static_cast<size_t>(accAB.rows());
                      bool any_c = false;

                      for (int n13C = u4C.n14(); n13C >= u4C.n24(); n13C--)
                      {
                        for (int n23C = u4C.n24(); n23C >= u4C.n34(); n23C--)
                        {
                          for (int n33C = u4C.n34(); n33C >= u4C.n44(); n33C--)
                          {
                            auto accAB_C = cAB_C->find_block(
                              u3::irrep(n13AB - u4AB.n44(),
                                        n23AB - u4AB.n44(),
                                        n33AB - u4AB.n44()),
                              u3::irrep(n13C - u4C.n44(), n23C - u4C.n44(),
                                        n33C - u4C.n44()),
                              u3::irrep(u4ABC.n14() - u4ABC.n44(),
                                        u4ABC.n24() - u4ABC.n44(),
                                        u4ABC.n34() - u4ABC.n44()));
                            if (accAB_C.size() == 0) continue;

                            auto accBC = cBC->find_block(
                              u3::irrep(n13B - u4B.n44(), n23B - u4B.n44(),
                                        n33B - u4B.n44()),
                              u3::irrep(n13C - u4C.n44(), n23C - u4C.n44(),
                                        n33C - u4C.n44()),
                              u3::irrep(u4BC.n14() - u4BC.n44(),
                                        u4BC.n24() - u4BC.n44(),
                                        u4BC.n34() - u4BC.n44()));
                            if (accBC.size() == 0) continue;
                                
                            u3::irrep u3c(n13C - n33C, n23C - n33C, 0);
                            
#ifdef U3LIB_ENABLE_U3U6_CACHE
                            const auto U6_coeffs = u3u6db.get_U3U6(
                              u3a, u3b, u3abc, u3c, 
                              u3ab, accAB.rows(), accAB_C.rows(), 
                              u3bc, accBC.rows(), accA_BC.rows());
#else
                            static const u3::gelfands empty_g3;
                            const auto U6_coeffs = u3::U6(
                              u3a, empty_g3, u3b, empty_g3, u3abc,
                              empty_g3, u3c, empty_g3, u3ab, empty_g3,
                              accAB.rows(), accAB_C.rows(), u3bc,
                              empty_g3, accBC.rows(), accA_BC.rows());
#endif
                            if (!any_c)
                            {
                              m_ab_buf.assign(
                                  rAB * static_cast<size_t>(etaAB_Cmax) *
                                      static_cast<size_t>(etaBCmax) *
                                      static_cast<size_t>(n_rows),
                                  0.0);
                              any_c = true;
                            }
                            detail::u4_tucker_accum_c(
                                U6_coeffs.data().data(), accAB_C, accBC, rAB,
                                static_cast<size_t>(n_rows), p1_buf, m_ab_buf);
                          }
                        }
                      }

                      if (any_c)
                      {
                        detail::u4_tucker_finish_ab(
                            accAB, m_ab_buf, static_cast<size_t>(etaAB_Cmax),
                            static_cast<size_t>(etaBCmax),
                            static_cast<size_t>(n_rows), t3_buf, B, r0);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // std::cout << A << std::endl;
    // std::cout << B << std::endl;

    A.conservativeResize(r, A.cols());
    B.conservativeResize(r, B.cols());
    Eigen::MatrixXd X = detail::solve_all_rows(A, B, etaA_BCmax, "u4::U6");

    // std::vector<double> U(etaABmax * etaAB_Cmax * etaBCmax * etaA_BCmax);
    U4U6<coeffs_t> U(etaABmax, etaAB_Cmax, etaBCmax, etaA_BCmax);

    for (int eAB = 0; eAB < etaABmax; eAB++)
      for (int eAB_C = 0; eAB_C < etaAB_Cmax; eAB_C++)
        for (int eBC = 0; eBC < etaBCmax; eBC++)
        {
          int col = (eAB * etaAB_Cmax + eAB_C) * etaBCmax + eBC;

          for (int eA_BC = 0; eA_BC < etaA_BCmax; eA_BC++)
          {
            /*
            if (std::fabs(X(eA_BC, col)) < 1e-14)
              X(eA_BC, col) = 0.0;

            U[((eAB * etaAB_Cmax + eAB_C) * etaBCmax + eBC) * etaA_BCmax +
              eA_BC] = X(eA_BC, col);
            */
            U[col * etaA_BCmax + eA_BC] =
              (std::fabs(X(eA_BC, col)) < 1e-14) ? 0.0 : X(eA_BC, col);
          }
        }

#ifdef TIME_U4U6Z6
    auto end = std::chrono::high_resolution_clock::now();
    u4u6_time += end - start;  // duration in seconds

    // Print occasionally 
    if (u4u6_time.count() - u4u6_last_print >= 1.0) 
    {
        std::cout << "Accumulated U4U6 time: " << u4u6_time.count() << " s\n";
        u4u6_last_print = u4u6_time.count();
    }
#endif

    return U;
  }

  // database for holding U6 recoupling coefficients
  class U4U6_db
  {
    // using key_type = std::array<uint8_t, 18>;
    using key_type = std::tuple<uint64_t, uint64_t, uint16_t>;
    using value_type = coeffs_t;
    using cached_type = std::shared_ptr<const value_type>;
    using return_type = utils::SharedCoeffs;

#ifdef U4LIB_ENABLE_U4U6_CACHE
    utils::Cache<key_type, cached_type> cache_;
#endif

  public:
    static void initialize() { }
    static void finalize() { }
    static void initialize_thread() { }
    static void finalize_thread() { }

  private:
    // This class is a singleton, and cannot be instantiated directly:
    U4U6_db() = default;
    U4U6_db(const U4U6_db&) = delete;
    U4U6_db& operator=(const U4U6_db&) = delete;

    static cached_type compute(
      const u4::irrep& u4A, const u4::irrep& u4B, 
      const u4::irrep& u4ABC, const u4::irrep& u4C,
      const u4::irrep& u4AB, int etaABmax, int etaAB_Cmax,
      const u4::irrep& u4BC, int etaBCmax, int etaA_BCmax)
    {
      // U6 fetches WigU4U3 tables directly and never reads the Gelfand bases.
      static const std::vector<u4::gelfand> empty_g;
      return std::make_shared<const value_type>(
          U6(u4A, empty_g, u4B, empty_g, u4ABC, empty_g, u4C, empty_g,
             u4AB, empty_g, etaABmax, etaAB_Cmax,
             u4BC, empty_g, etaBCmax, etaA_BCmax).data());
    }

  public:
    // pass by references to avoid copies
    U4U6<return_type> get_U4U6(
      const u4::irrep& u4A, const u4::irrep& u4B, 
      const u4::irrep& u4ABC, const u4::irrep& u4C,
      const u4::irrep& u4AB, int etaABmax, int etaAB_Cmax,
      const u4::irrep& u4BC, int etaBCmax, int etaA_BCmax)
    {
      auto coeffs = get(u4A, u4B, u4ABC, u4C, u4AB, etaABmax, etaAB_Cmax,
                                              u4BC, etaBCmax, etaA_BCmax);

      return {std::move(coeffs),
              static_cast<size_t>(etaABmax),
              static_cast<size_t>(etaAB_Cmax),
              static_cast<size_t>(etaBCmax),
              static_cast<size_t>(etaA_BCmax)};
    }

    // pass by values to normalize irreps (defined after U4Z6_db so m > 1
    // reversal can fetch cached interchange matrices Phi = Z6(A=0)).
    inline return_type get(u4::irrep u4A, u4::irrep u4B, u4::irrep u4ABC,
                           u4::irrep u4C, u4::irrep u4AB, int etaABmax,
                           int etaAB_Cmax, u4::irrep u4BC, int etaBCmax,
                           int etaA_BCmax);

    // TO BE REMOVED IN THE FUTURE:
    value_type get(
      int n14a, int n24a, int n34a, int n44a, 
      int n14b, int n24b, int n34b, int n44b, 
      int n14abc, int n24abc, int n34abc, int n44abc, 
      int n14c, int n24c, int n34c, int n44c, 
      int n14ab, int n24ab, int n34ab, int n44ab, 
      int n14bc, int n24bc, int n34bc, int n44bc)
    {
      u4::irrep u4A(n14a - n44a, n24a - n44a, n34a - n44a, 0), 
                u4B(n14b - n44b, n24b - n44b, n34b - n44b, 0), 
                u4C(n14c - n44c, n24c - n44c, n34c - n44c, 0), 
                u4AB(n14ab - n44ab, n24ab - n44ab, n34ab - n44ab, 0), 
                u4BC(n14bc - n44bc, n24bc - n44bc, n34bc - n44bc, 0), 
                u4ABC(n14abc - n44abc, n24abc - n44abc, n34abc - n44abc, 0);

      int etaABmax = Eta(u4A,u4B,u4AB), etaAB_Cmax = Eta(u4AB,u4C,u4ABC),
          etaBCmax = Eta(u4B,u4C,u4BC), etaA_BCmax = Eta(u4A,u4BC,u4ABC);

      auto res = get(u4A, u4B, u4ABC, u4C, u4AB, etaABmax, etaAB_Cmax,
                     u4BC, etaBCmax, etaA_BCmax);
      return value_type(res.begin(), res.end());
    }

    friend U4U6_db& u4u6db();

#ifdef U4LIB_ENABLE_U4U6_CACHE
    void clear() { cache_.clear(); }
#else
    void clear() { }
#endif
  };

  inline U4U6_db& u4u6db()
  {
    static U4U6_db u4u6db;

    return u4u6db;
  }

  // input by users: u4b, u4a, u4abc, u4c, u4ab, u4bc, all normalized
  inline auto
  Z6(const u4::irrep& u4B, const std::vector<u4::gelfand>& gArrB,
     const u4::irrep& u4A, const std::vector<u4::gelfand>& gArrA,
     const u4::irrep& u4ABC, const std::vector<u4::gelfand>& gArrABC,
     const u4::irrep& u4C, const std::vector<u4::gelfand>& gArrC,
     const u4::irrep& u4AB, const std::vector<u4::gelfand>& gArrAB,
     int etaABmax, int etaAB_Cmax, const u4::irrep& u4AC,
     const std::vector<u4::gelfand>& gArrAC, int etaACmax, int etaAC_Bmax)
  {
#ifdef TIME_U4U6Z6
    static std::chrono::duration<double> u4z6_time(0);
    static double u4z6_last_print = 0.0;
    auto start = std::chrono::high_resolution_clock::now();
#endif

    auto& wigU4U3db = u4::wigU4U3db();
    auto& u3z6db = u3::u3z6db();

    {
      U4Z6<coeffs_t> Z_zero(etaABmax, etaAB_Cmax, etaACmax, etaAC_Bmax);
      if (detail::try_u4z6_zero(u4B, u4A, u4ABC, u4C, u4AB, etaABmax,
                                etaAB_Cmax, u4AC, etaACmax, etaAC_Bmax, Z_zero))
        return Z_zero;
    }

    // Fetch the four U4U3 tables once (U(4) irrep-triple keys), resolve U(3)
    // blocks locally in the loop nest (see U6 above).
    auto cAC_B = wigU4U3db.get_coeffs(u4AC, u4B, u4ABC);
    auto cAB   = wigU4U3db.get_coeffs(u4A, u4B, u4AB);
    auto cAB_C = wigU4U3db.get_coeffs(u4AB, u4C, u4ABC);
    auto cAC   = wigU4U3db.get_coeffs(u4A, u4C, u4AC);
    assert(cAC_B && cAB && cAB_C && cAC);   // etamaxes > 0 per preconditions

    Eigen::MatrixXd A(etaAC_Bmax, etaAC_Bmax);
    Eigen::MatrixXd B(etaAC_Bmax, etaABmax * etaAB_Cmax * etaACmax);
    B.setZero();

    std::vector<double> p1_buf, m_ab_buf, t3_buf;

    int r = 0;
    for (int n13B = u4B.n14(); n13B >= u4B.n24(); n13B--)
    {
      for (int n23B = u4B.n24(); n23B >= u4B.n34(); n23B--)
      {
        for (int n33B = u4B.n34(); n33B >= u4B.n44(); n33B--)
        {
          auto accAC_B = cAC_B->find_block(
              u3::irrep(u4AC.n14() - u4AC.n44(), u4AC.n24() - u4AC.n44(),
                        u4AC.n34() - u4AC.n44()),
              u3::irrep(n13B - u4B.n44(), n23B - u4B.n44(),
                        n33B - u4B.n44()),
              u3::irrep(u4ABC.n14() - u4ABC.n44(), u4ABC.n24() - u4ABC.n44(),
                        u4ABC.n34() - u4ABC.n44()));
          if (accAC_B.size() == 0) continue;
          
          u3::irrep u3b(n13B - n33B, n23B - n33B, 0),
            u3ac(u4AC.n14() - u4AC.n34(), u4AC.n24() - u4AC.n34(), 0),
            u3abc(u4ABC.n14() - u4ABC.n34(), u4ABC.n24() - u4ABC.n34(), 0);

          // Process all n_rows = accAC_B.rows() rows together in a single pass
          // over (A, AB, C) instead of repeating find_block and U3Z6 lookups
          // once per rAC_B.
          const int r0 = r;
          const int n_rows = static_cast<int>(accAC_B.rows());
          detail::reserve_row(A, B, r0 + n_rows - 1);
          A.middleRows(r0, n_rows) = accAC_B;
          r += n_rows;

          for (int n13A = u4A.n14(); n13A >= u4A.n24(); n13A--)
          {
            for (int n23A = u4A.n24(); n23A >= u4A.n34(); n23A--)
            {
              for (int n33A = u4A.n34(); n33A >= u4A.n44(); n33A--)
              {
                for (int n13AB = u4AB.n14(); n13AB >= u4AB.n24(); n13AB--)
                {
                  for (int n23AB = u4AB.n24(); n23AB >= u4AB.n34(); n23AB--)
                  {
                    for (int n33AB = u4AB.n34(); n33AB >= u4AB.n44(); n33AB--)
                    {
                      auto accAB = cAB->find_block(
                        u3::irrep(n13A - u4A.n44(), n23A - u4A.n44(),
                                  n33A - u4A.n44()),
                        u3::irrep(n13B - u4B.n44(), n23B - u4B.n44(),
                                  n33B - u4B.n44()),
                        u3::irrep(n13AB - u4AB.n44(), n23AB - u4AB.n44(),
                                  n33AB - u4AB.n44()));
                      if (accAB.size() == 0) continue;
                        
                      u3::irrep u3a(n13A - n33A, n23A - n33A, 0),
                          u3ab(n13AB - n33AB, n23AB - n33AB, 0);

                      const size_t rAB = static_cast<size_t>(accAB.rows());
                      bool any_c = false;

                      for (int n13C = u4C.n14(); n13C >= u4C.n24(); n13C--)
                      {
                        for (int n23C = u4C.n24(); n23C >= u4C.n34(); n23C--)
                        {
                          for (int n33C = u4C.n34(); n33C >= u4C.n44(); n33C--)
                          {
                            auto accAB_C = cAB_C->find_block(
                              u3::irrep(n13AB - u4AB.n44(),
                                        n23AB - u4AB.n44(),
                                        n33AB - u4AB.n44()),
                              u3::irrep(n13C - u4C.n44(), n23C - u4C.n44(),
                                        n33C - u4C.n44()),
                              u3::irrep(u4ABC.n14() - u4ABC.n44(),
                                        u4ABC.n24() - u4ABC.n44(),
                                        u4ABC.n34() - u4ABC.n44()));
                            if (accAB_C.size() == 0) continue;

                            auto accAC = cAC->find_block(
                              u3::irrep(n13A - u4A.n44(), n23A - u4A.n44(),
                                        n33A - u4A.n44()),
                              u3::irrep(n13C - u4C.n44(), n23C - u4C.n44(),
                                        n33C - u4C.n44()),
                              u3::irrep(u4AC.n14() - u4AC.n44(),
                                        u4AC.n24() - u4AC.n44(),
                                        u4AC.n34() - u4AC.n44()));
                            if (accAC.size() == 0) continue;
                                
                            u3::irrep u3c(n13C - n33C, n23C - n33C, 0);
#ifdef U3LIB_ENABLE_U3Z6_CACHE
                            const auto Z6_coeffs = u3z6db.get_U3Z6(
                              u3b, u3a, u3abc, u3c, 
                              u3ab, accAB.rows(), accAB_C.rows(), 
                              u3ac, accAC.rows(), accAC_B.rows());
#else
                            static const u3::gelfands empty_g3;
                            const auto Z6_coeffs = u3::Z6(
                              u3b, empty_g3, u3a, empty_g3, u3abc,
                              empty_g3, u3c, empty_g3, u3ab, empty_g3,
                              accAB.rows(), accAB_C.rows(), u3ac,
                              empty_g3, accAC.rows(), accAC_B.rows());
#endif
                            if (!any_c)
                            {
                              m_ab_buf.assign(
                                  rAB * static_cast<size_t>(etaAB_Cmax) *
                                      static_cast<size_t>(etaACmax) *
                                      static_cast<size_t>(n_rows),
                                  0.0);
                              any_c = true;
                            }
                            detail::u4_tucker_accum_c(
                                Z6_coeffs.data().data(), accAB_C, accAC, rAB,
                                static_cast<size_t>(n_rows), p1_buf, m_ab_buf);
                          }
                        }
                      }

                      if (any_c)
                      {
                        detail::u4_tucker_finish_ab(
                            accAB, m_ab_buf, static_cast<size_t>(etaAB_Cmax),
                            static_cast<size_t>(etaACmax),
                            static_cast<size_t>(n_rows), t3_buf, B, r0);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // std::cout << A << std::endl;
    // std::cout << B << std::endl;

    A.conservativeResize(r, A.cols());
    B.conservativeResize(r, B.cols());
    Eigen::MatrixXd X = detail::solve_all_rows(A, B, etaAC_Bmax, "u4::Z6");

    //std::vector<double> Z(etaABmax * etaAB_Cmax * etaACmax * etaAC_Bmax);
    U4Z6<coeffs_t> Z(etaABmax, etaAB_Cmax, etaACmax, etaAC_Bmax);

    for (int eAB = 0; eAB < etaABmax; eAB++)
      for (int eAB_C = 0; eAB_C < etaAB_Cmax; eAB_C++)
        for (int eAC = 0; eAC < etaACmax; eAC++)
        {
          int col = (eAB * etaAB_Cmax + eAB_C) * etaACmax + eAC;

          for (int eAC_B = 0; eAC_B < etaAC_Bmax; eAC_B++)
          {
            /*
            if (std::fabs(X(eAC_B, col)) < 1e-14)
              X(eAC_B, col) = 0.0;

            Z[((eAB * etaAB_Cmax + eAB_C) * etaACmax + eAC) * etaAC_Bmax +
              eAC_B] = X(eAC_B, col);
            */
            Z[col * etaAC_Bmax + eAC_B] = 
              (std::fabs(X(eAC_B, col)) < 1e-14) ? 0.0 : X(eAC_B, col);
          }
        }

#ifdef TIME_U4U6Z6
    auto end = std::chrono::high_resolution_clock::now();
    u4z6_time += end - start;  // duration in seconds

    // Print occasionally 
    if (u4z6_time.count() - u4z6_last_print >= 1.0) 
    {
        std::cout << "Accumulated U4Z6 time: " << u4z6_time.count() << " s\n";
        u4z6_last_print = u4z6_time.count();
    }
#endif

    return Z;
  }

  // database for holding Z6 recoupling coefficients
  class U4Z6_db
  {
    // using key_type = std::array<uint8_t, 18>;
    using key_type = std::tuple<uint64_t, uint64_t, uint16_t>;
    using value_type = coeffs_t;
    using cached_type = std::shared_ptr<const value_type>;
    using return_type = utils::SharedCoeffs;

#ifdef U4LIB_ENABLE_U4Z6_CACHE
    utils::Cache<key_type, cached_type> cache_;
#endif

  public:
    static void initialize() { }
    static void finalize() { }
    static void initialize_thread() { }
    static void finalize_thread() { }

  private:
    // This class is a singleton, and cannot be instantiated directly:
    U4Z6_db() = default;
    U4Z6_db(const U4Z6_db&) = delete;
    U4Z6_db& operator=(const U4Z6_db&) = delete;

    static cached_type compute(
      const u4::irrep& u4B, const u4::irrep& u4A, 
      const u4::irrep& u4ABC, const u4::irrep& u4C,
      const u4::irrep& u4AB, int etaABmax, int etaAB_Cmax,
      const u4::irrep& u4AC, int etaACmax, int etaAC_Bmax)
    {
      // Z6 fetches WigU4U3 tables directly and never reads the Gelfand bases.
      static const std::vector<u4::gelfand> empty_g;
      return std::make_shared<const value_type>(
          Z6(u4B, empty_g, u4A, empty_g, u4ABC, empty_g, u4C, empty_g,
             u4AB, empty_g, etaABmax, etaAB_Cmax,
             u4AC, empty_g, etaACmax, etaAC_Bmax).data());
    }

  public:
    // pass by references to avoid copies
    U4Z6<return_type> get_U4Z6(
      const u4::irrep& u4B, const u4::irrep& u4A, 
      const u4::irrep& u4ABC, const u4::irrep& u4C,
      const u4::irrep& u4AB, int etaABmax, int etaAB_Cmax,
      const u4::irrep& u4AC, int etaACmax, int etaAC_Bmax)
    {
      auto coeffs = get(u4B, u4A, u4ABC, u4C, u4AB, etaABmax, etaAB_Cmax,
                                              u4AC, etaACmax, etaAC_Bmax);

      return {std::move(coeffs),
              static_cast<size_t>(etaABmax),
              static_cast<size_t>(etaAB_Cmax),
              static_cast<size_t>(etaACmax),
              static_cast<size_t>(etaAC_Bmax)};
    }

    // pass by values to normalize irreps
    return_type get(u4::irrep u4B, u4::irrep u4A, u4::irrep u4ABC, u4::irrep u4C,
                    u4::irrep u4AB, int etaABmax, int etaAB_Cmax,
                    u4::irrep u4AC, int etaACmax, int etaAC_Bmax)
    {
      if (etaABmax == 0 || etaAB_Cmax == 0 || etaACmax == 0 || etaAC_Bmax == 0)
        return {};

      u4A.normalize();
      u4B.normalize();
      u4C.normalize();
      u4AB.normalize();
      u4AC.normalize();
      u4ABC.normalize();

      assert(etaABmax == Eta(u4A,u4B,u4AB)); 
      assert(etaAB_Cmax == Eta(u4AB,u4C,u4ABC));
      assert(etaACmax == Eta(u4A,u4C,u4AC)); 
      assert(etaAC_Bmax == Eta(u4AC,u4B,u4ABC));

      // Single-zero analytical closed forms (all except A=0 with m > 1, which
      // is the interchange matrix Phi(B, C; ABC) itself).
      if (detail::is_scalar(u4B) || detail::is_scalar(u4C) ||
          detail::is_scalar(u4A) || detail::is_scalar(u4AB) ||
          detail::is_scalar(u4AC) || detail::is_scalar(u4ABC))
      {
        U4Z6<coeffs_t> Z_zero(etaABmax, etaAB_Cmax, etaACmax, etaAC_Bmax);
        if (detail::try_u4z6_zero(u4B, u4A, u4ABC, u4C, u4AB, etaABmax,
                                  etaAB_Cmax, u4AC, etaACmax, etaAC_Bmax,
                                  Z_zero))
          return return_type(value_type(Z_zero.data()));
      }

      // Unify Z6 into U6 for all non-scalar A (valid for all multiplicities):
      //   Z6(B,A,ABC,C;AB,AC) = Phi(A,B;AB) * U6(B,A,ABC,C;AB,AC) * Phi(B,AC;ABC).
      // For m=1 on (AB, AC_B), return U6 directly (zero-copy when sgn > 0) or negated.
      // For m > 1 on AB or AC_B, compute from U6 + Phi on miss and cache the
      // transformed block so repeated cache hits are O(1) zero-copy.
      if (!detail::is_scalar(u4A))
      {
        if (etaABmax == 1 && etaAC_Bmax == 1)
        {
          auto u6_sc = u4u6db().get(u4B, u4A, u4ABC, u4C, u4AB, etaABmax,
                                    etaAB_Cmax, u4AC, etaACmax, etaAC_Bmax);
          const double sgn =
              detail::phi4(u4A, u4B, u4AB) * detail::phi4(u4B, u4AC, u4ABC);
          if (sgn >= 0.0)
            return u6_sc;
          value_type neg(u6_sc.size());
          for (size_t i = 0; i < u6_sc.size(); ++i) neg[i] = -u6_sc[i];
          return return_type(std::move(neg));
        }
        auto compute_from_u6 = [&]() -> cached_type
        {
          auto u6_sc = u4u6db().get(u4B, u4A, u4ABC, u4C, u4AB, etaABmax,
                                    etaAB_Cmax, u4AC, etaACmax, etaAC_Bmax);
          const U4U6<std::span<const double>> u6(
              u6_sc, static_cast<size_t>(etaABmax),
              static_cast<size_t>(etaAB_Cmax), static_cast<size_t>(etaACmax),
              static_cast<size_t>(etaAC_Bmax));
          const u4::irrep z4(0, 0, 0);
          return_type pAB_sc =
              (etaABmax == 1)
                  ? return_type(value_type{detail::phi4(u4A, u4B, u4AB)})
                  : get(u4A, z4, u4AB, u4B, u4A, 1, etaABmax, u4B, 1, etaABmax);
          return_type pBAC_sc =
              (etaAC_Bmax == 1)
                  ? return_type(value_type{detail::phi4(u4B, u4AC, u4ABC)})
                  : get(u4B, z4, u4ABC, u4AC, u4B, 1, etaAC_Bmax, u4AC, 1,
                        etaAC_Bmax);

          U4Z6<coeffs_t> out(etaABmax, etaAB_Cmax, etaACmax, etaAC_Bmax);
          for (int a = 0; a < etaABmax; ++a)
            for (int b = 0; b < etaAB_Cmax; ++b)
              for (int c = 0; c < etaACmax; ++c)
                for (int d = 0; d < etaAC_Bmax; ++d)
                {
                  double val = 0.0;
                  for (int ap = 0; ap < etaABmax; ++ap)
                  {
                    const double pa =
                        pAB_sc[static_cast<size_t>(a) * etaABmax + ap];
                    if (pa == 0.0) continue;
                    for (int dp = 0; dp < etaAC_Bmax; ++dp)
                      val += pa * u6(ap, b, c, dp) *
                             pBAC_sc[static_cast<size_t>(dp) * etaAC_Bmax + d];
                  }
                  out(a, b, c, d) = (std::fabs(val) < 1e-14) ? 0.0 : val;
                }
          return std::make_shared<const value_type>(out.data());
        };

#ifdef U4LIB_ENABLE_U4Z6_CACHE
        std::array<utils::UInt8, 18> sk = {
            u4B.n14(), u4B.n24(), u4B.n34(), u4A.n14(), u4A.n24(), u4A.n34(),
            u4ABC.n14(), u4ABC.n24(), u4ABC.n34(), u4C.n14(), u4C.n24(),
            u4C.n34(), u4AB.n14(), u4AB.n24(), u4AB.n34(), u4AC.n14(),
            u4AC.n24(), u4AC.n34()};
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
        uint16_t k3 = (uint16_t(sk[16]) << 8) | uint16_t(sk[17]);
        key_type key = {k1, k2, k3};
        cached_type ptr;
        auto producer = [&compute_from_u6](key_type)
        { return compute_from_u6(); };
        auto accessor = [&ptr](const auto& element) { ptr = element.second; };
        cache_.visit(key, producer, accessor);
        return return_type(std::move(ptr));
#else
        return return_type(compute_from_u6());
#endif
      }

      // Remaining case: A == 0 with m > 1, the m x m interchange matrix
      // Phi(B, C; ABC) = Z6(B, 0, ABC, C; B, C). Transpose symmetry swaps B <-> C.
      const bool swap_bc = (detail::pack_su4(u4C) < detail::pack_su4(u4B));
      const u4::irrep& B_c = swap_bc ? u4C : u4B;
      const u4::irrep& C_c = swap_bc ? u4B : u4C;
      const int m = etaAB_Cmax;

#ifdef U4LIB_ENABLE_U4Z6_CACHE
      std::array<utils::UInt8, 18> safe_key = {
        B_c.n14(), B_c.n24(), B_c.n34(),
        u4A.n14(), u4A.n24(), u4A.n34(),
        u4ABC.n14(), u4ABC.n24(), u4ABC.n34(),
        C_c.n14(), C_c.n24(), C_c.n34(),
        B_c.n14(), B_c.n24(), B_c.n34(),
        C_c.n14(), C_c.n24(), C_c.n34()};

      uint64_t key_1 = 
        (uint64_t(safe_key[0]) << 56) | (uint64_t(safe_key[1]) << 48) |
        (uint64_t(safe_key[2]) << 40) | (uint64_t(safe_key[3]) << 32) |
        (uint64_t(safe_key[4]) << 24) | (uint64_t(safe_key[5]) << 16) |
        (uint64_t(safe_key[6]) << 8) | uint64_t(safe_key[7]);

      uint64_t key_2 = 
        (uint64_t(safe_key[8]) << 56) | (uint64_t(safe_key[9]) << 48) |
        (uint64_t(safe_key[10]) << 40) | (uint64_t(safe_key[11]) << 32) |
        (uint64_t(safe_key[12]) << 24) | (uint64_t(safe_key[13]) << 16) |
        (uint64_t(safe_key[14]) << 8) | uint64_t(safe_key[15]);

      uint16_t key_3 = 
        (uint16_t(safe_key[16]) << 8) | uint16_t(safe_key[17]);

      key_type key = {key_1, key_2, key_3};
      auto producer = [&B_c, &u4A, &u4ABC, &C_c, m](key_type)
      {
        return compute(B_c, u4A, u4ABC, C_c, B_c, 1, m, C_c, 1, m);
      };

      cached_type ptr;
      auto accessor = [&ptr](const auto& element) { ptr = element.second; };
      cache_.visit(key, producer, accessor);
#else
      cached_type ptr = compute(B_c, u4A, u4ABC, C_c, B_c, 1, m, C_c, 1, m);
#endif
      if (!swap_bc) return return_type(std::move(ptr));
      const auto& res = *ptr;
      value_type tr(res.size());
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
          tr[static_cast<size_t>(i) * m + j] =
              res[static_cast<size_t>(j) * m + i];
      return return_type(std::move(tr));
    }

    // TO BE REMOVED IN THE FUTURE:
    value_type get(
      int n14b, int n24b, int n34b, int n44b,
      int n14a, int n24a, int n34a, int n44a, 
      int n14abc, int n24abc, int n34abc, int n44abc, 
      int n14c, int n24c, int n34c, int n44c, 
      int n14ab, int n24ab, int n34ab, int n44ab, 
      int n14ac, int n24ac, int n34ac, int n44ac)
    {
      u4::irrep u4A(n14a - n44a, n24a - n44a, n34a - n44a, 0), 
                u4B(n14b - n44b, n24b - n44b, n34b - n44b, 0), 
                u4C(n14c - n44c, n24c - n44c, n34c - n44c, 0), 
                u4AB(n14ab - n44ab, n24ab - n44ab, n34ab - n44ab, 0), 
                u4AC(n14ac - n44ac, n24ac - n44ac, n34ac - n44ac, 0), 
                u4ABC(n14abc - n44abc, n24abc - n44abc, n34abc - n44abc, 0);

      int etaABmax = Eta(u4A,u4B,u4AB), etaAB_Cmax = Eta(u4AB,u4C,u4ABC),
          etaACmax = Eta(u4A,u4C,u4AC), etaAC_Bmax = Eta(u4AC,u4B,u4ABC);

      auto res = get(u4B, u4A, u4ABC, u4C, u4AB, etaABmax, etaAB_Cmax,
                     u4AC, etaACmax, etaAC_Bmax);
      return value_type(res.begin(), res.end());
    }

    friend U4Z6_db& u4z6db();

#ifdef U4LIB_ENABLE_U4Z6_CACHE
    void clear() { cache_.clear(); }
#else
    void clear() { }
#endif
  };

  inline U4Z6_db& u4z6db()
  {
    static U4Z6_db u4z6db;

    return u4z6db;
  }

  inline U4U6_db::return_type
  U4U6_db::get(u4::irrep u4A, u4::irrep u4B, u4::irrep u4ABC, u4::irrep u4C,
               u4::irrep u4AB, int etaABmax, int etaAB_Cmax, u4::irrep u4BC,
               int etaBCmax, int etaA_BCmax)
  {
    if (etaABmax == 0 || etaAB_Cmax == 0 || etaBCmax == 0 || etaA_BCmax == 0)
      return {};

    u4A.normalize();
    u4B.normalize();
    u4C.normalize();
    u4AB.normalize();
    u4BC.normalize();
    u4ABC.normalize();

    assert(etaABmax == Eta(u4A, u4B, u4AB));
    assert(etaAB_Cmax == Eta(u4AB, u4C, u4ABC));
    assert(etaBCmax == Eta(u4B, u4C, u4BC));
    assert(etaA_BCmax == Eta(u4A, u4BC, u4ABC));

    // Bypass cache for all six single-zero closed forms.
    if (detail::is_scalar(u4A) || detail::is_scalar(u4B) ||
        detail::is_scalar(u4C) || detail::is_scalar(u4AB) ||
        detail::is_scalar(u4BC) || detail::is_scalar(u4ABC))
    {
      U4U6<coeffs_t> U_zero(etaABmax, etaAB_Cmax, etaBCmax, etaA_BCmax);
      if (detail::try_u4u6_zero(u4A, u4B, u4ABC, u4C, u4AB, etaABmax,
                                etaAB_Cmax, u4BC, etaBCmax, etaA_BCmax, U_zero))
        return return_type(value_type(U_zero.data()));
    }

    auto make_key = [](const u4::irrep& A, const u4::irrep& B,
                       const u4::irrep& ABC, const u4::irrep& C,
                       const u4::irrep& AB, const u4::irrep& BC) -> key_type
    {
      std::array<utils::UInt8, 18> sk = {
          A.n14(), A.n24(), A.n34(), B.n14(), B.n24(), B.n34(),
          ABC.n14(), ABC.n24(), ABC.n34(), C.n14(), C.n24(), C.n34(),
          AB.n14(), AB.n24(), AB.n34(), BC.n14(), BC.n24(), BC.n34()};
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
      uint16_t k3 = (uint16_t(sk[16]) << 8) | uint16_t(sk[17]);
      return {k1, k2, k3};
    };

    const bool all_m1 = (etaABmax == 1 && etaAB_Cmax == 1 && etaBCmax == 1 &&
                         etaA_BCmax == 1);

    if (all_m1)
    {
      // Canonicalize under the 48-fold tetrahedral + conjugation group,
      // maximizing dim(BC) and dim(ABC) to minimize the solver loop volume.
      const std::array<u4::irrep, 6> orig = {u4A, u4B, u4ABC, u4C, u4AB, u4BC};
      const auto res = u3::detail::canonicalize_u6_48(
          orig, detail::pack_su4,
          [](const u4::irrep& r) { return ((r.P1() + r.P2()) & 1) != 0; },
          [](const u4::irrep& r) { return ((r.P1() + r.P3()) & 1) != 0; });
      const auto& cn = res.canon;

      cached_type cached;
#ifdef U4LIB_ENABLE_U4U6_CACHE
      const key_type key =
          make_key(cn[0], cn[1], cn[2], cn[3], cn[4], cn[5]);
      auto producer = [&cn](key_type)
      {
        return compute(cn[0], cn[1], cn[2], cn[3], cn[4], 1, 1, cn[5], 1, 1);
      };
      auto accessor = [&cached](const auto& element)
      { cached = element.second; };
      cache_.visit(key, producer, accessor);
#else
      cached = compute(cn[0], cn[1], cn[2], cn[3], cn[4], 1, 1, cn[5], 1, 1);
#endif
      if (res.scale == 1.0)
        return return_type(std::move(cached));
      double v = res.scale * (*cached)[0];
      if (std::fabs(v) < 1e-14) v = 0.0;
      return return_type(value_type{v});
    }

    // Multiplicity > 1: exact reversal symmetry U6(A,B,ABC,C;AB,BC) <->
    // U6(C,B,ABC,A;BC,AB) holds for ALL m. Pin the larger of (AB, BC) to BC.
    const int dAB = u4AB.dim();
    const int dBC = u4BC.dim();
    const std::array<uint64_t, 4> cur_ord = {
        detail::pack_su4(u4A), detail::pack_su4(u4C), detail::pack_su4(u4AB),
        detail::pack_su4(u4BC)};
    const std::array<uint64_t, 4> rev_ord = {
        detail::pack_su4(u4C), detail::pack_su4(u4A), detail::pack_su4(u4BC),
        detail::pack_su4(u4AB)};
    const bool use_rev = (dAB > dBC) || (dAB == dBC && rev_ord < cur_ord);

    if (!use_rev)
    {
#ifdef U4LIB_ENABLE_U4U6_CACHE
      const key_type key = make_key(u4A, u4B, u4ABC, u4C, u4AB, u4BC);
      cached_type ptr;
      auto producer = [&u4A, &u4B, &u4ABC, &u4C, &u4AB, &u4BC, etaABmax,
                       etaAB_Cmax, etaBCmax, etaA_BCmax](key_type)
      {
        return compute(u4A, u4B, u4ABC, u4C, u4AB, etaABmax, etaAB_Cmax, u4BC,
                       etaBCmax, etaA_BCmax);
      };
      auto accessor = [&ptr](const auto& element) { ptr = element.second; };
      cache_.visit(key, producer, accessor);
      return return_type(std::move(ptr));
#else
      return return_type(compute(u4A, u4B, u4ABC, u4C, u4AB, etaABmax,
                                 etaAB_Cmax, u4BC, etaBCmax, etaA_BCmax));
#endif
    }

    // Compute/fetch reversed U6(C, B, ABC, A; BC, AB) on cache miss and
    // transform back via the four interchange matrices Phi, caching under
    // key_orig so hot cache hits are O(1) zero-copy.
    auto compute_via_rev = [&]() -> cached_type
    {
      cached_type ur_ptr;
#ifdef U4LIB_ENABLE_U4U6_CACHE
      const key_type key_rev = make_key(u4C, u4B, u4ABC, u4A, u4BC, u4AB);
      auto prod_rev = [&u4A, &u4B, &u4ABC, &u4C, &u4AB, &u4BC, etaABmax,
                       etaAB_Cmax, etaBCmax, etaA_BCmax](key_type)
      {
        return compute(u4C, u4B, u4ABC, u4A, u4BC, etaBCmax, etaA_BCmax, u4AB,
                       etaABmax, etaAB_Cmax);
      };
      auto acc_rev = [&ur_ptr](const auto& element)
      { ur_ptr = element.second; };
      cache_.visit(key_rev, prod_rev, acc_rev);
#else
      ur_ptr = compute(u4C, u4B, u4ABC, u4A, u4BC, etaBCmax, etaA_BCmax, u4AB,
                       etaABmax, etaAB_Cmax);
#endif

      const U4U6<std::span<const double>> ur(
          *ur_ptr, static_cast<size_t>(etaBCmax),
          static_cast<size_t>(etaA_BCmax), static_cast<size_t>(etaABmax),
          static_cast<size_t>(etaAB_Cmax));
      const u4::irrep z4(0, 0, 0);
      auto get_phi = [&z4](const u4::irrep& X, const u4::irrep& Y,
                           const u4::irrep& Z, int m) -> return_type
      {
        if (m == 1) return return_type(value_type{detail::phi4(X, Y, Z)});
        return u4z6db().get(X, z4, Z, Y, X, 1, m, Y, 1, m);
      };
      const auto pAB = get_phi(u4A, u4B, u4AB, etaABmax);
      const auto pABC1 = get_phi(u4AB, u4C, u4ABC, etaAB_Cmax);
      const auto pBC = get_phi(u4B, u4C, u4BC, etaBCmax);
      const auto pABC2 = get_phi(u4A, u4BC, u4ABC, etaA_BCmax);

      U4U6<coeffs_t> out(etaABmax, etaAB_Cmax, etaBCmax, etaA_BCmax);
      for (int a = 0; a < etaABmax; ++a)
        for (int b = 0; b < etaAB_Cmax; ++b)
          for (int c = 0; c < etaBCmax; ++c)
            for (int d = 0; d < etaA_BCmax; ++d)
            {
              double val = 0.0;
              for (int ap = 0; ap < etaABmax; ++ap)
              {
                const double fa = pAB[static_cast<size_t>(a) * etaABmax + ap];
                if (fa == 0.0) continue;
                for (int bp = 0; bp < etaAB_Cmax; ++bp)
                {
                  const double fab =
                      fa * pABC1[static_cast<size_t>(b) * etaAB_Cmax + bp];
                  if (fab == 0.0) continue;
                  for (int cp = 0; cp < etaBCmax; ++cp)
                  {
                    const double fabc =
                        fab * pBC[static_cast<size_t>(c) * etaBCmax + cp];
                    if (fabc == 0.0) continue;
                    for (int dp = 0; dp < etaA_BCmax; ++dp)
                      val += fabc * ur(cp, dp, ap, bp) *
                             pABC2[static_cast<size_t>(d) * etaA_BCmax + dp];
                  }
                }
              }
              out(a, b, c, d) = (std::fabs(val) < 1e-14) ? 0.0 : val;
            }
      return std::make_shared<const value_type>(out.data());
    };

#ifdef U4LIB_ENABLE_U4U6_CACHE
    const key_type key_orig = make_key(u4A, u4B, u4ABC, u4C, u4AB, u4BC);
    cached_type ptr;
    auto prod_orig = [&compute_via_rev](key_type) { return compute_via_rev(); };
    auto acc_orig = [&ptr](const auto& element) { ptr = element.second; };
    cache_.visit(key_orig, prod_orig, acc_orig);
    return return_type(std::move(ptr));
#else
    return return_type(compute_via_rev());
#endif
  }

} // namespace u4
#endif
