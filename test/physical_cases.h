#pragma once
#include <U4generatorsRME.h>
#include "test_helpers.h"
namespace test
{
  inline void physical(Suite& suite, Reference& ref)
  {
    for (const auto& x : couplings())
      suite.run(
          "Physical " + label(x) +
              ": all spin-isospin blocks against documented values, "
              "orthogonality and canonical contraction",
          [&]
          {
            auto pa = u4::physicalBasis(x.a), pb = u4::physicalBasis(x.b),
                 pc = u4::physicalBasis(x.c);
            int eta = u4::Eta(x.a, x.b, x.c);
            auto [indices, coeffs] = u4::WigU4SU2SU2(eta, pa, pb, pc);
            require(!coeffs.empty(), "Nonempty physical blocks");
            for (int k = 0; k < int(pc.size()); ++k)
            {
              int n = pc[k].zeta() * eta;
              Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(n, n);
              for (int t = 0; t < int(indices.size()); ++t)
              {
                auto [i, j, z] = indices[t];
                if (z != k)
                  continue;
                const auto& v = coeffs[t];
                require(v.size() == size_t(pa[i].zeta() * pb[j].zeta() * n),
                        "Physical block dimensions");
                for (int a = 0; a < pa[i].zeta(); ++a)
                  for (int b = 0; b < pb[j].zeta(); ++b)
                  {
                    Eigen::VectorXd row(n);
                    for (int c = 0; c < pc[k].zeta(); ++c)
                      for (int e = 0; e < eta; ++e)
                      {
                        double value = v(a, b, c, e);
                        row[c * eta + e] = value;
                        ref.check(key(label(x), pa[i].SS(), pa[i].TT(),
                                      pb[j].SS(), pb[j].TT(), pc[k].SS(),
                                      pc[k].TT(), a, b, c, e),
                                  value);
                        if (x.a.zero())
                          near(value, b == c ? 1 : 0,
                               "Scalar physical identity");
                      }
                    gram += row * row.transpose();
                  }
              }
              near((gram - Eigen::MatrixXd::Identity(n, n)).norm(), 0,
                   "Physical reduced orthogonality", 1e-9, 0);
            }
            // Reconstruct one complete zeta/eta block at low magnetic
            // projections.
            auto [i, j, k] = indices[indices.size() / 2];
            auto ga = u4::gelfandBasis(x.a), gb = u4::gelfandBasis(x.b),
                 gc = u4::gelfandBasis(x.c);
            int mcS = pc[k].SS() % 2, mcT = pc[k].TT() % 2;
            auto choose = [](int ja, int jb, int jc, int mc)
            {
              int ma = 0;
              double cg = 0;
              for (int m = -ja; m <= ja; m += 2)
              {
                int mb = mc - m;
                if (std::abs(mb) > jb || (jb - mb) % 2)
                  continue;
                double candidate =
                    utils::cgcs().get({ja, jb, jc, m, mb, mc});
                if (std::abs(candidate) > std::abs(cg))
                {
                  cg = candidate;
                  ma = m;
                }
              }
              require(std::abs(cg) > 1e-12, "Nonzero spin/isospin CG");
              return std::make_pair(ma, cg);
            };
            auto [maS, cgS] = choose(pa[i].SS(), pb[j].SS(), pc[k].SS(), mcS);
            auto [maT, cgT] = choose(pa[i].TT(), pb[j].TT(), pc[k].TT(), mcT);
            auto [ia, ta] = u4::phys_to_cano(pa[i], maS, maT, ga);
            auto [ib, tb] = u4::phys_to_cano(pb[j], mcS - maS, mcT - maT, gb);
            auto [ic, tc] = u4::phys_to_cano(pc[k], mcS, mcT, gc);
            auto table = u4::wigU4U3db().get_coeffs(x.a, x.b, x.c);
            const auto& actual = coeffs[indices.size() / 2];
            std::vector<double> contracted(actual.size(), 0);
            std::map<int, int> ra, rb;
            for (int a = 0; a < int(ia.size()); ++a)
              ra[ia[a]] = a;
            for (int b = 0; b < int(ib.size()); ++b)
              rb[ib[b]] = b;
            for (int c = 0; c < int(ic.size()); ++c)
              for (auto [a, b] : u4::expand_to_uncoupled(gc[ic[c]], ga, gb))
              {
                if (!ra.count(a) || !rb.count(b))
                  continue;
                auto cg = full_cg(ga[a], gb[b], gc[ic[c]], *table, eta);
                for (int za = 0; za < ta.cols(); ++za)
                  for (int zb = 0; zb < tb.cols(); ++zb)
                    for (int zc = 0; zc < tc.cols(); ++zc)
                      for (int e = 0; e < eta; ++e)
                        contracted[((za * tb.cols() + zb) * tc.cols() + zc) *
                                       eta +
                                   e] +=
                            ta(ra[a], za) * tb(rb[b], zb) * tc(c, zc) * cg[e];
              }
            for (int e = 0; e < int(actual.size()); ++e)
              near(contracted[e], cgS * cgT * actual[e],
                   "Independent canonical contraction", 1e-10, 1e-10);
          });
    suite.run(
        "Tutorial physical block (111) (SS,TT)=(2,2) x (111) (4,2) -> (121) "
        "(4,2): zeta and eta multiplicities",
        [&]
        {
          const auto v = u4::wigU4SU2SU2db().get_U4SU2SU2(
              1, 1, 1, 2, 2, 1, 1, 1, 4, 2, 1, 2, 1, 4, 2);
          require(!v.empty() && v.etamax() > 1, "Tutorial outer multiplicity");
          require(v.zetaAmax() > 1 || v.zetaBmax() > 1 || v.zetaCmax() > 1,
                  "Tutorial branching multiplicity");
          // Complete values, including this block, are documented above.
        });

    suite.run(
        "Physical generator RMEs (S, T, U) zero-based multiplicity reporting",
        [&]
        {
          auto basis = u4::physicalBasis(u4::irrep(1, 2, 1));
          auto it = std::find_if(basis.begin(), basis.end(),
                                 [](const auto& p) { return p.zeta() > 1; });
          require(it != basis.end(), "Found state with zeta > 1");
          auto p = *it;
          int z = p.zeta();

          std::vector<int> bz_S, kz_S;
          auto rme_S = u4::RME_S(p, p, bz_S, kz_S);
          require(bz_S.size() == size_t(z) && kz_S.size() == size_t(z), "RME_S out-param size");
          for (int i = 0; i < z; ++i)
          {
            require(bz_S[i] == i, "RME_S bra_zeta zero-based");
            require(kz_S[i] == i, "RME_S ket_zeta zero-based");
          }
          require(rme_S.rows() == z && rme_S.cols() == z, "RME_S shape");
          const double exp_S = std::sqrt(p.SS() / 2.0 * (p.SS() / 2.0 + 1.0) *
                                         (p.SS() + 1.0) * (p.TT() + 1.0));
          for (int i = 0; i < z; ++i)
            for (int j = 0; j < z; ++j)
              near(rme_S(i, j), (i == j) ? exp_S : 0.0,
                   "RME_S diagonal only for zeta > 1");

          std::vector<int> bz_T, kz_T;
          auto rme_T = u4::RME_T(p, p, bz_T, kz_T);
          require(bz_T.size() == size_t(z) && kz_T.size() == size_t(z), "RME_T out-param size");
          for (int i = 0; i < z; ++i)
          {
            require(bz_T[i] == i, "RME_T bra_zeta zero-based");
            require(kz_T[i] == i, "RME_T ket_zeta zero-based");
          }
          require(rme_T.rows() == z && rme_T.cols() == z, "RME_T shape");
          const double exp_T = std::sqrt(p.TT() / 2.0 * (p.TT() / 2.0 + 1.0) *
                                         (p.TT() + 1.0) * (p.SS() + 1.0));
          for (int i = 0; i < z; ++i)
            for (int j = 0; j < z; ++j)
              near(rme_T(i, j), (i == j) ? exp_T : 0.0,
                   "RME_T diagonal only for zeta > 1");

          // Verify RME_T vanishes when SS differs even if TT matches.
          auto it2 = std::find_if(basis.begin(), basis.end(),
                                  [&](const auto& q)
                                  { return q.TT() == p.TT() && q.SS() != p.SS(); });
          require(it2 != basis.end(), "Found state with same TT and different SS");
          auto p_diffS = *it2;
          std::vector<int> bz_Td, kz_Td;
          auto rme_Td = u4::RME_T(p, p_diffS, bz_Td, kz_Td);
          near(rme_Td.norm(), 0.0, "RME_T must vanish when SS differs");

          std::vector<int> bz_U, kz_U;
          auto rme_U = u4::RME_U(p, p, bz_U, kz_U);
          require(bz_U.size() == size_t(z) && kz_U.size() == size_t(z), "RME_U out-param size");
          for (int i = 0; i < z; ++i)
          {
            require(bz_U[i] == i, "RME_U bra_zeta zero-based");
            require(kz_U[i] == i, "RME_U ket_zeta zero-based");
          }
          require(rme_U.rows() == z && rme_U.cols() == z, "RME_U shape");

          // Exact matrix SU(4) Casimir sum rule:
          //   2 * [S(S+1) I + T(T+1) I + sum_{S',T'} U^T U / ((2S+1)(2T+1))] = C2 * I
          // Validates all 9 (ss,tt) branches, ss==0/tt==0 normalization, S=0/T=0
          // zero guards, and consistent zeta multiplicity basis for zeta >= 2.
          for (const auto& ir_c : std::vector<u4::irrep>{
                   {1, 0, 0}, {1, 1, 0}, {2, 1, 0}, {1, 1, 1}, {2, 1, 2}})
          {
            auto pb = u4::physicalBasis(ir_c);
            const double expected_c2 = ir_c.C2();
            for (auto ket : pb)
            {
              const int kz = ket.zeta();
              const double S = ket.SS() / 2.0;
              const double T = ket.TT() / 2.0;
              Eigen::MatrixXd u2 = Eigen::MatrixXd::Zero(kz, kz);
              for (auto bra : pb)
              {
                std::vector<int> bz_t, kz_t;
                auto U = u4::RME_U(bra, ket, bz_t, kz_t);
                require(U.allFinite(), "RME_U finite on all (bra, ket) pairs");
                u2 += U.transpose() * U;
              }
              u2 /= static_cast<double>((ket.SS() + 1) * (ket.TT() + 1));
              Eigen::MatrixXd c2_mat =
                  2.0 * ((S * (S + 1.0) + T * (T + 1.0)) *
                             Eigen::MatrixXd::Identity(kz, kz) +
                         u2);
              near((c2_mat - expected_c2 * Eigen::MatrixXd::Identity(kz, kz))
                       .norm(),
                   0.0, "SU(4) Casimir sum rule 2(S^2+T^2+U^2)=C2*I", 1e-10, 0.0);
            }
          }

          // Cross-irrep RME_S/T/U vanish; U4U3 default & forbidden etamax == 0
          u4::physicalvector p_other(u4::irrep(1, 0, 0), 1, 1);
          std::vector<int> b0, k0;
          near(u4::RME_S(p, p_other, b0, k0).norm(), 0.0, "RME_S cross-irrep zero");
          near(u4::RME_T(p, p_other, b0, k0).norm(), 0.0, "RME_T cross-irrep zero");
          near(u4::RME_U(p, p_other, b0, k0).norm(), 0.0, "RME_U cross-irrep zero");
          u4::U4U3<u4::coeffs_t> empty_u4u3;
          require(empty_u4u3.etamax() == 0 && empty_u4u3.rhomax() == 0,
                  "Default U4U3 has zero etamax/rhomax");
          auto forb_u4u3 = u4::wigU4U3db().get_U4U3(
              1, 0, 0, 0, 1, 0, 0,
              0, 0, 0, 0, 0, 0, 0,
              2, 0, 0, 0, 2, 0, 0);
          require(forb_u4u3.empty() && forb_u4u3.etamax() == 0 &&
                      forb_u4u3.rhomax() == 0,
                  "Forbidden get_U4U3 has etamax == 0 and rhomax == 0");
        });

    suite.run("Phase 4: phys_to_cano recurrences and WigU4SU2SU2 scalar/symmetry fast paths",
              [&]
              {
                // Verify (P1, 0, 0) 2-term recurrence matches STprojection nullspace.
                for (int P1 = 0; P1 <= 6; ++P1)
                {
                  u4::irrep ir(P1, 0, 0);
                  auto gArr = u4::gelfandBasis(ir);
                  for (auto p : u4::physicalBasis(ir))
                  {
                    auto [c, T] = u4::phys_to_cano(p, p.SS(), p.TT(), gArr);
                    auto STproj = u4::STprojection(gArr, c);
                    auto T_ref = utils::null_space(STproj);
                    require(T.rows() == T_ref.rows() && T.cols() == T_ref.cols(),
                            "U4 single-row phys_to_cano shape");
                    near((T - T_ref).norm(), 0.0,
                         "U4 single-row phys_to_cano vs QR", 1e-11, 0.0);
                  }
                }
                // Compare WigU4SU2SU2_db (scalar + safe S3xZ2 symmetries) against
                // direct u4::WigU4SU2SU2 across non-sc, (0,P2,0), and unsafe P1=P3>0.
                std::vector<std::tuple<u4::irrep, u4::irrep, u4::irrep>> triples = {
                    {{0, 0, 0}, {1, 1, 0}, {1, 1, 0}},
                    {{1, 1, 0}, {0, 0, 0}, {1, 1, 0}},
                    {{1, 1, 0}, {0, 1, 1}, {0, 0, 0}}, // output scalar P1 != P3
                    {{0, 2, 0}, {0, 2, 0}, {0, 0, 0}}, // output scalar (0,P2,0)
                    {{1, 1, 1}, {1, 1, 1}, {0, 0, 0}}, // unsafe P1=P3>0 fallback!
                    {{1, 1, 0}, {0, 1, 0}, {2, 0, 1}}, // mixed sc (B self-conj)
                    {{1, 1, 0}, {1, 0, 0}, {2, 1, 0}}, // all P1!=P3 (full 12-fold)
                };
                for (const auto& [A, B, C] : triples)
                {
                  int eta = u4::Eta(A, B, C);
                  auto pa = u4::physicalBasis(A), pb = u4::physicalBasis(B),
                       pc = u4::physicalBasis(C);
                  auto [idxs, ref_blocks] = u4::WigU4SU2SU2(eta, pa, pb, pc);
                  for (size_t t = 0; t < idxs.size(); ++t)
                  {
                    auto [ai, bi, ci] = idxs[t];
                    auto db_v = u4::wigU4SU2SU2db().get_U4SU2SU2(
                        A.P1(), A.P2(), A.P3(), pa[ai].SS(), pa[ai].TT(),
                        B.P1(), B.P2(), B.P3(), pb[bi].SS(), pb[bi].TT(),
                        C.P1(), C.P2(), C.P3(), pc[ci].SS(), pc[ci].TT());
                    require(db_v.size() == ref_blocks[t].size(),
                            "WigU4SU2SU2 db vs direct size");
                    for (size_t k = 0; k < db_v.size(); ++k)
                      near(db_v[k], ref_blocks[t][k],
                           "WigU4SU2SU2 db vs direct value", 1e-10, 1e-10);
                  }
                }
              });

    suite.run("WigU4SU2SU2 zero-copy SharedCoeffs: simultaneous live handles and clear() safety",
              [&]
              {
                // Non-const handles test C++20 requires constraints on U4SU2SU2<SharedCoeffs>.
                auto w1 = u4::wigU4SU2SU2db().get_U4SU2SU2(
                    2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2);
                require(w1.size() == 24 && !w1.empty(), "WigU4SU2SU2 handle w1 size");
                const double* ptr1 = w1.data().data();
                std::span<const double> sp1 = w1.data();
                require(sp1.size() == 24 && sp1.data() == ptr1,
                        "WigU4SU2SU2 SharedCoeffs implicit std::span");
                std::vector<double> vec1 = u4::wigU4SU2SU2db().get(
                    2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2);
                require(vec1.size() == 24, "WigU4SU2SU2 SharedCoeffs implicit std::vector");
                u4::U4SU2SU2<u4::coeffs_t> owned1 = w1;
                require(owned1.size() == 24, "U4SU2SU2<SharedCoeffs> -> U4SU2SU2<coeffs_t>");

                // Fetch distinct cached, remapped, and analytic blocks while w1 stays live.
                auto w2 = u4::wigU4SU2SU2db().get_U4SU2SU2(
                    1, 0, 1, 2, 2, 1, 0, 1, 2, 2, 1, 0, 1, 2, 2);
                auto w3 = u4::wigU4SU2SU2db().get_U4SU2SU2(
                    1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 2, 1, 0, 2, 2);
                auto w4 = u4::wigU4SU2SU2db().get_U4SU2SU2(
                    0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1);
                require(!w2.empty() && !w3.empty() && !w4.empty(),
                        "WigU4SU2SU2 auxiliary handles non-empty");
                std::vector<double> snap2(w2.data().begin(), w2.data().end());
                std::vector<double> snap3(w3.data().begin(), w3.data().end());
                std::vector<double> snap4(w4.data().begin(), w4.data().end());

                for (size_t i = 0; i < vec1.size(); ++i)
                {
                  near(w1[i], vec1[i], "w1 intact after subsequent WigU4SU2SU2 lookups");
                  near(owned1[i], vec1[i], "owned1 matches w1");
                }
                near(w1(1, 0, 1, 2), owned1(1, 0, 1, 2),
                     "non-const w1(...) matches owned1");
#ifdef U4LIB_ENABLE_WIGU4SU2SU2_CACHE
                auto w1_hit = u4::wigU4SU2SU2db().get_U4SU2SU2(
                    2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2);
                require(w1_hit.data().data() == ptr1,
                        "WigU4SU2SU2 cache hit returns zero-copy shared buffer");
#endif
                // Clear cache and verify all live handles remain intact.
                u4::wigU4SU2SU2db().clear();
                for (size_t i = 0; i < vec1.size(); ++i)
                  near(w1[i], vec1[i], "w1 survives wigU4SU2SU2db().clear()");
                for (size_t i = 0; i < snap2.size(); ++i)
                  near(w2[i], snap2[i], "w2 survives wigU4SU2SU2db().clear()");
                for (size_t i = 0; i < snap3.size(); ++i)
                  near(w3[i], snap3[i], "w3 survives wigU4SU2SU2db().clear()");
                for (size_t i = 0; i < snap4.size(); ++i)
                  near(w4[i], snap4[i], "w4 survives wigU4SU2SU2db().clear()");
              });
  }
} // namespace test
