#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <U4generatorsRME.h>

#include "test_helpers.h"

namespace
{
  // Verify that a null-space problem crosses the krans LOBPCG routing
  // thresholds (size >= 10000 and cols > 5 * nullity), that LOBPCG converges
  // directly without falling back to QR when NULLSPACE_SOLVER_KRANS is active,
  // and that it reproduces the exact QR canonicalized basis with matching
  // signs and multiplicity ordering.
  template <class Matrix>
  void verify_lobpcg_route(const Matrix& mat, int nullity,
                           const std::string& label)
  {
    test::require(nullity > 0, label + ": positive nullity");
    test::require(mat.size() >= 10000,
                  label + ": matrix size must be >= 10000 for LOBPCG route");
    test::require(mat.cols() > 5 * nullity,
                  label + ": cols must exceed 5 * nullity for LOBPCG route");

    Eigen::MatrixXd qr_res = utils::null_space(mat);
    test::require(qr_res.rows() == mat.cols() && qr_res.cols() == nullity,
                  label + ": QR basis shape");
    test::near(utils::nullspace_error(mat, qr_res), 0.0,
               label + ": QR null-space residual", 1e-10, 0.0);
    test::orthogonal(qr_res, label + ": QR basis orthonormality");

#if defined(NULLSPACE_SOLVER_KRANS)
    // Run libkrans LOBPCG directly with a fixed RNG seed and the exact solver
    // options used in utils::null_space_krans so the test is deterministic and
    // a silent QR fall-back cannot hide failure.
    const auto n = mat.cols();
    krans::EigenSparseMatrixAdapter A(mat);
    krans::EigenVectorFactory vf(static_cast<std::size_t>(n), /*seed=*/42u);

    krans::solvers::LOBPCGOptions opt;
    opt.nev = static_cast<std::size_t>(nullity);
    opt.nullity_known = nullity;
    opt.block_size =
        std::max<std::size_t>(static_cast<std::size_t>(nullity) + 8, 16);
    opt.tol_abs = 1e-14;
    opt.tol_rel = 1e-14;

    auto basis = krans::solvers::find_nullspace_lobpcg(A, vf, opt);
    test::require(static_cast<int>(basis.size()) == nullity,
                  label + ": LOBPCG converged to full nullity");

    Eigen::MatrixXd lobpcg_res(n, nullity);
    for (int i = 0; i < nullity; ++i)
      lobpcg_res.col(i) =
          dynamic_cast<krans::EigenVectorAdapter&>(*basis[i]).view();

#ifdef FIX_MULTIS_AMBIGUITY
    Eigen::MatrixXd res_t = lobpcg_res.transpose();
    utils::ReducedRowEchelon(res_t);
    lobpcg_res = res_t.transpose();
    utils::GramSchmidt(lobpcg_res);
#endif
    utils::SignConvention(lobpcg_res, 1e-12);

    test::near(utils::nullspace_error(mat, lobpcg_res), 0.0,
               label + ": direct LOBPCG null-space residual", 1e-10, 0.0);
    test::orthogonal(lobpcg_res, label + ": direct LOBPCG orthonormality");
    test::near((lobpcg_res - qr_res).norm(), 0.0,
               label + ": direct LOBPCG vs QR Frobenius norm", 1e-9, 0.0);
    for (int i = 0; i < lobpcg_res.rows(); ++i)
      for (int j = 0; j < lobpcg_res.cols(); ++j)
        test::near(lobpcg_res(i, j), qr_res(i, j),
                   label + ": direct LOBPCG vs QR entry agreement", 1e-10,
                   1e-10);

    Eigen::MatrixXd krans_res = utils::null_space_krans(mat, nullity);
    test::near((krans_res - qr_res).norm(), 0.0,
               label + ": null_space_krans vs QR Frobenius norm", 1e-9, 0.0);
#endif
  }

  std::array<int, 6> gtkey(const u4::gelfand& g)
  {
    return {g.n13(), g.n23(), g.n33(), g.n12(), g.n22(), g.n11()};
  }

  std::vector<int> conjugate_permutation(const std::vector<u4::gelfand>& gs,
                                         const std::vector<u4::gelfand>& bs)
  {
    std::map<std::array<int, 6>, int> lookup;
    for (int i = 0; i < int(bs.size()); ++i)
      lookup[gtkey(bs[i])] = i;
    std::vector<int> perm(gs.size());
    for (int i = 0; i < int(gs.size()); ++i)
      perm[i] = lookup.at(gtkey(gs[i].conjugate()));
    return perm;
  }

  void check_canonical_identities(const u4::irrep& a, const u4::irrep& b,
                                  const u4::irrep& c)
  {
    int eta = u4::Eta(a, b, c);
    test::require(eta > 0, "Allowed coupling");
    auto table = u4::wigU4U3db().get_coeffs(a, b, c);
    test::require(bool(table), "Canonical coefficient table");
    int blocks = 0;
    for (auto uc : test::subreps(c))
    {
      Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(eta, eta);
      for (auto ua : test::subreps(a))
        for (auto ub : test::subreps(b))
        {
          auto v = table->find_block(ua, ub, uc);
          if (v.size() == 0)
            continue;
          ++blocks;
          test::require(v.rows() == u3::Rho(ua, ub, uc) && v.cols() == eta,
                        "rho/eta block dimensions");
          gram += v.transpose() * v;
        }
      test::near((gram - Eigen::MatrixXd::Identity(eta, eta)).norm(), 0.0,
                 "Reduced canonical orthogonality", 1e-9, 0.0);
    }
    test::require(blocks == table->size(), "All canonical blocks exercised");

    auto ga = u4::gelfandBasis(a), gb = u4::gelfandBasis(b),
         gc = u4::gelfandBasis(c);
    std::set<int> selected = {0, int(gc.size() / 2), int(gc.size() - 1)};
    for (int k : selected)
    {
      auto ids = u4::expand_to_uncoupled(gc[k], ga, gb);
      Eigen::MatrixXd v(ids.size(), eta);
      for (int i = 0; i < int(ids.size()); ++i)
      {
        auto ga_i = ga[ids[i].first], gb_i = gb[ids[i].second];
        v.row(i) = test::full_cg(ga_i, gb_i, gc[k], *table, eta);
        if (c.zero())
          test::near(v(i, 0),
                     ga_i.conjugate() == gb_i
                         ? ga_i.conjugate_phase() / std::sqrt(double(ga.size()))
                         : 0.0,
                     "Analytic singlet phase");
      }
      test::orthogonal(v, "Reconstructed full canonical CG orthogonality");
    }
  }
} // namespace

int main(int argc, char** argv)
{
  u4::initialize(&argc, &argv);
  test::Suite suite;

  // -------------------------------------------------------------------------
  // 1. Canonical U(4)>U(3) coupling null-space route (E34E23E12 -> LOBPCG)
  // -------------------------------------------------------------------------
  suite.run(
      "Nullspace E34E23E12 (1,1,1)x(1,1,1)->(1,0,1) (eta=3): LOBPCG route vs "
      "QR",
      [&]
      {
        u4::irrep a(1, 1, 1), c(1, 0, 1);
        auto ga = u4::gelfandBasis(a), gc = u4::gelfandBasis(c);
        auto idx = u4::expand_to_uncoupled(gc[0], ga, ga);
        auto mat = u4::E34E23E12(ga, ga, idx);
        verify_lobpcg_route(mat, u4::Eta(a, a, c),
                            "E34E23E12 (1,1,1)x(1,1,1)->(1,0,1)");
      });

  suite.run(
      "Nullspace E34E23E12 (2,1,1)x(1,1,2)->(1,0,1) (eta=3, 195k entries): "
      "LOBPCG route and canonical CG identities",
      [&]
      {
        u4::irrep a(2, 1, 1), b(1, 1, 2), c(1, 0, 1);
        auto ga = u4::gelfandBasis(a), gb = u4::gelfandBasis(b),
             gc = u4::gelfandBasis(c);
        auto idx = u4::expand_to_uncoupled(gc[0], ga, gb);
        auto mat = u4::E34E23E12(ga, gb, idx);
        verify_lobpcg_route(mat, u4::Eta(a, b, c),
                            "E34E23E12 (2,1,1)x(1,1,2)->(1,0,1)");
        check_canonical_identities(a, b, c);
      });

  suite.run(
      "Nullspace E34E23E12 (1,2,1)x(1,2,1)->(0,0,0) (eta=1, 768k entries): "
      "LOBPCG route and analytic singlet phases",
      [&]
      {
        u4::irrep a(1, 2, 1), z(0, 0, 0);
        auto ga = u4::gelfandBasis(a), gz = u4::gelfandBasis(z);
        auto idx = u4::expand_to_uncoupled(gz[0], ga, ga);
        auto mat = u4::E34E23E12(ga, ga, idx);
        verify_lobpcg_route(mat, 1, "E34E23E12 (1,2,1)x(1,2,1)->(0,0,0)");
        check_canonical_identities(a, a, z);
      });

  suite.run(
      "Nullspace E34E23E12 (3,1,1)x(1,1,3)->(0,0,0) and (1,0,1) (>1M..2.1M "
      "entries): LOBPCG route vs QR",
      [&]
      {
        u4::irrep a(3, 1, 1), b(1, 1, 3);
        auto ga = u4::gelfandBasis(a), gb = u4::gelfandBasis(b);
        for (u4::irrep c : {u4::irrep(0, 0, 0), u4::irrep(1, 0, 1)})
        {
          auto gc = u4::gelfandBasis(c);
          auto idx = u4::expand_to_uncoupled(gc[0], ga, gb);
          auto mat = u4::E34E23E12(ga, gb, idx);
          test::require(mat.size() > 1000000, "Expected >1M dense entries");
          verify_lobpcg_route(mat, u4::Eta(a, b, c),
                              "E34E23E12 (3,1,1)x(1,1,3)->" + test::irname(c));
        }
      });

  // -------------------------------------------------------------------------
  // 2. Physical SU(4)>SU(2)xSU(2) transformation null-space route (STproj)
  // -------------------------------------------------------------------------
  suite.run(
      "Nullspace STprojection (4,3,2)/(2,3,4) (SS,TT)=(2,2),(2,0): LOBPCG "
      "route, lowering and distinct-irrep conjugation",
      [&]
      {
        u4::irrep ir(4, 3, 2), bar(2, 3, 4);
        auto gs = u4::gelfandBasis(ir), bs = u4::gelfandBasis(bar);
        auto perm = conjugate_permutation(gs, bs);
        for (auto [SS, TT] : std::vector<std::pair<int, int>>{{2, 2}, {2, 0}})
        {
          u4::physicalvector p(ir, SS, TT), pbar(bar, SS, TT);
          auto cano = u4::expand_to_gelfand(SS, TT, gs);
          auto STproj = u4::STprojection(gs, cano);
          verify_lobpcg_route(STproj, p.zeta(),
                              "STproj (4,3,2) SS=" + std::to_string(SS) +
                                  " TT=" + std::to_string(TT));

          auto [ids, vs] = u4::phys_to_cano_allM(p, gs);
          auto [bids, bvs] = u4::phys_to_cano_allM(pbar, bs);
          for (int s = 0; s <= SS; ++s)
            for (int t = 0; t <= TT; ++t)
            {
              int ms = SS - 2 * s, mt = TT - 2 * t;
              auto f = test::full(ids[s][t], vs[s][t], int(gs.size()));
              auto bf = test::full(bids[SS - s][TT - t], bvs[SS - s][TT - t],
                                   int(bs.size()));
              auto [sids, sv] = u4::phys_to_cano(p, ms, mt, gs);
              test::near((f - test::full(sids, sv, int(gs.size()))).norm(), 0.0,
                         "Single/all-M agreement", 1e-9, 0.0);
              test::orthogonal(f, "Physical basis orthogonality");
              if (s > 0)
              {
                auto [ii, v] =
                    u4::lowerMS(p, ms, mt, gs, ids[s - 1][t], vs[s - 1][t]);
                test::near((f - test::full(ii, v, int(gs.size()))).norm(), 0.0,
                           "Explicit S_- lowering", 1e-9, 0.0);
              }
              if (t > 0)
              {
                auto [ii, v] =
                    u4::lowerMT(p, ms, mt, gs, ids[s][t - 1], vs[s][t - 1]);
                test::near((f - test::full(ii, v, int(gs.size()))).norm(), 0.0,
                           "Explicit T_- lowering", 1e-9, 0.0);
              }
              Eigen::MatrixXd mapped =
                  Eigen::MatrixXd::Zero(bs.size(), f.cols());
              for (int i = 0; i < int(gs.size()); ++i)
                mapped.row(perm[i]) = gs[i].conjugate_phase() * f.row(i);
              double phase = test::sign(ir.P1() + ir.P2() + ir.P3() -
                                        (SS + TT - ms - mt) / 2);
              test::near((mapped - phase * bf).norm(), 0.0,
                         "Distinct conjugate irreps (4,3,2)<->(2,3,4)", 1e-9,
                         0.0);
            }
        }
      });

  suite.run(
      "Nullspace STprojection (3,3,3) (SS,TT)=(4,0),(2,2): LOBPCG route, "
      "lowering and self-conjugate D",
      [&]
      {
        u4::irrep ir(3, 3, 3);
        auto gs = u4::gelfandBasis(ir);
        auto perm = conjugate_permutation(gs, gs);
        for (auto [SS, TT] : std::vector<std::pair<int, int>>{{4, 0}, {2, 2}})
        {
          u4::physicalvector p(ir, SS, TT);
          auto cano = u4::expand_to_gelfand(SS, TT, gs);
          auto STproj = u4::STprojection(gs, cano);
          verify_lobpcg_route(STproj, p.zeta(),
                              "STproj (3,3,3) SS=" + std::to_string(SS) +
                                  " TT=" + std::to_string(TT));

          auto [ids, vs] = u4::phys_to_cano_allM(p, gs);
          Eigen::MatrixXd D;
          for (int s = 0; s <= SS; ++s)
            for (int t = 0; t <= TT; ++t)
            {
              int ms = SS - 2 * s, mt = TT - 2 * t;
              auto f = test::full(ids[s][t], vs[s][t], int(gs.size()));
              auto bf = test::full(ids[SS - s][TT - t], vs[SS - s][TT - t],
                                   int(gs.size()));
              auto [sids, sv] = u4::phys_to_cano(p, ms, mt, gs);
              test::near((f - test::full(sids, sv, int(gs.size()))).norm(), 0.0,
                         "Single/all-M agreement", 1e-9, 0.0);
              test::orthogonal(f, "Physical basis orthogonality");
              if (s > 0)
              {
                auto [ii, v] =
                    u4::lowerMS(p, ms, mt, gs, ids[s - 1][t], vs[s - 1][t]);
                test::near((f - test::full(ii, v, int(gs.size()))).norm(), 0.0,
                           "Explicit S_- lowering", 1e-9, 0.0);
              }
              if (t > 0)
              {
                auto [ii, v] =
                    u4::lowerMT(p, ms, mt, gs, ids[s][t - 1], vs[s][t - 1]);
                test::near((f - test::full(ii, v, int(gs.size()))).norm(), 0.0,
                           "Explicit T_- lowering", 1e-9, 0.0);
              }
              Eigen::MatrixXd mapped =
                  Eigen::MatrixXd::Zero(gs.size(), f.cols());
              for (int i = 0; i < int(gs.size()); ++i)
                mapped.row(perm[i]) = gs[i].conjugate_phase() * f.row(i);
              double rotation = test::sign(s + t);
              Eigen::MatrixXd d = rotation * bf.transpose() * mapped;
              if (s == 0 && t == 0)
                D = d;
              test::near((d - D).norm(), 0.0, "D projection independence", 1e-9,
                         0.0);
              test::near((mapped - rotation * bf * D).norm(), 0.0,
                         "Self-conjugate reconstruction", 1e-9, 0.0);
              test::near((D - D.transpose()).norm(), 0.0, "D symmetry", 1e-9,
                         0.0);
              test::near(
                  (D * D - Eigen::MatrixXd::Identity(D.rows(), D.cols()))
                      .norm(),
                  0.0, "D squared = I", 1e-9, 0.0);
            }
        }
      });

  suite.run(
      "Nullspace STprojection (4,2,4) (SS,TT)=(4,2),(4,0),(2,4) (zeta=2,3): "
      "LOBPCG route, self-conjugate D and RME_U",
      [&]
      {
        u4::irrep ir(4, 2, 4);
        auto gs = u4::gelfandBasis(ir);
        auto perm = conjugate_permutation(gs, gs);
        for (auto [SS, TT, expected_zeta] :
             std::vector<std::tuple<int, int, int>>{
                 {4, 2, 3}, {4, 0, 2}, {2, 4, 3}})
        {
          u4::physicalvector p(ir, SS, TT);
          test::require(p.zeta() == expected_zeta, "Expected zeta");
          auto cano = u4::expand_to_gelfand(SS, TT, gs);
          auto STproj = u4::STprojection(gs, cano);
          verify_lobpcg_route(STproj, p.zeta(),
                              "STproj (4,2,4) SS=" + std::to_string(SS) +
                                  " TT=" + std::to_string(TT));

          auto [ids_h, T_h] = u4::phys_to_cano(p, SS, TT, gs);
          auto [ids_l, T_l] = u4::phys_to_cano(p, -SS, -TT, gs);
          test::near(utils::nullspace_error(STproj, T_h), 0.0,
                     "phys_to_cano STproj residual", 1e-10, 0.0);
          test::orthogonal(T_h, "phys_to_cano HWS orthogonality");
          auto f = test::full(ids_h, T_h, int(gs.size()));
          auto bf = test::full(ids_l, T_l, int(gs.size()));
          Eigen::MatrixXd mapped = Eigen::MatrixXd::Zero(gs.size(), f.cols());
          for (int i = 0; i < int(gs.size()); ++i)
            mapped.row(perm[i]) = gs[i].conjugate_phase() * f.row(i);
          Eigen::MatrixXd D = bf.transpose() * mapped;
          test::near((mapped - bf * D).norm(), 0.0, "D reconstruction", 1e-9,
                     0.0);
          test::near((D - D.transpose()).norm(), 0.0, "D symmetry", 1e-9, 0.0);
          test::near(
              (D * D - Eigen::MatrixXd::Identity(D.rows(), D.cols())).norm(),
              0.0, "D squared = I", 1e-9, 0.0);
        }

        // Physical U-generator RMEs across LOBPCG-solved subspaces with
        // distinct multiplicities (zeta=3 and zeta=2): verifies shape and
        // transpose relation in the tt = -2 branch.
        u4::physicalvector p42(ir, 4, 2), p40(ir, 4, 0);
        std::vector<int> bz42_40, kz42_40, bz40_42, kz40_42;
        auto u42_40 = u4::RME_U(p42, p40, bz42_40, kz42_40);
        auto u40_42 = u4::RME_U(p40, p42, bz40_42, kz40_42);
        test::require(u42_40.rows() == 3 && u42_40.cols() == 2,
                      "RME_U (4,2)->(4,0) shape");
        test::require(u40_42.rows() == 2 && u40_42.cols() == 3,
                      "RME_U (4,0)->(4,2) shape");
        test::require(bz40_42 == std::vector<int>({0, 1}) &&
                          kz40_42 == std::vector<int>({0, 1, 2}),
                      "RME_U tt=-2 zero-based zeta indices");
        test::near((u40_42 + u42_40.transpose()).norm(), 0.0,
                   "RME_U (4,2,4) tt=-2 transpose relation", 1e-9, 0.0);
      });

  suite.run(
      "Nullspace STprojection (3,4,3) (SS,TT)=(4,2),(4,4) (zeta=4,6): larger "
      "LOBPCG systems, lowering and self-conjugate D",
      [&]
      {
        u4::irrep ir(3, 4, 3);
        auto gs = u4::gelfandBasis(ir);
        auto perm = conjugate_permutation(gs, gs);
        for (auto [SS, TT, expected_zeta] :
             std::vector<std::tuple<int, int, int>>{{4, 2, 4}, {4, 4, 6}})
        {
          u4::physicalvector p(ir, SS, TT);
          test::require(p.zeta() == expected_zeta, "Expected zeta");
          auto cano = u4::expand_to_gelfand(SS, TT, gs);
          auto STproj = u4::STprojection(gs, cano);
          verify_lobpcg_route(STproj, p.zeta(),
                              "STproj (3,4,3) SS=" + std::to_string(SS) +
                                  " TT=" + std::to_string(TT));

          auto [ids_h, T_h] = u4::phys_to_cano(p, SS, TT, gs);
          auto [ids_s, T_s] = u4::phys_to_cano(p, SS - 2, TT, gs);
          auto [ids_t, T_t] = u4::phys_to_cano(p, SS, TT - 2, gs);
          auto [ids_l, T_l] = u4::phys_to_cano(p, -SS, -TT, gs);
          test::near(utils::nullspace_error(STproj, T_h), 0.0,
                     "phys_to_cano STproj residual", 1e-10, 0.0);
          test::orthogonal(T_h, "phys_to_cano HWS orthogonality");

          auto [ls_ids, ls_T] = u4::lowerMS(p, SS - 2, TT, gs, ids_h, T_h);
          test::near((test::full(ids_s, T_s, int(gs.size())) -
                      test::full(ls_ids, ls_T, int(gs.size())))
                         .norm(),
                     0.0, "S_- lowering one step", 1e-9, 0.0);
          auto [lt_ids, lt_T] = u4::lowerMT(p, SS, TT - 2, gs, ids_h, T_h);
          test::near((test::full(ids_t, T_t, int(gs.size())) -
                      test::full(lt_ids, lt_T, int(gs.size())))
                         .norm(),
                     0.0, "T_- lowering one step", 1e-9, 0.0);

          auto f = test::full(ids_h, T_h, int(gs.size()));
          auto bf = test::full(ids_l, T_l, int(gs.size()));
          Eigen::MatrixXd mapped = Eigen::MatrixXd::Zero(gs.size(), f.cols());
          for (int i = 0; i < int(gs.size()); ++i)
            mapped.row(perm[i]) = gs[i].conjugate_phase() * f.row(i);
          Eigen::MatrixXd D = bf.transpose() * mapped;
          test::near((mapped - bf * D).norm(), 0.0, "D reconstruction", 1e-9,
                     0.0);
          test::near((D - D.transpose()).norm(), 0.0, "D symmetry", 1e-9, 0.0);
          test::near(
              (D * D - Eigen::MatrixXd::Identity(D.rows(), D.cols())).norm(),
              0.0, "D squared = I", 1e-9, 0.0);
        }
      });

  // -------------------------------------------------------------------------
  // 3. Thread-safety of concurrent null_space_krans LOBPCG calls under OpenMP
  // -------------------------------------------------------------------------
#if defined(_OPENMP) && defined(NULLSPACE_SOLVER_KRANS)
  suite.run(
      "Nullspace OpenMP concurrency: parallel null_space_krans LOBPCG calls "
      "match serial solves",
      [&]
      {
        struct Job
        {
          Eigen::SparseMatrix<double> mat;
          int nullity;
        };
        std::vector<Job> jobs;
        // Three E34E23E12 and three STprojection LOBPCG-sized problems:
        for (auto [a, b, c] :
             std::vector<std::tuple<u4::irrep, u4::irrep, u4::irrep>>{
                 {{1, 1, 1}, {1, 1, 1}, {1, 0, 1}},
                 {{2, 0, 2}, {2, 0, 2}, {1, 0, 1}},
                 {{2, 1, 1}, {1, 1, 2}, {1, 0, 1}}})
        {
          auto ga = u4::gelfandBasis(a), gb = u4::gelfandBasis(b),
               gc = u4::gelfandBasis(c);
          auto idx = u4::expand_to_uncoupled(gc[0], ga, gb);
          jobs.push_back({u4::E34E23E12(ga, gb, idx), u4::Eta(a, b, c)});
        }
        {
          u4::irrep ir(4, 2, 4);
          auto gs = u4::gelfandBasis(ir);
          for (auto [SS, TT] :
               std::vector<std::pair<int, int>>{{4, 2}, {4, 0}, {2, 4}})
          {
            u4::physicalvector p(ir, SS, TT);
            auto cano = u4::expand_to_gelfand(SS, TT, gs);
            jobs.push_back({u4::STprojection(gs, cano), p.zeta()});
          }
        }

        std::vector<Eigen::MatrixXd> serial(jobs.size()), parallel(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i)
        {
          test::require(jobs[i].mat.size() >= 10000 &&
                            jobs[i].mat.cols() > 5 * jobs[i].nullity,
                        "Parallel job crosses LOBPCG threshold");
          serial[i] = utils::null_space_krans(jobs[i].mat, jobs[i].nullity);
        }

#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < int(jobs.size()); ++i)
          parallel[i] = utils::null_space_krans(jobs[i].mat, jobs[i].nullity);

        for (size_t i = 0; i < jobs.size(); ++i)
        {
          test::near((parallel[i] - serial[i]).norm(), 0.0,
                     "Concurrent vs serial null_space_krans agreement", 1e-10,
                     0.0);
        }
      });
#endif

  u4::finalize();
  return suite.result();
}
