#pragma once
#include "test_helpers.h"
namespace test
{
  inline void canonical(Suite& suite, Reference& ref)
  {
    for (const auto& x : couplings())
      suite.run(
          "Canonical " + label(x) +
              ": complete reduced blocks against documented values and "
              "normalization",
          [&]
          {
            int eta = u4::Eta(x.a, x.b, x.c);
            require(eta > 0, "Allowed coupling");
            auto table = u4::wigU4U3db().get_coeffs(x.a, x.b, x.c);
            require(bool(table), "Canonical coefficient table");
            int blocks = 0;
            for (auto c : subreps(x.c))
            {
              Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(eta, eta);
              for (auto a : subreps(x.a))
                for (auto b : subreps(x.b))
                {
                  auto v = table->find_block(a, b, c);
                  if (v.size() == 0)
                    continue;
                  ++blocks;
                  require(v.rows() == u3::Rho(a, b, c) && v.cols() == eta,
                          "rho/eta block dimensions");
                  gram += v.transpose() * v;
                  for (int r = 0; r < v.rows(); ++r)
                    for (int e = 0; e < eta; ++e)
                      ref.check(key(label(x), subname(a), subname(b),
                                    subname(c), r, e),
                                v(r, e));
                }
              near((gram - Eigen::MatrixXd::Identity(eta, eta)).norm(), 0,
                   "Reduced canonical orthogonality", 1e-9, 0);
            }
            require(blocks == table->size(), "All canonical blocks exercised");
            auto ga = u4::gelfandBasis(x.a), gb = u4::gelfandBasis(x.b),
                 gc = u4::gelfandBasis(x.c);
            std::set<int> selected = {0, int(gc.size() / 2),
                                      int(gc.size() - 1)};
            for (int k : selected)
            {
              auto ids = u4::expand_to_uncoupled(gc[k], ga, gb);
              Eigen::MatrixXd v(ids.size(), eta);
              for (int i = 0; i < int(ids.size()); ++i)
              {
                auto a = ga[ids[i].first], b = gb[ids[i].second];
                v.row(i) = full_cg(a, b, gc[k], *table, eta);
                if (x.a.zero())
                  near(v(i, 0), b == gc[k] ? 1 : 0, "Analytic scalar identity");
                if (x.c.zero())
                  near(v(i, 0),
                       a.conjugate() == b
                           ? a.conjugate_phase() / std::sqrt(double(ga.size()))
                           : 0,
                       "Analytic singlet");
              }
              orthogonal(v, "Reconstructed full canonical CG orthogonality");
            }
          });
    suite.run("Tutorial canonical block [2110]x[3210]->[3210]: rho and eta "
              "multiplicities",
              [&]
              {
                auto table = u4::wigU4U3db().get_coeffs(
                    {2, 1, 1, 0}, {3, 2, 1, 0}, {3, 2, 1, 0});
                auto block = table->find_block({2, 1, 0}, {3, 2, 0}, {3, 2, 0});
                require(block.rows() > 1 && block.cols() > 1,
                        "Tutorial block has rho and eta multiplicities");
                // Its complete values were checked above under the explicit
                // coupling labels.
              });

    suite.run("Analytic WigU4U3 closed forms and 12-fold S3xZ2 symmetry",
              [&]
              {
                // Compare wigU4U3db (analytic + 12-fold remap) against direct
                // WigU4U3 solver across scalars, fund, antifund, 2x1-row,
                // 2xdual-1-row, and non-analytic rho-free 12-element orbits.
                std::vector<std::tuple<u4::irrep, u4::irrep, u4::irrep>> cases = {
                    {{0, 0, 0}, {1, 1, 0}, {1, 1, 0}},
                    {{1, 1, 0}, {0, 0, 0}, {1, 1, 0}},
                    {{1, 1, 0}, {0, 1, 1}, {0, 0, 0}},
                    {{1, 1, 0}, {1, 0, 0}, {2, 1, 0}},
                    {{1, 1, 0}, {1, 0, 0}, {0, 2, 0}},
                    {{1, 1, 0}, {1, 0, 0}, {1, 0, 1}},
                    {{1, 0, 1}, {1, 0, 0}, {1, 0, 0}},
                    {{1, 1, 0}, {0, 0, 1}, {0, 1, 0}},
                    {{1, 1, 0}, {0, 0, 1}, {2, 0, 0}},
                    {{1, 1, 0}, {0, 0, 1}, {1, 1, 1}},
                    {{2, 0, 0}, {2, 0, 0}, {4, 0, 0}}, // 1-row k=0
                    {{2, 0, 0}, {2, 0, 0}, {2, 1, 0}}, // 1-row k=1
                    {{2, 0, 0}, {2, 0, 0}, {0, 2, 0}}, // 1-row k=2
                    {{0, 0, 2}, {0, 0, 2}, {0, 0, 4}}, // dual 1-row k=0
                    {{0, 0, 2}, {0, 0, 2}, {0, 2, 0}}, // dual 1-row k=2
                    {{1, 1, 0}, {0, 1, 0}, {2, 0, 1}}, // non-analytic rho-free
                };
                for (const auto& [A, B, C] : cases)
                {
                  for (int op = 0; op < 12; ++op)
                  {
                    u4::irrep tA = A, tB = B, tC = C;
                    for (int s = 0; s < 4 && u3::detail::kWig12Steps[op][s] != 0;
                         ++s)
                      u4::detail::apply_wigu4_triple_step(
                          u3::detail::kWig12Steps[op][s], tA, tB, tC);
                    auto ga = u4::gelfandBasis(tA), gb = u4::gelfandBasis(tB),
                         gc = u4::gelfandBasis(tC);
                    auto ref_tbl = u4::WigU4U3(tA, tB, tC, 1, -1, ga, gb, gc);
                    auto db_tbl = u4::wigU4U3db().get_coeffs(tA, tB, tC);
                    require(bool(db_tbl) && db_tbl->size() == ref_tbl.size(),
                            "WigU4U3 analytic/12-fold size match");
                    ref_tbl.for_each_scalar_block(
                        [&](const u3::irrep& u3a, const u3::irrep& u3b,
                            const u3::irrep& u3c, double rv)
                        {
                          auto blk = db_tbl->find_block(u3a, u3b, u3c);
                          require(blk.size() == 1, "WigU4U3 block present");
                          near(blk(0, 0), rv,
                               "WigU4U3 analytic/12-fold vs solver", 1e-11,
                               1e-11);
                        });
                  }
                }
              });
  }
} // namespace test
