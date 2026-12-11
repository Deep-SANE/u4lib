#ifndef U4LIB_DECOMPOSITION_H
#define U4LIB_DECOMPOSITION_H

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

#include "U4basis.h"

namespace u4
{

  inline std::pair<std::vector<u4::irrep>, std::vector<int>>
  decomposition(const u4::irrep& u41, const u4::irrep& u42)
  {
    if (u41.P1() == 0 && u41.P2() == 0 && u41.P3() == 0)
    {
      u4::irrep r = u42;
      r.normalize();
      return {{r}, {1}};
    }
    if (u42.P1() == 0 && u42.P2() == 0 && u42.P3() == 0)
    {
      u4::irrep r = u41;
      r.normalize();
      return {{r}, {1}};
    }

    std::vector<u4::irrep> u4cs;
    std::vector<int> etamaxs;

    u4::irrep u4a, u4b;

    if (u41.dim() <= u42.dim())
    {
      u4a = u41;
      u4b = u42;
    }
    else
    {
      u4a = u42;
      u4b = u41;
    }

    for (int n13 = u4a.n14(); n13 >= u4a.n24(); n13--)
    {
      for (int n23 = u4a.n24(); n23 >= u4a.n34(); n23--)
      {
        for (int n33 = u4a.n34(); n33 >= u4a.n44(); n33--)
        {
          for (int n12 = n13; n12 >= n23; n12--)
          {
            for (int n22 = n23; n22 >= n33; n22--)
            {
              for (int n11 = n12; n11 >= n22; n11--)
              {
                int b14 = u4a.n14() - n13, b24 = u4a.n24() - n23,
                    b34 = u4a.n34() - n33, b44 = u4a.n44(), b13 = n13 - n12,
                    b23 = n23 - n22, b33 = n33, b12 = n12 - n11, b22 = n22,
                    b11 = n11;

                assert(b14 >= 0);
                assert(b24 >= 0);
                assert(b34 >= 0);
                assert(b44 >= 0);
                assert(b13 >= 0);
                assert(b23 >= 0);
                assert(b33 >= 0);
                assert(b12 >= 0);
                assert(b22 >= 0);
                assert(b11 >= 0);

                // u4::irrep u4c = u4b;
                int n14 = u4b.n14();
                int n24 = u4b.n24();
                int n34 = u4b.n34();
                int n44 = u4b.n44();

                // u4c.n44(u4c.n44() + b14);
                n44 += b14;
                if (n44 > n34) continue;

                // u4c.n34(u4c.n34() + b13);
                n34 += b13;
                if (n34 > n24) continue;

                // u4c.n24(u4c.n24() + b12);
                n24 += b12;
                if (n24 > n14) continue;

                // u4c.n14(u4c.n14() + b11);
                n14 += b11;

                // u4c.n44(u4c.n44() + b24);
                n44 += b24;
                if (n44 > n34) continue;

                // u4c.n34(u4c.n34() + b23);
                n34 += b23;
                if (n34 > n24) continue;

                // u4c.n24(u4c.n24() + b22);
                n24 += b22;
                if (n24 > n14) continue;

                // u4c.n44(u4c.n44() + b34);
                n44 += b34;
                if (n44 > n34) continue;

                // u4c.n34(u4c.n34() + b33);
                n34 += b33;
                if (n34 > n24) continue;

                // u4c.n44(u4c.n44() + b44);
                n44 += b44;
                if (n44 > n34) continue;

                u4::irrep u4c(n14, n24, n34, n44);
                u4c.normalize();

                auto iter = std::find(u4cs.begin(), u4cs.end(), u4c);
                if (iter == u4cs.end())
                {
                  u4cs.push_back(u4c);
                  etamaxs.push_back(1);
                }
                else
                {
                  auto index = std::distance(u4cs.begin(), iter);
                  etamaxs[index]++;
                }
              }
            }
          }
        }
      }
    }

    return std::make_pair(std::move(u4cs), std::move(etamaxs));
  }

  // compute the outer multiplicity directly
  // input irreps are normalized
  inline int Eta(const u4::irrep& u4a, const u4::irrep& u4b,
                 const u4::irrep& u4c)
  {
    //std::cout << u4a << u4b << u4c << std::endl;

    // Implementation based on decomposition
    /*
    int x = u4a.quanta() + u4b.quanta() - u4c.quanta();

    if(x % 4 != 0) return 0;
    
    x /= 4;

    if ((u4c.n44() + x) < 0) x = - (u4c.n44() + x);
    u4::irrep u4c_temp(u4c.n14() + x, u4c.n24() + x, u4c.n34() + x,
                       u4c.n44() + x);

    int eta = 0, n11 = u4c_temp.n14() - u4b.n14();

    for (int n13 = u4a.n14(); n13 >= u4a.n24(); n13--)
    {
      for (int n23 = u4a.n24(); n23 >= u4a.n34(); n23--)
      {
        for (int n33 = u4a.n34(); n33 >= u4a.n44(); n33--)
        {
          for (int n12 = n13; n12 >= std::max(n23, n11); n12--)
          {
            for (int n22 = std::min(n23, n11); n22 >= n33; n22--)
            {
              int b14 = u4a.n14() - n13, b24 = u4a.n24() - n23,
                  b34 = u4a.n34() - n33, b44 = u4a.n44(), b13 = n13 - n12,
                  b23 = n23 - n22, b33 = n33, b12 = n12 - n11, b22 = n22,
                  b11 = n11;

              assert(b14 >= 0);
              assert(b24 >= 0);
              assert(b34 >= 0);
              assert(b44 >= 0);
              assert(b13 >= 0);
              assert(b23 >= 0);
              assert(b33 >= 0);
              assert(b12 >= 0);
              assert(b22 >= 0);
              assert(b11 >= 0);

              // u4::irrep u4C = u4b;
              int n14 = u4b.n14();
              int n24 = u4b.n24();
              int n34 = u4b.n34();
              int n44 = u4b.n44();

              // u4C.n44(u4C.n44() + b14);
              n44 += b14;
              if (n44 > n34) continue;

              // u4C.n34(u4C.n34() + b13);
              n34 += b13;
              if (n34 > n24) continue;

              // u4C.n24(u4C.n24() + b12);
              n24 += b12;
              if (n24 > n14) continue;

              // u4C.n14(u4C.n14() + b11);
              n14 += b11;
              if (n14 != u4c_temp.n14()) continue;

              // u4C.n44(u4C.n44() + b24);
              n44 += b24;
              if (n44 > n34) continue;

              // u4C.n34(u4C.n34() + b23);
              n34 += b23;
              if (n34 > n24) continue;

              // u4C.n24(u4C.n24() + b22);
              n24 += b22;
              if (n24 > n14) continue;
              if (n24 != u4c_temp.n24()) continue;

              // u4C.n44(u4C.n44() + b34);
              n44 += b34;
              if (n44 > n34) continue;

              // u4C.n34(u4C.n34() + b33);
              n34 += b33;
              if (n34 > n24) continue;
              if (n34 != u4c_temp.n34()) continue;

              // u4C.n44(u4C.n44() + b44);
              n44 += b44;
              if (n44 > n34) continue;
              if (n44 != u4c_temp.n44()) continue;
              
              eta++;
            }
          }
        }
      }
    }
    */

    // Implementation based on http://arxiv.org/abs/quant-ph/9704014v1,
    // with exact scalar, Pieri (1-row / dual 1-row), symmetry (swap + conj),
    // and closed-form e3 count fast paths.
    int a1 = u4a.P1(), a2 = u4a.P2(), a3 = u4a.P3();
    int b1 = u4b.P1(), b2 = u4b.P2(), b3 = u4b.P3();
    int c1 = u4c.P1(), c2 = u4c.P2(), c3 = u4c.P3();

    // Exact scalar fast paths.
    if ((a1 | a2 | a3) == 0)
      return (b1 == c1 && b2 == c2 && b3 == c3) ? 1 : 0;
    if ((b1 | b2 | b3) == 0)
      return (a1 == c1 && a2 == c2 && a3 == c3) ? 1 : 0;
    if ((c1 | c2 | c3) == 0)
      return (a1 == b3 && a2 == b2 && a3 == b1) ? 1 : 0;

    // Use Eta(a,b,c) = Eta(b,a,c) = Eta(a*,b*,c*) to minimize (m3, m2) on b,
    // collapsing the e2 loop whenever either factor is 1-row, 2-row, or dual.
    const int best_no_conj = std::min(b3, a3);
    const int best_conj = std::min(b1, a1);
    if (best_conj < best_no_conj ||
        (best_conj == best_no_conj &&
         std::min(b1 + b2, a1 + a2) < std::min(b2 + b3, a2 + a3)))
    {
      std::swap(a1, a3);
      std::swap(b1, b3);
      std::swap(c1, c3);
    }
    if (a3 < b3 || (a3 == b3 && a2 < b2))
    {
      std::swap(a1, b1);
      std::swap(a2, b2);
      std::swap(a3, b3);
    }

    const int l3 = a3, l2 = a2 + a3, l1 = a1 + l2;
    const int m3 = b3, m2 = b2 + b3, m1 = b1 + m2;
    const int k3 = c3, k2 = c2 + c3, k1 = c1 + k2;

    const int q = (l1 + l2 + l3) + (m1 + m2 + m3) - (k1 + k2 + k3);
    if ((q & 3) != 0) return 0;

    const int n4 = q >> 2;
    if (n4 < 0) return 0;

    const int n1 = k1 + n4;
    const int n2 = k2 + n4;
    const int n3 = k3 + n4;

    // Exact Pieri rule for 1-row factor (m2 == m3 == 0) or its conjugate.
    if (m2 == 0)
      return (n1 >= l1 && l1 >= n2 && n2 >= l2 &&
              l2 >= n3 && n3 >= l3 && l3 >= n4)
                 ? 1
                 : 0;

    const int e1min = std::max(0, n2 - l1);
    int e1max = std::min({n2 - l2, n1 - l1, m2});
    if (e1min > e1max) return 0;

    const int c_a = m2 + n4 - n3 - m3;
    const int c_b = l3 + m2 - n3;
    const int c_c = n4 - l3 - m3;
    const int c_d = l1 + l2 + l3 + 2 * m2 - n1 - n2 - n3;
    const int c_e = l1 + l2 + m2 - n1 - n2;
    const int c_f = m2 - m3;
    const int c_g = l2 - n3 + m2;

    // 2-row factor (m3 == 0) or its conjugate: e2 == 0 only.
    if (m3 == 0)
    {
      e1max = std::min(e1max, n2 - n3);
      if (e1min > e1max) return 0;
      const int e3_lo_c = std::max({0, c_c, c_d});
      const int e3_hi_c = std::min({c_f, n4, m2});
      int eta = 0;
      for (int e1 = e1min; e1 <= e1max; ++e1)
      {
        const int lo = std::max({e3_lo_c, e1 + c_e, c_a - e1, c_b - e1});
        const int hi = std::min({e3_hi_c, m2 - e1, c_g - e1});
        if (hi >= lo) eta += (hi - lo + 1);
      }
      return eta;
    }

    const int e2_hi_c = std::min(m3, n3 - n4);
    int eta = 0;
    for (int e1 = e1min; e1 <= e1max; ++e1)
    {
      const int e2min = std::max(n3 - n2 + e1, 0);
      const int e2max = std::min(e1, e2_hi_c);
      if (e2min > e2max) continue;

      const int lo_e1 = std::max(e1 + c_e, 0);
      const int hi_e1 = std::min(m2 - e1, c_f);
      if (lo_e1 > hi_e1) continue;

      for (int e2 = e2min; e2 <= e2max; ++e2)
      {
        const int e3min = std::max({lo_e1,
                                    2 * e2 - e1 + c_a,
                                    e2 - e1 + c_b,
                                    e2 + c_c,
                                    e2 + c_d});
        const int e3max = std::min({hi_e1,
                                    n4 - m3 + e2,
                                    c_g - e1 + e2,
                                    m2 - e2});
        if (e3max >= e3min) eta += (e3max - e3min + 1);
      }
    }

    return eta;
  }

  // alternative called 'mult':
  inline int mult(const u4::irrep& u4a, const u4::irrep& u4b,
                  const u4::irrep& u4c)
  {
    return u4::Eta(u4a, u4b, u4c);
  }
} // namespace u4

#endif
