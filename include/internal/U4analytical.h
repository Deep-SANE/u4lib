#ifndef U4LIB_INTERNAL_U4ANALYTICAL_H
#define U4LIB_INTERNAL_U4ANALYTICAL_H

#include <array>
#include <cstdint>

#include "../U4irrep.h"
#include <internal/U3analytical.h>

namespace u4
{
  namespace detail
  {
    using u3::detail::sign_pow;

    // check for SU(4)-scalar irrep (0,0,0), ignoring U(1) shift n44
    inline bool is_scalar(const u4::irrep& r)
    {
      return (r.P1() == 0) && (r.P2() == 0) && (r.P3() == 0);
    }

    // SU(4) interchange phase for multiplicity-1 coupling X x Y -> Z:
    //   Phi_4(X, Y; Z) = (-1)^((P1_X + P2_X) + (P1_Y + P2_Y) - (P1_Z + P2_Z))
    inline double phi4(const u4::irrep& X, const u4::irrep& Y,
                       const u4::irrep& Z)
    {
      return sign_pow((X.P1() + X.P2()) + (Y.P1() + Y.P2()) -
                      (Z.P1() + Z.P2()));
    }

    // SU(4) physical conjugation sign for non-self-conjugate irreps (P1 != P3)
    inline double eps4(const u4::irrep& r)
    {
      return (r.P1() > r.P3()) ? sign_pow(r.P1() + r.P2() + r.P3())
                               : sign_pow(r.P2());
    }

    // SU(4) GT double-conjugation sign C_GT^2(R) = (-1)^(P1 + P3)
    inline double fs4(const u4::irrep& r)
    {
      return sign_pow(r.P1() + r.P3());
    }

    // pack a normalized SU(4) irrep into a rank-ordered 64-bit key
    inline uint64_t pack_su4(const u4::irrep& r)
    {
      return (static_cast<uint64_t>(r.P1() + r.P2() + r.P3()) << 24) |
             (static_cast<uint64_t>(r.P1()) << 16) |
             (static_cast<uint64_t>(r.P2()) << 8) |
             static_cast<uint64_t>(r.P3());
    }

  } // namespace detail
} // namespace u4

#endif
