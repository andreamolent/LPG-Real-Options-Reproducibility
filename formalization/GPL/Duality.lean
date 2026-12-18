import GPL.Core

open scoped BigOperators

noncomputable section

namespace GPL

-- Supplement B: finite-outcome weak-duality implication.
-- This proves the final integration step only. In particular it assumes
-- the pathwise relaxed upper bound and the zero expected penalty;
-- it does not prove conditional centring of the actual simulator.
theorem weak_duality_finite {Omega : Type*} [Fintype Omega]
    (p reward penalty upper : Omega → ℝ)
    (hp : ∀ o, 0 ≤ p o)
    (hpath : ∀ o, reward o - penalty o ≤ upper o)
    (hzero : (∑ o, p o * penalty o) = 0) :
    (∑ o, p o * reward o) ≤ ∑ o, p o * upper o := by
  have h : (∑ o, p o * (reward o - penalty o)) ≤ ∑ o, p o * upper o :=
    Finset.sum_le_sum (fun o _ => mul_le_mul_of_nonneg_left (hpath o) (hp o))
  simpa only [mul_sub, Finset.sum_sub_distrib, hzero, sub_zero] using h

end GPL

end
