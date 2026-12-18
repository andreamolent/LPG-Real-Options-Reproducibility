import GPL.Core

/-! Proposition 5, nonnegative moment feasibility. A finite endpoint law
with weights U and a finite conditional law at each endpoint is used.
The necessary inequality is proved for any finite conditional support;
the sufficient law is explicitly constructed on Fin 2, using the same
independent multiplier at all endpoints. No assertion about feasibility
for the specific projected CIR endpoints is made. -/

open scoped BigOperators
noncomputable section

namespace GPL

theorem weighted_jensen_square {A : Type*} [Fintype A]
    (q x : A → ℝ) (m : ℝ) (hq : ∀ a, 0 ≤ q a)
    (hmass : (∑ a, q a) = 1) (hmean : (∑ a, q a * x a) = m) :
    m ^ 2 ≤ ∑ a, q a * x a ^ 2 := by
  have hn : 0 ≤ ∑ a, q a * (x a - m) ^ 2 :=
    Finset.sum_nonneg (fun a _ => mul_nonneg (hq a) (sq_nonneg _))
  have he : (∑ a, q a * (x a - m) ^ 2) =
      (∑ a, q a * x a ^ 2) - (2 * m) * (∑ a, q a * x a) + m ^ 2 * (∑ a, q a) := by
    calc
      (∑ a, q a * (x a - m) ^ 2) =
          ∑ a, (q a * x a ^ 2 - (2 * m) * (q a * x a) + m ^ 2 * q a) := by
        apply Finset.sum_congr rfl
        intro a ha
        ring
      _ = _ := by simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
  rw [hmean, hmass] at he
  nlinarith only [hn, he]

noncomputable def condMean {J A : Type*} [Fintype A]
    (q x : J → A → ℝ) (j : J) : ℝ := ∑ a, q j a * x j a

noncomputable def condSecond {J A : Type*} [Fintype A]
    (q x : J → A → ℝ) (j : J) : ℝ := ∑ a, q j a * x j a ^ 2

-- vbar is the endpoint mean in the paper. Algebra below permits any fixed
-- center, so the covariance interpretation additionally takes vbar = E[V'].
def MomentFeasible {J : Type*} [Fintype J]
    (U v : J → ℝ) (vbar M S C : ℝ) : Prop :=
  ∃ m : J → ℝ, (∀ j, 0 ≤ m j) ∧
    (∑ j, U j * m j) = M ∧
    (∑ j, U j * (v j - vbar) * m j) = C ∧
    (∑ j, U j * (m j)^2) ≤ S

def JointMoments {J A : Type*} [Fintype J] [Fintype A]
    (U v : J → ℝ) (vbar M S C : ℝ) (q x : J → A → ℝ) : Prop :=
  (∀ j a, 0 ≤ q j a) ∧ (∀ j a, 0 ≤ x j a) ∧
  (∀ j, (∑ a, q j a) = 1) ∧
  (∑ j, U j * condMean q x j) = M ∧
  (∑ j, U j * (v j - vbar) * condMean q x j) = C ∧
  (∑ j, U j * condSecond q x j) = S

theorem moment_necessity {J A : Type*} [Fintype J] [Fintype A]
    (U v : J → ℝ) (vbar M S C : ℝ) (hU : ∀ j, 0 ≤ U j)
    (q x : J → A → ℝ) (h : JointMoments U v vbar M S C q x) :
    MomentFeasible U v vbar M S C := by
  obtain ⟨hq, hx, hr, hm, hc, hs⟩ := h
  refine ⟨condMean q x, ?_, hm, hc, ?_⟩
  · intro j
    exact Finset.sum_nonneg (fun a _ => mul_nonneg (hq j a) (hx j a))
  · rw [← hs]
    apply Finset.sum_le_sum
    intro j hj
    exact mul_le_mul_of_nonneg_left
      (weighted_jensen_square (q j) (x j) (condMean q x j) (hq j) (hr j) rfl) (hU j)

-- If M>0, the positive conditional mean has strictly positive second
-- moment B; the common multiplier takes values S/B and 0, with
-- probabilities B/S and 1-B/S respectively.
theorem moment_sufficiency {J : Type*} [Fintype J]
    (U v : J → ℝ) (vbar M S C : ℝ) (hU : ∀ j, 0 ≤ U j)
    (hMass : (∑ j, U j) = 1) (hM : 0 < M)
    (h : MomentFeasible U v vbar M S C) :
    ∃ q x : J → Fin 2 → ℝ, JointMoments U v vbar M S C q x := by
  obtain ⟨m, hm, hmean, hcov, hsecond⟩ := h
  let B : ℝ := ∑ j, U j * (m j)^2
  have hMB : M^2 ≤ B := weighted_jensen_square U m M hU hMass hmean
  have hB : 0 < B := by
    have hsquare : 0 < M^2 := pow_pos hM _
    exact hsquare.trans_le hMB
  have hBS : B ≤ S := hsecond
  have hS : 0 < S := hB.trans_le hBS
  have hp0 : 0 ≤ B / S := div_nonneg hB.le hS.le
  have hp1 : B / S ≤ 1 := (div_le_iff₀ hS).2 (by simpa using hBS)
  let q : J → Fin 2 → ℝ := fun _ a => if a = 0 then B / S else 1 - B / S
  let x : J → Fin 2 → ℝ := fun j a => if a = 0 then m j * (S / B) else 0
  have hq : ∀ j a, 0 ≤ q j a := by
    intro j a
    dsimp [q]
    split_ifs
    · exact hp0
    · linarith
  have hx : ∀ j a, 0 ≤ x j a := by
    intro j a
    dsimp [x]
    split_ifs
    · exact mul_nonneg (hm j) (div_nonneg hS.le hB.le)
    · exact le_rfl
  have hr : ∀ j, (∑ a, q j a) = 1 := by
    intro j
    norm_num [q, Fin.sum_univ_two] <;> ring
  have hcm : ∀ j, condMean q x j = m j := by
    intro j
    norm_num [condMean, q, x, Fin.sum_univ_two] <;>
      field_simp [ne_of_gt hB, ne_of_gt hS] <;> ring
  have hcs : ∀ j, condSecond q x j = (S / B) * (m j)^2 := by
    intro j
    norm_num [condSecond, q, x, Fin.sum_univ_two] <;>
      field_simp [ne_of_gt hB, ne_of_gt hS] <;> ring
  refine ⟨q, x, hq, hx, hr, ?_, ?_, ?_⟩
  · simpa only [hcm] using hmean
  · simpa only [hcm] using hcov
  · simp only [hcs]
    calc
      (∑ j, U j * ((S / B) * (m j)^2)) =
          ∑ j, (S / B) * (U j * (m j)^2) := by
        apply Finset.sum_congr rfl
        intro j hj
        ring
      _ = (S / B) * B := by simp only [B, Finset.mul_sum]
      _ = S := by field_simp [ne_of_gt hB] <;> ring

theorem moment_feasible_iff_two_point {J : Type*} [Fintype J]
    (U v : J → ℝ) (vbar M S C : ℝ) (hU : ∀ j, 0 ≤ U j)
    (hMass : (∑ j, U j) = 1) (hM : 0 < M) :
    MomentFeasible U v vbar M S C ↔
      ∃ q x : J → Fin 2 → ℝ, JointMoments U v vbar M S C q x := by
  constructor
  · exact moment_sufficiency U v vbar M S C hU hMass hM
  · rintro ⟨q, x, h⟩
    exact moment_necessity U v vbar M S C hU q x h

end GPL

end
