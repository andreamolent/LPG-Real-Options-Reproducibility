import Mathlib

open scoped BigOperators

noncomputable section

namespace GPL

-- Algebraic identity used in the loss-of-expiry-flexibility proposition.
theorem positive_part_loss (x y : ℝ) (h : y ≤ x) :
    max x 0 - max y 0 = min (max x 0) (x - y) := by
  by_cases hx : 0 ≤ x
  · rw [max_eq_left hx]
    by_cases hy : 0 ≤ y
    · rw [max_eq_left hy, min_eq_right (by linarith : x - y ≤ x)]
    · have hy' : y ≤ 0 := le_of_not_ge hy
      rw [max_eq_right hy', min_eq_left (by linarith : x ≤ x - y)] <;> ring
  · have hx' : x ≤ 0 := le_of_not_ge hx
    have hy' : y ≤ 0 := h.trans hx'
    rw [max_eq_right hx', max_eq_right hy', min_eq_left (sub_nonneg.mpr h)] <;> ring

-- Renewal-date branch, assuming nonnegative renewal cost and ordered values.
theorem renewal_loss (a j k : ℝ) (ha : 0 ≤ a) (hj : j ≤ a)
    (hk : 0 ≤ k) :
    a - max (j - k) 0 = min a (k + (a - j)) := by
  have h : j - k ≤ a := by linarith
  have e := positive_part_loss a (j - k) h
  rw [max_eq_left ha] at e
  have he : a - (j - k) = k + (a - j) := by ring
  rw [he] at e
  exact e

-- Finite-state discounted transition operator.
noncomputable def propagate {S : Type*} [Fintype S]
    (p : S → S → ℝ) (f : S → ℝ) (s : S) : ℝ :=
  ∑ t, p s t * f t

theorem propagate_mono {S : Type*} [Fintype S]
    (p : S → S → ℝ) (hp : ∀ s t, 0 ≤ p s t)
    (f g : S → ℝ) (hfg : ∀ t, f t ≤ g t) (s : S) :
    propagate p f s ≤ propagate p g s := by
  unfold propagate
  exact Finset.sum_le_sum (fun t _ => mul_le_mul_of_nonneg_left (hfg t) (hp s t))

theorem propagate_sub {S : Type*} [Fintype S]
    (p : S → S → ℝ) (f g : S → ℝ) (s : S) :
    propagate p (fun t => f t - g t) s = propagate p f s - propagate p g s := by
  simp only [propagate, mul_sub, Finset.sum_sub_distrib]

-- One-step pre-expiry recursion at a voluntary cessation date.
-- Here a and j are the successor values A_(n+1), J_(n+1)^u.
-- Their ordering is a hypothesis, not a proof of the global ordering.
theorem pre_expiry_loss {S : Type*} [Fintype S]
    (p : S → S → ℝ) (hp : ∀ s t, 0 ≤ p s t)
    (a j c : S → ℝ) (h : ∀ t, j t ≤ a t) (s : S) :
    max (c s + propagate p a s) 0 - max (c s + propagate p j s) 0 =
      min (max (c s + propagate p a s) 0)
        (propagate p (fun t => a t - j t) s) := by
  have hmono := propagate_mono p hp j a h s
  have horder : c s + propagate p j s ≤ c s + propagate p a s := by linarith
  rw [propagate_sub]
  have hd : (c s + propagate p a s) - (c s + propagate p j s) =
      propagate p a s - propagate p j s := by ring
  rw [← hd]
  exact positive_part_loss _ _ horder

-- Section 5.1: forced-operation and immediate-cessation entry conventions.
-- They agree on the optimal value and strict entry decision, not on all gaps.
theorem entry_value_equivalence (x k w : ℝ) (hk : 0 ≤ k) (hw : 0 ≤ w) :
    max (max x 0 - k) w = max (x - k) w := by
  by_cases hx : 0 ≤ x
  · rw [max_eq_left hx]
  · have hx' : x ≤ 0 := le_of_not_ge hx
    have h1 : 0 - k ≤ w := by linarith
    have h2 : x - k ≤ w := by linarith
    rw [max_eq_right hx', max_eq_right h1, max_eq_right h2]

theorem entry_decision_equivalence (x k w : ℝ) (hk : 0 ≤ k) (hw : 0 ≤ w) :
    (w < max x 0 - k) ↔ (w < x - k) := by
  by_cases hx : 0 ≤ x
  · rw [max_eq_left hx]
  · rw [max_eq_right (le_of_not_ge hx)]
    constructor <;> intro h <;> linarith

-- Action-margin stability lemma.
theorem margin_error (i w ih wh ei ew : ℝ)
    (hi : |ih - i| ≤ ei) (hw : |wh - w| ≤ ew) :
    |(ih - wh) - (i - w)| ≤ ei + ew := by
  obtain ⟨hiL, hiU⟩ := abs_le.mp hi
  obtain ⟨hwL, hwU⟩ := abs_le.mp hw
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem strict_preference_preserved (i w ih wh ei ew : ℝ)
    (hi : |ih - i| ≤ ei) (hw : |wh - w| ≤ ew)
    (hgap : ei + ew < |i - w|) : (w < i) ↔ (wh < ih) := by
  obtain ⟨hL, hU⟩ := abs_le.mp (margin_error i w ih wh ei ew hi hw)
  by_cases h : 0 ≤ i - w
  · rw [abs_of_nonneg h] at hgap
    have he : 0 ≤ ei + ew := add_nonneg ((abs_nonneg _).trans hi) ((abs_nonneg _).trans hw)
    constructor <;> intro hs <;> linarith
  · rw [abs_of_nonpos (le_of_not_ge h)] at hgap
    constructor <;> intro hs <;> linarith

theorem bellman_max_error (i w ih wh ei ew : ℝ)
    (hi : |ih - i| ≤ ei) (hw : |wh - w| ≤ ew) :
    |max ih wh - max i w| ≤ max ei ew := by
  obtain ⟨hiL, hiU⟩ := abs_le.mp hi
  obtain ⟨hwL, hwU⟩ := abs_le.mp hw
  have h1 := le_max_left ei ew
  have h2 := le_max_right ei ew
  apply abs_le.mpr
  constructor
  · have hI : i ≤ max ih wh + max ei ew := by
      have hh := le_max_left ih wh
      linarith
    have hW : w ≤ max ih wh + max ei ew := by
      have hh := le_max_right ih wh
      linarith
    have hm := max_le hI hW
    linarith
  · have hI : ih ≤ max i w + max ei ew := by
      have hh := le_max_left i w
      linarith
    have hW : wh ≤ max i w + max ei ew := by
      have hh := le_max_right i w
      linarith
    have hm := max_le hI hW
    linarith

end GPL

end
