import GPL.Core

/-! Convexity-preservation and finite policy-envelope arguments from
Propositions 2 and 4 and Corollary 1. This module isolates their algebraic
content; the price-diffusion coupling and identification of the exposures
as expectations are not formalized. The envelope includes the zero payoff. -/

open scoped BigOperators
noncomputable section

namespace GPL

-- The mixing operation is explicit so that pair and cost-vector coordinates
-- need not depend on a particular library's vector-space representation.
def MixConvex {X : Type*} (mix : ℝ → X → X → X) (f : X → ℝ) : Prop :=
  ∀ x y a, 0 ≤ a → a ≤ 1 → f (mix a x y) ≤ a * f x + (1 - a) * f y

theorem convex_const {X : Type*} (mix : ℝ → X → X → X) (c : ℝ) :
    MixConvex mix (fun _ => c) := by
  intro x y a ha ha1
  change c ≤ a * c + (1 - a) * c
  apply le_of_eq
  ring

theorem convex_max {X : Type*} (mix : ℝ → X → X → X) (f g : X → ℝ)
    (hf : MixConvex mix f) (hg : MixConvex mix g) :
    MixConvex mix (fun x => max (f x) (g x)) := by
  intro x y a ha ha1
  have hb : 0 ≤ 1 - a := by linarith
  apply max_le
  · exact (hf x y a ha ha1).trans (add_le_add
      (mul_le_mul_of_nonneg_left (le_max_left (f x) (g x)) ha)
      (mul_le_mul_of_nonneg_left (le_max_left (f y) (g y)) hb))
  · exact (hg x y a ha ha1).trans (add_le_add
      (mul_le_mul_of_nonneg_left (le_max_right (f x) (g x)) ha)
      (mul_le_mul_of_nonneg_left (le_max_right (f y) (g y)) hb))

theorem convex_sub_const {X : Type*} (mix : ℝ → X → X → X) (f : X → ℝ)
    (hf : MixConvex mix f) (c : ℝ) : MixConvex mix (fun x => f x - c) := by
  intro x y a ha ha1
  have h := hf x y a ha ha1
  change f (mix a x y) - c ≤ a * (f x - c) + (1 - a) * (f y - c)
  linarith

theorem convex_weighted_sum {X J : Type*} [Fintype J]
    (mix : ℝ → X → X → X) (p : J → ℝ) (f : J → X → ℝ)
    (hp : ∀ j, 0 ≤ p j) (hf : ∀ j, MixConvex mix (f j)) :
    MixConvex mix (fun x => ∑ j, p j * f j x) := by
  intro x y a ha ha1
  change (∑ j, p j * f j (mix a x y)) ≤
    a * (∑ j, p j * f j x) + (1 - a) * (∑ j, p j * f j y)
  calc
    (∑ j, p j * f j (mix a x y)) ≤
        ∑ j, p j * (a * f j x + (1 - a) * f j y) :=
      Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (hf j x y a ha ha1) (hp j))
    _ = a * (∑ j, p j * f j x) + (1 - a) * (∑ j, p j * f j y) := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j hj
      ring

def mixPrices (a : ℝ) (x y : ℝ × ℝ) : ℝ × ℝ :=
  (a * x.1 + (1 - a) * y.1, a * x.2 + (1 - a) * y.2)

noncomputable def grossSaving (a b c : ℝ) (x : ℝ × ℝ) : ℝ :=
  max (a * x.1 - b * x.2 + c) 0

theorem grossSaving_convex (a b c : ℝ) : MixConvex mixPrices (grossSaving a b c) := by
  have h : MixConvex mixPrices (fun x => a * x.1 - b * x.2 + c) := by
    intro x y t ht ht1
    change a * (t * x.1 + (1 - t) * y.1) -
      b * (t * x.2 + (1 - t) * y.2) + c ≤
      t * (a * x.1 - b * x.2 + c) + (1 - t) * (a * y.1 - b * y.2 + c)
    apply le_of_eq
    ring
  exact convex_max mixPrices _ _ h (convex_const mixPrices 0)

theorem grossSaving_mono (a b c : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (x y : ℝ × ℝ) (hP : x.1 ≤ y.1) (hG : y.2 ≤ x.2) :
    grossSaving a b c x ≤ grossSaving a b c y := by
  have h1 := mul_le_mul_of_nonneg_left hP ha
  have h2 := mul_le_mul_of_nonneg_left hG hb
  unfold grossSaving
  exact max_le_max (by linarith) le_rfl

-- Jointly convex sublevel sets, expressed directly as closure under mixing.
theorem convex_sublevel {X : Type*} (mix : ℝ → X → X → X) (f : X → ℝ)
    (hf : MixConvex mix f) (c : ℝ) (x y : X) (a : ℝ)
    (ha : 0 ≤ a) (ha1 : a ≤ 1) (hx : f x ≤ c) (hy : f y ≤ c) :
    f (mix a x y) ≤ c := by
  have h := hf x y a ha ha1
  have h1 := mul_le_mul_of_nonneg_left hx ha
  have h2 := mul_le_mul_of_nonneg_left hy (show 0 ≤ 1 - a by linarith)
  linarith

-- A finite family of strategy scores, including the zero outside option.
noncomputable def envelope {P X : Type*} (score : P → X → ℝ) : List P → X → ℝ
  | [], _ => 0
  | p :: ps, x => max (score p x) (envelope score ps x)

theorem envelope_nonneg {P X : Type*} (score : P → X → ℝ) (ps : List P) (x : X) :
    0 ≤ envelope score ps x := by
  induction ps with
  | nil => simp [envelope]
  | cons p ps ih => exact ih.trans (le_max_right _ _)

theorem envelope_convex {P X : Type*} (mix : ℝ → X → X → X)
    (score : P → X → ℝ) (ps : List P) (h : ∀ p ∈ ps, MixConvex mix (score p)) :
    MixConvex mix (envelope score ps) := by
  induction ps with
  | nil => exact convex_const mix 0
  | cons p ps ih =>
      exact convex_max mix _ _ (h p (by simp)) (ih (fun q hq => h q (by simp [hq])))

-- If each fixed strategy loses at most D, so does the optimized envelope.
-- This is the finite-policy analogue of the maintenance-sensitivity argument.
theorem envelope_compare {P X Y : Type*} (f : P → X → ℝ) (g : P → Y → ℝ)
    (ps : List P) (x : X) (y : Y) (D : ℝ) (hD : 0 ≤ D)
    (h : ∀ p ∈ ps, f p x ≤ g p y + D) :
    envelope f ps x ≤ envelope g ps y + D := by
  induction ps with
  | nil => simpa [envelope] using hD
  | cons p ps ih =>
      have hp := h p (by simp)
      have ht := ih (fun q hq => h q (by simp [hq]))
      simp only [envelope]
      exact max_le
        (hp.trans (add_le_add_right (le_max_left _ _) D))
        (ht.trans (add_le_add_right (le_max_right _ _) D))

structure Costs where
  installation : ℝ
  renewal : ℝ
  fixedMaintenance : ℝ
  variableMaintenance : ℝ

structure Exposure where
  saving : ℝ
  installation : ℝ
  renewal : ℝ
  maintenance : ℝ
  mileage : ℝ

def NonnegativeExposure (e : Exposure) : Prop :=
  0 ≤ e.installation ∧ 0 ≤ e.renewal ∧ 0 ≤ e.maintenance ∧ 0 ≤ e.mileage

def mixCosts (a : ℝ) (x y : Costs) : Costs :=
  ⟨a * x.installation + (1 - a) * y.installation,
   a * x.renewal + (1 - a) * y.renewal,
   a * x.fixedMaintenance + (1 - a) * y.fixedMaintenance,
   a * x.variableMaintenance + (1 - a) * y.variableMaintenance⟩

noncomputable def reward (theta : ℝ) (e : Exposure) (k : Costs) : ℝ :=
  theta * e.saving - k.installation * e.installation - k.renewal * e.renewal -
    k.fixedMaintenance * e.maintenance - k.variableMaintenance * theta * e.mileage

theorem reward_cost_convex (theta : ℝ) (e : Exposure) :
    MixConvex mixCosts (reward theta e) := by
  intro x y a ha ha1
  apply le_of_eq
  simp only [reward, mixCosts]
  ring

theorem reward_cost_mono (theta : ℝ) (ht : 0 ≤ theta) (e : Exposure)
    (he : NonnegativeExposure e) (x y : Costs)
    (h1 : x.installation ≤ y.installation) (h2 : x.renewal ≤ y.renewal)
    (h3 : x.fixedMaintenance ≤ y.fixedMaintenance)
    (h4 : x.variableMaintenance ≤ y.variableMaintenance) : reward theta e y ≤ reward theta e x := by
  obtain ⟨he1, he2, he3, he4⟩ := he
  have h1' := mul_le_mul_of_nonneg_right h1 he1
  have h2' := mul_le_mul_of_nonneg_right h2 he2
  have h3' := mul_le_mul_of_nonneg_right h3 he3
  have h4' := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h4 ht) he4
  unfold reward
  linarith

theorem envelope_cost_convex (theta : ℝ) (ps : List Exposure) :
    MixConvex mixCosts (envelope (reward theta) ps) :=
  envelope_convex mixCosts _ ps (fun e _ => reward_cost_convex theta e)

theorem envelope_cost_mono (theta : ℝ) (ht : 0 ≤ theta) (ps : List Exposure)
    (he : ∀ e ∈ ps, NonnegativeExposure e) (x y : Costs)
    (h1 : x.installation ≤ y.installation) (h2 : x.renewal ≤ y.renewal)
    (h3 : x.fixedMaintenance ≤ y.fixedMaintenance)
    (h4 : x.variableMaintenance ≤ y.variableMaintenance) :
    envelope (reward theta) ps y ≤ envelope (reward theta) ps x := by
  have h := envelope_compare (reward theta) (reward theta) ps y x 0 le_rfl
    (fun e hm => by simpa using reward_cost_mono theta ht e (he e hm) x y h1 h2 h3 h4)
  simpa using h

def mixReal (a x y : ℝ) : ℝ := a * x + (1 - a) * y

theorem envelope_mileage_convex (k : Costs) (ps : List Exposure) :
    MixConvex mixReal (envelope (fun e theta => reward theta e k) ps) := by
  apply envelope_convex
  intro e hm x y a ha ha1
  apply le_of_eq
  simp only [reward, mixReal]
  ring

-- Positive-part affine functions with nonpositive intercepts are monotone on
-- nonnegative mileage, even when individual slopes are negative.
theorem affine_below_positive_part (a b x y : ℝ) (hb : 0 ≤ b) (hx : 0 ≤ x)
    (hxy : x ≤ y) : a * x - b ≤ max (a * y - b) 0 := by
  by_cases ha : 0 ≤ a
  · exact (sub_le_sub_right (mul_le_mul_of_nonneg_left hxy ha) b).trans (le_max_left _ _)
  · have hm := mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge ha) hx
    exact (show a * x - b ≤ 0 by linarith).trans (le_max_right _ _)

theorem mileage_envelope_mono (ps : List (ℝ × ℝ)) (h : ∀ p ∈ ps, 0 ≤ p.2)
    (x y : ℝ) (hx : 0 ≤ x) (hxy : x ≤ y) :
    envelope (fun p t => p.1 * t - p.2) ps x ≤
      envelope (fun p t => p.1 * t - p.2) ps y := by
  induction ps with
  | nil => simp [envelope]
  | cons p ps ih =>
      have hp := affine_below_positive_part p.1 p.2 x y (h p (by simp)) hx hxy
      have ht := ih (fun q hq => h q (by simp [hq]))
      have hz := envelope_nonneg (fun (p : ℝ × ℝ) t => p.1 * t - p.2) ps y
      simp only [envelope]
      apply max_le
      · exact hp.trans (max_le_max le_rfl hz)
      · exact ht.trans (le_max_right _ _)

-- For a maintenance increment, the paper bounds each strategy's exposure
-- by a common discounted occupation integral A. This lemma propagates it.
theorem maintenance_exposure_bound (theta d0 d1 kmax A M L : ℝ)
    (ht : 0 ≤ theta) (hd0 : 0 ≤ d0) (hd1 : 0 ≤ d1)
    (hM : M ≤ A) (hL : L ≤ kmax * A) :
    d0 * M + theta * d1 * L ≤ (d0 + theta * kmax * d1) * A := by
  have h1 := mul_le_mul_of_nonneg_left hM hd0
  have h2 := mul_le_mul_of_nonneg_left hL (mul_nonneg ht hd1)
  linarith

end GPL

end
