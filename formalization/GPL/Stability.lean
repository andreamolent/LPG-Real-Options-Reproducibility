import GPL.Core

/-! Finite-grid stability from section 6.3. The approximate linear kernel
may be signed. Row bounds use absolute weights, not probability row sums.
Same-date cost/arithmetic errors must be included in the one-step residual.
The scalar iteration below does not establish a uniform bound along a
refinement family. -/

open scoped BigOperators
noncomputable section

namespace GPL

theorem kernel_error {S : Type*} [Fintype S]
    (p : S → S → ℝ) (f g : S → ℝ) (e : ℝ)
    (h : ∀ t, |f t - g t| ≤ e) (s : S) :
    |propagate p f s - propagate p g s| ≤ (∑ t, |p s t|) * e := by
  rw [← propagate_sub]
  unfold propagate
  calc
    |∑ t, p s t * (f t - g t)| ≤ ∑ t, |p s t * (f t - g t)| := by
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ t, |p s t| * e := by
      apply Finset.sum_le_sum
      intro t ht
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (h t) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_mul]

-- The one-step comparison splits numerical residual on the reference
-- successor from propagation of successor error.
theorem continuation_error {S : Type*} [Fintype S]
    (p : S → S → ℝ) (f g : S → ℝ) (ref approxSource e eta Lambda : ℝ)
    (s : S) (he : 0 ≤ e)
    (h : ∀ t, |f t - g t| ≤ e)
    (hrow : (∑ t, |p s t|) ≤ Lambda)
    (hres : |approxSource + propagate p g s - ref| ≤ eta) :
    |approxSource + propagate p f s - ref| ≤ eta + Lambda * e := by
  have hk := kernel_error p f g e h s
  have hL := mul_le_mul_of_nonneg_right hrow he
  have hsum : approxSource + propagate p f s - ref =
      (approxSource + propagate p g s - ref) + (propagate p f s - propagate p g s) := by ring
  rw [hsum]
  exact (abs_add_le _ _).trans (by linarith)

structure ErrorStep where
  eta : ℝ
  gain : ℝ

-- List is in chronological order; zero-length horizon has multiplier one.
noncomputable def gainProduct : List ErrorStep → ℝ
  | [] => 1
  | d :: ds => d.gain * gainProduct ds

noncomputable def residualSum : List ErrorStep → ℝ
  | [] => 0
  | d :: ds => d.eta + d.gain * residualSum ds

noncomputable def errorBudget : List ErrorStep → ℝ → ℝ
  | [], terminal => terminal
  | d :: ds, terminal => d.eta + d.gain * errorBudget ds terminal

-- Recursive form of the hypotheses on e_n, including terminal error.
def ErrorChain : List ErrorStep → (ℕ → ℝ) → ℝ → Prop
  | [], e, terminal => e 0 ≤ terminal
  | d :: ds, e, terminal =>
      0 ≤ d.gain ∧ e 0 ≤ d.eta + d.gain * e 1 ∧
      ErrorChain ds (fun n => e (n + 1)) terminal

theorem errorBudget_closed_form (ds : List ErrorStep) (terminal : ℝ) :
    errorBudget ds terminal = terminal * gainProduct ds + residualSum ds := by
  induction ds with
  | nil => simp [errorBudget, gainProduct, residualSum]
  | cons d ds ih =>
      simp only [errorBudget, gainProduct, residualSum, ih]
      ring

theorem iterate_error (ds : List ErrorStep) (e : ℕ → ℝ) (terminal : ℝ)
    (h : ErrorChain ds e terminal) : e 0 ≤ errorBudget ds terminal := by
  induction ds generalizing e with
  | nil => exact h
  | cons d ds ih =>
      have hh : 0 ≤ d.gain ∧ e 0 ≤ d.eta + d.gain * e 1 ∧
          ErrorChain ds (fun n => e (n + 1)) terminal := h
      have ht := ih (fun n => e (n + 1)) hh.2.2
      have hm := mul_le_mul_of_nonneg_left ht hh.1
      exact hh.2.1.trans (add_le_add_left hm d.eta)

theorem finite_horizon_stability (ds : List ErrorStep) (e : ℕ → ℝ) (terminal : ℝ)
    (h : ErrorChain ds e terminal) :
    e 0 ≤ terminal * gainProduct ds + residualSum ds := by
  rw [← errorBudget_closed_form]
  exact iterate_error ds e terminal h

end GPL

end
