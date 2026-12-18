import GPL.Core

/-! Finite-state specialization of section 5.1. The list is ordered from
current date towards maturity. `life` counts the number of propagation steps
in a technical lifetime minus one, so the actual lifetime is `life + 1`.
`r` is the remaining number of steps to expiry; zero means expiry now.
A date with expiry must allow cessation for the global comparison with A.
No condition that discounted row sums be at most one is used. -/

noncomputable section

namespace GPL

structure Period (S : Type*) where
  kernel : S → S → ℝ
  cash : S → ℝ
  installation : S → ℝ
  renewal : S → ℝ
  canStop : Bool
  canEnter : Bool

def GoodPeriod {S : Type*} (d : Period S) : Prop :=
  (∀ s t, 0 ≤ d.kernel s t) ∧ (∀ s, 0 ≤ d.renewal s)

noncomputable def stopValue (allowed : Bool) (x : ℝ) : ℝ :=
  if allowed then max x 0 else x

theorem stopValue_mono (allowed : Bool) (x y : ℝ) (h : x ≤ y) :
    stopValue allowed x ≤ stopValue allowed y := by
  cases allowed
  · simpa [stopValue] using h
  · change max x 0 ≤ max y 0
    exact max_le_max h le_rfl

theorem stopValue_loss_le (allowed : Bool) (x y : ℝ) (h : y ≤ x) :
    stopValue allowed x - stopValue allowed y ≤ x - y := by
  cases allowed
  · simp [stopValue]
  · change max x 0 - max y 0 ≤ x - y
    rw [positive_part_loss x y h]
    exact min_le_right _ _

noncomputable def noExpiry {S : Type*} [Fintype S] : List (Period S) → S → ℝ
  | [], _ => 0
  | d :: ds, s => stopValue d.canStop (d.cash s + propagate d.kernel (noExpiry ds) s)

noncomputable def active {S : Type*} [Fintype S] (life : ℕ) :
    List (Period S) → ℕ → S → ℝ
  | [], _, _ => 0
  | d :: ds, 0, s =>
      max (stopValue d.canStop (d.cash s + propagate d.kernel (active life ds life) s)
        - d.renewal s) 0
  | d :: ds, r + 1, s =>
      stopValue d.canStop (d.cash s + propagate d.kernel (active life ds r) s)

noncomputable def uninstalled {S : Type*} [Fintype S] (life : ℕ) :
    List (Period S) → S → ℝ
  | [], _ => 0
  | d :: ds, s =>
      if d.canEnter then
        max (active life (d :: ds) (life + 1) s - d.installation s)
          (propagate d.kernel (uninstalled life ds) s)
      else propagate d.kernel (uninstalled life ds) s

-- Only expiry dates (including subsequent expiries) need be cessation dates.
def expiryAligned {S : Type*} (life : ℕ) : List (Period S) → ℕ → Prop
  | [], _ => True
  | d :: ds, 0 => d.canStop = true ∧ expiryAligned life ds life
  | _ :: ds, r + 1 => expiryAligned life ds r

-- At expiry on/after maturity the cohort is exactly the no-expiry value.
theorem active_noExpiry {S : Type*} [Fintype S] (life : ℕ)
    (ds : List (Period S)) (r : ℕ) (h : ds.length ≤ r) (s : S) :
    active life ds r s = noExpiry ds s := by
  induction ds generalizing r s with
  | nil => simp [active, noExpiry]
  | cons d ds ih =>
      cases r with
      | zero => simp at h
      | succ r =>
          simp only [List.length_cons] at h
          have ht : ds.length ≤ r := by omega
          have he : active life ds r = noExpiry ds := funext (fun t => ih r ht t)
          simp only [active, noExpiry, he]

-- Reachable expiry dates are closed under adding the technical lifetime,
-- provided the result remains pre-terminal. This is the schedule part of P1.
def reachableExpiry (entry : ℕ → Prop) (life horizon u : ℕ) : Prop :=
  u < horizon ∧ ∃ s j : ℕ, entry s ∧ 1 ≤ j ∧ u = s + j * life

theorem reachableExpiry_next (entry : ℕ → Prop) (life horizon u : ℕ)
    (h : reachableExpiry entry life horizon u) (ht : u + life < horizon) :
    reachableExpiry entry life horizon (u + life) := by
  obtain ⟨_, s, j, hs, hj, hu⟩ := h
  refine ⟨ht, s, j + 1, hs, by omega, ?_⟩
  rw [hu]
  ring

-- Backward induction for the loss ordering, with expiry alignment explicit.
theorem active_le_noExpiry {S : Type*} [Fintype S] (life : ℕ)
    (ds : List (Period S)) (r : ℕ)
    (hg : ∀ d ∈ ds, GoodPeriod d) (hal : expiryAligned life ds r) (s : S) :
    active life ds r s ≤ noExpiry ds s := by
  induction ds generalizing r s with
  | nil => simp [active, noExpiry]
  | cons d ds ih =>
      have hd : GoodPeriod d := hg d (by simp)
      have ht : ∀ d' ∈ ds, GoodPeriod d' := fun d' hm => hg d' (by simp [hm])
      cases r with
      | zero =>
          have ha : d.canStop = true ∧ expiryAligned life ds life := hal
          have hp := propagate_mono d.kernel hd.1 (active life ds life) (noExpiry ds)
            (fun t => ih life ht ha.2 t) s
          have hv := stopValue_mono d.canStop _ _ (add_le_add_left hp (d.cash s))
          have hz : 0 ≤ stopValue d.canStop
              (d.cash s + propagate d.kernel (noExpiry ds) s) := by
            rw [ha.1]
            simpa [stopValue] using (le_max_right (d.cash s + propagate d.kernel (noExpiry ds) s) (0 : ℝ))
          simp only [active, noExpiry]
          exact max_le (by linarith [hd.2 s]) hz
      | succ r =>
          have ha : expiryAligned life ds r := hal
          have hp := propagate_mono d.kernel hd.1 (active life ds r) (noExpiry ds)
            (fun t => ih r ht ha t) s
          simp only [active, noExpiry]
          exact stopValue_mono d.canStop _ _ (add_le_add_left hp (d.cash s))

-- The never-enter policy is feasible even if active running cash is negative.
theorem uninstalled_nonneg {S : Type*} [Fintype S] (life : ℕ)
    (ds : List (Period S)) (hg : ∀ d ∈ ds, GoodPeriod d) (s : S) :
    0 ≤ uninstalled life ds s := by
  induction ds generalizing s with
  | nil => simp [uninstalled]
  | cons d ds ih =>
      have hd : GoodPeriod d := hg d (by simp)
      have ht : ∀ d' ∈ ds, GoodPeriod d' := fun d' hm => hg d' (by simp [hm])
      have hp := propagate_mono d.kernel hd.1 (fun _ => 0) (uninstalled life ds)
        (fun t => ih ht t) s
      have hw : 0 ≤ propagate d.kernel (uninstalled life ds) s := by
        simpa [propagate] using hp
      simp only [uninstalled]
      split_ifs
      · exact hw.trans (le_max_right _ _)
      · exact hw

-- Discounted cost of all scheduled renewals, including ones later abandoned.
noncomputable def renewalBudget {S : Type*} [Fintype S] (life : ℕ) :
    List (Period S) → ℕ → S → ℝ
  | [], _, _ => 0
  | d :: ds, 0, s => d.renewal s + propagate d.kernel (renewalBudget life ds life) s
  | d :: ds, r + 1, s => propagate d.kernel (renewalBudget life ds r) s

-- A common continuation source cancels out; the stopping operation cannot
-- increase an ordered continuation loss.
theorem stop_propagation_loss {S : Type*} [Fintype S]
    (d : Period S) (hp : ∀ s t, 0 ≤ d.kernel s t)
    (a j b : S → ℝ) (horder : ∀ t, j t ≤ a t)
    (hbound : ∀ t, a t - j t ≤ b t) (s : S) :
    stopValue d.canStop (d.cash s + propagate d.kernel a s) -
      stopValue d.canStop (d.cash s + propagate d.kernel j s) ≤
      propagate d.kernel b s := by
  have hm := propagate_mono d.kernel hp j a horder s
  have hs := stopValue_loss_le d.canStop (d.cash s + propagate d.kernel a s)
    (d.cash s + propagate d.kernel j s) (add_le_add_left hm (d.cash s))
  have hb := propagate_mono d.kernel hp (fun t => a t - j t) b hbound s
  rw [propagate_sub] at hb
  linarith

-- Global scheduled-renewal upper bound, not a pathwise simulator assertion.
theorem loss_le_renewalBudget {S : Type*} [Fintype S] (life : ℕ)
    (ds : List (Period S)) (r : ℕ)
    (hg : ∀ d ∈ ds, GoodPeriod d) (hal : expiryAligned life ds r) (s : S) :
    noExpiry ds s - active life ds r s ≤ renewalBudget life ds r s := by
  induction ds generalizing r s with
  | nil => simp [active, noExpiry, renewalBudget]
  | cons d ds ih =>
      have hd : GoodPeriod d := hg d (by simp)
      have ht : ∀ d' ∈ ds, GoodPeriod d' := fun d' hm => hg d' (by simp [hm])
      cases r with
      | zero =>
          have ha : d.canStop = true ∧ expiryAligned life ds life := hal
          have hb := stop_propagation_loss d hd.1 (noExpiry ds) (active life ds life)
            (renewalBudget life ds life)
            (fun t => active_le_noExpiry life ds life ht ha.2 t)
            (fun t => ih life ht ha.2 t) s
          have hm := le_max_left
            (stopValue d.canStop (d.cash s + propagate d.kernel (active life ds life) s)
              - d.renewal s) (0 : ℝ)
          simp only [noExpiry, active, renewalBudget]
          linarith
      | succ r =>
          have ha : expiryAligned life ds r := hal
          simp only [noExpiry, active, renewalBudget]
          exact stop_propagation_loss d hd.1 (noExpiry ds) (active life ds r)
            (renewalBudget life ds r)
            (fun t => active_le_noExpiry life ds r ht ha t)
            (fun t => ih r ht ha t) s

-- P1: for N <= 2L any actual expiry u >= L has no further pre-terminal expiry.
theorem no_second_preterminal_expiry (N L u : ℕ) (hN : N ≤ 2 * L)
    (hu : L ≤ u) : N ≤ u + L := by omega

-- P3: the min identity is attached to the recursively defined cohort arrays.
theorem loss_at_cessation_date {S : Type*} [Fintype S] (life : ℕ)
    (d : Period S) (ds : List (Period S)) (r : ℕ)
    (hg : ∀ e ∈ d :: ds, GoodPeriod e)
    (hal : expiryAligned life ds r) (hs : d.canStop = true) (s : S) :
    noExpiry (d :: ds) s - active life (d :: ds) (r + 1) s =
      min (noExpiry (d :: ds) s)
        (propagate d.kernel (fun t => noExpiry ds t - active life ds r t) s) := by
  have hd : GoodPeriod d := hg d (by simp)
  have ht : ∀ e ∈ ds, GoodPeriod e := fun e he => hg e (by simp [he])
  have h := pre_expiry_loss d.kernel hd.1 (noExpiry ds) (active life ds r)
    d.cash (fun t => active_le_noExpiry life ds r ht hal t) s
  simpa [noExpiry, active, stopValue, hs] using h

theorem loss_at_propagation_date {S : Type*} [Fintype S] (life : ℕ)
    (d : Period S) (ds : List (Period S)) (r : ℕ) (hs : d.canStop = false) (s : S) :
    noExpiry (d :: ds) s - active life (d :: ds) (r + 1) s =
      propagate d.kernel (fun t => noExpiry ds t - active life ds r t) s := by
  simp [noExpiry, active, stopValue, hs, propagate_sub] <;> ring

theorem loss_at_renewal_date {S : Type*} [Fintype S] (life : ℕ)
    (d : Period S) (ds : List (Period S))
    (hg : ∀ e ∈ d :: ds, GoodPeriod e)
    (hal : expiryAligned life (d :: ds) 0) (s : S) :
    noExpiry (d :: ds) s - active life (d :: ds) 0 s =
      min (noExpiry (d :: ds) s)
        (d.renewal s + (noExpiry (d :: ds) s - active life (d :: ds) (life + 1) s)) := by
  have ha : d.canStop = true ∧ expiryAligned life ds life := hal
  have hd : GoodPeriod d := hg d (by simp)
  have hnew : expiryAligned life (d :: ds) (life + 1) := ha.2
  have hj := active_le_noExpiry life (d :: ds) (life + 1) hg hnew s
  have hn : 0 ≤ noExpiry (d :: ds) s := by
    simpa [noExpiry, stopValue, ha.1] using
      (le_max_right (d.cash s + propagate d.kernel (noExpiry ds) s) (0 : ℝ))
  have h := renewal_loss (noExpiry (d :: ds) s)
    (active life (d :: ds) (life + 1) s) (d.renewal s) hn hj (hd.2 s)
  simpa only [active] using h

end GPL

end
