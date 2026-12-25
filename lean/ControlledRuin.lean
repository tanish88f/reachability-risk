/-
The core of "Controlled Ruin Under Binding Constraints". Each theorem names the statement of the
paper it supports; README.md says what is not formalized.
-/
import Mathlib

open MeasureTheory Set Finset

namespace ControlledRuin

/-! ### Theorem 1: the recursion gives the smallest ruin probability -/

section Recursion

variable {S A : Type*} [Fintype S]
variable (P : ℕ → S → A → S → ℝ) (F : ℕ → S → Prop) [∀ k, DecidablePred (F k)]
variable (acts : ℕ → S → Finset A) (hne : ∀ k s, (acts k s).Nonempty)

/-- The value with `k` steps to go. -/
noncomputable def value : ℕ → S → ℝ
  | 0, s => if F 0 s then 1 else 0
  | k + 1, s =>
    if F (k + 1) s then 1
    else (acts (k + 1) s).inf' (hne _ _) fun a => ∑ s', P (k + 1) s a s' * value k s'

/-- Ruin probability of the randomized Markov policy `π`. -/
noncomputable def ruin (π : ℕ → S → A → ℝ) : ℕ → S → ℝ
  | 0, s => if F 0 s then 1 else 0
  | k + 1, s =>
    if F (k + 1) s then 1
    else ∑ a ∈ acts (k + 1) s, π (k + 1) s a * ∑ s', P (k + 1) s a s' * ruin π k s'

/-- No policy supported on the feasible actions does better than the recursion. -/
theorem value_le_ruin (hP : ∀ k s a s', 0 ≤ P k s a s') (π : ℕ → S → A → ℝ)
    (hπ0 : ∀ k s a, 0 ≤ π k s a) (hπ1 : ∀ k s, ∑ a ∈ acts k s, π k s a = 1) :
    ∀ k s, value P F acts hne k s ≤ ruin P F acts π k s := by
  intro k
  induction k with
  | zero => intro s; simp [value, ruin]
  | succ k ih =>
    intro s
    by_cases hF : F (k + 1) s
    · simp [value, ruin, hF]
    · simp only [value, ruin, ite_eq_right hF]
      set v := (acts (k + 1) s).inf' (hne _ _) fun a =>
        ∑ s', P (k + 1) s a s' * value P F acts hne k s' with hv
      calc v = ∑ a ∈ acts (k + 1) s, π (k + 1) s a * v := by rw [← Finset.sum_mul, hπ1, one_mul]
        _ ≤ ∑ a ∈ acts (k + 1) s, π (k + 1) s a * ∑ s', P (k + 1) s a s' * ruin P F acts π k s' := by
            refine Finset.sum_le_sum fun a ha => mul_le_mul_of_nonneg_left ?_ (hπ0 _ _ _)
            refine le_trans (Finset.inf'_le _ ha) (Finset.sum_le_sum fun s' _ => ?_)
            exact mul_le_mul_of_nonneg_left (ih s') (hP _ _ _ _)

/-- A deterministic Markov policy attains the recursion. -/
theorem exists_optimal [DecidableEq A] :
    ∃ d : ℕ → S → A, (∀ k s, d k s ∈ acts k s) ∧
      ∀ k s, ruin P F acts (fun k s a => if a = d k s then 1 else 0) k s = value P F acts hne k s := by
  classical
  have h : ∀ k s, ∃ a ∈ acts (k + 1) s, ∀ b ∈ acts (k + 1) s,
      ∑ s', P (k + 1) s a s' * value P F acts hne k s'
        ≤ ∑ s', P (k + 1) s b s' * value P F acts hne k s' :=
    fun k s => Finset.exists_min_image _ _ (hne _ _)
  choose best hbest hmin using h
  let d : ℕ → S → A := fun k s => match k with
    | 0 => (hne 0 s).choose
    | k + 1 => best k s
  refine ⟨d, fun k s => ?_, fun k => ?_⟩
  · cases k with
    | zero => exact (hne 0 s).choose_spec
    | succ k => exact hbest k s
  induction k with
  | zero => intro s; simp [value, ruin]
  | succ k ih =>
    intro s
    by_cases hF : F (k + 1) s
    · simp [value, ruin, hF]
    · simp only [value, ruin, ite_eq_right hF]
      have hd : d (k + 1) s = best k s := rfl
      rw [Finset.sum_eq_single_of_mem (best k s) (hbest k s) (fun b _ hb => by simp [hd, hb]),
        ite_eq_left hd.symm, one_mul]
      simp only [ih]
      exact le_antisymm (Finset.le_inf' _ _ fun b hb => hmin k s b hb)
        (Finset.inf'_le _ (hbest k s))

end Recursion

/-! ### Theorem 3: what the path without action can tell -/

section Band

variable {Ω ι : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsFiniteMeasure P]

/-- If no policy raises the lowest wealth by more than `κ`, and doing nothing is one of the policies,
the smallest ruin probability lies between `P(M₀ ≤ −κ)` and `P(M₀ ≤ 0)`. -/
theorem band (M₀ : Ω → ℝ) (M : ι → Ω → ℝ) (κ : ℝ) (i₀ : ι) (h₀ : M i₀ = M₀)
    (hκ : ∀ i ω, M i ω ≤ M₀ ω + κ) :
    P.real {ω | M₀ ω ≤ -κ} ≤ ⨅ i, P.real {ω | M i ω ≤ 0}
      ∧ ⨅ i, P.real {ω | M i ω ≤ 0} ≤ P.real {ω | M₀ ω ≤ 0} := by
  have : Nonempty ι := ⟨i₀⟩
  refine ⟨le_ciInf fun i => measureReal_mono fun ω hω => ?_, ?_⟩
  · simp only [Set.mem_ofPred_eq] at hω ⊢
    linarith [hκ i ω]
  · have hb : BddBelow (Set.range fun i => P.real {ω | M i ω ≤ 0}) :=
      ⟨0, by rintro _ ⟨i, rfl⟩; exact measureReal_nonneg⟩
    refine (ciInf_le hb i₀).trans (le_of_eq ?_)
    rw [h₀]

/-- Every value of the band is attained: support of size `κ` that is honoured with probability `θ`,
independently of returns, gives `θ lo + (1 − θ) hi`. -/
theorem band_attained (lo hi q : ℝ) (h₁ : lo ≤ q) (h₂ : q ≤ hi) :
    ∃ θ ∈ Set.Icc (0 : ℝ) 1, θ * lo + (1 - θ) * hi = q := by
  rcases eq_or_lt_of_le (h₁.trans h₂) with h | h
  · exact ⟨0, ⟨le_rfl, zero_le_one⟩, by linarith⟩
  · have hd : 0 < hi - lo := sub_pos.mpr h
    refine ⟨(hi - q) / (hi - lo), ⟨div_nonneg (by linarith) hd.le, ?_⟩, ?_⟩
    · rw [div_le_one hd]; linarith
    · field_simp
      ring

/-- No number computed without knowing the constraints is within less than half the band of both
ends, and the midpoint is within half the band of every value. -/
theorem band_midpoint (lo hi z q : ℝ) (h₁ : lo ≤ q) (h₂ : q ≤ hi) :
    (hi - lo) / 2 ≤ max |z - lo| |z - hi| ∧ |(lo + hi) / 2 - q| ≤ (hi - lo) / 2 := by
  constructor
  · have a := le_max_left |z - lo| |z - hi|
    have b := le_max_right |z - lo| |z - hi|
    have c := le_abs_self (z - lo)
    have d := neg_le_abs (z - hi)
    linarith
  · rw [abs_le]
    constructor <;> linarith

end Band

/-! ### Theorem 4: averaging two balance sheets -/

section Average

/-- Ruin (`1`) or survival (`0`) of the balance sheet with collateral `c` and cash `m` when a call of
size `M` falls due. Waiting needs `c + m ≥ M`. A line that takes a pledge of `K` and pays `M` can be
arranged only if `c ≥ K`, and then the institution has `(c − K) + m + M`. -/
noncomputable def ruinLine (K M c m : ℝ) : ℝ :=
  if K ≤ c then min (if M ≤ c + m then 0 else 1) (if M ≤ (c - K) + m + M then 0 else 1)
  else if M ≤ c + m then 0 else 1

theorem ruinLine_eq (K M c m : ℝ) (hm : 0 ≤ m) :
    ruinLine K M c m = if c < K ∧ c + m < M then 1 else 0 := by
  unfold ruinLine
  by_cases hc : K ≤ c
  · have h : M ≤ (c - K) + m + M := by linarith
    have hn : ¬(c < K ∧ c + m < M) := fun h' => absurd h'.1 (not_lt.mpr hc)
    rw [ite_eq_left hc, ite_eq_left h, ite_eq_right hn]
    split <;> norm_num
  · rw [ite_eq_right hc]
    by_cases hcm : M ≤ c + m
    · have hn : ¬(c < K ∧ c + m < M) := fun h' => absurd h'.2 (not_lt.mpr hcm)
      rw [ite_eq_left hcm, ite_eq_right hn]
    · have hy : c < K ∧ c + m < M := ⟨not_le.mp hc, not_le.mp hcm⟩
      rw [ite_eq_right hcm, ite_eq_left hy]

/-- Two balance sheets that never fail, whose average always fails. -/
theorem average_fails (K M : ℝ) (hK : 0 < K) (hKM : K < M) :
    ruinLine K M K 0 = 0 ∧ ruinLine K M 0 M = 0 ∧ ruinLine K M (K / 2) (M / 2) = 1 := by
  have hM : 0 ≤ M := by linarith
  rw [ruinLine_eq K M K 0 le_rfl, ruinLine_eq K M 0 M hM, ruinLine_eq K M (K / 2) (M / 2) (by linarith)]
  refine ⟨ite_eq_right fun h => lt_irrefl _ h.1, ite_eq_right fun h => ?_, ite_eq_left ⟨by linarith, by linarith⟩⟩
  have := h.2
  linarith

/-- Hence controlled ruin with the all-or-nothing line is not quasi-convex in the balance sheet. -/
theorem line_not_quasiconvex (K M : ℝ) (hK : 0 < K) (hKM : K < M) :
    ¬ QuasiconvexOn ℝ Set.univ fun x : ℝ × ℝ => ruinLine K M x.1 x.2 := by
  intro h
  obtain ⟨hA, hB, hH⟩ := average_fails K M hK hKM
  have hAm : ((K, 0) : ℝ × ℝ) ∈ {x | x ∈ Set.univ ∧ ruinLine K M x.1 x.2 ≤ 0} :=
    ⟨Set.mem_univ _, hA.le⟩
  have hBm : ((0, M) : ℝ × ℝ) ∈ {x | x ∈ Set.univ ∧ ruinLine K M x.1 x.2 ≤ 0} :=
    ⟨Set.mem_univ _, hB.le⟩
  have hmem := h 0 hAm hBm (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (1 : ℝ) / 2 + 1 / 2 = 1 by norm_num)
  have hmid : (1 / 2 : ℝ) • ((K, 0) : ℝ × ℝ) + (1 / 2 : ℝ) • ((0, M) : ℝ × ℝ) = (K / 2, M / 2) := by
    ext <;> simp <;> ring
  rw [hmid] at hmem
  have := hmem.2
  simp only at this
  rw [hH] at this
  linarith

lemma quasiconvex_of_convex_survival {E : Type*} [AddCommGroup E] [Module ℝ E] {C : Set E}
    (hC : Convex ℝ C) (f : E → ℝ) (h0 : ∀ x ∈ C, f x = 0) (h1 : ∀ x ∉ C, f x = 1) :
    QuasiconvexOn ℝ Set.univ f := by
  intro r
  by_cases hr1 : 1 ≤ r
  · have : {x | x ∈ Set.univ ∧ f x ≤ r} = Set.univ := by
      ext x
      by_cases hx : x ∈ C
      · simp [h0 x hx, zero_le_one.trans hr1]
      · simp [h1 x hx, hr1]
    rw [this]; exact convex_univ
  by_cases hr0 : 0 ≤ r
  · have : {x | x ∈ Set.univ ∧ f x ≤ r} = C := by
      ext x
      by_cases hx : x ∈ C
      · simp [h0 x hx, hr0, hx]
      · simp [h1 x hx, hr1, hx]
    rw [this]; exact hC
  · have : {x | x ∈ Set.univ ∧ f x ≤ r} = ∅ := by
      ext x
      by_cases hx : x ∈ C
      · simp [h0 x hx, hr0]
      · simp [h1 x hx, hr1]
    rw [this]; exact convex_empty

lemma convex_halfplane (α β M : ℝ) : Convex ℝ {x : ℝ × ℝ | M ≤ α * x.1 + β * x.2} :=
  (convex_Ici M).linear_preimage (α • LinearMap.fst ℝ ℝ ℝ + β • LinearMap.snd ℝ ℝ ℝ)

/-- Ruin without action is quasi-convex in the balance sheet. -/
theorem passive_quasiconvex (M : ℝ) :
    QuasiconvexOn ℝ Set.univ fun x : ℝ × ℝ => if M ≤ x.1 + x.2 then (0 : ℝ) else 1 := by
  refine quasiconvex_of_convex_survival (convex_halfplane 1 1 M) _ (fun x hx => ?_) fun x hx => ?_
  · simp only [Set.mem_ofPred_eq, one_mul] at hx
    exact ite_eq_left hx
  · simp only [Set.mem_ofPred_eq, one_mul] at hx
    exact ite_eq_right hx

/-- With a divisible line, a share `a` pledging `K a` and paying `M a` (net `(M − K) a`), survival needs
exactly `c M / K + m ≥ M`, which is quasi-convex. -/
theorem divisible_survival (K M c m : ℝ) (hK : 0 < K) (hKM : K < M) (hc : 0 ≤ c) (hm : 0 ≤ m) :
    (∃ a ∈ Set.Icc (0 : ℝ) 1, K * a ≤ c ∧ M ≤ c + m + (M - K) * a) ↔ M ≤ c * M / K + m := by
  have hM : 0 < M := hK.trans hKM
  rw [show c * M / K = c + (M - K) * (c / K) by field_simp; ring]
  constructor
  · rintro ⟨a, ⟨_, _⟩, haK, h⟩
    have : a ≤ c / K := by rw [le_div_iff₀ hK]; linarith
    nlinarith [mul_le_mul_of_nonneg_left this (sub_pos.mpr hKM).le]
  · intro h
    by_cases hcK : c ≤ K
    · refine ⟨c / K, ⟨div_nonneg hc hK.le, (div_le_one hK).mpr hcK⟩, ?_, by linarith⟩
      rw [mul_div_cancel₀ _ hK.ne']
    · refine ⟨1, ⟨zero_le_one, le_rfl⟩, ?_, ?_⟩
      · rw [mul_one]; exact (not_le.mp hcK).le
      · have := not_le.mp hcK
        rw [mul_one]; linarith

theorem divisible_quasiconvex (K M : ℝ) :
    QuasiconvexOn ℝ Set.univ fun x : ℝ × ℝ => if M ≤ x.1 * M / K + x.2 then (0 : ℝ) else 1 := by
  have e : ∀ x : ℝ × ℝ, x.1 * M / K + x.2 = (M / K) * x.1 + 1 * x.2 := fun x => by ring
  refine quasiconvex_of_convex_survival (convex_halfplane (M / K) 1 M) _ (fun x hx => ?_)
    fun x hx => ?_
  · simp only [Set.mem_ofPred_eq] at hx
    exact ite_eq_left (by rw [e]; exact hx)
  · simp only [Set.mem_ofPred_eq] at hx
    exact ite_eq_right (by rw [e]; exact hx)

end Average

end ControlledRuin
