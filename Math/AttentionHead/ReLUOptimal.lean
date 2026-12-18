module
import all Math.AttentionHead.ReLUMargin
import all Math.AttentionHead.ReLUUpper
public import Math.AttentionHead.ReLUMargin
public import Math.AttentionHead.ReLUUpper
public import Mathlib.Analysis.Asymptotics.Defs

/-! Sharp order of the best uniform one-layer margin, with or without a
quadratic ReLU circuit budget. No maximizer is assumed. -/
public section
noncomputable section
namespace AttentionHead.OneLayer
open Filter Asymptotics PolyReLU
open PolyReadout (Net)

/-- The head cap H is fixed across lengths. State spaces and decoder
parameters may vary. Setting polynomial to true imposes the circuit budget. -/
def achievable (polynomial : Bool) (H : ℕ) (β R M : ℝ) (n : ℕ) : Set ℝ :=
  {γ | 0 < γ ∧ ∃ (E : Type) (_ : NormedAddCommGroup E) (_ : NormedSpace ℝ E)
    (K : Type) (_ : DecidableEq K) (A : CausalMaskedLayerConfig E (n + 1) K)
    (emb : PCToken n → E) (f : E → E) (w : Fin n → E →L[ℝ] ℝ),
    A.heads.card ≤ H ∧
    (∀ i ∈ A.heads, ‖A.logits i‖ ≤ β ∧ ‖A.values i‖ ≤ R) ∧
    (∀ t, ‖emb t‖ ≤ 1) ∧ (∀ c, ‖w c‖ ≤ 1) ∧
    f 0 = 0 ∧ (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
    (polynomial = true → ∃ d a : ℕ, d ≤ 2 * Nat.clog 2 n + 2 ∧ a ≤ 18 * n ^ 2 ∧ Net d a f) ∧
    Solves A f emb w γ}

/-- At lengths without a competitor, use zero as a totalization only. -/
def optimum (polynomial : Bool) (H : ℕ) (β R M : ℝ) (n : ℕ) : ℝ :=
  if 2 ≤ n then sSup (achievable polynomial H β R M n) else 0

variable {β R M γ : ℝ} {H n : ℕ} {p : Bool}

theorem achievable_upper (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M)
    (hg : γ ∈ achievable p H β R M n) :
    γ ≤ 2 * H * R * (1 + M) * Real.exp (2 * β) / (n + 1 : ℝ) := by
  obtain ⟨_, E, a, b, K, c, A, emb, f, w, hH, hA, he, hw, _, hf, _, sol⟩ := hg
  refine (upper hn A f emb w hA he hw hm hf sol).trans ?_
  gcongr

/-- Also covers one or two heads and small logit budgets. Each length
may use its own decoder, provided the budgets and head cap are fixed. -/
theorem upper_order (hr : 0 ≤ R) (hm : 0 ≤ M) (g : ℕ → ℝ)
    (hg : ∀ᶠ n in atTop, g n ∈ achievable p H β R M n) :
    g =O[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ)) := by
  refine isBigO_iff.mpr ⟨2 * H * R * (1 + M) * Real.exp (2 * β), ?_⟩
  filter_upwards [eventually_ge_atTop 2, hg] with n hn hgn
  rw [Real.norm_of_nonneg hgn.1.le, Real.norm_of_nonneg (by positivity), mul_one_div]
  exact achievable_upper hn hr hm hgn

theorem witness (p : Bool) (hn : 2 ≤ n) (hH : 3 ≤ H)
    (h : 2 ≤ Real.exp (β / Real.sqrt 3)) (hr : 0 < R) (hm : 0 < M) :
    M * R / (4 * Real.sqrt 3 * ((n + 1 : ℝ) + 1)) ∈ achievable p H β R M n := by
  have : NeZero n := ⟨by omega⟩
  obtain ⟨A, emb, f, w, allHeads, hA, he, hw, h0, hf, net, size, pos, sol⟩ :=
    polynomial_relu n h hr hm
  refine ⟨pos, State n, inferInstance, inferInstance, Fin 3, inferInstance, A, emb, f, w,
    ?_, fun i _ => hA i, fun t => (he t).le, hw, h0, hf,
    fun _ => ⟨_, _, le_rfl, size, net⟩, ?_⟩
  · simpa [allHeads] using hH
  · exact sol

theorem bounds (p : Bool) (hn : 2 ≤ n) (hH : 3 ≤ H)
    (h : 2 ≤ Real.exp (β / Real.sqrt 3)) (hr : 0 < R) (hm : 0 < M) :
    M * R / (4 * Real.sqrt 3 * ((n + 1 : ℝ) + 1)) ≤ optimum p H β R M n ∧
    optimum p H β R M n ≤ 2 * H * R * (1 + M) * Real.exp (2 * β) / (n + 1 : ℝ) := by
  have hw := witness p hn hH h hr hm
  have hu : 2 * H * R * (1 + M) * Real.exp (2 * β) / (n + 1 : ℝ) ∈
      upperBounds (achievable p H β R M n) :=
    fun _ hg => achievable_upper hn hr.le hm.le hg
  rw [optimum, ite_eq_left hn]
  exact ⟨le_csSup ⟨_, hu⟩ hw, csSup_le ⟨_, hw⟩ (fun _ hg => hu hg)⟩

theorem optimal_order (p : Bool) (hH : 3 ≤ H)
    (h : 2 ≤ Real.exp (β / Real.sqrt 3)) (hr : 0 < R) (hm : 0 < M) :
    optimum p H β R M =Θ[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ)) := by
  constructor
  · refine isBigO_iff.mpr ⟨2 * H * R * (1 + M) * Real.exp (2 * β), ?_⟩
    filter_upwards [eventually_ge_atTop 2] with n hn
    obtain ⟨lo, hi⟩ := bounds p hn hH h hr hm
    rw [Real.norm_of_nonneg ((by positivity : 0 ≤ M * R /
      (4 * Real.sqrt 3 * ((n + 1 : ℝ) + 1))).trans lo), Real.norm_of_nonneg (by positivity),
      mul_one_div]
    exact hi
  · refine isBigO_iff.mpr ⟨8 * Real.sqrt 3 / (M * R), ?_⟩
    filter_upwards [eventually_ge_atTop 2] with n hn
    have lo := (bounds p hn hH h hr hm).1
    rw [Real.norm_of_nonneg (by positivity : 0 ≤ 1 / (n + 1 : ℝ)),
      Real.norm_of_nonneg ((by positivity : 0 ≤ M * R /
        (4 * Real.sqrt 3 * ((n + 1 : ℝ) + 1))).trans lo)]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left lo (by positivity :
      0 ≤ 8 * Real.sqrt 3 / (M * R)))
    field_simp
    linarith [Nat.cast_nonneg (α := ℝ) n]

end AttentionHead.OneLayer
