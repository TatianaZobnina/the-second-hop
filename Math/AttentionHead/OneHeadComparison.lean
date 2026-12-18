module
import all Math.AttentionHead.OneHeadSmoothMargin
import all Math.AttentionHead.OneHeadLipschitz
public import Math.AttentionHead.OneHeadLipschitz
public import Math.AttentionHead.OneHeadReLUCircuit
public import Math.AttentionHead.OneHeadSmoothMargin
public import Mathlib.Analysis.Asymptotics.Defs

/-! Three suprema for the same embedding, uniform head and readout.
Only the positionwise function varies. The smooth class uses local budgets. -/
public section
noncomputable section
namespace AttentionHead.OneHead

open Filter Asymptotics Topology

/-- Synchronous bias-free circuits within the audited double-lookup budget. -/
def reluMargins (n : ℕ) (R M : ℝ) : Set ℝ :=
  {g | ∃ f : State n → State n, f 0 = 0 ∧
    (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
    (∃ d u : ℕ, d ≤ 3 * Nat.clog 2 n + 3 ∧ u ≤ reluUnits n ∧ PolyReadout.Net d u f) ∧
    Solves R f g}

/-- No global Lipschitz assumption is imposed on the smooth class. -/
def smoothMargins (n : ℕ) (R M M' : ℝ) : Set ℝ :=
  {g | ∃ D : SmoothResidualMLP (State n), 1 + R ≤ D.radius ∧
    D.lipschitz ≤ M ∧ D.curvature ≤ M' ∧ Solves R D.f g}

variable {n : ℕ} {R M M' : ℝ}

theorem relu_subset (n : ℕ) (R M : ℝ) : reluMargins n R M ⊆ Lip.margins n R M := by
  rintro _ ⟨f, hz, hl, _, hs⟩
  exact ⟨f, hz, hl, hs⟩

theorem relu_bounds (hn : 2 ≤ n) (hr : 0 < R) (hm : 0 < M) :
    M / 4 * min 1 (R / (n + 1 : ℝ)) ≤ sSup (reluMargins n R M) ∧
    sSup (reluMargins n R M) ≤ sSup (Lip.margins n R M) := by
  have : NeZero n := ⟨by omega⟩
  have hw : M / 4 * min 1 (R / (n + 1 : ℝ)) ∈ reluMargins n R M :=
    ⟨reluMLP M, relu_zero M, relu_lipschitz hm.le,
      ⟨_, _, le_rfl, le_rfl, relu_net M⟩, relu_solves hr.le M⟩
  have hb : BddAbove (Lip.margins n R M) := ⟨_, (Lip.maximum hn hr.le hm.le).2⟩
  exact ⟨le_csSup (hb.mono (relu_subset n R M)) hw,
    csSup_le_csSup hb ⟨_, hw⟩ (relu_subset n R M)⟩

theorem smooth_bounds (hn : 3 ≤ n) (hr : 0 < R) (hm : 0 < M) (hk : 0 < M') :
    Smooth.gap n R (Smooth.coeff M M') ≤ sSup (smoothMargins n R M M') ∧
    sSup (smoothMargins n R M M') ≤ min (sSup (Lip.margins n R M))
      (M' * (R / (n + 1 : ℝ))^2) := by
  have hn' : 2 ≤ n := by omega
  obtain ⟨D, _, hd, hl, hc, _, _, _, _, _, hg⟩ := Smooth.witness hn' hr hm hk
  have hw : Smooth.gap n R (Smooth.coeff M M') ∈ smoothMargins n R M M' :=
    ⟨D, hd.ge, hl, hc, hg.1⟩
  have hu : min (sSup (Lip.margins n R M)) (M' * (R / (n + 1 : ℝ))^2) ∈
      upperBounds (smoothMargins n R M M') := by
    rintro g ⟨A, ha, h₁, h₂, hs⟩
    rw [Lip.supremum hn' hr.le hm.le]
    exact (smooth_upper hn hr.le A ha hs).trans (min_le_min
      (mul_le_mul_of_nonneg_right h₁ (by positivity))
      (mul_le_mul_of_nonneg_right h₂ (sq_nonneg _)))
  exact ⟨le_csSup ⟨_, hu⟩ hw, csSup_le ⟨_, hw⟩ (fun _ h => hu h)⟩

private theorem theta_of_bounds {f g : ℕ → ℝ} {a b : ℝ} (ha : 0 < a)
    (bounds : ∀ᶠ n in atTop, 0 ≤ g n ∧ a * g n ≤ f n ∧ f n ≤ b * g n) :
    f =Θ[atTop] g := by
  constructor
  · refine isBigO_iff.mpr ⟨b, ?_⟩
    filter_upwards [bounds] with n h
    rw [Real.norm_of_nonneg ((mul_nonneg ha.le h.1).trans h.2.1), Real.norm_of_nonneg h.1]
    exact h.2.2
  · refine isBigO_iff.mpr ⟨a⁻¹, ?_⟩
    filter_upwards [bounds] with n h
    rw [Real.norm_of_nonneg h.1, Real.norm_of_nonneg ((mul_nonneg ha.le h.1).trans h.2.1)]
    exact (le_inv_mul_iff₀ ha).mpr h.2.1

private theorem eventually_long (R : ℝ) : ∀ᶠ n : ℕ in atTop, R ≤ (n + 1 : ℝ) := by
  filter_upwards [(tendsto_natCast_atTop_atTop (R := ℝ)).eventually (eventually_ge_atTop R)]
    with n hn
  exact hn.trans (le_add_of_nonneg_right zero_le_one)

theorem lip_order (hr : 0 < R) (hm : 0 < M) :
    (fun n => sSup (Lip.margins n R M)) =Θ[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ)) := by
  refine theta_of_bounds (b := M * R) (mul_pos hm hr) ?_
  filter_upwards [eventually_ge_atTop 2, eventually_long R] with n hn hR
  rw [Lip.supremum hn hr.le hm.le, min_eq_right ((div_le_one (by positivity)).mpr hR),
    mul_one_div, mul_div_assoc]
  exact ⟨by positivity, le_rfl, le_rfl⟩

theorem relu_order (hr : 0 < R) (hm : 0 < M) :
    (fun n => sSup (reluMargins n R M)) =Θ[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ)) := by
  refine theta_of_bounds (a := M / 4 * R) (b := M * R) (by positivity) ?_
  filter_upwards [eventually_ge_atTop 2, eventually_long R] with n hn hR
  have h := relu_bounds hn hr hm
  rw [Lip.supremum hn hr.le hm.le, min_eq_right ((div_le_one (by positivity)).mpr hR)] at h
  simp only [mul_one_div, mul_div_assoc]
  exact ⟨by positivity, h⟩

theorem smooth_order (hr : 0 < R) (hm : 0 < M) (hk : 0 < M') :
    (fun n => sSup (smoothMargins n R M M')) =Θ[atTop]
      (fun n : ℕ => 1 / (n + 1 : ℝ)^2) := by
  let c := Smooth.coeff M M'
  have hc : 0 < c := Smooth.coeff_pos hm hk
  have hp : 0 < c * R^2 := by positivity
  have ht := (Smooth.normalized_limit R c).eventually
    (lt_mem_nhds (show c * R^2 / 4 < c * R^2 / 2 by linarith))
  refine theta_of_bounds (a := c * R^2 / 4) (b := M' * R^2) (by positivity) ?_
  filter_upwards [eventually_ge_atTop 3, ht] with n hn h
  obtain ⟨lo, hi⟩ := smooth_bounds hn hr hm hk
  refine ⟨by positivity, le_trans ?_ lo, (hi.trans (min_le_right _ _)).trans_eq ?_⟩
  · rw [mul_one_div, div_le_iff₀ (by positivity), mul_comm (Smooth.gap _ _ _)]
    exact le_of_lt h
  · rw [div_pow, mul_one_div, mul_div_assoc]

/-- A sufficient finite-length condition for the explicit ReLU witness
to exceed the supremum of the smooth class. -/
theorem strict_separation (hn : 3 ≤ n) (hr : 0 < R) (hm : 0 < M) (hk : 0 < M')
    (hl : R ≤ (n + 1 : ℝ)) (ht : 4 * M' * R < M * (n + 1 : ℝ)) :
    sSup (smoothMargins n R M M') < M / 4 * min 1 (R / (n + 1 : ℝ)) ∧
    M / 4 * min 1 (R / (n + 1 : ℝ)) ≤ sSup (reluMargins n R M) := by
  refine ⟨?_, (relu_bounds (by omega) hr hm).1⟩
  refine lt_of_le_of_lt ((smooth_bounds hn hr hm hk).2.trans (min_le_right _ _)) ?_
  rw [min_eq_right ((div_le_one (by positivity)).mpr hl)]
  field_simp
  linarith

theorem eventually_strict (hr : 0 < R) (hm : 0 < M) (hk : 0 < M') :
    ∀ᶠ n : ℕ in atTop, sSup (smoothMargins n R M M') < sSup (reluMargins n R M) := by
  filter_upwards [eventually_ge_atTop 3, eventually_long R,
    eventually_long (4 * M' * R / M + 1)] with n hn hl ht
  have h : 4 * M' * R < M * (n + 1 : ℝ) := by
    rw [mul_comm M, ← div_lt_iff₀ hm]
    linarith
  exact lt_of_lt_of_le (strict_separation hn hr hm hk hl h).1 (relu_bounds (by omega) hr hm).1

/-- All three suprema are taken with exactly the same OneHead.Solves.
The finite bounds apply for n ≥ 3. The asymptotic statements fix all budgets. -/
theorem comparison (hr : 0 < R) (hm : 0 < M) (hk : 0 < M') :
    (∀ n : ℕ, 3 ≤ n →
      let N : ℝ := n + 1
      let δ := min 1 (R / N)
      let c := min (M / 5) (M' / 14)
      let L := sSup (Lip.margins n R M)
      let P := sSup (reluMargins n R M)
      let S := sSup (smoothMargins n R M M')
      IsGreatest (Lip.margins n R M) L ∧ L = M * δ ∧
      M / 4 * δ ≤ P ∧ P ≤ L ∧
      c * R^2 / (2 * N^2 + n * R^2) ≤ S ∧ S ≤ min L (M' * (R / N)^2)) ∧
    ((fun n => sSup (Lip.margins n R M)) =Θ[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ))) ∧
    ((fun n => sSup (reluMargins n R M)) =Θ[atTop] (fun n : ℕ => 1 / (n + 1 : ℝ))) ∧
    ((fun n => sSup (smoothMargins n R M M')) =Θ[atTop]
      (fun n : ℕ => 1 / (n + 1 : ℝ)^2)) := by
  refine ⟨?_, lip_order hr hm, relu_order hr hm, smooth_order hr hm hk⟩
  intro n hn
  have hn' : 2 ≤ n := by omega
  have he := Lip.supremum hn' hr.le hm.le
  have hp := relu_bounds hn' hr hm
  have hs := smooth_bounds hn hr hm hk
  refine ⟨?_, he, hp.1, hp.2, hs.1, hs.2⟩
  rw [he]
  exact Lip.maximum hn' hr.le hm.le

end AttentionHead.OneHead
