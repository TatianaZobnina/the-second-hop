module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.OneHeadNormalizer
import all Math.AttentionHead.OneHeadProduct
import all Math.AttentionHead.OneHeadSmooth
public import Math.AttentionHead.OneHeadSmooth

/-! Exact uniform margin of the normalized cubic on the fixed uniform head. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

open Filter Topology
variable {n : ℕ} {R M M' c γ : ℝ}

def coeff (M M' : ℝ) := min (M / 5) (M' / 14)

theorem coeff_pos (hm : 0 < M) (hm' : 0 < M') : 0 < coeff M M' := by
  unfold coeff
  positivity

theorem coeff_bounds (M M' : ℝ) :
    5 * coeff M M' ≤ M ∧ 14 * coeff M M' ≤ M' := by
  unfold coeff
  constructor
  · linarith [min_le_left (M / 5) (M' / 14)]
  · linarith [min_le_right (M / 5) (M' / 14)]

def gap (n : ℕ) (R c : ℝ) := c * R^2 / (2 * (n + 1 : ℝ)^2 + n * R^2)

theorem gap_pos (n : ℕ) (hr : 0 < R) (hc : 0 < c) : 0 < gap n R c := by
  unfold gap
  positivity

theorem gap_eq (n : ℕ) (R c : ℝ) :
    c * ((1 + (1 + n * (scale n R)^2))⁻¹ * (scale n R)^2) = gap n R c := by
  rw [← div_eq_inv_mul, ← mul_div_assoc]
  unfold gap scale
  rw [div_eq_div_iff (by positivity) (by positivity)]
  field_simp
  ring

theorem class_score (R c : ℝ) (π : Fin n → Fin n) (s j : Fin n) :
    read j (OneLayer.finalState (layer n R) (mlp c) embed π s) =
      if j = π (π s) then gap n R c else 0 := by
  change read j (X R π s + mlp c (X R π s)) = _
  rw [map_add, read_X, zero_add, mlp, map_smul, read_write, normalized,
    PiLp.smul_apply, smul_eq_mul, smul_eq_mul, cubic_project, weight, project_norm_sq]
  split
  · exact gap_eq n R c
  · simp

theorem exact_gap (R c : ℝ) (π : Fin n → Fin n) (s j : Fin n) (hj : j ≠ π (π s)) :
    let y := OneLayer.finalState (layer n R) (mlp c) embed π s
    read (π (π s)) y - read j y = gap n R c := by
  dsimp only
  rw [class_score, class_score, ite_eq_left rfl, ite_eq_right hj, sub_zero]

theorem solves (n : ℕ) (R c : ℝ) : Solves R (mlp (n := n) c) (gap n R c) :=
  fun π s j hj => (exact_gap R c π s j hj).ge

/-- At least two labels are needed for a non-vacuous maximum. -/
theorem solves_iff (hn : 2 ≤ n) :
    Solves R (mlp (n := n) c) γ ↔ γ ≤ gap n R c := by
  constructor
  · intro sol
    let s : Fin n := ⟨0, by omega⟩
    let j : Fin n := ⟨1, by omega⟩
    have hj : j ≠ id (id s) := by simp [j, s]
    exact (sol id s j hj).trans_eq (exact_gap R c id s j hj)
  · exact fun h π s j hj => h.trans_eq (exact_gap R c π s j hj).symm

/-- The same coefficient and head work for every length. -/
theorem witness (hn : 2 ≤ n) (hr : 0 < R) (hm : 0 < M) (hm' : 0 < M') :
    let a := coeff M M'
    ∃ D : SmoothResidualMLP (State n),
      D.f = mlp a ∧ D.radius = 1 + R ∧ D.lipschitz ≤ M ∧ D.curvature ≤ M' ∧
      (layer n R).heads.card = 1 ∧
      (∀ i, ‖(layer n R).logits i‖ = 0 ∧ ‖(layer n R).values i‖ ≤ R) ∧
      (∀ t : PCToken n, ‖embed t‖ = 1) ∧ (∀ j : Fin n, ‖read j‖ ≤ 1) ∧
      0 < gap n R a ∧ IsGreatest {g : ℝ | Solves R D.f g} (gap n R a) := by
  have hc := coeff_pos hm hm'
  exact ⟨certified n hc.le (show 0 ≤ 1 + R by positivity), rfl, rfl,
    (coeff_bounds M M').1, (coeff_bounds M M').2, (budgets n hr.le).1,
    (budgets n hr.le).2, embed_norm, read_bound, gap_pos n hr hc,
    solves n R _, fun _ hg => (solves_iff hn).mp hg⟩

theorem scaled_gap (n : ℕ) (R c : ℝ) :
    (n + 1 : ℝ)^2 * gap n R c =
      c * R^2 / (2 + (n : ℝ) / (n + 1 : ℝ)^2 * R^2) := by
  unfold gap
  rw [← mul_div_assoc, div_eq_div_iff (by positivity) (by positivity)]
  field_simp

private theorem length_ratio :
    Tendsto (fun n : ℕ => (n : ℝ) / (n + 1 : ℝ)^2) atTop (𝓝 0) := by
  have ht : Tendsto (fun n : ℕ => (n : ℝ) + 1) atTop atTop := by
    simpa [Function.comp_def] using
      (tendsto_natCast_atTop_atTop (R := ℝ)).comp (tendsto_add_atTop_nat 1)
  have hi := (tendsto_const_nhds (x := (1 : ℝ))).div_atTop ht
  have h := hi.sub (hi.pow 2)
  norm_num only [zero_pow, OfNat.ofNat_ne_zero, not_false_eq_true, sub_zero] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  dsimp
  field_simp
  ring

theorem normalized_limit (R c : ℝ) :
    Tendsto (fun n : ℕ => (n + 1 : ℝ)^2 * gap n R c) atTop (𝓝 (c * R^2 / 2)) := by
  simp_rw [scaled_gap]
  have hd := (length_ratio.mul_const (R^2)).const_add 2
  simpa [Pi.div_def] using (tendsto_const_nhds (x := c * R^2)).div hd (by norm_num)

/-- A positive limit for the very same margins realized by the witnesses. -/
theorem attainment (hr : 0 < R) (hm : 0 < M) (hm' : 0 < M') :
    let a := min (M / 5) (M' / 14)
    (∀ n : ℕ, 2 ≤ n → ∃ D : SmoothResidualMLP (State n),
      D.f = mlp a ∧ D.radius = 1 + R ∧ D.lipschitz ≤ M ∧ D.curvature ≤ M' ∧
      IsGreatest {g : ℝ | Solves R D.f g} (a * R^2 / (2 * (n + 1 : ℝ)^2 + n * R^2))) ∧
    0 < a * R^2 / 2 ∧
    Tendsto (fun n : ℕ => (n + 1 : ℝ)^2 *
      (a * R^2 / (2 * (n + 1 : ℝ)^2 + n * R^2))) atTop (𝓝 (a * R^2 / 2)) := by
  refine ⟨?_, div_pos (mul_pos (coeff_pos hm hm') (pow_pos hr 2)) (by norm_num),
    normalized_limit R (coeff M M')⟩
  intro n hn
  obtain ⟨D, hf, hd, hl, hk, _, _, _, _, _, hg⟩ := witness hn hr hm hm'
  exact ⟨D, hf, hd, hl, hk, hg⟩

end AttentionHead.OneHead.Smooth
