module
public import Math.AttentionHead.OneHeadCubic
public import Mathlib.Analysis.InnerProductSpace.Calculus

/-! The inverse quadratic normalizer is smooth also at zero. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def weight (x : E) : ℝ := (1 + ‖x‖^2)⁻¹

omit [InnerProductSpace ℝ E] in
theorem weight_pos (x : E) : 0 < weight x := by unfold weight; positivity

theorem weight_smooth (m : WithTop ℕ∞) : ContDiff ℝ m (weight (E := E)) := by
  exact (contDiff_const.add (contDiff_norm_sq ℝ) : ContDiff ℝ m
    (fun x : E => 1 + ‖x‖^2)).inv (fun x => by positivity)

theorem weight_deriv (x h : E) :
    fderiv ℝ weight x h = -2 * weight x ^ 2 * inner ℝ x h := by
  have hd := (hasStrictFDerivAt_norm_sq x).hasFDerivAt.const_add (1 : ℝ)
  have d := (hasDerivAt_inv (show 1 + ‖x‖^2 ≠ 0 by positivity)).comp_hasFDerivAt x hd
  refine (congrArg (fun L : E →L[ℝ] ℝ => L h) d.fderiv).trans ?_
  simp [weight, innerSL_apply_apply, inv_pow, two_smul]
  ring

theorem weight_second (x h k : E) :
    fderiv ℝ (fun y => fderiv ℝ weight y h) x k =
      8 * weight x ^ 3 * inner ℝ x h * inner ℝ x k -
      2 * weight x ^ 2 * inner ℝ k h := by
  have hu := ((weight_smooth 1).differentiable (by norm_num) x).hasFDerivAt
  have hi := (innerSL ℝ).hasFDerivAt.clm_apply (hasFDerivAt_const (𝕜 := ℝ) h x)
  have d := (((hu.pow 2).mul hi).const_smul (-2 : ℝ)).fderiv
  simp only [weight_deriv, mul_assoc]
  refine (congrArg (fun L : E →L[ℝ] ℝ => L k) d).trans ?_
  have e (a b : E) : innerSL ℝ a b = inner ℝ a b := rfl
  rw [real_inner_comm h k]
  simp [e, weight_deriv, two_smul]
  ring

theorem weight_deriv_le (x h : E) :
    ‖fderiv ℝ weight x h‖ ≤ 2 * weight x ^ 2 * ‖x‖ * ‖h‖ := by
  rw [weight_deriv, norm_mul, norm_mul, norm_neg, Real.norm_of_nonneg (sq_nonneg _),
    Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2), mul_assoc (2 * _)]
  exact mul_le_mul_of_nonneg_left (norm_inner_le_norm _ _) (by positivity)

theorem weight_second_le (x h k : E) :
    ‖fderiv ℝ (fun y => fderiv ℝ weight y h) x k‖ ≤
      (2 * weight x ^ 2 + 8 * weight x ^ 3 * ‖x‖^2) * ‖h‖ * ‖k‖ := by
  have hu := weight_pos x
  rw [weight_second]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, norm_mul, norm_mul (2 * _), Real.norm_of_nonneg (by positivity :
    0 ≤ 8 * weight x ^ 3), Real.norm_of_nonneg (by positivity : 0 ≤ 2 * weight x ^ 2)]
  refine (add_le_add (mul_le_mul (mul_le_mul_of_nonneg_left
    (norm_inner_le_norm (𝕜 := ℝ) x h) (by positivity : 0 ≤ 8 * weight x ^ 3))
    (norm_inner_le_norm (𝕜 := ℝ) x k) (norm_nonneg _) (by positivity))
    (mul_le_mul_of_nonneg_left (norm_inner_le_norm (𝕜 := ℝ) k h)
      (by positivity : 0 ≤ 2 * weight x ^ 2))).trans_eq ?_
  ring

omit [InnerProductSpace ℝ E] in
theorem weight_radius (x : E) :
    ‖x‖^2 * weight x ≤ 1 ∧ ‖x‖ * weight x ≤ 1 / 2 := by
  unfold weight
  rw [← div_eq_mul_inv, ← div_eq_mul_inv, div_le_iff₀ (by positivity),
    div_le_iff₀ (by positivity)]
  constructor <;> nlinarith [sq_nonneg (‖x‖ - 1)]

end AttentionHead.OneHead.Smooth
