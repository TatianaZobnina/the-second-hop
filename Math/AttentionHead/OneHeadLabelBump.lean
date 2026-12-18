module
public import Math.AttentionHead.OneHeadProduct
public import Mathlib.Analysis.Calculus.FDeriv.Extend
public import Mathlib.Analysis.Calculus.ContDiff.Deriv

/-! Appendix F. A compactly supported scalar profile on the one-head state space.
The estimates hold in any real inner product space, including at the support boundary. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels.Bump

private theorem power_deriv (m : ℕ) (hm : 2 ≤ m) (x : ℝ) :
    HasDerivAt (fun v : ℝ => max v 0 ^ m) ((m : ℝ) * max x 0 ^ (m - 1)) x := by
  have away (v : ℝ) (hv : v ≠ 0) :
      HasDerivAt (fun z : ℝ => max z 0 ^ m) ((m : ℝ) * max v 0 ^ (m - 1)) v := by
    rcases lt_or_gt_of_ne hv with h | h
    · rw [max_eq_right h.le, zero_pow (by omega : m - 1 ≠ 0), mul_zero]
      apply (hasDerivAt_const v (0 : ℝ)).congr_of_eventuallyEq
      filter_upwards [gt_mem_nhds h] with z hz
      simp [max_eq_right (le_of_lt hz), zero_pow (by omega : m ≠ 0)]
    · rw [max_eq_left h.le]
      apply (hasDerivAt_pow m v).congr_of_eventuallyEq
      filter_upwards [lt_mem_nhds h] with z hz
      rw [max_eq_left (le_of_lt hz)]
  by_cases hx : x = 0
  · subst x
    exact hasDerivAt_of_hasDerivAt_of_ne
      (g := fun z : ℝ => (m : ℝ) * max z 0 ^ (m - 1)) away (by fun_prop) (by fun_prop)
  exact away x hx

def profile (v : ℝ) := max v 0 ^ 3
def slope (v : ℝ) := 3 * max v 0 ^ 2

theorem profile_deriv (v : ℝ) : HasDerivAt profile (slope v) v := by
  unfold profile
  simpa [slope] using power_deriv 3 (by decide) v

theorem slope_deriv (v : ℝ) : HasDerivAt slope (6 * max v 0) v := by
  unfold slope
  simpa [← mul_assoc, show (3 : ℝ) * 2 = 6 by norm_num] using
    (power_deriv 2 (by decide) v).const_mul (3 : ℝ)

theorem profile_smooth : ContDiff ℝ 2 profile := by
  rw [show (2 : WithTop ℕ∞) = 1 + 1 by norm_num, contDiff_succ_iff_deriv,
    show deriv profile = slope from funext fun v => (profile_deriv v).deriv,
    contDiff_one_iff_deriv, show deriv slope = _ from funext fun v => (slope_deriv v).deriv]
  exact ⟨fun v => (profile_deriv v).differentiableAt, by simp,
    fun v => (slope_deriv v).differentiableAt, by fun_prop⟩

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (c : E) (r : ℝ)

def level (x : E) : ℝ := 1 - (r^2)⁻¹ * ‖x - c‖^2
def bump (x : E) : ℝ := profile (level c r x)

omit [InnerProductSpace ℝ E] in
theorem bump_eq (x : E) :
    bump c r x = (max (1 - ‖x - c‖^2 / r^2) 0)^3 := by
  rw [bump, profile, level, div_eq_inv_mul]

theorem level_smooth : ContDiff ℝ 2 (level c r) :=
  contDiff_const.sub (contDiff_const.mul ((contDiff_norm_sq ℝ).comp
    (contDiff_id.sub (contDiff_const (c := c)))))

theorem smooth : ContDiff ℝ 2 (bump c r) := profile_smooth.comp (level_smooth c r)

theorem level_deriv (x h : E) :
    fderiv ℝ (level c r) x h = (-2 / r^2) * inner ℝ (x - c) h := by
  have d := (hasStrictFDerivAt_norm_sq (x - c)).hasFDerivAt.comp x
    ((hasFDerivAt_id (𝕜 := ℝ) x).sub_const c)
  have e := ((d.const_smul (r^2)⁻¹).const_sub (1 : ℝ)).fderiv
  refine (congrArg (fun L : E →L[ℝ] ℝ => L h) e).trans ?_
  simp [innerSL_apply_apply, two_smul, div_eq_mul_inv, inner_sub_left]
  ring

theorem deriv_apply (x h : E) :
    fderiv ℝ (bump c r) x h = slope (level c r x) * fderiv ℝ (level c r) x h := by
  have d := ((level_smooth c r).differentiable (by norm_num) x).hasFDerivAt
  exact congrArg (fun L : E →L[ℝ] ℝ => L h)
    ((profile_deriv _).comp_hasFDerivAt x d).fderiv

theorem second_apply (x h k : E) :
    fderiv ℝ (fun z => fderiv ℝ (bump c r) z h) x k =
      6 * max (level c r x) 0 * fderiv ℝ (level c r) x k * fderiv ℝ (level c r) x h +
        slope (level c r x) * ((-2 / r^2) * inner ℝ k h) := by
  have d := ((level_smooth c r).differentiable (by norm_num) x).hasFDerivAt
  have ds := (slope_deriv _).comp_hasFDerivAt x d
  have di := ((innerSL ℝ).hasFDerivAt.comp x
    ((hasFDerivAt_id (𝕜 := ℝ) x).sub_const c)).clm_apply (hasFDerivAt_const (𝕜 := ℝ) h x)
  have eq := (ds.mul (di.const_smul (-2 / r^2))).fderiv
  simp only [deriv_apply, level_deriv]
  refine (congrArg (fun L : E →L[ℝ] ℝ => L k) eq).trans ?_
  have e (a b : E) : innerSL ℝ a b = inner ℝ a b := rfl
  rw [real_inner_comm h k]
  simp [level_deriv, e, inner_sub_left]
  ring

omit [InnerProductSpace ℝ E] in
theorem center : bump c r c = 1 := by simp [bump, profile, level]

variable {c r} {x : E}

omit [InnerProductSpace ℝ E] in
private theorem cutoff (hr : 0 < r) (hx : r ≤ ‖x - c‖) : max (level c r x) 0 = 0 := by
  apply max_eq_right
  rw [level, sub_nonpos, ← div_eq_inv_mul, le_div_iff₀ (by positivity), one_mul]
  exact pow_le_pow_left₀ hr.le hx 2

omit [InnerProductSpace ℝ E] in
theorem outside (hr : 0 < r) (hx : r ≤ ‖x - c‖) : bump c r x = 0 := by
  simp [bump, profile, cutoff hr hx]

theorem deriv_zero (hr : 0 < r) (hx : r ≤ ‖x - c‖) :
    fderiv ℝ (bump c r) x = 0 := by
  ext h
  simp [deriv_apply, slope, cutoff hr hx]

theorem second_zero (hr : 0 < r) (hx : r ≤ ‖x - c‖) :
    fderiv ℝ (fderiv ℝ (bump c r)) x = 0 := by
  apply norm_le_zero_iff.mp
  apply Smooth.second_op_bound (smooth c r) x le_rfl
  intro h k
  simp [second_apply, slope, cutoff hr hx]

theorem boundary (hr : 0 < r) (hx : ‖x - c‖ = r) :
    bump c r x = 0 ∧ fderiv ℝ (bump c r) x = 0 ∧
      fderiv ℝ (fderiv ℝ (bump c r)) x = 0 :=
  ⟨outside hr hx.ge, deriv_zero hr hx.ge, second_zero hr hx.ge⟩

private theorem level_bound (hr : 0 < r) (hx : ‖x - c‖ ≤ r) (h : E) :
    ‖fderiv ℝ (level c r) x h‖ ≤ 2 / r * ‖h‖ := by
  rw [level_deriv, norm_mul, norm_div, norm_neg, Real.norm_of_nonneg (sq_nonneg _),
    Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  refine (mul_le_mul_of_nonneg_left ((norm_inner_le_norm (𝕜 := ℝ) _ _).trans
    (mul_le_mul_of_nonneg_right hx (norm_nonneg h))) (by positivity : 0 ≤ 2 / r^2)).trans_eq ?_
  field_simp

omit [InnerProductSpace ℝ E] in
private theorem cap (c x : E) (r : ℝ) : max (level c r x) 0 ≤ 1 :=
  max_le (sub_le_self _ (by positivity)) zero_le_one

omit [InnerProductSpace ℝ E] in
private theorem slope_bound (c x : E) (r : ℝ) : ‖slope (level c r x)‖ ≤ 3 := by
  unfold slope
  rw [Real.norm_of_nonneg (by positivity)]
  have h := pow_le_pow_left₀ (le_max_right _ _) (cap c x r) 2
  nlinarith

theorem deriv_bound (c : E) (hr : 0 < r) (x : E) : ‖fderiv ℝ (bump c r) x‖ ≤ 6 / r := by
  rcases le_total r ‖x - c‖ with hx | hx
  · rw [deriv_zero hr hx, norm_zero]; positivity
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro h
  rw [deriv_apply, norm_mul]
  exact (mul_le_mul (slope_bound c x r) (level_bound hr hx h) (norm_nonneg _)
    (by norm_num)).trans_eq (by ring)

theorem second_bound (c : E) (hr : 0 < r) (x : E) :
    ‖fderiv ℝ (fderiv ℝ (bump c r)) x‖ ≤ 30 / r^2 := by
  rcases le_total r ‖x - c‖ with hx | hx
  · rw [second_zero hr hx, norm_zero]; positivity
  apply Smooth.second_op_bound (smooth c r) x (by positivity)
  intro h k
  rw [second_apply]
  refine (norm_add_le _ _).trans ?_
  have h6 : ‖6 * max (level c r x) 0‖ ≤ 6 := by
    rw [Real.norm_of_nonneg (by positivity)]
    linarith [cap c x r]
  have hi : ‖(-2 / r^2) * inner ℝ k h‖ ≤ 2 / r^2 * (‖k‖ * ‖h‖) := by
    rw [norm_mul, norm_div, norm_neg, Real.norm_of_nonneg (sq_nonneg _),
      Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    exact mul_le_mul_of_nonneg_left (norm_inner_le_norm _ _) (by positivity)
  rw [norm_mul, norm_mul, norm_mul (slope _)]
  refine (add_le_add (mul_le_mul (mul_le_mul h6 (level_bound hr hx k)
    (norm_nonneg _) (by norm_num)) (level_bound hr hx h) (norm_nonneg _) (by positivity))
    (mul_le_mul (slope_bound c x r) hi (norm_nonneg _) (by norm_num))).trans_eq ?_
  ring

end AttentionHead.OneHead.Labels.Bump
