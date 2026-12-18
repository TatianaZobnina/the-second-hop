module
public import Math.AttentionHead.OneHeadNormalizer

/-! Dimension-free estimates for the normalized cubic, before output scaling. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

section
variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E → F}

theorem eval_diff (hf : ContDiff ℝ 2 f) (h : E) :
    Differentiable ℝ (fun y => fderiv ℝ f y h) :=
  ((hf.fderiv_right (by norm_num : (1 : WithTop ℕ∞) + 1 ≤ 2)).clm_apply
    contDiff_const).differentiable (by norm_num)

theorem second_op_bound (hf : ContDiff ℝ 2 f) (x : E) {B : ℝ} (hb : 0 ≤ B)
    (bound : ∀ h k, ‖fderiv ℝ (fun y => fderiv ℝ f y h) x k‖ ≤ B * ‖h‖ * ‖k‖) :
    ‖fderiv ℝ (fderiv ℝ f) x‖ ≤ B := by
  have hd : ContDiff ℝ 1 (fderiv ℝ f) := hf.fderiv_right (by norm_num)
  have df := (hd.differentiable (by norm_num) x).hasFDerivAt
  apply ContinuousLinearMap.opNorm_le_bound _ hb
  intro k
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro h
  have a := bound h k
  rw [(df.clm_apply (hasFDerivAt_const (𝕜 := ℝ) h x)).fderiv, mul_right_comm B] at a
  simpa [ContinuousLinearMap.flip_apply] using a
end

variable {n : ℕ}

def normalized (x : Input n) : Vec n := weight x • cubic x

theorem normalized_smooth (m : WithTop ℕ∞) : ContDiff ℝ m (normalized (n := n)) :=
  (weight_smooth m).smul (cubic_smooth m)

theorem normalized_deriv (x h : Input n) :
    fderiv ℝ normalized x h =
      weight x • fderiv ℝ cubic x h + fderiv ℝ weight x h • cubic x := by
  have d := fderiv_smul ((weight_smooth 1).differentiable (by norm_num) x)
    ((cubic_smooth 1).differentiable (by norm_num) x)
  exact congrArg (fun L : Input n →L[ℝ] Vec n => L h) d

theorem normalized_second (x h k : Input n) :
    fderiv ℝ (fun y => fderiv ℝ normalized y h) x k =
    (weight x • fderiv ℝ (fun y => fderiv ℝ cubic y h) x k +
      fderiv ℝ weight x k • fderiv ℝ cubic x h) +
    (fderiv ℝ weight x h • fderiv ℝ cubic x k +
      fderiv ℝ (fun y => fderiv ℝ weight y h) x k • cubic x) := by
  have hu := ((weight_smooth 1).differentiable (by norm_num) x).hasFDerivAt
  have hf := ((cubic_smooth 1).differentiable (by norm_num) x).hasFDerivAt
  have du := (eval_diff (weight_smooth 2) h x).hasFDerivAt
  have df := (eval_diff (cubic_smooth 2) h x).hasFDerivAt
  simp only [normalized_deriv]
  exact congrArg (fun L : Input n →L[ℝ] Vec n => L k) ((hu.smul df).add (du.smul hf)).fderiv

private theorem cubic_dir (x h : Input n) :
    ‖fderiv ℝ cubic x h‖ ≤ 3 * ‖x‖^2 * ‖h‖ :=
  ((fderiv ℝ cubic x).le_opNorm h).trans
    (mul_le_mul_of_nonneg_right (cubic_deriv_le x) (norm_nonneg _))

theorem normalized_deriv_le (x : Input n) : ‖fderiv ℝ normalized x‖ ≤ 5 := by
  have hu := weight_pos x
  have ha := (weight_radius x).1
  apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
  intro h
  rw [normalized_deriv]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_of_nonneg hu.le]
  calc
    _ ≤ weight x * (3 * ‖x‖^2 * ‖h‖) +
        (2 * weight x ^ 2 * ‖x‖ * ‖h‖) * ‖x‖^3 := by
      gcongr
      · exact cubic_dir x h
      · exact weight_deriv_le x h
      · exact cubic_le x
    _ = (3 * (‖x‖^2 * weight x) + 2 * (‖x‖^2 * weight x)^2) * ‖h‖ := by ring
    _ ≤ (3 * 1 + 2 * 1^2) * ‖h‖ := by gcongr
    _ = _ := by ring

theorem normalized_second_le (x h k : Input n) :
    ‖fderiv ℝ (fun y => fderiv ℝ normalized y h) x k‖ ≤ 14 * ‖h‖ * ‖k‖ := by
  have hu := weight_pos x
  obtain ⟨ha, hb⟩ := weight_radius x
  rw [normalized_second]
  refine (norm_add_le _ _).trans ((add_le_add (norm_add_le _ _) (norm_add_le _ _)).trans ?_)
  simp only [norm_smul, Real.norm_of_nonneg hu.le]
  calc
    _ ≤ (weight x * (6 * ‖x‖ * ‖h‖ * ‖k‖) +
        (2 * weight x ^ 2 * ‖x‖ * ‖k‖) * (3 * ‖x‖^2 * ‖h‖)) +
        ((2 * weight x ^ 2 * ‖x‖ * ‖h‖) * (3 * ‖x‖^2 * ‖k‖) +
        ((2 * weight x ^ 2 + 8 * weight x ^ 3 * ‖x‖^2) * ‖h‖ * ‖k‖) * ‖x‖^3) := by
      exact add_le_add
        (add_le_add (mul_le_mul_of_nonneg_left (cubic_second_action_le x h k) hu.le)
          (mul_le_mul (weight_deriv_le x k) (cubic_dir x h) (norm_nonneg _) (by positivity)))
        (add_le_add (mul_le_mul (weight_deriv_le x h) (cubic_dir x k)
          (norm_nonneg _) (by positivity))
          (mul_le_mul (weight_second_le x h k) (cubic_le x) (norm_nonneg _) (by positivity)))
    _ = (‖x‖ * weight x) * (6 + 14 * (‖x‖^2 * weight x) +
        8 * (‖x‖^2 * weight x)^2) * ‖h‖ * ‖k‖ := by ring
    _ ≤ (1 / 2 : ℝ) * (6 + 14 * 1 + 8 * 1^2) * ‖h‖ * ‖k‖ := by gcongr
    _ = _ := by ring

theorem normalized_hessian_le (x : Input n) : ‖fderiv ℝ (fderiv ℝ normalized) x‖ ≤ 14 :=
  second_op_bound (normalized_smooth 2) x (by norm_num) (normalized_second_le x)

end AttentionHead.OneHead.Smooth
