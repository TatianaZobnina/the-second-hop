module
import all Math.AttentionHead.OneHeadTrilinear
public import Math.AttentionHead.OneHeadTrilinear

/-! Fréchet derivatives of the diagonal of the ordered trilinear map.
No symmetry of its three slots is assumed. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

variable {n : ℕ}

theorem cubic_smooth (m : WithTop ℕ∞) : ContDiff ℝ m (cubic (n := n)) :=
  (tri.contDiff.clm_apply contDiff_id).clm_apply contDiff_id

theorem cubic_deriv (x h : Input n) :
    fderiv ℝ cubic x h = tri x x h + (tri x h x + tri h x x) := by
  have hi := hasFDerivAt_id (𝕜 := ℝ) x
  have d := ((tri.hasFDerivAt.clm_apply hi).clm_apply hi).fderiv
  exact congrArg (fun L : Input n →L[ℝ] Vec n => L h) d

theorem cubic_deriv_le (x : Input n) : ‖fderiv ℝ cubic x‖ ≤ 3 * ‖x‖^2 := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro h
  rw [cubic_deriv]
  refine (norm_add_le _ _).trans ((add_le_add (tri_le x x h)
    ((norm_add_le _ _).trans (add_le_add (tri_le x h x) (tri_le h x x)))).trans_eq ?_)
  ring

/-- Differentiate the first derivative evaluated at a fixed direction, as
in the second derivative budget of SmoothResidualMLP. -/
theorem cubic_second_action (x h k : Input n) :
    fderiv ℝ (fun y => fderiv ℝ cubic y h) x k =
      (tri x k h + tri k x h) + ((tri x h k + tri k h x) + (tri h x k + tri h k x)) := by
  have hi := hasFDerivAt_id (𝕜 := ℝ) x
  have hc := hasFDerivAt_const (𝕜 := ℝ) h x
  have d₁ := (tri.hasFDerivAt.clm_apply hi).clm_apply hc
  have d₂ := (tri.hasFDerivAt.clm_apply hc).clm_apply hi
  have d₃ := ((tri h).hasFDerivAt.clm_apply hi)
  have d := (d₁.add (d₂.add d₃)).fderiv
  simp only [cubic_deriv]
  refine (congrArg (fun L : Input n →L[ℝ] Vec n => L k) d).trans ?_
  simp [ContinuousLinearMap.flip_apply]

theorem cubic_second_action_le (x h k : Input n) :
    ‖fderiv ℝ (fun y => fderiv ℝ cubic y h) x k‖ ≤ 6 * ‖x‖ * ‖h‖ * ‖k‖ := by
  rw [cubic_second_action]
  have h₁ := (norm_add_le _ _).trans (add_le_add (tri_le x k h) (tri_le k x h))
  have h₂ := (norm_add_le _ _).trans (add_le_add (tri_le x h k) (tri_le k h x))
  have h₃ := (norm_add_le _ _).trans (add_le_add (tri_le h x k) (tri_le h k x))
  refine (norm_add_le _ _).trans ((add_le_add h₁
    ((norm_add_le _ _).trans (add_le_add h₂ h₃))).trans_eq ?_)
  ring

theorem cubic_second_eq (x h k : Input n) :
    fderiv ℝ (fderiv ℝ cubic) x k h = fderiv ℝ (fun y => fderiv ℝ cubic y h) x k := by
  have hd : ContDiff ℝ 1 (fderiv ℝ (cubic (n := n))) :=
    (cubic_smooth 2).fderiv_right (by norm_num)
  have df := (hd.differentiable (by norm_num) x).hasFDerivAt
  rw [(df.clm_apply (hasFDerivAt_const (𝕜 := ℝ) h x)).fderiv]
  simp [ContinuousLinearMap.flip_apply]

theorem cubic_second_le (x : Input n) : ‖fderiv ℝ (fderiv ℝ cubic) x‖ ≤ 6 * ‖x‖ := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro k
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro h
  rw [cubic_second_eq, mul_right_comm (6 * ‖x‖)]
  exact cubic_second_action_le x h k

end AttentionHead.OneHead.Smooth
