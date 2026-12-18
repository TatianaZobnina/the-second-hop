module
public import Math.AttentionHead.OneHeadProduct
public import Math.AttentionHead.OneHeadReLU
public import Math.AttentionHead.MLPResidual
import all Math.AttentionHead.OneHeadProduct
import all Math.AttentionHead.OneHeadCubic
import all Math.AttentionHead.OneHeadTrilinear

/-! The smooth positionwise function on the full decoder state. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

variable {n : ℕ} {c : ℝ}

def mlp (c : ℝ) (x : State n) : State n :=
  c • writeAnswer (normalized (project x))

theorem mlp_zero (c : ℝ) : mlp (n := n) c 0 = 0 := by
  simp [mlp, normalized, cubic]

theorem mlp_smooth (c : ℝ) (m : WithTop ℕ∞) :
    ContDiff ℝ m (mlp (n := n) c) :=
  (contDiff_const : ContDiff ℝ m (fun _ : State n => c)).smul
    (writeAnswer.contDiff.comp ((normalized_smooth m).comp project.contDiff))

private theorem lift_deriv (g : Input n → Vec n) (dg : Differentiable ℝ g)
    (c : ℝ) (x h : State n) :
    fderiv ℝ (fun y => c • writeAnswer (g (project y))) x h =
      c • writeAnswer (fderiv ℝ g (project x) (project h)) := by
  have d := (dg (project x)).hasFDerivAt.comp x project.hasFDerivAt
  have dd := (writeAnswer.hasFDerivAt.comp x d).const_smul c
  exact congrArg (fun L : State n →L[ℝ] State n => L h) dd.fderiv

theorem mlp_deriv (c : ℝ) (x h : State n) :
    fderiv ℝ (mlp c) x h = c • writeAnswer
      (fderiv ℝ normalized (project x) (project h)) :=
  lift_deriv normalized ((normalized_smooth 1).differentiable (by norm_num)) c x h

theorem mlp_deriv_le (hc : 0 ≤ c) (x : State n) : ‖fderiv ℝ (mlp c) x‖ ≤ 5 * c := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro h
  rw [mlp_deriv, norm_smul, write_norm, Real.norm_of_nonneg hc]
  calc
    _ ≤ c * (5 * ‖h‖) := mul_le_mul_of_nonneg_left
      (((fderiv ℝ normalized (project x)).le_opNorm _).trans
        (mul_le_mul (normalized_deriv_le _) (project_le h) (norm_nonneg _) (by norm_num))) hc
    _ = _ := by ring

theorem mlp_second_le (hc : 0 ≤ c) (x h k : State n) :
    ‖fderiv ℝ (fun y => fderiv ℝ (mlp c) y h) x k‖ ≤ 14 * c * ‖h‖ * ‖k‖ := by
  simp only [mlp_deriv]
  rw [lift_deriv _ (eval_diff (normalized_smooth 2) (project h)), norm_smul,
    write_norm, Real.norm_of_nonneg hc]
  calc
    _ ≤ c * (14 * ‖h‖ * ‖k‖) := mul_le_mul_of_nonneg_left
      ((normalized_second_le _ _ _).trans (mul_le_mul
        (mul_le_mul_of_nonneg_left (project_le h) (by norm_num : (0 : ℝ) ≤ 14))
        (project_le k) (norm_nonneg _) (by positivity))) hc
    _ = _ := by ring

theorem mlp_hessian_le (hc : 0 ≤ c) (x : State n) :
    ‖fderiv ℝ (fderiv ℝ (mlp c)) x‖ ≤ 14 * c :=
  second_op_bound (mlp_smooth c 2) x (by positivity) (mlp_second_le hc x)

theorem residual_second_le (hc : 0 ≤ c) (x h k : State n) :
    ‖fderiv ℝ (fun z => fderiv ℝ (fun y => y + mlp c y) z h) x k‖ ≤
      14 * c * ‖h‖ * ‖k‖ := by
  have eq (z : State n) : fderiv ℝ (fun y => y + mlp c y) z h =
      h + fderiv ℝ (mlp c) z h := by
    have d := (hasFDerivAt_id (𝕜 := ℝ) z).add
      (((mlp_smooth c 1).differentiable (by norm_num) z).hasFDerivAt)
    exact congrArg (fun L : State n →L[ℝ] State n => L h) d.fderiv
  simp only [eq]
  have dh := (eval_diff (mlp_smooth c 2) h x).hasFDerivAt
  rw [(dh.const_add h).fderiv]
  exact mlp_second_le hc x h k

/-- On any prescribed ball the global bounds supply the original local interface. -/
def certified (n : ℕ) {c r : ℝ} (hc : 0 ≤ c) (hr : 0 ≤ r) :
    SmoothResidualMLP (State n) where
  f := mlp c
  radius := r
  lipschitz := 5 * c
  curvature := 14 * c
  radius_nonneg := hr
  lipschitz_nonneg := by positivity
  curvature_nonneg := by positivity
  map_zero := mlp_zero c
  smoothAt _ _ := (mlp_smooth c 2).contDiffAt
  deriv_bound x _ := mlp_deriv_le hc x
  second_deriv_action_bound x _ := residual_second_le hc x

theorem mlp_lipschitz (hc : 0 ≤ c) (x y : State n) :
    ‖mlp c x - mlp c y‖ ≤ 5 * c * ‖x - y‖ := by
  let D := certified n hc (show 0 ≤ max ‖x‖ ‖y‖ from
    (norm_nonneg x).trans (le_max_left _ _))
  exact D.map_lipschitz (x := x) (y := y) (le_max_left _ _) (le_max_right _ _)

end AttentionHead.OneHead.Smooth
