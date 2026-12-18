module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.OneHeadLabelRectangle
public import Math.AttentionHead.OneHeadLabelRectangle
public import Math.AttentionHead.OneHeadTrilinear
public import Math.AttentionHead.OneHeadReLU

/-! A fixed row can be read with zero curvature, on the very same codes. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

open Smooth
variable {n : ℕ} {R M M' : ℝ}

def fixedRow (i : Fin n) : Label n := fun p _ => p i

def rowMap (i : Fin n) (M : ℝ) : State n →L[ℝ] State n :=
  M • writeAnswer.comp ((action.flip (EuclideanSpace.single i 1)).comp project)

theorem rowMap_bound (i : Fin n) (hm : 0 ≤ M) : ‖rowMap i M‖ ≤ M := by
  apply ContinuousLinearMap.opNorm_le_bound _ hm
  intro x
  change ‖M • writeAnswer (action (project x) (EuclideanSpace.single i 1))‖ ≤ _
  rw [norm_smul, Real.norm_of_nonneg hm, write_norm]
  apply mul_le_mul_of_nonneg_left _ hm
  apply (action_le _ _).trans
  simpa using project_le x

theorem rowMap_solves (i : Fin n) (R M : ℝ) :
    Solves (fixedRow i) R (rowMap i M) (M * scale n R) := by
  intro p s j hj
  change j ≠ p i at hj
  have score (k : Fin n) :
      read k (OneLayer.finalState (layer n R) (rowMap i M) embed p s) =
        if k = p i then M * scale n R else 0 := by
    change read k (X R p s + M • writeAnswer
      (action (project (X R p s)) (EuclideanSpace.single i 1))) = _
    rw [map_add, read_X, zero_add, map_smul, read_write, action_apply]
    simp [project_table, EuclideanSpace.single, mul_ite]
  rw [score, score, ite_eq_right hj, ite_eq_left (show fixedRow i p s = p i from rfl), sub_zero]

theorem fixedRow_maximum (i : Fin n) (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M)
    (hc : 0 ≤ M') :
    IsGreatest (smoothMargins (fixedRow i) R M M') (M * scale n R) := by
  let L := rowMap i M
  let D : SmoothResidualMLP (State n) :=
    { f := L
      radius := 1 + R
      lipschitz := M
      curvature := 0
      radius_nonneg := by positivity
      lipschitz_nonneg := hm
      curvature_nonneg := le_rfl
      map_zero := L.map_zero
      smoothAt := fun _ _ => L.contDiff.contDiffAt
      deriv_bound := by intro x _; rw [L.hasFDerivAt.fderiv]; exact rowMap_bound i hm
      second_deriv_action_bound := by
        intro x _ a b
        have h (z : State n) : fderiv ℝ (fun y => y + L y) z =
            ContinuousLinearMap.id ℝ (State n) + L :=
          ((hasFDerivAt_id z).add L.hasFDerivAt).fderiv
        simp_rw [h]
        simp }
  refine ⟨⟨D, le_rfl, le_rfl, hc, rowMap_solves i R M⟩, ?_⟩
  rintro g ⟨B,hb,hl,_,sol⟩
  have dep : Depends (fixedRow i) :=
    ⟨fun _ => ⟨0, by omega⟩, fun _ => ⟨1, by omega⟩, i, by simp [fixedRow]⟩
  have rad (p s) : ‖X R p s‖ ≤ B.radius := (row_bound hr p s (Fin.last n)).trans hb
  exact (upper _ dep hr (fun p q s => B.map_lipschitz (rad p s) (rad q s)) sol).trans
    (mul_le_mul_of_nonneg_right hl (scale_nonneg n hr))

end AttentionHead.OneHead.Labels
