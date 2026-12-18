/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.GradientHessian
public import Math.FourPoint

/-!
# Four-point identity for one attention head

Apply the paper's four-point identity to the state-to-output map of a head.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The output at position `j` viewed as a function of the full state table;
the query is the state at `j`. -/
def head_state_output (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (x : ι → E) : E :=
  output B V (x j) x

omit [CompleteSpace E] [Nonempty ι] in
/-- Expose the query/key decomposition of the state-to-output map. -/
@[simp]
theorem head_state_output_eq_output (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (x : ι → E) :
    head_state_output B V j x = output B V (x j) x := by
  unfold head_state_output
  rfl

omit [CompleteSpace E] in
/-- Each softmax weight is smooth in the full state table. -/
theorem head_state_weight_contDiff
    (B : BilinearLogit (E := E)) (j k : ι) :
    ContDiff ℝ ⊤ (fun x : ι → E => weight B (x j) x k) := by
  have hnum : ContDiff ℝ ⊤ (fun x : ι → E => Real.exp ((B (x j)) (x k))) := by
    fun_prop
  have hden : ContDiff ℝ ⊤ (fun x : ι → E => partition B (x j) x) := by
    unfold partition
    fun_prop
  change ContDiff ℝ ⊤ (fun x : ι → E =>
    Real.exp ((B (x j)) (x k)) / partition B (x j) x)
  exact hnum.div hden (fun x => ne_of_gt (partition_pos B (x j) x))

omit [CompleteSpace E] in
/-- A softmax head is globally smooth in the full table of states. -/
theorem head_state_output_contDiff
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι) :
    ContDiff ℝ ⊤ (head_state_output B V j) := by
  unfold head_state_output output
  have hw : ∀ k : ι,
      ContDiff ℝ ⊤ (fun x : ι → E => weight B (x j) x k) :=
    fun k => head_state_weight_contDiff B j k
  fun_prop

omit [CompleteSpace E] in
/-- The first Fréchet derivative of the state-to-output map agrees with the
complete gradient action, including the shared query/key state at `j`. -/
theorem head_state_output_fderiv_apply_eq_gradient_action
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a : ι → E) [DecidableEq ι] (j : ι) :
    fderiv ℝ (head_state_output B V j) x a =
      head_gradient_action B V x a j := by
  have hline : HasDerivAt (fun t : ℝ => x + t • a) a 0 := by
    have hconst : HasDerivAt (fun _ : ℝ => x) (0 : ι → E) 0 := by
      simpa using (hasDerivAt_const (c := x) (x := (0 : ℝ)))
    have hsmul : HasDerivAt (fun t : ℝ => t • a) a 0 := by
      simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const a
    convert hconst.add hsmul using 1; ext t; simp
  have hG : DifferentiableAt ℝ (head_state_output B V j) x :=
    ((head_state_output_contDiff B V j).contDiffAt (x := x)).differentiableAt
      (by simp)
  have hcomp := hG.hasFDerivAt.comp_hasDerivAt_of_eq 0 hline (by simp)
  have hpath : (fun t : ℝ => head_state_output B V j (x + t • a)) =
      fun t => output B V (x j + t • a j) (fun k => x k + t • a k) := by
    funext t
    rfl
  calc
    fderiv ℝ (head_state_output B V j) x a =
        deriv (fun t : ℝ => head_state_output B V j (x + t • a)) 0 :=
      hcomp.deriv.symm
    _ = deriv (fun t : ℝ => output B V (x j + t • a j)
        (fun k => x k + t • a k)) 0 :=
      congrArg (fun f : ℝ → E => deriv f 0) hpath
    _ = head_gradient_action B V x a j :=
      (head_gradient_action_eq_simultaneous_deriv B V x a j).symm

omit [CompleteSpace E] in
/-- The derivative of the first Fréchet derivative, applied to two table
directions, is the full Hessian action with blocks D3--D6. -/
theorem head_state_output_hessian_integrand_eq_hessian_action
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    fderiv ℝ (fun z => fderiv ℝ (head_state_output B V j) z a) x b =
      head_hessian_action B V x a b j := by
  let G := head_state_output B V j
  let H := fun z => fderiv ℝ G z a
  have hG2 : ContDiff ℝ 2 G :=
    (head_state_output_contDiff B V j).of_le (by norm_num)
  have hFderiv : ContDiff ℝ 1 (fun z => fderiv ℝ G z) :=
    hG2.fderiv_right (by norm_num)
  have hH : ContDiff ℝ 1 H := by
    dsimp [H]
    exact hFderiv.clm_apply contDiff_const
  have hHdiff : DifferentiableAt ℝ H x := hH.contDiffAt.differentiableAt (by norm_num)
  have hline : HasDerivAt (fun u : ℝ => x + u • b) b 0 := by
    have hconst : HasDerivAt (fun _ : ℝ => x) (0 : ι → E) 0 := by
      simpa using (hasDerivAt_const (c := x) (x := (0 : ℝ)))
    have hsmul : HasDerivAt (fun u : ℝ => u • b) b 0 := by
      simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const b
    convert hconst.add hsmul using 1; ext u; simp
  have hcomp := hHdiff.hasFDerivAt.comp_hasDerivAt_of_eq 0 hline (by simp)
  have hpointwise : (fun u : ℝ => H (x + u • b)) =
      fun u => head_gradient_action B V (fun k => x k + u • b k) a j := by
    funext u
    convert (head_state_output_fderiv_apply_eq_gradient_action B V
      (fun k => x k + u • b k) a j) using 1
  calc
    fderiv ℝ H x b = deriv (fun u : ℝ => H (x + u • b)) 0 := hcomp.deriv.symm
    _ = deriv (fun u : ℝ => head_gradient_action B V
        (fun k => x k + u • b k) a j) 0 :=
      congrArg (fun f : ℝ → E => deriv f 0) hpointwise
    _ = head_hessian_action B V x a b j :=
      head_gradient_action_deriv_eq_hessian_action B V x a b j

omit [Nonempty ι] in
/-- The four-point integral identity specialized to the state-to-output map
of one attention head. The regularity assumption is local to the interpolation
surface, exactly as in the general four-point theorem. -/
theorem head_state_output_fourPoint_identity
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (x00 x10 x01 x11 : ι → E)
    (hG : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 (head_state_output B V j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t)) :
    FourPoint.mixedDiff (head_state_output B V j) x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ (head_state_output B V j)
          (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11)) +
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (head_state_output B V j) z)
            (FourPoint.fourPointA x00 x10))
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11)) := by
  exact FourPoint.fourPoint_identity_paper_notation
    x00 x10 x01 x11 hG

/-- The four-point identity for one attention head, with smoothness discharged
from the explicit softmax formula. -/
theorem head_state_output_fourPoint_identity_smooth
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (x00 x10 x01 x11 : ι → E) :
    FourPoint.mixedDiff (head_state_output B V j) x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ (head_state_output B V j)
          (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11)) +
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (head_state_output B V j) z)
            (FourPoint.fourPointA x00 x10))
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11)) := by
  apply head_state_output_fourPoint_identity
  intro u hu t ht
  exact ((head_state_output_contDiff B V j).contDiffAt).of_le (by simp)

end AttentionHead

end
