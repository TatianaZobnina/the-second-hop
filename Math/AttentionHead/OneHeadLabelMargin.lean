module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.OneHeadLabelRectangle
import all Math.AttentionHead.OneHeadLabelSum
public import Math.AttentionHead.OneHeadLabelRectangle
public import Math.AttentionHead.OneHeadLabelSum

/-! Appendix F. A common smooth positional map for every input of a fixed length.
Its exact gap supplies a lower bound for the class, including constant labelings. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

variable {n : ℕ} {R M M' : ℝ} (y : Label n)

/-- The identity summand of the residual block contributes no second derivative. -/
private theorem residual_bound {F : State n → State n} (hs : ContDiff ℝ 2 F)
    (x h k : State n) (hb : ‖fderiv ℝ (fderiv ℝ F) x‖ ≤ M') :
    ‖fderiv ℝ (fun z => fderiv ℝ (fun u => u + F u) z h) x k‖ ≤ M' * ‖h‖ * ‖k‖ := by
  have eq (z : State n) : fderiv ℝ (fun u => u + F u) z h = h + fderiv ℝ F z h := by
    have d := (hasFDerivAt_id (𝕜 := ℝ) z).add
      (((hs.differentiable (by norm_num)) z).hasFDerivAt)
    exact congrArg (fun L : State n →L[ℝ] State n => L h) d.fderiv
  simp only [eq]
  have dh := (Smooth.eval_diff hs h x).hasFDerivAt
  have hd : ContDiff ℝ 1 (fderiv ℝ F) := hs.fderiv_right (by norm_num)
  have df := (hd.differentiable (by norm_num) x).hasFDerivAt
  rw [(dh.const_add h).fderiv, (df.clm_apply (hasFDerivAt_const (𝕜 := ℝ) h x)).fderiv,
    mul_right_comm M']
  simpa [ContinuousLinearMap.flip_apply] using
    (fderiv ℝ (fderiv ℝ F) x k).le_of_opNorm_le
      ((fderiv ℝ (fderiv ℝ F) x).le_of_opNorm_le hb k) h

private theorem value_nonneg (ht : 0 < scale n R) : 0 ≤ R := by
  rw [scale, lt_div_iff₀ (by positivity), zero_mul] at ht
  exact ht.le

def decoder (ht : 0 < scale n R) (hu : scale n R ≤ 1) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    SmoothResidualMLP (State n) where
  f := interpolate y R (amplitude (scale n R) M M')
  radius := 1 + R
  lipschitz := M
  curvature := M'
  radius_nonneg := add_nonneg zero_le_one (value_nonneg ht)
  lipschitz_nonneg := hm
  curvature_nonneg := hc
  map_zero := interpolate_zero y ht hu _
  smoothAt _ _ := (interpolate_smooth y _ _).contDiffAt
  deriv_bound x _ := (interpolate_budgets y ht hu hm hc x).1
  second_deriv_action_bound x _ h k := residual_bound (interpolate_smooth y _ _) x h k
    (interpolate_budgets y ht hu hm hc x).2

theorem class_score (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (hm : 0 ≤ M) (hc : 0 ≤ M') (p : Fin n → Fin n) (s j : Fin n) :
    read j (OneLayer.finalState (layer n R) (decoder y ht hu hm hc).f embed p s) =
      if j = y p s then amplitude (scale n R) M M' else 0 := by
  let a := amplitude (scale n R) M M'
  have he : interpolate y R a (X R p s) = a • unitVec (ans (y p s)) :=
    interpolate_code y ht hu a (p,s)
  change read j (X R p s + interpolate y R a (X R p s)) = _
  rw [map_add, read_X, zero_add, he, map_smul]
  simp [read, unitVec, ans, EuclideanSpace.single, mul_ite, a]

theorem exact_gap (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (hm : 0 ≤ M) (hc : 0 ≤ M') (p : Fin n → Fin n) (s j : Fin n) (hj : j ≠ y p s) :
    let z := OneLayer.finalState (layer n R) (decoder y ht hu hm hc).f embed p s
    read (y p s) z - read j z = amplitude (scale n R) M M' := by
  dsimp only
  rw [class_score, class_score, ite_eq_left rfl, ite_eq_right hj, sub_zero]

theorem attained (ht : 0 < scale n R) (hu : scale n R ≤ 1) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    amplitude (scale n R) M M' ∈ smoothMargins y R M M' :=
  ⟨decoder y ht hu hm hc, le_rfl, le_rfl, le_rfl,
    fun p s j hj => (exact_gap y ht hu hm hc p s j hj).ge⟩

private theorem competitor (hn : 2 ≤ n) : ∃ s j : Fin n, j ≠ y id s := by
  let s : Fin n := ⟨0, by omega⟩
  let u : Fin n := ⟨1, by omega⟩
  by_cases h : s = y id s
  · exact ⟨s,u,by rw [← h]; simp [s,u]⟩
  exact ⟨s,s,h⟩

theorem smooth_witness (hn : 2 ≤ n) (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (hm : 0 < M) (hc : 0 < M') :
    let a := min (M * scale n R / 12) (M' * (scale n R)^2 / 120)
    ∃ D : SmoothResidualMLP (State n),
      D.f = interpolate y R a ∧ D.radius = 1 + R ∧ D.lipschitz = M ∧ D.curvature = M' ∧
      (layer n R).heads.card = 1 ∧
      (∀ i, ‖(layer n R).logits i‖ = 0 ∧ ‖(layer n R).values i‖ ≤ R) ∧
      (∀ u : PCToken n, ‖embed u‖ = 1) ∧ (∀ j : Fin n, ‖read j‖ ≤ 1) ∧
      (∀ p s j, read j (OneLayer.finalState (layer n R) D.f embed p s) =
        if j = y p s then a else 0) ∧
      0 < a ∧ IsGreatest {g : ℝ | Solves y R D.f g} a := by
  obtain ⟨s,j,hj⟩ := competitor y hn
  have hb := budgets n (value_nonneg ht)
  exact ⟨decoder y ht hu hm.le hc.le, rfl, rfl, rfl, rfl, hb.1, hb.2, embed_norm, read_bound,
    class_score y ht hu hm.le hc.le, by positivity,
    fun p k l hl => (exact_gap y ht hu hm.le hc.le p k l hl).ge,
    fun _ hg => (hg id s j hj).trans_eq (exact_gap y ht hu hm.le hc.le id s j hj)⟩

/-- A fixed comparison bounds the class even if no two inputs have different labels. -/
theorem smooth_bddAbove (hn : 2 ≤ n) (hr : 0 ≤ R) (M M' : ℝ) :
    BddAbove (smoothMargins y R M M') := by
  obtain ⟨s,j,hj⟩ := competitor y hn
  refine ⟨Real.sqrt 2 * (M * ‖X R id s‖), ?_⟩
  rintro g ⟨D,hd,hl,_,sol⟩
  have h := margin y sol id s _ _ rfl hj.symm
  simp only [map_add, read_X, zero_add] at h
  have hx : ‖X R id s‖ ≤ D.radius := (row_bound hr id s (Fin.last n)).trans hd
  have hz : ‖(0 : State n)‖ ≤ D.radius := by simpa using D.radius_nonneg
  have hf := D.map_lipschitz hx hz
  rw [D.map_zero, sub_zero, sub_zero] at hf
  exact (h.trans (read_diff hj.symm _)).trans (mul_le_mul_of_nonneg_left
    (hf.trans (mul_le_mul_of_nonneg_right hl (norm_nonneg _))) (Real.sqrt_nonneg _))

theorem smooth_lower (hn : 2 ≤ n) (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (hm : 0 ≤ M) (hc : 0 ≤ M') :
    min (M * scale n R / 12) (M' * (scale n R)^2 / 120) ≤ sSup (smoothMargins y R M M') :=
  le_csSup (smooth_bddAbove y hn (value_nonneg ht) M M') (attained y ht hu hm hc)

theorem Rectangle.smooth_bounds {label : Label n} (A : Rectangle label)
    (hn : 2 ≤ n) (ht : 0 < scale n R) (hu : scale n R ≤ 1) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    let t := scale n R
    let G := sSup (smoothMargins label R M M')
    min (M * t / 12) (M' * t^2 / 120) ≤ G ∧ G ≤ min (M * t) (A.factor * M' * t^2) :=
  ⟨smooth_lower label hn ht hu hm hc, A.supremum_le (value_nonneg ht) hm hc⟩

end AttentionHead.OneHead.Labels
