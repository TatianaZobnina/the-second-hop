module
import all Math.AttentionHead.OneHead
public import Math.AttentionHead.OneHeadLabels

/-! Appendix F. Derive the parallelogram and its edge lengths from the edited rows. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

variable {n : ℕ} {R γ M M' : ℝ}

def edits (p q : Fin n → Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun i => q i ≠ p i

def combine (p q r : Fin n → Fin n) (i : Fin n) : Fin n :=
  if q i = p i then r i else q i

theorem edge (hr : 0 ≤ R) (p q : Fin n → Fin n) (s : Fin n) :
    ‖X R q s - X R p s‖ = scale n R * Real.sqrt (2 * ((edits p q).card : ℝ)) := by
  let v := fun i => cell i (q i) - cell i (p i)
  have h : ‖∑ i, v i‖ ^ 2 = 2 * ((edits p q).card : ℝ) := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    calc
      _ = ∑ i, if q i ≠ p i then (2 : ℝ) else 0 := by
        apply Finset.sum_congr rfl
        intro i _
        rw [inner_sum, Finset.sum_eq_single i]
        · rw [real_inner_self_eq_norm_sq]
          by_cases hi : q i = p i
          · simp [v, hi]
          · rw [ite_eq_left hi, show ‖v i‖ = _ from cell_sub i hi, Real.sq_sqrt (by norm_num)]
        · intro j _ hj
          simp [v, inner_sub_left, inner_sub_right, cell, unitVec,
            EuclideanSpace.inner_single_left, EuclideanSpace.single, Ne.symm hj]
        · simp
      _ = _ := by rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_comm]; rfl
  rw [X_eq, X_eq, add_sub_add_left_eq_sub, ← smul_sub, ← Finset.sum_sub_distrib,
    norm_smul, Real.norm_of_nonneg (scale_nonneg n hr), ← h, Real.sqrt_sq (norm_nonneg _)]

theorem parallel (R : ℝ) (p q r : Fin n → Fin n) (s : Fin n)
    (hd : Disjoint (edits p q) (edits p r)) :
    X R (combine p q r) s - X R q s = X R r s - X R p s := by
  simp only [X_eq, add_sub_add_left_eq_sub, ← smul_sub, ← Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : q i = p i
  · simp [combine, hi]
  have hr : r i = p i := by
    by_contra h
    exact Finset.disjoint_left.mp hd (by simp [edits, hi] : i ∈ edits p q) (by simp [edits, h])
  simp [combine, hi, hr]

/-- Row counts are computed from the tables, with no geometric assumptions on the codes. -/
structure Rectangle (y : Label n) where
  p : Fin n → Fin n
  q : Fin n → Fin n
  r : Fin n → Fin n
  s : Fin n
  disjoint : Disjoint (edits p q) (edits p r)
  different : y p s ≠ y q s
  offDiag : y r s = y q s
  diag : y (combine p q r) s = y p s

variable {y : Label n}

def Rectangle.factor (A : Rectangle y) : ℝ :=
  Real.sqrt (((edits A.p A.q).card : ℝ) * (edits A.p A.r).card / 2)

private theorem coeff (k l : ℕ) (t c : ℝ) :
    Real.sqrt 2 * (c * (t * Real.sqrt (2 * (k : ℝ))) * (t * Real.sqrt (2 * (l : ℝ)))) =
      4 * (Real.sqrt ((k : ℝ) * l / 2) * c * t^2) := by
  have he : Real.sqrt 2 * Real.sqrt (2 * (k : ℝ)) * Real.sqrt (2 * (l : ℝ)) =
      4 * Real.sqrt ((k : ℝ) * l / 2) := by
    rw [← Real.sqrt_mul (by norm_num), ← Real.sqrt_mul (by positivity),
      show 2 * (2 * (k : ℝ)) * (2 * l) = 4^2 * ((k : ℝ) * l / 2) by ring,
      Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  linear_combination c * t^2 * he

theorem Rectangle.curvature (A : Rectangle y) (hr : 0 ≤ R)
    (D : SmoothResidualMLP (State n)) (hrad : 1 + R ≤ D.radius) (sol : Solves y R D.f γ) :
    γ ≤ A.factor * D.curvature * (scale n R)^2 := by
  let w := combine A.p A.q A.r
  let x := fun p => X R p A.s
  have rad (p) : ‖x p‖ ≤ D.radius := (row_bound hr p A.s (Fin.last n)).trans hrad
  have par : x w - x A.q = x A.r - x A.p := parallel R _ _ _ _ A.disjoint
  have bound := D.residual_mixedDiff_bound (x A.p) (x A.q) (x A.r) (x w)
    (fun _ hu _ hv => mlp_fourPoint_surface_radius_bound hu hv (rad _) (rad _) (rad _) (rad _))
  have zero : FourPoint.fourPointR (x A.p) (x A.q) (x A.r) (x w) = 0 := by
    unfold FourPoint.fourPointR FourPoint.upperIncrement
    rw [par]; abel
  rw [zero, norm_zero, mul_zero, zero_add, FourPoint.fourPointA, FourPoint.fourPointB,
    FourPoint.fourPointB', par, max_self] at bound
  dsimp only [x, w] at bound
  rw [edge hr A.p A.q, edge hr A.p A.r] at bound
  have h := (read_diff A.different _).trans (mul_le_mul_of_nonneg_left bound (Real.sqrt_nonneg _))
  rw [coeff] at h
  have m₀ := margin y sol A.p A.s _ _ rfl A.different
  have m₁ := margin y sol A.q A.s _ _ rfl A.different.symm
  have m₂ := margin y sol A.r A.s _ _ A.offDiag A.different.symm
  have m₃ := margin y sol _ A.s _ _ A.diag A.different
  simp only [FourPoint.mixedDiff, map_sub, map_add] at h m₀ m₁ m₂ m₃
  unfold factor
  linarith

theorem Rectangle.upper (A : Rectangle y) (hr : 0 ≤ R)
    (D : SmoothResidualMLP (State n)) (hrad : 1 + R ≤ D.radius)
    (hl : D.lipschitz ≤ M) (hc : D.curvature ≤ M') (sol : Solves y R D.f γ) :
    γ ≤ min (M * scale n R) (A.factor * M' * (scale n R)^2) := by
  have rad (p s) : ‖X R p s‖ ≤ D.radius := (row_bound hr p s (Fin.last n)).trans hrad
  refine le_min ?_ ((A.curvature hr D hrad sol).trans ?_)
  · exact (Labels.upper y ⟨_, _, _, A.different⟩ hr
      (fun p q s => D.map_lipschitz (rad p s) (rad q s)) sol).trans
        (mul_le_mul_of_nonneg_right hl (scale_nonneg n hr))
  · exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hc (Real.sqrt_nonneg _))
      (sq_nonneg _)

def smoothMargins (y : Label n) (R M M' : ℝ) : Set ℝ :=
  {g | ∃ D : SmoothResidualMLP (State n), 1 + R ≤ D.radius ∧
    D.lipschitz ≤ M ∧ D.curvature ≤ M' ∧ Solves y R D.f g}

theorem zero_mem (y : Label n) (hr : 0 ≤ R) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    0 ∈ smoothMargins y R M M' := by
  let D : SmoothResidualMLP (State n) :=
    { f := fun _ => 0
      radius := 1 + R
      lipschitz := 0
      curvature := 0
      radius_nonneg := by positivity
      lipschitz_nonneg := le_rfl
      curvature_nonneg := le_rfl
      map_zero := rfl
      smoothAt := fun _ _ => contDiffAt_const
      deriv_bound := by intros; simp
      second_deriv_action_bound := by intros; simp }
  refine ⟨D, le_rfl, hm, hc, ?_⟩
  intro p s j _
  change 0 ≤ read (y p s) (X R p s + 0) - read j (X R p s + 0)
  simp

theorem Rectangle.supremum_le (A : Rectangle y) (hr : 0 ≤ R) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    sSup (smoothMargins y R M M') ≤ min (M * scale n R) (A.factor * M' * (scale n R)^2) := by
  apply csSup_le ⟨_, zero_mem y hr hm hc⟩
  rintro g ⟨D,hd,hl,hk,sol⟩
  exact A.upper hr D hd hl hk sol

end AttentionHead.OneHead.Labels
