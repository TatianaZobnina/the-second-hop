module
import all Math.AttentionHead.OneHead
public import Math.AttentionHead.OneHead
public import Math.AttentionHead.MLPResidual

/-! Sharp Lipschitz upper bound and curvature bound with coefficient one.
The geometry is specific to the fixed uniform layer, embedding and readout. -/
public section
noncomputable section
namespace AttentionHead.OneHead

variable {n : ℕ} {R M γ : ℝ} {f : State n → State n}

private theorem pair_bound (sol : Solves R f γ)
    (p q : Fin n → Fin n) (s k : Fin n) (hy : p (p s) ≠ q (q k))
    (hf : ‖f (X R p s) - f (X R q k)‖ ≤ M * ‖X R p s - X R q k‖)
    (d : ℝ) (hd : ‖X R p s - X R q k‖ = d * Real.sqrt 2) : γ ≤ M * d := by
  have hp := margin sol p s _ _ rfl hy
  have hq := margin sol q k _ _ rfl hy.symm
  simp only [map_add, read_X, zero_add] at hp hq
  have h := (read_diff hy _).trans (mul_le_mul_of_nonneg_left hf (Real.sqrt_nonneg _))
  rw [map_sub, map_sub, hd, show Real.sqrt 2 * (M * (d * Real.sqrt 2)) =
    2 * (M * d) by
      calc
        _ = (Real.sqrt 2)^2 * (M * d) := by ring
        _ = _ := by rw [Real.sq_sqrt (by norm_num)]] at h
  linarith

theorem upper_on_codes (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M)
    (hf : ∀ p q s k, ‖f (X R p s) - f (X R q k)‖ ≤ M * ‖X R p s - X R q k‖)
    (sol : Solves R f γ) : γ ≤ M * min 1 (scale n R) := by
  let s : Fin n := ⟨0, by omega⟩
  let k : Fin n := ⟨1, by omega⟩
  have hsk : s ≠ k := by simp [s, k]
  rw [mul_min_of_nonneg _ _ hm]
  apply le_min
  · apply pair_bound sol id id s k hsk (hf _ _ _ _)
    rw [X_eq, X_eq, add_sub_add_right_eq_sub, one_mul]
    exact unit_sub (by simp [hsk])
  · let p := fun _ : Fin n => k
    apply pair_bound sol (Function.update p k s) p s s _ (hf _ _ _ _)
    · rw [update_X, norm_smul, Real.norm_of_nonneg (scale_nonneg n hr), cell_sub k hsk]
    · simp [p, hsk]

theorem lipschitz_upper (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M)
    (hf : ∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖)
    (sol : Solves R f γ) : γ ≤ M * min 1 (R / (n + 1 : ℝ)) :=
  upper_on_codes hn hr hm (fun _ _ _ _ => hf _ _) sol

/-- Swap the two targets while preserving the choice in the query row. -/
def flipRows (p : Fin n → Fin n) (a b : Fin n) :=
  Function.update (Function.update p a b) b a

theorem flip_diff (R : ℝ) (p : Fin n → Fin n) (s a b : Fin n)
    (hab : a ≠ b) (ha : p a = a) (hb : p b = b) :
    X R (flipRows p a b) s - X R p s =
      scale n R • ((cell a b - cell a a) + (cell b a - cell b b)) := by
  have h := update_X R (Function.update p a b) s b a
  rw [Function.update_of_ne hab.symm, hb] at h
  have g := update_X R p s a b
  rw [ha] at g
  unfold flipRows
  rw [smul_add, ← g, ← h]
  abel

private theorem rectangle (D : SmoothResidualMLP (State n)) (x y z w : State n)
    (hx : ‖x‖ ≤ D.radius) (hy : ‖y‖ ≤ D.radius)
    (hz : ‖z‖ ≤ D.radius) (hw : ‖w‖ ≤ D.radius)
    (par : w - y = z - x) (t : ℝ)
    (ha : ‖y - x‖ = t * Real.sqrt 2) (hb : ‖z - x‖ = t * 2)
    (a b : Fin n) (hab : a ≠ b)
    (m₀ : γ ≤ read a (x + D.f x) - read b (x + D.f x))
    (m₁ : γ ≤ read b (y + D.f y) - read a (y + D.f y))
    (m₂ : γ ≤ read b (z + D.f z) - read a (z + D.f z))
    (m₃ : γ ≤ read a (w + D.f w) - read b (w + D.f w)) :
    γ ≤ D.curvature * t^2 := by
  have bound := D.residual_mixedDiff_bound x y z w
    (fun _ hu _ hv => mlp_fourPoint_surface_radius_bound hu hv hx hy hz hw)
  have zero : FourPoint.fourPointR x y z w = 0 := by
    unfold FourPoint.fourPointR FourPoint.upperIncrement
    rw [par]; abel
  rw [zero, norm_zero, mul_zero, zero_add, FourPoint.fourPointA, FourPoint.fourPointB,
    FourPoint.fourPointB', par, max_self, ha, hb] at bound
  have h := (read_diff hab _).trans (mul_le_mul_of_nonneg_left bound (Real.sqrt_nonneg _))
  have coeff : Real.sqrt 2 * (D.curvature * (t * Real.sqrt 2) * (t * 2)) =
      4 * (D.curvature * t^2) := by
    calc
      _ = (Real.sqrt 2)^2 * (2 * D.curvature * t^2) := by ring
      _ = _ := by rw [Real.sq_sqrt (by norm_num)]; ring
  rw [coeff] at h
  simp only [FourPoint.mixedDiff, map_sub, map_add] at h m₀ m₁ m₂ m₃
  linarith

theorem curvature_upper (hn : 3 ≤ n) (hr : 0 ≤ R) (D : SmoothResidualMLP (State n))
    (hrad : 1 + R ≤ D.radius) (sol : Solves R D.f γ) :
    γ ≤ D.curvature * (R / (n + 1 : ℝ))^2 := by
  let s : Fin n := ⟨0, by omega⟩
  let a : Fin n := ⟨1, by omega⟩
  let b : Fin n := ⟨2, by omega⟩
  have sa : s ≠ a := by simp [s, a]
  have sb : s ≠ b := by simp [s, b]
  have ab : a ≠ b := by simp [a, b]
  let p := Function.update (id : Fin n → Fin n) s a
  let q := Function.update p s b
  have ps : p s = a := by simp [p]
  have pa : p a = a := by simp [p, sa.symm]
  have pb : p b = b := by simp [p, sb.symm]
  have qs : q s = b := by simp [q]
  have qa : q a = a := by simp [q, sa.symm, pa]
  have qb : q b = b := by simp [q, sb.symm, pb]
  have hp := flip_diff R p s a b ab pa pb
  have hq := flip_diff R q s a b ab qa qb
  have rad (π : Fin n → Fin n) : ‖X R π s‖ ≤ D.radius :=
    (row_bound hr π s (Fin.last n)).trans hrad
  refine rectangle D (X R p s) (X R q s) (X R (flipRows p a b) s)
    (X R (flipRows q a b) s) (rad _) (rad _) (rad _) (rad _) (hq.trans hp.symm)
    (scale n R) ?_ ?_ a b ab (margin sol p s a b ?_ ab) (margin sol q s b a ?_ ab.symm)
    (margin sol (flipRows p a b) s b a ?_ ab.symm) (margin sol (flipRows q a b) s a b ?_ ab)
  · unfold q
    rw [update_X, ps, norm_smul, Real.norm_of_nonneg (scale_nonneg n hr), cell_sub s ab.symm]
  · rw [hp, norm_smul, Real.norm_of_nonneg (scale_nonneg n hr), two_rows ab ab]
  · rw [ps, pa]
  · rw [qs, qb]
  · simp [flipRows, sa, sb, ps, ab]
  · simp [flipRows, sa, sb, qs]

/-- Joint finite-length bound using only the local regularity of the article. -/
theorem smooth_upper (hn : 3 ≤ n) (hr : 0 ≤ R) (D : SmoothResidualMLP (State n))
    (hrad : 1 + R ≤ D.radius) (sol : Solves R D.f γ) :
    γ ≤ min (D.lipschitz * min 1 (R / (n + 1 : ℝ)))
      (D.curvature * (R / (n + 1 : ℝ))^2) := by
  have rad (π : Fin n → Fin n) (s : Fin n) : ‖X R π s‖ ≤ D.radius :=
    (row_bound hr π s (Fin.last n)).trans hrad
  exact le_min (upper_on_codes (by omega) hr D.lipschitz_nonneg
    (fun p q s k => D.map_lipschitz (rad p s) (rad q k)) sol)
    (curvature_upper hn hr D hrad sol)

end AttentionHead.OneHead
