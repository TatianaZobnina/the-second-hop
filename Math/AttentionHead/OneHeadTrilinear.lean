module
import all Math.AttentionHead.OneHead
public import Math.AttentionHead.OneHead

/-! The projected input has precisely the query and table coordinates.
The table acts by its transpose, including for non-injective pointers. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Smooth

abbrev Input (n : ℕ) := EuclideanSpace ℝ (Fin n ⊕ (Fin n × Fin n))
abbrev Vec (n : ℕ) := EuclideanSpace ℝ (Fin n)
variable {n : ℕ}

def project : State n →L[ℝ] Input n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := State n) (F' := Input n)
    { toFun := fun x => WithLp.toLp 2 (Sum.elim (fun i => x (.inl (.inl i)))
        (fun p => x (.inr p)))
      map_add' := by intro x y; ext i; cases i <;> rfl
      map_smul' := by intro a x; ext i; cases i <;> rfl }

def queryPart : Input n →L[ℝ] Vec n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Input n) (F' := Vec n)
    { toFun := fun x => WithLp.toLp 2 (fun i => x (.inl i))
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }

theorem project_le (x : State n) : ‖project x‖ ≤ ‖x‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, Fintype.sum_sum_type,
    Fintype.sum_sum_type, Fintype.sum_sum_type]
  apply Real.sqrt_le_sqrt
  exact add_le_add (le_add_of_nonneg_right (by positivity)) le_rfl

theorem query_le (x : Input n) : ‖queryPart x‖ ≤ ‖x‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, Fintype.sum_sum_type]
  exact Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))

def mulT (x : Input n) : Vec n →L[ℝ] Vec n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Vec n) (F' := Vec n)
    { toFun := fun v => WithLp.toLp 2 (fun j => ∑ i, x (.inr (i,j)) * v i)
      map_add' := by intro v w; ext j; simp [mul_add, Finset.sum_add_distrib]
      map_smul' := by intro a v; ext j; simp [Finset.mul_sum, mul_left_comm] }

theorem mulT_apply (x : Input n) (v : Vec n) (j : Fin n) :
    mulT x v j = ∑ i, x (.inr (i,j)) * v i := by simp [mulT]

def action : Input n →L[ℝ] Vec n →L[ℝ] Vec n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Input n) (F' := Vec n →L[ℝ] Vec n)
    { toFun := mulT
      map_add' := by intro x y; ext v j; simp [mulT_apply, add_mul, Finset.sum_add_distrib]
      map_smul' := by intro a x; ext v j; simp [mulT_apply, Finset.mul_sum, mul_assoc] }

theorem action_apply (x : Input n) (v : Vec n) (j : Fin n) :
    action x v j = ∑ i, x (.inr (i,j)) * v i := mulT_apply x v j

theorem action_le (x : Input n) (v : Vec n) : ‖action x v‖ ≤ ‖x‖ * ‖v‖ := by
  have sq : ‖action x v‖^2 ≤ (‖x‖ * ‖v‖)^2 := by
    rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq,
      EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type_right]
    simp only [Real.norm_eq_abs, sq_abs, action_apply]
    apply le_trans _ (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (by positivity))
      (by positivity))
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ =>
      Finset.sum_mul_sq_le_sq_mul_sq _ (fun i => x (.inr (i,j))) (fun i => v i)
  nlinarith [show 0 ≤ ‖x‖ * ‖v‖ by positivity]

open ContinuousLinearMap in
def tri : Input n →L[ℝ] Input n →L[ℝ] Input n →L[ℝ] Vec n :=
  (compL ℝ (Input n) (Vec n) (Vec n)).bilinearComp action
    (((compL ℝ (Input n) (Vec n) (Vec n)).flip queryPart).comp action)

theorem tri_apply (x y z : Input n) :
    tri x y z = action x (action y (queryPart z)) := by rfl

theorem tri_le (x y z : Input n) : ‖tri x y z‖ ≤ ‖x‖ * ‖y‖ * ‖z‖ := by
  rw [tri_apply, mul_assoc]
  exact (action_le _ _).trans (mul_le_mul_of_nonneg_left
    ((action_le _ _).trans (mul_le_mul_of_nonneg_left (query_le z) (norm_nonneg _)))
    (norm_nonneg _))

theorem tri_norm_le (n : ℕ) : ‖tri (n := n)‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [one_mul]
  apply ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _)
  intro y
  exact ContinuousLinearMap.opNorm_le_bound _ (by positivity) (tri_le x y)

/-- For nonempty index sets the bound is attained by two single-entry
tables and a query, all supported on the same index. -/
theorem tri_norm (n : ℕ) [NeZero n] : ‖tri (n := n)‖ = 1 := by
  let i : Fin n := 0
  let t : Input n := EuclideanSpace.single (.inr (i,i)) 1
  let q : Input n := EuclideanSpace.single (.inl i) 1
  let v : Vec n := EuclideanSpace.single i 1
  have ht : ‖t‖ = 1 := by simp [t, EuclideanSpace.single, PiLp.norm_single]
  have hq : ‖q‖ = 1 := by simp [q, EuclideanSpace.single, PiLp.norm_single]
  have hv : ‖v‖ = 1 := by simp [v, EuclideanSpace.single, PiLp.norm_single]
  have select : queryPart q = v := by
    ext j
    change q (.inl j) = v j
    simp [q, v, EuclideanSpace.single]
  have keep : action t v = v := by
    ext j
    rw [action_apply]
    simp [v, EuclideanSpace.single, mul_ite, t]
  apply le_antisymm (tri_norm_le n)
  have h₁ := tri.le_opNorm t
  have h₂ := (tri t).le_opNorm t
  have h₃ := (tri t t).le_opNorm q
  rw [ht, mul_one] at h₁ h₂
  rw [tri_apply, select, keep, keep, hv, hq, mul_one] at h₃
  exact h₃.trans (h₂.trans h₁)

def cubic (x : Input n) : Vec n := tri x x x

theorem cubic_coord (x : Input n) (j : Fin n) :
    cubic x j = ∑ i, x (.inr (i,j)) * ∑ k, x (.inr (k,i)) * x (.inl k) := by
  simp only [cubic, tri_apply, action_apply]
  rfl

theorem cubic_le (x : Input n) : ‖cubic x‖ ≤ ‖x‖^3 := by
  exact (tri_le x x x).trans_eq (by ring)

theorem project_query (R : ℝ) (π : Fin n → Fin n) (s k : Fin n) :
    project (X R π s) (.inl k) = if k = s then 1 else 0 := X_query R π s k

theorem project_table (R : ℝ) (π : Fin n → Fin n) (s i k : Fin n) :
    project (X R π s) (.inr (i,k)) = if k = π i then scale n R else 0 :=
  X_table R π s i k

theorem project_norm_sq (R : ℝ) (π : Fin n → Fin n) (s : Fin n) :
    ‖project (X R π s)‖^2 = 1 + n * (scale n R)^2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp [project_query, project_table, Real.norm_eq_abs, ite_pow]

theorem cubic_project (R : ℝ) (π : Fin n → Fin n) (s j : Fin n) :
    cubic (project (X R π s)) j = if j = π (π s) then (scale n R)^2 else 0 := by
  rw [cubic_coord]
  simp [project_query, project_table, mul_ite, ite_mul, sq]

end AttentionHead.OneHead.Smooth
