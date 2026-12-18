module
import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.ReLUUpper
public import Math.AttentionHead.ReLUUpper

/-! Common uniform head for the Lipschitz and smooth one-layer problems. -/
public section
noncomputable section
namespace AttentionHead.OneHead

abbrev Idx (n : ℕ) := (Fin n ⊕ Fin n) ⊕ (Fin n × Fin n)
abbrev State (n : ℕ) := EuclideanSpace ℝ (Idx n)
variable {n : ℕ} {R γ : ℝ}

theorem dimension (n : ℕ) : Fintype.card (Idx n) = n^2 + 2*n := by
  simp [Idx]; ring

def unitVec (i : Idx n) : State n := EuclideanSpace.single i 1
abbrev query (s : Fin n) := unitVec (.inl (.inl s))
abbrev cell (j k : Fin n) := unitVec (.inr (j,k))
abbrev ans (s : Fin n) : Idx n := .inl (.inr s)
def read (s : Fin n) : State n →L[ℝ] ℝ := EuclideanSpace.proj (ans s)

@[simp] theorem unit_norm (i : Idx n) : ‖unitVec i‖ = 1 := by
  simp [unitVec, EuclideanSpace.single, PiLp.norm_single]

theorem read_bound (s : Fin n) : ‖read s‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [one_mul]
  exact PiLp.norm_apply_le x (ans s)

def embed : PCToken n → State n
  | .start s => query s
  | .pair j k => cell j k

theorem embed_norm (t : PCToken n) : ‖embed t‖ = 1 := by
  cases t <;> simp [embed, query, cell]

def table : State n →L[ℝ] State n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := State n) (F' := State n)
    { toFun := fun x => WithLp.toLp 2 (Sum.elim (fun _ => 0) (fun p => x (.inr p)))
      map_add' := by intro x y; ext i; cases i <;> simp
      map_smul' := by intro a x; ext i; cases i <;> simp }

theorem table_le (x : State n) : ‖table x‖ ≤ ‖x‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  apply Real.sqrt_le_sqrt
  apply Finset.sum_le_sum
  intro i _
  cases i with
  | inl i => change ‖(0 : ℝ)‖^2 ≤ _; simp [sq_nonneg]
  | inr i => exact le_rfl

@[simp] theorem table_query (s : Fin n) : table (query s) = 0 := by
  ext i
  cases i with
  | inl i => rfl
  | inr i => change query s (.inr i) = 0; simp [query, unitVec, EuclideanSpace.single]

@[simp] theorem table_cell (j k : Fin n) : table (cell j k) = cell j k := by
  ext i
  cases i with
  | inl i => change 0 = cell j k (.inl i); simp [cell, unitVec, EuclideanSpace.single]
  | inr i => rfl

def layer (n : ℕ) (R : ℝ) : CausalMaskedLayerConfig (State n) (n + 1) Unit where
  heads := {()}
  logits _ := 0
  values _ := R • table

theorem budgets (n : ℕ) (hr : 0 ≤ R) :
    (layer n R).heads.card = 1 ∧ ∀ i, ‖(layer n R).logits i‖ = 0 ∧
      ‖(layer n R).values i‖ ≤ R := by
  refine ⟨by simp [layer], fun i => ⟨norm_zero, ?_⟩⟩
  apply ContinuousLinearMap.opNorm_le_bound _ hr
  intro x
  change ‖R • table x‖ ≤ _
  rw [norm_smul, Real.norm_of_nonneg hr]
  exact mul_le_mul_of_nonneg_left (table_le _) hr

def scale (n : ℕ) (R : ℝ) := R / (n + 1 : ℝ)
theorem scale_nonneg (n : ℕ) (hr : 0 ≤ R) : 0 ≤ scale n R := by
  unfold scale; positivity

def X (R : ℝ) (π : Fin n → Fin n) (s : Fin n) :=
  causalMaskedLayerMap (layer n R) (pcInputState embed π s) (Fin.last n)

theorem X_eq (R : ℝ) (π : Fin n → Fin n) (s : Fin n) :
    X R π s = query s + scale n R • ∑ j, cell j (π j) := by
  simp only [X, causalMaskedLayerMap, layer, Finset.sum_singleton, OneLayer.last_head,
    output, weight, partition]
  rw [Fin.sum_univ_castSucc]
  simp [embed, smul_smul, scale, Finset.smul_sum, div_eq_mul_inv, mul_comm]

theorem row_bound (hr : 0 ≤ R) (π : Fin n → Fin n) (s : Fin n) (i : Fin (n + 1)) :
    ‖causalMaskedLayerMap (layer n R) (pcInputState embed π s) i‖ ≤ 1 + R := by
  have h (k : Fin (n + 1)) : ‖pcInputState embed π s k‖ ≤ 1 := by
    cases k using Fin.lastCases <;> simp [embed_norm]
  simpa [(budgets n hr).1] using causalMaskedLayerMap_norm_le (layer n R)
    (pcInputState embed π s) R 1 hr zero_le_one (fun j _ => ((budgets n hr).2 j).2) h i

@[simp] theorem read_X (R : ℝ) (π : Fin n → Fin n) (s c : Fin n) :
    read c (X R π s) = 0 := by
  rw [X_eq, map_add, map_smul, map_sum]
  simp [read, ans, query, cell, unitVec, EuclideanSpace.single]

theorem X_query (R : ℝ) (π : Fin n → Fin n) (s i : Fin n) :
    X R π s (.inl (.inl i)) = if i = s then 1 else 0 := by
  change EuclideanSpace.proj (.inl (.inl i) : Idx n) (X R π s) = _
  rw [X_eq, map_add, map_smul, map_sum]
  simp [query, cell, unitVec, EuclideanSpace.single]

theorem X_table (R : ℝ) (π : Fin n → Fin n) (s i j : Fin n) :
    X R π s (.inr (i,j)) = if j = π i then scale n R else 0 := by
  change EuclideanSpace.proj (.inr (i,j) : Idx n) (X R π s) = _
  rw [X_eq, map_add, map_smul, map_sum, Finset.sum_eq_single i]
  · simp [query, cell, unitVec, EuclideanSpace.single, mul_ite]
  · intro k _ h
    simp [cell, unitVec, EuclideanSpace.single, h.symm]
  · simp

abbrev Solves (R : ℝ) (f : State n → State n) (γ : ℝ) :=
  OneLayer.Solves (layer n R) f embed read γ

theorem margin {f : State n → State n} (sol : Solves R f γ)
    (π : Fin n → Fin n) (s a b : Fin n) (hy : π (π s) = a) (hab : a ≠ b) :
    γ ≤ read a (X R π s + f (X R π s)) - read b (X R π s + f (X R π s)) := by
  subst a
  exact sol π s b hab.symm

theorem unit_sub {i j : Idx n} (h : i ≠ j) :
    ‖unitVec i - unitVec j‖ = Real.sqrt 2 := by
  symm
  rw [Real.sqrt_eq_iff_eq_sq (by norm_num) (norm_nonneg _), norm_sub_sq_real,
    unit_norm, unit_norm]
  norm_num [unitVec, EuclideanSpace.inner_single_left, EuclideanSpace.single, h]

theorem read_diff {a b : Fin n} (h : a ≠ b) (x : State n) :
    read a x - read b x ≤ Real.sqrt 2 * ‖x‖ := by
  have hh : ans a ≠ ans b := by simp [ans, h]
  have z := real_inner_le_norm (unitVec (ans a) - unitVec (ans b)) x
  rw [unit_sub hh, inner_sub_left] at z
  simpa [unitVec, EuclideanSpace.inner_single_left, read] using z

theorem update_X (R : ℝ) (π : Fin n → Fin n) (s i v : Fin n) :
    X R (Function.update π i v) s - X R π s =
      scale n R • (cell i v - cell i (π i)) := by
  rw [X_eq, X_eq, add_sub_add_left_eq_sub, ← smul_sub, ← Finset.sum_sub_distrib,
    Finset.sum_eq_single i]
  · simp
  · intro j _ hj
    simp [Function.update_of_ne hj]
  · simp

theorem cell_sub (i : Fin n) {a b : Fin n} (h : a ≠ b) :
    ‖cell i a - cell i b‖ = Real.sqrt 2 :=
  unit_sub (by simp [h])

theorem two_rows {i j a b : Fin n} (hij : i ≠ j) (hab : a ≠ b) :
    ‖(cell i b - cell i a) + (cell j a - cell j b)‖ = 2 := by
  have orth : inner ℝ (cell i b - cell i a) (cell j a - cell j b) = 0 := by
    simp [inner_sub_left, inner_sub_right, cell, unitVec,
      EuclideanSpace.inner_single_left, EuclideanSpace.single, hij]
  have sq := norm_add_sq_real (cell i b - cell i a) (cell j a - cell j b)
  rw [orth, cell_sub i hab.symm, cell_sub j hab, Real.sq_sqrt (by norm_num)] at sq
  nlinarith [norm_nonneg ((cell i b - cell i a) + (cell j a - cell j b))]

end AttentionHead.OneHead
