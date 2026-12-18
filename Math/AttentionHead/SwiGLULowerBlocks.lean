module

import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.SwiGLU
public import Math.AttentionHead.PointerChasing
public import Math.AttentionHead.SwiGLU

/-! # Five Euclidean blocks for the two-hop SwiGLU decoder (Appendix D) -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

abbrev Vec (n : ℕ) := EuclideanSpace ℝ (Fin n)
abbrev State (n : ℕ) := Vec (5 * n)

abbrev key : Fin 5 := 0
abbrev value : Fin 5 := 1
abbrev query : Fin 5 := 2
abbrev pointer : Fin 5 := 3
abbrev answer : Fin 5 := 4

variable {n : ℕ}

/-- The flat coordinates match the dimension required by finite SwiGLU layers. -/
def project (b : Fin 5) : State n →L[ℝ] Vec n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := State n) (F' := Vec n)
    { toFun := fun x => WithLp.toLp 2 fun i => x (finProdFinEquiv (b, i))
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }

/-- Write one block, padding all remaining coordinates with zeros. -/
def inject (b : Fin 5) : Vec n →L[ℝ] State n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Vec n) (F' := State n)
    { toFun := fun x => WithLp.toLp 2 fun j =>
        let p : Fin 5 × Fin n := finProdFinEquiv.symm j
        if p.1 = b then x p.2 else 0
      map_add' := by
        intro x y
        ext j
        simp; split <;> simp
      map_smul' := by
        intro a x
        ext j
        simp }

theorem project_inject (b c : Fin 5) (x : Vec n) :
    project b (inject c x) = if b = c then x else 0 := by
  ext i
  change (if (finProdFinEquiv.symm (finProdFinEquiv (b, i))).1 = c then
    x (finProdFinEquiv.symm (finProdFinEquiv (b, i))).2 else 0) = _
  rw [Equiv.symm_apply_apply]
  by_cases h : b = c <;> simp [h]

theorem norm_sq_blocks (x : State n) :
    ‖x‖ ^ 2 = ∑ b : Fin 5, ‖project b x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, ← Equiv.sum_comp
    (finProdFinEquiv : Fin 5 × Fin n ≃ Fin (5 * n)), Fintype.sum_prod_type]
  simp only [EuclideanSpace.norm_sq_eq]
  rfl

theorem norm_project_le (b : Fin 5) (x : State n) : ‖project b x‖ ≤ ‖x‖ := by
  have h : ‖project b x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    rw [norm_sq_blocks x]
    exact Finset.single_le_sum (f := fun c => ‖project c x‖ ^ 2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ b)
  nlinarith [norm_nonneg x]

@[simp] theorem norm_inject (b : Fin 5) (x : Vec n) : ‖inject b x‖ = ‖x‖ := by
  have h : ‖inject b x‖ ^ 2 = ‖x‖ ^ 2 := by
    rw [norm_sq_blocks]
    rw [Finset.sum_eq_single b]
    · simp [project_inject]
    · intro c _ h; simp [project_inject, h]
    · simp
  nlinarith [norm_nonneg x, norm_nonneg (inject b x)]

theorem project_bound (b : Fin 5) : ‖project (n := n) b‖ ≤ 1 :=
  ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun x => by
    simpa using norm_project_le b x

theorem inject_bound (b : Fin 5) : ‖inject (n := n) b‖ ≤ 1 :=
  ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun x => by simp

def basis (i : Fin n) : Vec n := EuclideanSpace.single i 1

@[simp] theorem norm_basis (i : Fin n) : ‖basis i‖ = 1 := by
  simp [basis, EuclideanSpace.single, PiLp.norm_single]

theorem inject_norm (hn : 0 < n) (b : Fin 5) : ‖inject (n := n) b‖ = 1 := by
  apply le_antisymm (inject_bound b)
  simpa using (inject b).le_opNorm (basis ⟨0, hn⟩)

theorem project_norm (hn : 0 < n) (b : Fin 5) : ‖project (n := n) b‖ = 1 := by
  apply le_antisymm (project_bound b)
  simpa [project_inject] using (project b).le_opNorm (inject b (basis ⟨0, hn⟩))

/-- The actual weight product determines the radius recursion. -/
theorem weight_product (hn : 0 < n) (dst : Fin 5) :
    ‖(1/5 : ℝ) • project (n := n) dst‖ * ‖(1/5 : ℝ) • inject (n := n) dst‖ *
      ‖(1/5 : ℝ) • project (n := n) dst‖ = 1/125 := by
  norm_num [norm_smul, project_norm hn, inject_norm hn]

def embed : PCToken n → State n
  | .pair j k => (1/2 : ℝ) • (inject key (basis j) + inject value (basis k))
  | .start s => inject query (basis s)

theorem embed_pair_sq (j k : Fin n) : ‖embed (.pair j k)‖ ^ 2 = 1/2 := by
  rw [norm_sq_blocks]
  norm_num [Fin.sum_univ_succ, embed, project_inject, norm_smul, key, value]

theorem embed_bound (t : PCToken n) : ‖embed t‖ ≤ 1 := by
  cases t with
  | pair j k => nlinarith [embed_pair_sq j k]
  | start s => simp [embed]

/-- Initial contents, including the zero key and value in the final row. -/
theorem input_blocks (π : Fin n → Fin n) (s : Fin n) :
    let x := pcInputState embed π s
    (∀ j : Fin n, project key (x j.castSucc) = (1/2 : ℝ) • basis j ∧
      project value (x j.castSucc) = (1/2 : ℝ) • basis (π j)) ∧
    (∀ b, project b (x (Fin.last n)) = if b = query then basis s else 0) := by
  simp [embed, project_inject, key, value]

/-- Both heads copy the value block, with signed coefficients. -/
def heads (dst : Fin 5) (B : BilinearLogit (E := State n)) (c : ℝ) :
    CausalMaskedLayerConfig (State n) (n + 1) (Fin 2) where
  heads := Finset.univ
  logits h := if h = 0 then B else 0
  values h := (if h = 0 then (1/4 : ℝ) else -c/4) •
    ((inject dst).comp (project value))

/-- The gate and linear branch read the same destination block. -/
def layer (dst : Fin 5) (B : BilinearLogit (E := State n)) (c r : ℝ) (hr : 0 ≤ r) :
    CausalSmoothMLPLayer (State n) (n + 1) (Fin 2) where
  attention := heads dst B c
  mlp := swigluSmoothResidualMLP ((1/5 : ℝ) • project dst)
    ((1/5 : ℝ) • inject dst) ((1/5 : ℝ) • project dst) r hr

/-- No cancellation is assumed on short prefixes. -/
theorem layer_preserves {b dst : Fin 5} (h : b ≠ dst)
    (B : BilinearLogit (E := State n)) (c r : ℝ) (hr : 0 ≤ r)
    (x : Fin (n + 1) → State n) (j : Fin (n + 1)) :
    project b (causalSmoothMLPLayerMap (layer dst B c r hr) x j) = project b (x j) := by
  simp [-ite_smul, causalSmoothMLPLayerMap, layer, swigluSmoothResidualMLP, swiglu,
    causalMaskedLayerMap, maskedHeadStateOutput, heads, map_sum, project_inject, h]

/-- The nonuniform head compares the source with the key. -/
def score (src : Fin 5) : BilinearLogit (E := State n) :=
  (1/20 : ℝ) • (innerSL ℝ (E := Vec n)).bilinearComp (project src) (project key)

theorem score_apply (src : Fin 5) (x y : State n) :
    score src x y = (1/20 : ℝ) * inner ℝ (project src x) (project key y) := by
  simp [score, innerSL_apply_apply]

theorem score_bound (src : Fin 5) : ‖score (n := n) src‖ ≤ 1/20 := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
  intro x
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro y
  rw [score_apply, norm_mul, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1/20),
    mul_assoc]
  exact mul_le_mul_of_nonneg_left ((norm_inner_le_norm _ _).trans
    (mul_le_mul (norm_project_le _ _) (norm_project_le _ _) (norm_nonneg _)
      (norm_nonneg _))) (by norm_num)

theorem value_bound (dst : Fin 5) (B : BilinearLogit (E := State n))
    {c : ℝ} (hc : 0 ≤ c) (hc' : c ≤ 1) (i : Fin 2) :
    ‖(heads dst B c).values i‖ ≤ 1/4 := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
  intro x
  change ‖((if i = 0 then (1/4 : ℝ) else -c/4) •
    ((inject dst).comp (project value))) x‖ ≤ _
  rw [smul_apply, norm_smul, ContinuousLinearMap.comp_apply,
    norm_inject, Real.norm_eq_abs]
  apply mul_le_mul _ (norm_project_le _ _) (norm_nonneg _) (by norm_num)
  split <;> rw [abs_le] <;> constructor <;> linarith

/-- Two concrete layers, with the two compensation coefficients left as parameters. -/
def run (c₁ c₂ : ℝ) (x : Fin (n + 1) → State n) : Fin (n + 1) → State n :=
  causalSmoothMLPLayerMap (layer answer (score pointer) c₂ (3/2 * 1.5378) (by norm_num))
    (causalSmoothMLPLayerMap (layer pointer (score query) c₁ (3/2) (by norm_num)) x)

/-- In particular, both layers preserve every key and value, including the query row. -/
theorem run_preserves (c₁ c₂ : ℝ) (x : Fin (n + 1) → State n) (j : Fin (n + 1))
    (b : Fin 5) (hb : b = key ∨ b = value ∨ b = query) :
    project b (run c₁ c₂ x j) = project b (x j) := by
  have ha : b ≠ answer := by rcases hb with rfl | rfl | rfl <;> decide
  have hp : b ≠ pointer := by rcases hb with rfl | rfl | rfl <;> decide
  rw [run, layer_preserves ha, layer_preserves hp]

end AttentionHead.SwiGLULower
