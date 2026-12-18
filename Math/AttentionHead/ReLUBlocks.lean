module
public import Math.AttentionHead.ReLUReadout

/-! Seven orthogonal blocks for the polynomial ReLU decoder. -/
public section
noncomputable section
namespace AttentionHead.PolyReLU

abbrev Idx (n : ℕ) := (Fin 5 × Fin n) ⊕ (Fin 2 × (Fin n × Fin n))
abbrev State (n : ℕ) := EuclideanSpace ℝ (Idx n)
abbrev Vec (n : ℕ) := EuclideanSpace ℝ (Fin n)
abbrev Mat (n : ℕ) := EuclideanSpace ℝ (Fin n × Fin n)
abbrev key : Fin 5 := 0
abbrev value : Fin 5 := 1
abbrev query : Fin 5 := 2
abbrev pointer : Fin 5 := 3
abbrev answer : Fin 5 := 4
variable {n : ℕ}

theorem dimension (n : ℕ) : Fintype.card (Idx n) = 5*n+2*n^2 := by
  simp [Idx]; ring

def get (b : Fin 5) : State n →L[ℝ] Vec n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := State n) (F' := Vec n)
    { toFun := fun x => WithLp.toLp 2 fun i => x (.inl (b,i))
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }

def grid (b : Fin 2) : State n →L[ℝ] Mat n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := State n) (F' := Mat n)
    { toFun := fun x => WithLp.toLp 2 fun i => x (.inr (b,i))
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }

def put (b : Fin 5) : Vec n →L[ℝ] State n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Vec n) (F' := State n)
    { toFun := fun x => WithLp.toLp 2 (Sum.elim (fun p => if p.1 = b then x p.2 else 0)
        (fun _ => 0))
      map_add' := by
        intro x y; ext j; cases j <;> simp
        split <;> simp
      map_smul' := by intro a x; ext j; cases j <;> simp }

def store (b : Fin 2) : Mat n →L[ℝ] State n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := Mat n) (F' := State n)
    { toFun := fun x => WithLp.toLp 2 (Sum.elim (fun _ => 0)
        (fun p => if p.1 = b then x p.2 else 0))
      map_add' := by
        intro x y; ext j; cases j <;> simp
        split <;> simp
      map_smul' := by intro a x; ext j; cases j <;> simp }

@[simp] theorem get_put (b c : Fin 5) (x : Vec n) :
    get b (put c x) = if b = c then x else 0 := by
  ext i
  change (if b = c then x i else 0) = _
  split <;> rfl

@[simp] theorem grid_store (b c : Fin 2) (x : Mat n) :
    grid b (store c x) = if b = c then x else 0 := by
  ext i
  change (if b = c then x i else 0) = _
  split <;> rfl

@[simp] theorem get_store (b : Fin 5) (c : Fin 2) (x : Mat n) :
    get b (store c x) = 0 := by ext; rfl
@[simp] theorem grid_put (b : Fin 2) (c : Fin 5) (x : Vec n) :
    grid b (put c x) = 0 := by ext; rfl

theorem blocks (x : State n) :
    ‖x‖^2 = (∑ b, ‖get b x‖^2) + ∑ b, ‖grid b x‖^2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type,
    Fintype.sum_prod_type]
  simp only [EuclideanSpace.norm_sq_eq]
  rfl

theorem get_le (b : Fin 5) (x : State n) : ‖get b x‖ ≤ ‖x‖ := by
  have h : ‖get b x‖^2 ≤ ‖x‖^2 := by
    rw [blocks]
    exact (Finset.single_le_sum (f := fun c => ‖get c x‖^2) (fun _ _ => sq_nonneg _)
      (Finset.mem_univ b)).trans (le_add_of_nonneg_right (by positivity))
  nlinarith [norm_nonneg x]

theorem grid_le (b : Fin 2) (x : State n) : ‖grid b x‖ ≤ ‖x‖ := by
  have h : ‖grid b x‖^2 ≤ ‖x‖^2 := by
    rw [blocks]
    exact (Finset.single_le_sum (f := fun c => ‖grid c x‖^2) (fun _ _ => sq_nonneg _)
      (Finset.mem_univ b)).trans (le_add_of_nonneg_left (by positivity))
  nlinarith [norm_nonneg x]

@[simp] theorem put_norm (b : Fin 5) (x : Vec n) : ‖put b x‖ = ‖x‖ := by
  have h : ‖put b x‖^2 = ‖x‖^2 := by
    rw [blocks, Finset.sum_eq_single b]
    · simp
    · intro c _ h; simp [h]
    · simp
  nlinarith [norm_nonneg x, norm_nonneg (put b x)]

@[simp] theorem store_norm (b : Fin 2) (x : Mat n) : ‖store b x‖ = ‖x‖ := by
  have h : ‖store b x‖^2 = ‖x‖^2 := by
    rw [blocks]
    simp only [get_store, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
      zero_pow, Finset.sum_const_zero, zero_add]
    rw [Finset.sum_eq_single b]
    · simp
    · intro c _ h; simp [h]
    · simp
  nlinarith [norm_nonneg x, norm_nonneg (store b x)]

def e {I : Type} [Fintype I] [DecidableEq I] (i : I) : EuclideanSpace ℝ I :=
  EuclideanSpace.single i 1

@[simp] theorem e_norm {I : Type} [Fintype I] [DecidableEq I] (i : I) : ‖e i‖ = 1 := by
  simp [e, EuclideanSpace.single, PiLp.norm_single]

def scale : ℝ := 1 / Real.sqrt 3
theorem scale_pos : 0 < scale := by unfold scale; positivity

def embed : PCToken n → State n
  | .pair j k => scale • (put key (e j) + put value (e k) + store 0 (e (j,k)))
  | .start s => put query (e s)

theorem embed_norm (t : PCToken n) : ‖embed t‖ = 1 := by
  cases t with
  | start s => simp [embed]
  | pair j k =>
    have h : ‖embed (.pair j k)‖^2 = 1 := by
      rw [blocks]
      norm_num [Fin.sum_univ_succ, embed, norm_smul, key, value, scale, div_pow]
    nlinarith [norm_nonneg (embed (.pair j k))]

end AttentionHead.PolyReLU
