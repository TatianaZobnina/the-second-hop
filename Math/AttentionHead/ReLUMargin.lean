module
import all Math.AttentionHead.ReLUAttention
import all Math.AttentionHead.ReLUBlocks
import all Math.AttentionHead.ReLUReadout
import all Math.AttentionHead.ReLUCircuit
public import Math.AttentionHead.ReLUAttention
public import Math.AttentionHead.ReLUCircuit

/-! Proposition 3 with explicit synchronous ReLU size and depth. -/
public section
noncomputable section
namespace AttentionHead.PolyReLU
open PolyReadout
variable {n : ℕ} [NeZero n] {β R M : ℝ}

def mlp (M : ℝ) (x : State n) : State n :=
  put answer (PolyReadout.output M (get pointer x) (fun k c => grid 1 x (k,c)))

theorem mlp_net (M : ℝ) : Net (Net.depth n) (Net.units n) (mlp (n := n) M) :=
  (Net.readout (fun k => (Sum.inl (pointer,k) : Idx n))
    (fun k c => Sum.inr (1,(k,c))) M).post (put answer) (map_add _) (map_smul _)

theorem mlp_zero (M : ℝ) : mlp (n := n) M 0 = 0 := by
  unfold mlp
  rw [map_zero, map_zero]
  change put answer (PolyReadout.output M (fun _ : Fin n => 0) (fun _ _ => 0)) = 0
  rw [PolyReadout.zero, map_zero]

theorem mlp_lip (hm : 0 ≤ M) (x y : State n) : ‖mlp M x - mlp M y‖ ≤ M * ‖x-y‖ := by
  unfold mlp
  rw [← map_sub, put_norm]
  exact full_state (fun k : Fin n => Sum.inl (pointer,k))
    (fun k c => Sum.inr (1,(k,c))) x y hm

def read (c : Fin n) : State n →L[ℝ] ℝ := (EuclideanSpace.proj c).comp (get answer)

omit [NeZero n] in
theorem read_bound (c : Fin n) : ‖read c‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [one_mul]
  exact (PiLp.norm_apply_le (get answer x) c).trans (get_le _ _)

variable (π : Fin n → Fin n) (s : Fin n)
omit [NeZero n] in
theorem codes (h : 2 ≤ boost β) (R : ℝ) :
    get pointer (after π s β R) = ptr n β R • e (π s) ∧
    (∀ k c, grid 1 (after π s β R) (k,c) = if c = π k then cell n R else 0) ∧
    get answer (after π s β R) = 0 := by
  rw [after_eq π s h]
  refine ⟨by simp [map_sum, pointer, query], ?_, by simp [map_sum, answer, pointer, query]⟩
  intro k c
  have ev (u : Mat n) : u (k,c) = (EuclideanSpace.proj (k,c) : Mat n →L[ℝ] ℝ) u := rfl
  rw [ev]
  simp only [map_add, map_smul, map_sum, grid_put, grid_store, ↓reduceIte,
    smul_zero, zero_add]
  rw [Finset.sum_eq_single k]
  · by_cases hc : c = π k <;> simp [e, EuclideanSpace.single, hc]
  · intro j _ hj
    simp [e, EuclideanSpace.single, Ne.symm hj]
  · simp

def run (A : CausalMaskedLayerConfig (State n) (n + 1) (Fin 3))
    (f : State n → State n) (emb : PCToken n → State n)
    (ρ : Fin n → Fin n) (i : Fin n) (j : Fin (n + 1)) :=
  let u := causalMaskedLayerMap A (pcInputState emb ρ i) j
  u + f u

theorem class_score (h : 2 ≤ boost β) (hr : 0 ≤ R) (M : ℝ) (c : Fin n) :
    read c (run (heads n β R) (mlp M) embed π s (Fin.last n)) =
      if c = π (π s) then M/4 * min (ptr n β R) (cell n R) else 0 := by
  obtain ⟨hp, ht, ha⟩ := codes π s h R
  have hp' : ⇑(get pointer (after π s β R)) =
      fun k => if k = π s then ptr n β R else 0 := by
    rw [hp]
    funext k
    by_cases hk : k = π s <;> simp [e, EuclideanSpace.single, hk]
  have ht' : (fun k c => grid 1 (after π s β R) (k,c)) =
      fun k c => if c = π k then cell n R else 0 := funext fun k => funext (ht k)
  change get answer (after π s β R + mlp M (after π s β R)) c = _
  rw [map_add, ha, zero_add, mlp, get_put, ite_eq_left rfl, hp', ht']
  have hs := scale_pos
  have hz := denom_pos n h
  have he : 0 ≤ boost β - 1 := by linarith
  exact encoded π s _ _ M (by unfold ptr κ; positivity) (by unfold cell; positivity) c

/-- The gap is uniform over all tables, starts, and distinct competing classes. -/
theorem gap_bound (h : 2 ≤ boost β) (hr : 0 ≤ R) (hm : 0 ≤ M) (c : Fin n)
    (hc : c ≠ π (π s)) :
    let x := run (heads n β R) (mlp M) embed π s (Fin.last n)
    M*R/(4*Real.sqrt 3*((n + 1 : ℝ)+1)) ≤ read (π (π s)) x - read c x := by
  dsimp only
  rw [class_score π s h hr, class_score π s h hr, ite_eq_left rfl, ite_eq_right hc, sub_zero]
  have hs := scale_pos
  refine le_trans (le_of_eq ?_) (PolyReadout.margin (n + 1 : ℝ) (boost β)
    (R*scale) M (by positivity) h (by positivity) hm)
  unfold scale
  field_simp

/-- One common decoder per length. All the budget and size claims refer to
the same function used in the actual causal forward pass. -/
theorem polynomial_relu (n : ℕ) [NeZero n] (h : 2 ≤ Real.exp (β / Real.sqrt 3))
    (hr : 0 < R) (hm : 0 < M) :
    ∃ (A : CausalMaskedLayerConfig (State n) (n + 1) (Fin 3))
      (emb : PCToken n → State n) (f : State n → State n) (w : Fin n → State n →L[ℝ] ℝ),
      A.heads = Finset.univ ∧
      (∀ i, ‖A.logits i‖ ≤ β ∧ ‖A.values i‖ ≤ R) ∧
      (∀ t, ‖emb t‖ = 1) ∧ (∀ c, ‖w c‖ ≤ 1) ∧
      f 0 = 0 ∧ (∀ x y, ‖f x - f y‖ ≤ M * ‖x-y‖) ∧
      Net (2 * Nat.clog 2 n + 2) (Net.units n) f ∧ Net.units n ≤ 18*n^2 ∧
      0 < M*R/(4*Real.sqrt 3*((n + 1 : ℝ)+1)) ∧
      ∀ (ρ : Fin n → Fin n) (i c : Fin n), c ≠ ρ (ρ i) →
        let x := run A f emb ρ i (Fin.last n)
        M*R/(4*Real.sqrt 3*((n + 1 : ℝ)+1)) ≤ w (ρ (ρ i)) x - w c x := by
  exact ⟨heads n β R, embed, mlp M, read, rfl,
    fun i => ⟨logit_bound h i, value_bound h hr.le i⟩, embed_norm, read_bound,
    mlp_zero M, mlp_lip hm.le, mlp_net M, Net.quadratic n, by positivity,
    fun ρ i => gap_bound ρ i h hr.le hm.le⟩

end AttentionHead.PolyReLU
