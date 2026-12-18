module

import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.SwiGLULowerBlocks
public import Math.AttentionHead.SwiGLULowerBlocks

/-! # Exact two-head cancellation at the last causal row (Appendix D) -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

variable {n : ℕ} {π : Fin n → Fin n} {x : Fin (n + 1) → State n}
  {src : Fin 5} {i : Fin n} {a : ℝ}

/-- The rows needed for lookup. No injectivity of the pointer table is required. -/
structure Table (π : Fin n → Fin n) (x : Fin (n + 1) → State n) : Prop where
  keys (j : Fin n) : project key (x j.castSucc) = (1/2 : ℝ) • basis j
  vals (j : Fin n) : project value (x j.castSucc) = (1/2 : ℝ) • basis (π j)
  last : project key (x (Fin.last n)) = 0

theorem input_table (π : Fin n → Fin n) (s : Fin n) : Table π (pcInputState embed π s) := by
  obtain ⟨h, q⟩ := input_blocks π s
  exact ⟨fun j => (h j).1, fun j => (h j).2, (q key).trans (ite_eq_right (by decide))⟩

theorem Table.after_layer (t : Table π x) {dst : Fin 5} (hk : key ≠ dst)
    (hv : value ≠ dst) (B : BilinearLogit (E := State n)) (c r : ℝ) (hr : 0 ≤ r) :
    Table π (causalSmoothMLPLayerMap (layer dst B c r hr) x) := by
  constructor
  · intro j; rw [layer_preserves hk, t.keys]
  · intro j; rw [layer_preserves hv, t.vals]
  · rw [layer_preserves hk, t.last]

theorem visible_last (n : ℕ) : causalVisiblePrefix (Fin.last n) = Finset.univ := by
  ext j
  simp [Fin.le_last]

/-- Includes the query itself, whose logit vanishes. -/
theorem last_logit (t : Table π x) (hs : project src (x (Fin.last n)) = a • basis i)
    (k : Fin (n + 1)) :
    score src (x (Fin.last n)) (x k) = if k = i.castSucc then a/40 else 0 := by
  rw [score_apply, hs]
  cases k using Fin.lastCases with
  | last => simp [t.last, Ne.symm (Fin.castSucc_ne_last i)]
  | cast j =>
    rw [t.keys, real_inner_smul_left, real_inner_smul_right]
    by_cases h : j = i <;>
      simp [basis, EuclideanSpace.inner_single_left, EuclideanSpace.single,
        h]
    ring

def denom (n : ℕ) (a : ℝ) : ℝ := (n + 1 : ℝ) + (Real.exp (a/40) - 1)
def compensation (n : ℕ) (a : ℝ) : ℝ := (n + 1 : ℝ) / denom n a
def signal (n : ℕ) (a : ℝ) : ℝ := (Real.exp (a/40) - 1) / (8 * denom n a)

theorem denom_pos (n : ℕ) (a : ℝ) : 0 < denom n a := by
  unfold denom
  linarith [Real.exp_pos (a/40), Nat.cast_nonneg (α := ℝ) n]

theorem compensation_bounds (n : ℕ) (ha : 0 ≤ a) :
    0 < compensation n a ∧ compensation n a ≤ 1 := by
  unfold compensation
  refine ⟨div_pos (by positivity) (denom_pos n a), (div_le_one (denom_pos n a)).2 ?_⟩
  exact le_add_of_nonneg_right (sub_nonneg.mpr (Real.one_le_exp (by positivity)))

theorem last_partition (t : Table π x) (hs : project src (x (Fin.last n)) = a • basis i) :
    maskedPartition (score src) (x (Fin.last n)) x (causalVisiblePrefix (Fin.last n)) =
      denom n a := by
  have he (k : Fin (n + 1)) :
      Real.exp (score src (x (Fin.last n)) (x k)) =
        1 + (if k = i.castSucc then Real.exp (a/40) - 1 else 0) := by
    rw [last_logit t hs]
    split <;> simp
  simp [maskedPartition, visible_last, he, Finset.sum_add_distrib, denom]

theorem uniform_partition (x : Fin (n + 1) → State n) :
    maskedPartition 0 (x (Fin.last n)) x (causalVisiblePrefix (Fin.last n)) =
      (n + 1 : ℝ) := by
  simp [maskedPartition, visible_last]

/-- The uniform head cancels the background weight at every position separately. -/
theorem weight_difference (t : Table π x)
    (hs : project src (x (Fin.last n)) = a • basis i) (k : Fin (n + 1)) :
    maskedWeight (score src) (x (Fin.last n)) x (causalVisiblePrefix (Fin.last n)) k -
      compensation n a *
        maskedWeight 0 (x (Fin.last n)) x (causalVisiblePrefix (Fin.last n)) k =
    if k = i.castSucc then (Real.exp (a/40) - 1) / denom n a else 0 := by
  have hk : k ∈ causalVisiblePrefix (Fin.last n) := by simp [visible_last]
  rw [maskedWeight, maskedWeight, ite_eq_left hk, ite_eq_left hk, last_partition t hs,
    uniform_partition, last_logit t hs]
  have hc : compensation n a * (1 / (n + 1 : ℝ)) = 1 / denom n a := by
    unfold compensation
    have hn : (n + 1 : ℝ) ≠ 0 := by positivity
    field_simp
  simp only [zero_apply, Real.exp_zero, hc]
  split <;> simp [sub_div]

/-- The full residual state, before the SwiGLU update. The destination need not be empty. -/
theorem attention_last (t : Table π x) (hs : project src (x (Fin.last n)) = a • basis i)
    (dst : Fin 5) :
    causalMaskedLayerMap (heads dst (score src) (compensation n a)) x (Fin.last n) =
      x (Fin.last n) + signal n a • inject dst (basis (π i)) := by
  let w (B : BilinearLogit (E := State n)) :=
    maskedWeight B (x (Fin.last n)) x (causalVisiblePrefix (Fin.last n))
  let v (k : Fin (n + 1)) := inject dst (project value (x k))
  simp only [causalMaskedLayerMap, heads, Fin.sum_univ_two, ↓reduceIte, one_ne_zero,
    maskedHeadStateOutput, smul_apply, ContinuousLinearMap.comp_apply]
  congr 1
  rw [← Finset.sum_add_distrib]
  have combine (k : Fin (n + 1)) :
      w (score src) k • ((1/4 : ℝ) • v k) +
        w 0 k • ((-compensation n a / 4) • v k) =
        ((w (score src) k - compensation n a * w 0 k) / 4) • v k := by
    rw [smul_smul, smul_smul, ← add_smul]
    congr 1
    ring
  change (∑ k ∈ causalVisiblePrefix (Fin.last n),
    (w (score src) k • ((1/4 : ℝ) • v k) +
      w 0 k • ((-compensation n a / 4) • v k))) = _
  simp only [combine]
  rw [Finset.sum_eq_single i.castSucc]
  · unfold w v
    rw [weight_difference t hs, ite_eq_left rfl, t.vals, map_smul, smul_smul]
    congr 1
    unfold signal
    ring
  · intro k _ h
    unfold w
    rw [weight_difference t hs, ite_eq_right h, zero_div, zero_smul]
  · simp [visible_last]

/-- First lookup, instantiated on the actual input, before the first MLP. -/
theorem first_attention (π : Fin n → Fin n) (s : Fin n) :
    let x := pcInputState embed π s
    causalMaskedLayerMap (heads pointer (score query) (compensation n 1)) x (Fin.last n) =
      x (Fin.last n) + signal n 1 • inject pointer (basis (π s)) := by
  apply attention_last (input_table π s)
  simpa using (input_blocks π s).2 query

/-- Second lookup needs only the pointer produced by the first MLP.
The key and value assumptions follow from the first layer itself. -/
theorem second_attention (π : Fin n → Fin n) (s : Fin n) (a : ℝ) :
    let y := causalSmoothMLPLayerMap
      (layer pointer (score query) (compensation n 1) (3/2) (by norm_num))
      (pcInputState embed π s)
    project pointer (y (Fin.last n)) = a • basis (π s) →
      causalMaskedLayerMap (heads answer (score pointer) (compensation n a)) y (Fin.last n) =
        y (Fin.last n) + signal n a • inject answer (basis (π (π s))) := by
  intro y hs
  have t : Table π y :=
    (input_table π s).after_layer (dst := pointer) (by decide) (by decide) _ _ _ _
  exact attention_last t hs answer

/-- Scalar target for the residual MLP. Its identification with the network
output is a separate step. -/
def amplitude (n : ℕ) (a : ℝ) : ℝ :=
  let z := signal n a
  z + (1/5 : ℝ) * (z/5)^2 / (1 + Real.exp (-(z/5)))

theorem signal_pos (n : ℕ) (ha : 0 < a) : 0 < signal n a := by
  have ht : 0 < Real.exp (a/40) - 1 := by linarith [Real.add_one_le_exp (a/40)]
  exact div_pos ht
    (mul_pos (by norm_num) (denom_pos n a))

theorem amplitude_pos (n : ℕ) (ha : 0 < a) : 0 < amplitude n a := by
  have hz := signal_pos n ha
  unfold amplitude
  dsimp only
  positivity

/-- Both coefficients can be fixed from the length alone. -/
theorem both_compensations (n : ℕ) :
    (0 < compensation n 1 ∧ compensation n 1 ≤ 1) ∧
    (0 < compensation n (amplitude n 1) ∧ compensation n (amplitude n 1) ≤ 1) :=
  ⟨compensation_bounds n zero_le_one,
    compensation_bounds n (amplitude_pos n zero_lt_one).le⟩

end AttentionHead.SwiGLULower
