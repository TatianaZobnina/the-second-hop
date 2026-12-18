module
import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.ReLUBlocks
public import Math.AttentionHead.ReLUBlocks

/-! Exact self-inclusive attention for the three-head construction. -/
public section
noncomputable section
namespace AttentionHead.PolyReLU
variable {n : ℕ}

def logits (β : ℝ) : BilinearLogit (E := State n) :=
  β • (innerSL ℝ (E := Vec n)).bilinearComp (get query) (get key)

theorem logit_eq (β : ℝ) (x y : State n) :
    logits β x y = β * inner ℝ (get query x) (get key y) := by
  simp [logits, innerSL_apply_apply]

def boost (β : ℝ) := Real.exp (β / Real.sqrt 3)
def Z (n : ℕ) (β : ℝ) := boost β + (n + 1 : ℝ) - 1
def coeff (n : ℕ) (β : ℝ) := (n + 1 : ℝ) / Z n β
def κ (n : ℕ) (β : ℝ) := (boost β - 1) / Z n β

def heads (n : ℕ) (β R : ℝ) : CausalMaskedLayerConfig (State n) (n + 1) (Fin 3) where
  heads := Finset.univ
  logits i := if i = 0 then logits β else 0
  values i := if i = 2 then R • ((store 1).comp (grid 0))
    else (if i = 0 then R else -coeff n β * R) • ((put pointer).comp (get value))

variable {β R : ℝ}

theorem logit_bound (h : 2 ≤ boost β) (i : Fin 3) :
    ‖(heads n β R).logits i‖ ≤ β := by
  have hb : 0 ≤ β := by
    have hh : 1 ≤ Real.exp (β / Real.sqrt 3) := le_trans (by norm_num) h
    have := Real.one_le_exp_iff.mp hh
    simpa using (le_div_iff₀ (by positivity : 0 < Real.sqrt 3)).mp this
  change ‖(if i = 0 then logits (n := n) β else 0)‖ ≤ _
  split
  · apply ContinuousLinearMap.opNorm_le_bound _ hb
    intro x
    apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
    intro y
    rw [logit_eq, norm_mul, Real.norm_of_nonneg hb, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((norm_inner_le_norm _ _).trans
      (mul_le_mul (get_le _ _) (get_le _ _) (norm_nonneg _) (norm_nonneg _))) hb
  · exact (norm_zero (E := BilinearLogit (E := State n))).le.trans hb

theorem denom_pos (n : ℕ) (h : 2 ≤ boost β) : 0 < Z n β := by
  unfold Z; linarith [Nat.cast_nonneg (α := ℝ) n]

theorem value_bound (h : 2 ≤ boost β) (hr : 0 ≤ R) (i : Fin 3) :
    ‖(heads n β R).values i‖ ≤ R := by
  have hz := denom_pos n h
  have hc : 0 ≤ coeff n β := by unfold coeff; positivity
  have hc' : coeff n β ≤ 1 := (div_le_one hz).mpr (by unfold Z; linarith)
  apply ContinuousLinearMap.opNorm_le_bound _ hr
  intro x
  simp only [heads]
  split
  · rw [smul_apply, norm_smul, ContinuousLinearMap.comp_apply, store_norm,
      Real.norm_of_nonneg hr]
    exact mul_le_mul_of_nonneg_left (grid_le _ _) hr
  · rw [smul_apply, norm_smul, ContinuousLinearMap.comp_apply, put_norm]
    refine mul_le_mul ?_ (get_le _ _) (norm_nonneg _) hr
    split
    · exact (Real.norm_of_nonneg hr).le
    · rw [norm_mul, norm_neg, Real.norm_of_nonneg hr, Real.norm_of_nonneg hc]
      exact mul_le_of_le_one_left hr hc'

variable (π : Fin n → Fin n) (s : Fin n)
abbrev input := pcInputState embed π s
theorem visible (n : ℕ) : causalVisiblePrefix (Fin.last n) = Finset.univ := by
  ext j; simp [Fin.le_last]

theorem last_logit (β : ℝ) (k : Fin (n + 1)) :
    logits β (input π s (Fin.last n)) (input π s k) =
      if k = s.castSucc then β / Real.sqrt 3 else 0 := by
  rw [logit_eq]
  cases k using Fin.lastCases with
  | last => simp [input, embed, query, key, Ne.symm (Fin.castSucc_ne_last s)]
  | cast j =>
    by_cases hj : j = s <;>
      simp [input, embed, query, key, value,
        e, EuclideanSpace.inner_single_left, EuclideanSpace.single, hj, scale]; ring

def w (B : BilinearLogit (E := State n)) :=
  maskedWeight B (input π s (Fin.last n)) (input π s) (causalVisiblePrefix (Fin.last n))

theorem uniform (k : Fin (n + 1)) : w π s 0 k = 1/(n + 1 : ℝ) := by
  simp [w, maskedWeight, maskedPartition, visible]

theorem difference (h : 2 ≤ boost β) (k : Fin (n + 1)) :
    w π s (logits β) k - coeff n β * w π s 0 k =
      if k = s.castSucc then κ n β else 0 := by
  have he (j : Fin (n + 1)) :
      Real.exp (logits β (input π s (Fin.last n)) (input π s j)) =
        1 + (if j = s.castSucc then boost β - 1 else 0) := by
    rw [last_logit]; split <;> simp [boost]
  have hz : maskedPartition (logits β) (input π s (Fin.last n)) (input π s)
      (causalVisiblePrefix (Fin.last n)) = Z n β := by
    simp only [maskedPartition, visible, he, Finset.sum_add_distrib]
    simp [Z]; ring
  rw [uniform, w, maskedWeight, ite_eq_left (by simp [visible]), hz, he, coeff,
    ← mul_div_assoc, mul_one]
  have hc := PolyReadout.cancel (n + 1 : ℝ) (boost β) (by positivity) h (k = s.castSucc)
  unfold κ Z
  simpa only [show (1 : ℝ) + (if k = s.castSucc then boost β - 1 else 0) =
    (if k = s.castSucc then boost β else 1) by split <;> ring] using hc

def ptr (n : ℕ) (β R : ℝ) := R * scale * κ n β
def cell (n : ℕ) (R : ℝ) := R * scale / (n + 1 : ℝ)

def after (β R : ℝ) :=
  causalMaskedLayerMap (heads n β R) (input π s) (Fin.last n)

set_option maxHeartbeats 600000 in
-- Unfolding the three continuous linear maps in the final row is expensive.
theorem after_eq (h : 2 ≤ boost β) (R : ℝ) :
    after π s β R = put query (e s) + (ptr n β R • put pointer (e (π s)) +
      ∑ j : Fin n, cell n R • store 1 (e (j,π j))) := by
  let v (k : Fin (n + 1)) := put pointer (get value (input π s k))
  let t (k : Fin (n + 1)) := store 1 (grid 0 (input π s k))
  have p : (∑ k ∈ causalVisiblePrefix (Fin.last n), w π s (logits β) k • (R • v k)) +
      (∑ k ∈ causalVisiblePrefix (Fin.last n), w π s 0 k • ((-coeff n β * R) • v k)) =
      ptr n β R • put pointer (e (π s)) := by
    rw [← Finset.sum_add_distrib]
    have comb (k : Fin (n + 1)) :
        w π s (logits β) k • (R • v k) + w π s 0 k • ((-coeff n β * R) • v k) =
        ((w π s (logits β) k - coeff n β * w π s 0 k)*R) • v k := by
      rw [smul_smul, smul_smul, ← add_smul]; congr 1; ring
    simp only [comb, difference π s h]
    rw [Finset.sum_eq_single s.castSucc]
    · simp [v, input, embed, value, key, smul_smul, ptr]
      congr 1; ring
    · intro k _ hk; simp [hk]
    · simp [visible]
  have q : (∑ k ∈ causalVisiblePrefix (Fin.last n), w π s 0 k • (R • t k)) =
      ∑ j : Fin n, cell n R • store 1 (e (j,π j)) := by
    rw [visible, Fin.sum_univ_castSucc]
    simp only [uniform]
    have z : t (Fin.last n) = 0 := by simp [t, input, embed]
    rw [z, smul_zero, smul_zero, add_zero]
    apply Finset.sum_congr rfl
    intro j _
    simp [t, input, embed, smul_smul, cell]
    congr 1; ring
  have u : input π s (Fin.last n) = put query (e s) := by simp [input, embed]
  rw [← p, ← q, ← u]
  simp only [after, causalMaskedLayerMap, heads, Fin.sum_univ_three]
  rfl

end AttentionHead.PolyReLU
