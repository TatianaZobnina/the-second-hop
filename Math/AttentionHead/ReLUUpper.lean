module
import all Math.AttentionHead.MaskedSoftmax
public import Math.AttentionHead.PointerChasing

/-! A one-row perturbation of an arbitrary single causal attention layer. -/
public section
noncomputable section
namespace AttentionHead.OneLayer

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  {I : Type*} [Fintype I] [Nonempty I]
  {β R M γ : ℝ} {n : ℕ} {K : Type*} [DecidableEq K]

/-- Orient the comparison by the partition functions. Every unchanged row
loses weight on the side with the larger denominator. -/
theorem ordered (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (q : E) (x y : I → E) (k : I) (same : ∀ i, i ≠ k → x i = y i)
    (ord : partition B q y ≤ partition B q x)
    (hx : ∀ i, ‖x i‖ ≤ 1) (hy : ∀ i, ‖y i‖ ≤ 1) (hv : ‖V‖ ≤ R) :
    ‖output B V q x - output B V q y‖ ≤ 2 * weight B q x k * R := by
  classical
  let a := weight B q x
  let b := weight B q y
  have v (z : E) (hz : ‖z‖ ≤ 1) : ‖V z‖ ≤ R :=
    (V.le_opNorm z).trans ((mul_le_of_le_one_right (norm_nonneg _) hz).trans hv)
  have ha (i : I) : 0 ≤ a i := (weight_pos B q x i).le
  have hb (i : I) : 0 ≤ b i := (weight_pos B q y i).le
  unfold output
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc
    _ ≤ ∑ i, ((b i - a i) + if i = k then 2 * a k else 0) * R := by
      apply Finset.sum_le_sum
      intro i _
      change ‖a i • V (x i) - b i • V (y i)‖ ≤ _
      by_cases hi : i = k
      · subst i
        rw [ite_eq_left rfl, show b k - a k + 2 * a k = a k + b k by ring, add_mul]
        apply (norm_sub_le _ _).trans
        rw [norm_smul, norm_smul, Real.norm_of_nonneg (ha k), Real.norm_of_nonneg (hb k)]
        exact add_le_add (mul_le_mul_of_nonneg_left (v _ (hx k)) (ha k))
          (mul_le_mul_of_nonneg_left (v _ (hy k)) (hb k))
      · have hab : a i ≤ b i := by
          unfold a b weight
          rw [same i hi]
          exact div_le_div_of_nonneg_left (Real.exp_pos _).le (partition_pos B q y) ord
        rw [ite_eq_right hi, add_zero, same i hi, norm_sub_rev, ← sub_smul, norm_smul,
          Real.norm_of_nonneg (sub_nonneg.mpr hab)]
        exact mul_le_mul_of_nonneg_left (v _ (hy i)) (sub_nonneg.mpr hab)
    _ = _ := by
      rw [← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib]
      simp [a, b, sum_weight_eq_one]

theorem head (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (q : E) (x y : I → E) (k : I) (same : ∀ i, i ≠ k → x i = y i)
    (hq : ‖q‖ ≤ 1) (hx : ∀ i, ‖x i‖ ≤ 1) (hy : ∀ i, ‖y i‖ ≤ 1)
    (hB : ‖B‖ ≤ β) (hv : ‖V‖ ≤ R) :
    ‖output B V q x - output B V q y‖ ≤
      2 * (Real.exp (2 * β) / Fintype.card I) * R := by
  have hR := (norm_nonneg V).trans hv
  have bound (z : I → E) (hz : ∀ i, ‖z i‖ ≤ 1) :
      2 * weight B q z k * R ≤ 2 * (Real.exp (2 * β) / Fintype.card I) * R := by
    apply mul_le_mul_of_nonneg_right _ hR
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    simpa using weight_le_exp_two_mul_sq_div_card B q z k β 1
      ((norm_nonneg B).trans hB) zero_le_one hB hq hz
  rcases le_total (partition B q y) (partition B q x) with h | h
  · exact (ordered B V q x y k same h hx hy hv).trans (bound x hx)
  · rw [norm_sub_rev]
    exact (ordered B V q y x k (fun i hi => (same i hi).symm) h hy hx hv).trans (bound y hy)

theorem last_head (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x : Fin (n + 1) → E) :
    maskedHeadStateOutput B V (Fin.last n) (causalVisiblePrefix (Fin.last n)) x =
      output B V (x (Fin.last n)) x := by
  have h : causalVisiblePrefix (Fin.last n) = Finset.univ := by ext; simp [Fin.le_last]
  simp [maskedHeadStateOutput, h, maskedWeight, maskedPartition, output, weight, partition]

theorem layer (A : CausalMaskedLayerConfig E (n + 1) K)
    (x y : Fin (n + 1) → E) (k : Fin n)
    (same : ∀ i, i ≠ k.castSucc → x i = y i)
    (hx : ∀ i, ‖x i‖ ≤ 1) (hy : ∀ i, ‖y i‖ ≤ 1)
    (hA : ∀ i ∈ A.heads, ‖A.logits i‖ ≤ β ∧ ‖A.values i‖ ≤ R) :
    ‖causalMaskedLayerMap A x (Fin.last n) - causalMaskedLayerMap A y (Fin.last n)‖ ≤
      A.heads.card * (2 * (Real.exp (2 * β) / (n + 1 : ℝ)) * R) := by
  have hq := same (Fin.last n) (Ne.symm (Fin.castSucc_ne_last k))
  simp only [causalMaskedLayerMap, last_head, hq, add_sub_add_left_eq_sub,
    ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  rw [← nsmul_eq_mul, ← Finset.sum_const]
  apply Finset.sum_le_sum
  intro i hi
  simpa using head (A.logits i) (A.values i) (y (Fin.last n)) x y k.castSucc
    same (hy _) hx hy (hA i hi).1 (hA i hi).2

theorem swap (u v : E →L[ℝ] ℝ) (x y : E) (hu : ‖u‖ ≤ 1) (hv : ‖v‖ ≤ 1)
    (hx : γ ≤ u x - v x) (hy : γ ≤ v y - u y) : γ ≤ ‖x - y‖ := by
  have one (w : E →L[ℝ] ℝ) (hw : ‖w‖ ≤ 1) (a b : E) : w a - w b ≤ ‖a - b‖ := by
    rw [← map_sub]
    exact (le_abs_self _).trans ((w.le_opNorm _).trans
      (mul_le_of_le_one_left (norm_nonneg _) hw))
  have h := one v hv y x
  rw [norm_sub_rev] at h
  linarith [one u hu x y]

def finalState (A : CausalMaskedLayerConfig E (n + 1) K) (f : E → E)
    (emb : PCToken n → E) (π : Fin n → Fin n) (s : Fin n) :=
  let u := causalMaskedLayerMap A (pcInputState emb π s) (Fin.last n)
  u + f u

def Solves (A : CausalMaskedLayerConfig E (n + 1) K) (f : E → E)
    (emb : PCToken n → E) (w : Fin n → E →L[ℝ] ℝ) (γ : ℝ) : Prop :=
  ∀ (π : Fin n → Fin n) (s c : Fin n), c ≠ π (π s) →
    let x := finalState A f emb π s
    γ ≤ w (π (π s)) x - w c x

/-- No width, dimension, curvature or zero-at-origin hypothesis. Only the
active heads are budgeted. The coefficient is linear in their number. -/
theorem upper (hn : 2 ≤ n) (A : CausalMaskedLayerConfig E (n + 1) K)
    (f : E → E) (emb : PCToken n → E) (w : Fin n → E →L[ℝ] ℝ)
    (hA : ∀ i ∈ A.heads, ‖A.logits i‖ ≤ β ∧ ‖A.values i‖ ≤ R)
    (he : ∀ t, ‖emb t‖ ≤ 1) (hw : ∀ c, ‖w c‖ ≤ 1)
    (hm : 0 ≤ M) (hf : ∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖)
    (sol : Solves A f emb w γ) :
    γ ≤ 2 * A.heads.card * R * (1 + M) * Real.exp (2 * β) / (n + 1 : ℝ) := by
  let s : Fin n := ⟨0, by omega⟩
  let k : Fin n := ⟨1, by omega⟩
  have hsk : s ≠ k := by simp [s, k]
  let p := fun _ : Fin n => k
  let q := fun j : Fin n => if j = k then s else k
  let x := pcInputState emb p s
  let y := pcInputState emb q s
  have same (i : Fin (n + 1)) (hi : i ≠ k.castSucc) : x i = y i := by
    cases i using Fin.lastCases with
    | last => simp [x, y]
    | cast j =>
      have hj : j ≠ k := fun h => hi (congrArg Fin.castSucc h)
      simp [x, y, p, q, hj]
  have bounded (π : Fin n → Fin n) (i : Fin (n + 1)) :
      ‖pcInputState emb π s i‖ ≤ 1 := by
    cases i using Fin.lastCases <;> simp only [pcInputState_at_last, pcInputState_at_castSucc]
      <;> exact he _
  let u := causalMaskedLayerMap A x (Fin.last n)
  let v := causalMaskedLayerMap A y (Fin.last n)
  have hp := sol p s s hsk
  have hq : q (q s) = s := by simp [q, hsk]
  have ht := sol q s k (by rw [hq]; exact hsk.symm)
  rw [hq] at ht
  have hd : γ ≤ ‖(u + f u) - (v + f v)‖ :=
    swap (w k) (w s) _ _ (hw k) (hw s) hp ht
  have hl := layer A x y k same (bounded p) (bounded q) hA
  rw [add_sub_add_comm] at hd
  calc
    γ ≤ ‖u - v‖ + ‖f u - f v‖ := hd.trans (norm_add_le _ _)
    _ ≤ (1 + M) * ‖u - v‖ := by rw [add_mul, one_mul]; exact add_le_add le_rfl (hf u v)
    _ ≤ _ := (mul_le_mul_of_nonneg_left hl (by positivity : 0 ≤ 1 + M)).trans_eq (by ring)

end AttentionHead.OneLayer
