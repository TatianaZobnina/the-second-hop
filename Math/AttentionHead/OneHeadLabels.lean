module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.OneHeadLipschitz
public import Math.AttentionHead.OneHeadLipschitz

/-! Appendix F. Only the labels change. The uniform layer, answer coordinates
and common residual function are those of the one-head comparison. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

abbrev Label (n : ℕ) := (Fin n → Fin n) → Fin n → Fin n

variable {n : ℕ} {R M γ : ℝ} {f : State n → State n}

abbrev Depends (y : Label n) : Prop := ∃ p q s, y p s ≠ y q s

abbrev Solves (y : Label n) (R : ℝ) (f : State n → State n) (γ : ℝ) : Prop :=
  ∀ p s j, j ≠ y p s →
    γ ≤ read (y p s) (OneLayer.finalState (layer n R) f embed p s) -
      read j (OneLayer.finalState (layer n R) f embed p s)

theorem twoHop_iff : Solves (fun p s => p (p s)) R f γ ↔ OneHead.Solves R f γ := by
  rfl

theorem single_edit {y : Label n} (h : Depends y) :
    ∃ p s i v, y (Function.update p i v) s ≠ y p s := by
  obtain ⟨p,q,s,hpq⟩ := h
  by_contra! same
  have aux (I : Finset (Fin n)) :
      y (fun j => if j ∈ I then q j else p j) s = y p s := by
    induction I using Finset.induction_on with
    | empty => simp
    | @insert i I _ ih =>
      have he : (fun j => if j ∈ insert i I then q j else p j) =
          Function.update (fun j => if j ∈ I then q j else p j) i (q i) := by
        funext j
        by_cases hj : j = i
        · subst j; simp
        · simp [hj]
      rw [he, same, ih]
  exact hpq (by simpa using (aux Finset.univ).symm)

variable (y : Label n)

theorem margin (sol : Solves y R f γ)
    (p : Fin n → Fin n) (s a b : Fin n) (hy : y p s = a) (hab : a ≠ b) :
    γ ≤ read a (X R p s + f (X R p s)) - read b (X R p s + f (X R p s)) := by
  subst a
  exact sol p s b hab.symm

private theorem pair_bound (sol : Solves y R f γ)
    (p q : Fin n → Fin n) (s k : Fin n) (hy : y p s ≠ y q k)
    (hf : ‖f (X R p s) - f (X R q k)‖ ≤ M * ‖X R p s - X R q k‖)
    (d : ℝ) (hd : ‖X R p s - X R q k‖ = d * Real.sqrt 2) : γ ≤ M * d := by
  have hp := margin y sol p s _ _ rfl hy
  have hq := margin y sol q k _ _ rfl hy.symm
  simp only [map_add, read_X, zero_add] at hp hq
  have h := (read_diff hy _).trans (mul_le_mul_of_nonneg_left hf (Real.sqrt_nonneg _))
  rw [map_sub, map_sub, hd, show Real.sqrt 2 * (M * (d * Real.sqrt 2)) =
    2 * (M * d) by
      calc
        _ = (Real.sqrt 2)^2 * (M * d) := by ring
        _ = _ := by rw [Real.sq_sqrt (by norm_num)]] at h
  linarith


theorem upper (dep : Depends y) (hr : 0 ≤ R)
    (hf : ∀ p q s, ‖f (X R p s) - f (X R q s)‖ ≤ M * ‖X R p s - X R q s‖)
    (sol : Solves y R f γ) : γ ≤ M * scale n R := by
  obtain ⟨p,s,i,v,h⟩ := single_edit dep
  have hv : v ≠ p i := by
    rintro rfl
    simp at h
  apply pair_bound y sol _ _ _ _ h (hf _ _ _)
  rw [update_X, norm_smul, Real.norm_of_nonneg (scale_nonneg n hr), cell_sub i hv]

/-- Separation is a property of the inputs, even when their answers agree. -/
theorem input_distance (R : ℝ) (p q : Fin n → Fin n) (s k : Fin n)
    (hne : (p, s) ≠ (q, k)) :
    min 1 (scale n R) * Real.sqrt 2 ≤ ‖X R p s - X R q k‖ := by
  by_cases h : s = k
  · subst k
    have hp : p ≠ q := by rintro rfl; exact hne rfl
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hp
    refine (mul_le_mul_of_nonneg_right (min_le_right _ _) (Real.sqrt_nonneg _)).trans
      (Lip.separate (i := .inr (i, p i)) (j := .inr (i, q i)) (by simp [hi]) _ _ ?_ ?_)
    · simp [X_table, hi]
    · simp [X_table, hi.symm]
  · refine (mul_le_mul_of_nonneg_right (min_le_left _ _) (Real.sqrt_nonneg _)).trans
      (Lip.separate (i := .inl (.inl s)) (j := .inl (.inl k)) (by simp [h]) _ _ ?_ ?_)
    · simp [X_query, h]
    · simp [X_query, Ne.symm h]

theorem code_distance (R : ℝ) (p q : Fin n → Fin n) (s k : Fin n)
    (hy : y p s ≠ y q k) :
    min 1 (scale n R) * Real.sqrt 2 ≤ ‖X R p s - X R q k‖ := by
  apply input_distance
  rintro h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
  exact hy rfl

private abbrev Samples (n : ℕ) := Option ((Fin n → Fin n) × Fin n)

private def source (R : ℝ) : Samples n → State n
  | none => 0
  | some (p,s) => X R p s

private def target (y : Label n) (R M : ℝ) : Samples n → State n
  | none => 0
  | some (p,s) => (M * min 1 (scale n R)) • unitVec (ans (y p s))

private theorem target_bound (hr : 0 ≤ R) (hm : 0 ≤ M) (i j : Samples n) :
    ‖target y R M i - target y R M j‖ ≤ M * ‖source R i - source R j‖ := by
  have hd : 0 ≤ M * min 1 (scale n R) :=
    mul_nonneg hm (le_min zero_le_one (scale_nonneg n hr))
  have hz (p : Fin n → Fin n) (s : Fin n) :
      ‖target y R M (some (p,s)) - target y R M none‖ ≤
        M * ‖source R (some (p,s)) - source R none‖ := by
    simp only [source, target, sub_zero, norm_smul, unit_norm, mul_one, Real.norm_of_nonneg hd]
    exact mul_le_mul_of_nonneg_left ((min_le_left _ _).trans (Lip.code_radius R p s)) hm
  rcases i with _ | ⟨p,s⟩ <;> rcases j with _ | ⟨q,k⟩
  · simp
  · rw [norm_sub_rev, norm_sub_rev (source R none)]
    exact hz q k
  · exact hz p s
  · simp only [source, target]
    by_cases h : y p s = y q k
    · rw [h, sub_self, norm_zero]
      exact mul_nonneg hm (norm_nonneg _)
    · rw [← smul_sub, norm_smul, Real.norm_of_nonneg hd, unit_sub (by simp [ans, h]), mul_assoc]
      exact mul_le_mul_of_nonneg_left (code_distance y R p q s k h) hm

theorem extension (hr : 0 ≤ R) (hm : 0 ≤ M) :
    ∃ f : State n → State n, f 0 = 0 ∧
      (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
      ∀ p s, f (X R p s) = (M * min 1 (scale n R)) • unitVec (ans (y p s)) := by
  obtain ⟨f, hf, hl⟩ := FiniteExtension.extend hm (source (n := n) R)
    (target y R M) (target_bound y hr hm)
  exact ⟨f, hf none, hl, fun p s => hf (some (p,s))⟩

theorem witness (hr : 0 ≤ R) (hm : 0 ≤ M) :
    ∃ f : State n → State n, f 0 = 0 ∧
      (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
      (∀ p s j, read j (OneLayer.finalState (layer n R) f embed p s) =
        if j = y p s then M * min 1 (R / (n + 1 : ℝ)) else 0) ∧
      Solves y R f (M * min 1 (R / (n + 1 : ℝ))) := by
  obtain ⟨f, hz, hl, hf⟩ := extension y hr hm
  have score (p : Fin n → Fin n) (s j : Fin n) :
      read j (OneLayer.finalState (layer n R) f embed p s) =
        if j = y p s then M * min 1 (R / (n + 1 : ℝ)) else 0 := by
    change read j (X R p s + f (X R p s)) = _
    rw [map_add, read_X, zero_add, hf, map_smul]
    simp [read, unitVec, ans, EuclideanSpace.single, scale, mul_ite]
  refine ⟨f, hz, hl, score, ?_⟩
  intro p s j hj
  rw [score, score, ite_eq_left rfl, ite_eq_right hj, sub_zero]

/-- All feasible real lower bounds on the margin, including zero when a budget vanishes. -/
def margins (R M : ℝ) : Set ℝ :=
  {g | ∃ f : State n → State n, f 0 = 0 ∧
    (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧ Solves y R f g}


theorem maximum (dep : Depends y) (hr : 0 ≤ R) (hm : 0 ≤ M) (ht : scale n R ≤ 1) :
    IsGreatest (margins y R M) (M * scale n R) := by
  obtain ⟨f, hz, hl, _, hs⟩ := witness y hr hm
  change Solves y R f (M * min 1 (scale n R)) at hs
  rw [min_eq_right ht] at hs
  refine ⟨⟨f, hz, hl, hs⟩, ?_⟩
  rintro g ⟨u, _, hu, sol⟩
  exact upper y dep hr (fun _ _ _ => hu _ _) sol

theorem supremum (dep : Depends y) (hr : 0 ≤ R) (hm : 0 ≤ M) (ht : scale n R ≤ 1) :
    sSup (margins y R M) = M * scale n R :=
  (maximum y dep hr hm ht).csSup_eq

end AttentionHead.OneHead.Labels
