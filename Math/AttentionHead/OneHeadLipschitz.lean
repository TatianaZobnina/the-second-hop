module
import all Math.AttentionHead.OneHead
public import Math.AttentionHead.FiniteExtension
public import Math.AttentionHead.OneHeadUpper

/-! Exact maximum over arbitrary globally Lipschitz positional functions,
with the fixed embedding, self-inclusive uniform head and readout. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Lip

variable {n : ℕ} {R M γ : ℝ}

private theorem separate {i j : Idx n} (h : i ≠ j) (x : State n) (d : ℝ)
    (hi : x i = d) (hj : x j = -d) : d * Real.sqrt 2 ≤ ‖x‖ := by
  have hh := real_inner_le_norm (unitVec i - unitVec j) x
  rw [unit_sub h, inner_sub_left] at hh
  have hu (k : Idx n) : inner ℝ (unitVec k) x = x k := by
    simp [unitVec, EuclideanSpace.inner_single_left]
  rw [hu, hu, hi, hj] at hh
  apply le_of_mul_le_mul_left _ (by positivity : 0 < Real.sqrt 2)
  calc
    _ = d - -d := by
      rw [← mul_assoc, mul_comm (Real.sqrt 2) d, mul_assoc, ← sq, Real.sq_sqrt (by norm_num)]
      ring
    _ ≤ _ := hh

theorem code_distance (R : ℝ) (p q : Fin n → Fin n) (s k : Fin n)
    (hy : p (p s) ≠ q (q k)) :
    min 1 (scale n R) * Real.sqrt 2 ≤ ‖X R p s - X R q k‖ := by
  by_cases h : s = k
  · subst k
    have hp : p ≠ q := by rintro rfl; exact hy rfl
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hp
    refine (mul_le_mul_of_nonneg_right (min_le_right _ _) (Real.sqrt_nonneg _)).trans
      (separate (i := .inr (i, p i)) (j := .inr (i, q i)) (by simp [hi]) _ _ ?_ ?_)
    · simp [X_table, hi]
    · simp [X_table, hi.symm]
  · refine (mul_le_mul_of_nonneg_right (min_le_left _ _) (Real.sqrt_nonneg _)).trans
      (separate (i := .inl (.inl s)) (j := .inl (.inl k)) (by simp [h]) _ _ ?_ ?_)
    · simp [X_query, h]
    · simp [X_query, Ne.symm h]

theorem code_radius (R : ℝ) (p : Fin n → Fin n) (s : Fin n) : 1 ≤ ‖X R p s‖ := by
  have h := PiLp.norm_apply_le (X R p s) (.inl (.inl s))
  simpa [X_query] using h

private abbrev Samples (n : ℕ) := Option ((Fin n → Fin n) × Fin n)

private def source (R : ℝ) : Samples n → State n
  | none => 0
  | some (p,s) => X R p s

private def target (R M : ℝ) : Samples n → State n
  | none => 0
  | some (p,s) => (M * min 1 (scale n R)) • unitVec (ans (p (p s)))

private theorem target_bound (hr : 0 ≤ R) (hm : 0 ≤ M) (i j : Samples n) :
    ‖target R M i - target R M j‖ ≤ M * ‖source R i - source R j‖ := by
  have hd : 0 ≤ M * min 1 (scale n R) :=
    mul_nonneg hm (le_min zero_le_one (scale_nonneg n hr))
  have hz (p : Fin n → Fin n) (s : Fin n) :
      ‖target R M (some (p,s)) - target R M none‖ ≤
        M * ‖source R (some (p,s)) - source R none‖ := by
    simp only [source, target, sub_zero, norm_smul, unit_norm, mul_one, Real.norm_of_nonneg hd]
    exact mul_le_mul_of_nonneg_left ((min_le_left _ _).trans (code_radius R p s)) hm
  rcases i with _ | ⟨p,s⟩ <;> rcases j with _ | ⟨q,k⟩
  · simp
  · rw [norm_sub_rev, norm_sub_rev (source R none)]
    exact hz q k
  · exact hz p s
  · simp only [source, target]
    by_cases h : p (p s) = q (q k)
    · rw [h, sub_self, norm_zero]
      exact mul_nonneg hm (norm_nonneg _)
    · rw [← smul_sub, norm_smul, Real.norm_of_nonneg hd, unit_sub (by simp [ans, h]), mul_assoc]
      exact mul_le_mul_of_nonneg_left (code_distance R p q s k h) hm

theorem extension (n : ℕ) (hr : 0 ≤ R) (hm : 0 ≤ M) :
    ∃ f : State n → State n, f 0 = 0 ∧
      (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
      ∀ p s, f (X R p s) = (M * min 1 (scale n R)) • unitVec (ans (p (p s))) := by
  obtain ⟨f, hf, hl⟩ := FiniteExtension.extend hm (source (n := n) R)
    (target R M) (target_bound hr hm)
  exact ⟨f, hf none, hl, fun p s => hf (some (p,s))⟩

theorem witness (n : ℕ) (hr : 0 ≤ R) (hm : 0 ≤ M) :
    ∃ f : State n → State n, f 0 = 0 ∧
      (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
      (∀ p s j, read j (OneLayer.finalState (layer n R) f embed p s) =
        if j = p (p s) then M * min 1 (R / (n + 1 : ℝ)) else 0) ∧
      Solves R f (M * min 1 (R / (n + 1 : ℝ))) := by
  obtain ⟨f, hz, hl, hf⟩ := extension n hr hm
  have score (p : Fin n → Fin n) (s j : Fin n) :
      read j (OneLayer.finalState (layer n R) f embed p s) =
        if j = p (p s) then M * min 1 (R / (n + 1 : ℝ)) else 0 := by
    change read j (X R p s + f (X R p s)) = _
    rw [map_add, read_X, zero_add, hf, map_smul]
    simp [read, unitVec, ans, EuclideanSpace.single, scale, mul_ite]
  refine ⟨f, hz, hl, score, ?_⟩
  intro p s j hj
  dsimp only
  rw [score, score, ite_eq_left rfl, ite_eq_right hj, sub_zero]

/-- All feasible real lower bounds on the margin, including zero when a budget vanishes. -/
def margins (n : ℕ) (R M : ℝ) : Set ℝ :=
  {g | ∃ f : State n → State n, f 0 = 0 ∧
    (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧ Solves R f g}

theorem maximum (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M) :
    IsGreatest (margins n R M) (M * min 1 (R / (n + 1 : ℝ))) := by
  obtain ⟨f, hz, hl, _, hs⟩ := witness n hr hm
  refine ⟨⟨f, hz, hl, hs⟩, ?_⟩
  rintro g ⟨u, _, hu, sol⟩
  exact lipschitz_upper hn hr hm hu sol

theorem supremum (hn : 2 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M) :
    sSup (margins n R M) = M * min 1 (R / (n + 1 : ℝ)) :=
  (maximum hn hr hm).csSup_eq

end AttentionHead.OneHead.Lip
