module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.OneHeadUpper
import all Math.AttentionHead.OneHeadLabelRectangle
import all Math.AttentionHead.OneHeadComparison
public import Math.AttentionHead.OneHeadLabelMargin
public import Math.AttentionHead.OneHeadComparison

/-! Appendix F specialized to the two lookups of Theorem 2. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

variable {n : ℕ} {R M M' : ℝ}

abbrev twoHop (n : ℕ) : Label n := fun p s => p (p s)

theorem twoHop_margins (n : ℕ) (R M M' : ℝ) :
    smoothMargins (twoHop n) R M M' = OneHead.smoothMargins n R M M' := by
  unfold smoothMargins OneHead.smoothMargins twoHop
  simp only [twoHop_iff]

/-- The fourth corner is exactly the simultaneous edit used in the original proof. -/
theorem twoHop_rectangle {s a b : Fin n} (sa : s ≠ a) (sb : s ≠ b) (ab : a ≠ b) :
    ∃ A : Rectangle (twoHop n),
      A.s = s ∧ edits A.p A.q = {s} ∧ edits A.p A.r = {a,b} ∧
      combine A.p A.q A.r = flipRows A.q a b ∧
      twoHop n A.p s = a ∧ twoHop n A.q s = b ∧ twoHop n A.r s = b ∧
      twoHop n (combine A.p A.q A.r) s = a := by
  let p := Function.update (id : Fin n → Fin n) s a
  let q := Function.update p s b
  let r := flipRows p a b
  have ps : p s = a := by simp [p]
  have pa : p a = a := by simp [p, sa.symm]
  have pb : p b = b := by simp [p, sb.symm]
  have qs : q s = b := by simp [q]
  have e₁ : edits p q = {s} := by
    ext i
    by_cases h : i = s
    · subst i; simp [edits, ps, qs, ab.symm]
    · simp [edits, q, h]
  have e₂ : edits p r = {a,b} := by
    ext i
    by_cases ha : i = a
    · subst i; simp [edits, r, flipRows, ab, ab.symm, pa]
    by_cases hb : i = b
    · subst i; simp [edits, r, flipRows, ab, pb]
    · simp [edits, r, flipRows, ha, hb]
  have hd : Disjoint (edits p q) (edits p r) := by
    rw [e₁, e₂]; simp [sa, sb]
  have both : combine p q r = flipRows q a b := by
    funext i
    by_cases h : i = s
    · subst i; simp [combine, flipRows, ps, qs, sa, sb, ab.symm]
    · by_cases ha : i = a
      · subst i; simp [combine, q, sa.symm, r, flipRows, ab]
      by_cases hb : i = b
      · subst i; simp [combine, q, sb.symm, r, flipRows]
      · simp [combine, q, r, flipRows, h, ha, hb]
  have x₀ : twoHop n p s = a := by simp [twoHop, ps, pa]
  have x₁ : twoHop n q s = b := by simp [twoHop, q, sb.symm, pb]
  have x₂ : twoHop n r s = b := by simp [twoHop, r, flipRows, sa, sb, ps, ab]
  have x₃ : twoHop n (combine p q r) s = a := by
    rw [both]; simp [twoHop, flipRows, sa, sb, qs]
  exact ⟨⟨p, q, r, s, hd, by rw [x₀, x₁]; exact ab, x₂.trans x₁.symm, x₃.trans x₀.symm⟩,
    rfl, e₁, e₂, both, x₀, x₁, x₂, x₃⟩

theorem twoHop_factor (hn : 3 ≤ n) :
    ∃ A : Rectangle (twoHop n),
      (edits A.p A.q).card = 1 ∧ (edits A.p A.r).card = 2 ∧ A.factor = 1 := by
  let s : Fin n := ⟨0, by omega⟩
  let a : Fin n := ⟨1, by omega⟩
  let b : Fin n := ⟨2, by omega⟩
  have ab : a ≠ b := by simp [a,b]
  obtain ⟨A, _, e₁, e₂, _⟩ := twoHop_rectangle (s := s) (by simp [s,a]) (by simp [s,b]) ab
  refine ⟨A, ?_⟩
  rw [Rectangle.factor, e₁, e₂, Finset.card_singleton, Finset.card_pair ab]
  norm_num

/-- The generic interpolation lower bound and the curvature coefficient of Theorem 2. -/
theorem twoHop_bounds (hn : 3 ≤ n) (hr : 0 < R) (hu : R / (n + 1 : ℝ) ≤ 1)
    (hm : 0 ≤ M) (hc : 0 ≤ M') :
    let t := R / (n + 1 : ℝ)
    let G := sSup (OneHead.smoothMargins n R M M')
    min (M * t / 12) (M' * t^2 / 120) ≤ G ∧ G ≤ min (M * t) (M' * t^2) := by
  obtain ⟨A, _, _, hA⟩ := twoHop_factor hn
  have ht : 0 < scale n R := by unfold scale; positivity
  have h := A.smooth_bounds (by omega) ht hu hm hc
  dsimp only at h
  rw [twoHop_margins, hA, one_mul] at h
  exact h

/-- The rectangle argument itself has no small-scale restriction. -/
theorem twoHop_curvature (hn : 3 ≤ n) (hr : 0 ≤ R) {g : ℝ}
    (D : SmoothResidualMLP (State n)) (hd : 1 + R ≤ D.radius)
    (hs : OneHead.Solves R D.f g) :
    g ≤ D.curvature * (R / (n + 1 : ℝ))^2 := by
  obtain ⟨A, _, _, hA⟩ := twoHop_factor hn
  have h := A.curvature hr D hd (twoHop_iff.mpr hs)
  rw [hA, one_mul] at h
  exact h

/-- Recover the upper half of the original comparison at every scale using the
generic rectangle and the original two-distance Lipschitz estimate. -/
theorem twoHop_upper (hn : 3 ≤ n) (hr : 0 ≤ R) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    sSup (OneHead.smoothMargins n R M M') ≤
      min (sSup (Lip.margins n R M)) (M' * (R / (n + 1 : ℝ))^2) := by
  have hz := zero_mem (twoHop n) hr hm hc
  rw [twoHop_margins] at hz
  rw [Lip.supremum (by omega) hr hm]
  apply csSup_le ⟨_, hz⟩
  rintro g ⟨D,hd,hl,hk,hs⟩
  have rad (p s) : ‖X R p s‖ ≤ D.radius := (row_bound hr p s (Fin.last n)).trans hd
  refine le_min ?_ ((twoHop_curvature hn hr D hd hs).trans
    (mul_le_mul_of_nonneg_right hk (sq_nonneg _)))
  exact (upper_on_codes (by omega) hr D.lipschitz_nonneg
    (fun p q s k => D.map_lipschitz (rad p s) (rad q k)) hs).trans
      (mul_le_mul_of_nonneg_right hl (le_min zero_le_one (scale_nonneg n hr)))

end AttentionHead.OneHead.Labels
