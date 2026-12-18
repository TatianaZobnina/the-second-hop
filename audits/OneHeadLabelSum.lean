import Math.AttentionHead.OneHeadLabelSum

open AttentionHead.OneHead AttentionHead.OneHead.Labels

/- Check the displayed finite sum directly, including the outer scalar. -/
example {n : ℕ} (y : Label n) {R a : ℝ}
    (ht : 0 < scale n R) (hu : scale n R ≤ 1) (ha : 0 ≤ a) :
    let r := scale n R / 2
    let F := fun x : State n => a • ∑ i : Sample n,
      (max (1 - ‖x - code R i‖^2 / r^2) 0)^3 • unitVec (ans (y i.1 i.2))
    ContDiff ℝ 2 F ∧ F 0 = 0 ∧ ∀ x,
      ‖fderiv ℝ F x‖ ≤ 6 * a / r ∧ ‖fderiv ℝ (fderiv ℝ F) x‖ ≤ 30 * a / r^2 := by
  dsimp only
  simp only [← Bump.bump_eq, ← interpolate_eq]
  exact ⟨interpolate_smooth y R a, interpolate_zero y ht hu a, interpolate_bounds y ht hu ha⟩

#print axioms Labels.interpolate_eq
#print axioms Labels.interpolate_smooth
#print axioms Labels.interpolate_code
#print axioms Labels.local_zero
#print axioms Labels.local_term
#print axioms Labels.interpolate_zero
#print axioms Labels.interpolate_bounds
#print axioms Labels.amplitude_bounds
#print axioms Labels.interpolate_budgets
