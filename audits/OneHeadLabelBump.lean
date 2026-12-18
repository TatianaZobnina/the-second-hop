import Math.AttentionHead.OneHeadLabelBump

/- Appendix F, single center. Check the paper formula and both operator norms. -/
open AttentionHead.OneHead.Labels.Bump

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

example (c : E) {r : ℝ} (hr : 0 < r) :
    let φ := fun x : E => (max (1 - ‖x - c‖^2 / r^2) 0)^3
    ContDiff ℝ 2 φ ∧ φ c = 1 ∧ ∀ x,
      ‖fderiv ℝ φ x‖ ≤ 6 / r ∧ ‖fderiv ℝ (fderiv ℝ φ) x‖ ≤ 30 / r^2 ∧
      (‖x - c‖ = r → φ x = 0 ∧ fderiv ℝ φ x = 0 ∧ fderiv ℝ (fderiv ℝ φ) x = 0) := by
  rw [← funext (bump_eq c r)]
  exact ⟨smooth c r, center c r, fun x => ⟨deriv_bound c hr x, second_bound c hr x,
    fun hx => boundary hr hx⟩⟩

#print axioms AttentionHead.OneHead.Labels.Bump.bump_eq
#print axioms AttentionHead.OneHead.Labels.Bump.profile_smooth
#print axioms AttentionHead.OneHead.Labels.Bump.smooth
#print axioms AttentionHead.OneHead.Labels.Bump.center
#print axioms AttentionHead.OneHead.Labels.Bump.deriv_apply
#print axioms AttentionHead.OneHead.Labels.Bump.second_apply
#print axioms AttentionHead.OneHead.Labels.Bump.outside
#print axioms AttentionHead.OneHead.Labels.Bump.deriv_zero
#print axioms AttentionHead.OneHead.Labels.Bump.second_zero
#print axioms AttentionHead.OneHead.Labels.Bump.boundary
#print axioms AttentionHead.OneHead.Labels.Bump.deriv_bound
#print axioms AttentionHead.OneHead.Labels.Bump.second_bound
