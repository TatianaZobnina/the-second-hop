module

public import Math.AttentionHead.HessianBounds

/-! # Full-row bounds before separating the query from the keys -/

public section
noncomputable section
namespace AttentionHead.Regroup

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Every visible key contributes, including the query row. Only the
nonnegative upper estimate for the distinct-key sum includes the diagonal. -/
theorem hessian (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x v w : ι → E) [DecidableEq ι] (j : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let α := weight B (x j) x
    let m := fun a : ι → E => ∑ k, α k * ‖a k‖
    ‖head_hessian_action B V x v w j‖ ≤
      K * ‖v j‖ * ‖w j‖ + K * ‖v j‖ * m w + K * ‖w j‖ * m v +
      K / 2 * (∑ k, α k * ‖v k‖ * ‖w k‖) + K / 2 * m v * m w := by
  intro K α m
  have hK : 0 ≤ K := by positivity [K]
  have hα (k : ι) : 0 < α k := weight_pos B (x j) x k
  have d3 : ‖head_hessian_query_query_formula B V x v w j‖ ≤ K * ‖v j‖ * ‖w j‖ := by
    refine (head_hessian_query_query_formula_norm_le B V x v w j R β ρ
      hR hβ hρ hV hB hx).trans ?_
    gcongr
    dsimp [K]
    apply sub_nonneg.mp
    ring_nf
    positivity
  have d4 (a b : ι → E) :
      ‖∑ k, head_hessian_query_key_formula B V x a b j k‖ ≤ K * ‖a j‖ * m b := by
    refine (norm_sum_le _ _).trans ?_
    unfold m
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro k _
    refine (head_hessian_query_key_formula_norm_le B V x a b j k R β ρ
      hR hβ hρ hV hB hx).trans_eq ?_
    dsimp [K, α]
    ring
  have d5 : ‖∑ k, head_hessian_key_diagonal_formula B V x v w j k‖ ≤
      K / 2 * (∑ k, α k * ‖v k‖ * ‖w k‖) := by
    refine (norm_sum_le _ _).trans ?_
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro k _
    refine (head_hessian_key_diagonal_formula_norm_le B V x v w j k R β ρ
      hR hβ hρ hV hB hx).trans ?_
    have hk := hα k
    change 2 * R * β * ρ * (1 + β * ρ ^ 2) * α k * ‖v k‖ * ‖w k‖ ≤ _
    dsimp [K]
    apply sub_nonneg.mp
    ring_nf
    positivity
  have d6 : ‖∑ k, ∑ l, if k ≠ l then
      head_hessian_key_cross_formula B V x v w j k l else 0‖ ≤ K / 2 * m v * m w := by
    refine (norm_sum_le _ _).trans ?_
    unfold m
    conv_rhs => lhs; rw [Finset.mul_sum]
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro k _
    refine (norm_sum_le _ _).trans ?_
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro l _
    split
    · rename_i hkl
      refine (head_hessian_key_cross_formula_norm_le B V x v w j k l hkl R β ρ
        hR hβ hρ hV hB hx).trans_eq ?_
      dsimp [K, α]
      ring
    · rw [norm_zero]
      have hk := hα k
      have hl := hα l
      positivity
  rw [head_hessian_action_eq_explicit_blocks]
  refine (norm_add_le _ _).trans (add_le_add ?_ d6)
  refine (norm_add_le _ _).trans (add_le_add ?_ d5)
  refine (norm_add_le _ _).trans (add_le_add ?_ (d4 w v))
  exact (norm_add_le _ _).trans (add_le_add d3 (d4 v w))

end AttentionHead.Regroup
