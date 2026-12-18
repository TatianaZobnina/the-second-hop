/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.GradientHessian

/-!
# Norm bounds for the full attention-head Hessian

Combine the D3--D6 block estimates into the paper's full Hessian estimate (H).
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The D3 query-query block estimate, with arbitrary direction norms. -/
theorem head_hessian_query_query_formula_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖head_hessian_query_query_formula B V x a b j‖ ≤
      8 * R * β ^ 2 * ρ ^ 3 * ‖a j‖ * ‖b j‖ := by
  simpa only [head_hessian_query_query_formula,
    ← head_hessian_query_query_block_eq] using
    output_query_mixed_deriv_norm_le_general B V (x j) (a j) (b j) x
      R β ρ hR hβ hρ hV hB hx

/-- The D4 query-key block estimate, with arbitrary direction norms. -/
theorem head_hessian_query_key_formula_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j k : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ m, ‖x m‖ ≤ ρ) :
    ‖head_hessian_query_key_formula B V x a b j k‖ ≤
      4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) *
        weight B (x j) x k * ‖a j‖ * ‖b k‖ := by
  classical
  simpa only [head_hessian_query_key_formula,
    ← head_hessian_query_key_block_eq] using
    output_query_key_mixed_deriv_norm_le_general B V (x j) (a j) x k (b k)
      R β ρ hR hβ hρ hV hB (hx j) hx

/-- The D5 diagonal key-key block estimate for arbitrary directions. -/
theorem head_hessian_key_diagonal_formula_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j k : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ m, ‖x m‖ ≤ ρ) :
    ‖head_hessian_key_diagonal_formula B V x a b j k‖ ≤
      2 * R * β * ρ * (1 + β * ρ ^ 2) *
        weight B (x j) x k * ‖a k‖ * ‖b k‖ := by
  classical
  simpa only [head_hessian_key_diagonal_formula,
    ← head_hessian_key_diagonal_block_eq] using
    output_key_second_deriv_norm_le_general B V (x j) x k (a k) (b k)
      R β ρ hR hβ hρ hV hB (hx j) hx

/-- The D6 distinct-key block estimate for arbitrary directions. -/
theorem head_hessian_key_cross_formula_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E)
    (j k m : ι) (hkm : k ≠ m) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ r, ‖x r‖ ≤ ρ) :
    ‖head_hessian_key_cross_formula B V x a b j k m‖ ≤
      2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) *
        weight B (x j) x k * weight B (x j) x m * ‖a k‖ * ‖b m‖ := by
  classical
  simpa only [head_hessian_key_cross_formula,
    ← head_hessian_key_cross_block_eq B V x a b j k m hkm] using
    output_key_cross_second_deriv_norm_le_general B V (x j) x k m hkm
      (a k) (b m) R β ρ hR hβ hρ hV hB (hx j) hx

omit [Nonempty ι] in
/-- Splitting a weighted direction norm separates the query position from the
other positions measured by `head_sigma`. -/
theorem head_weighted_norm_sum_eq_sigma (B : BilinearLogit (E := E))
    (q : E) (x a : ι → E) [DecidableEq ι] (j : ι) :
    (∑ k : ι, weight B q x k * ‖a k‖) =
      weight B q x j * ‖a j‖ + head_sigma B q x a j := by
  classical
  let f : ι → ℝ := fun k => weight B q x k * ‖a k‖
  have hsigma : head_sigma B q x a j = ∑ k ∈ Finset.univ.erase j, f k := by
    have hge : (∑ k ∈ Finset.univ.erase j, (if k = j then 0 else f k)) =
        ∑ k : ι, (if k = j then 0 else f k) := by
      simp
    have hge' : (∑ k ∈ Finset.univ.erase j, (if k = j then 0 else f k)) =
        ∑ k ∈ Finset.univ.erase j, f k := by
      apply Finset.sum_congr rfl
      intro k hk
      simp [(Finset.mem_erase.mp hk).1]
    unfold head_sigma
    simpa [f] using hge.symm.trans hge'
  rw [hsigma]
  rw [← Finset.sum_erase_add (s := Finset.univ) (f := f) (Finset.mem_univ j)]
  simp [f, add_comm]

omit [Nonempty ι] in
/-- Separate one distinguished index from a finite sum. -/
theorem sum_eq_query_add_off (f : ι → ℝ) [DecidableEq ι] (j : ι) :
    (∑ k : ι, f k) = f j + ∑ k : ι, if k = j then 0 else f k := by
  classical
  have hoff : (∑ k : ι, if k = j then 0 else f k) =
      ∑ k ∈ Finset.univ.erase j, f k := by
    have hge : (∑ k ∈ Finset.univ.erase j, (if k = j then 0 else f k)) =
        ∑ k : ι, (if k = j then 0 else f k) := by
      simp
    have hge' : (∑ k ∈ Finset.univ.erase j, (if k = j then 0 else f k)) =
        ∑ k ∈ Finset.univ.erase j, f k := by
      apply Finset.sum_congr rfl
      intro k hk
      simp [(Finset.mem_erase.mp hk).1]
    exact hge.symm.trans hge'
  calc
    (∑ k : ι, f k) = (∑ k ∈ Finset.univ.erase j, f k) + f j :=
      (Finset.sum_erase_add (Finset.univ) f (Finset.mem_univ j)).symm
    _ = f j + ∑ k : ι, if k = j then 0 else f k := by rw [← hoff]; ring

/-- Full Hessian estimate (H), obtained by assembling the D3--D6 blocks.
The off-query weighted sums are exactly `head_sigma` as in the paper. -/
theorem head_hessian_action_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) [DecidableEq ι] (j : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖head_hessian_action B V x a b j‖ ≤
      (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * ‖a j‖ * ‖b j‖ +
          2 * ‖a j‖ * head_sigma B (x j) x b j +
          2 * ‖b j‖ * head_sigma B (x j) x a j +
          (∑ k : ι, if k = j then 0 else
            weight B (x j) x k * ‖a k‖ * ‖b k‖) +
          head_sigma B (x j) x a j * head_sigma B (x j) x b j) := by
  classical
  let K : ℝ := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
  let α : ι → ℝ := fun k => weight B (x j) x k
  let σa : ℝ := head_sigma B (x j) x a j
  let σb : ℝ := head_sigma B (x j) x b j
  let τ : ℝ := ∑ k : ι, if k = j then 0 else α k * ‖a k‖ * ‖b k‖
  have hK0 : 0 ≤ K := by positivity [K]
  have hX : 0 ≤ β * ρ ^ 2 := mul_nonneg hβ (sq_nonneg ρ)
  have hjw : α j ≤ 1 := by
    rw [← sum_weight_eq_one B (x j) x]
    exact Finset.single_le_sum (fun k hk => le_of_lt (weight_pos B (x j) x k))
      (Finset.mem_univ j)
  have hsigA : (∑ k : ι, α k * ‖a k‖) = α j * ‖a j‖ + σa := by
    simpa [α, σa] using head_weighted_norm_sum_eq_sigma B (x j) x a j
  have hsigB : (∑ k : ι, α k * ‖b k‖) = α j * ‖b j‖ + σb := by
    simpa [α, σb] using head_weighted_norm_sum_eq_sigma B (x j) x b j
  have hpair : (∑ k : ι, α k * ‖a k‖ * ‖b k‖) = α j * ‖a j‖ * ‖b j‖ + τ := by
    simpa [α, τ] using sum_eq_query_add_off
      (fun k => weight B (x j) x k * ‖a k‖ * ‖b k‖) j
  have hD3 : ‖head_hessian_query_query_formula B V x a b j‖ ≤
      K * ‖a j‖ * ‖b j‖ := by
    have hcoeff : 8 * R * β ^ 2 * ρ ^ 3 ≤ K := by
      dsimp [K]
      nlinarith [hX, mul_nonneg (mul_nonneg hR hβ) hρ]
    calc
      _ ≤ 8 * R * β ^ 2 * ρ ^ 3 * ‖a j‖ * ‖b j‖ :=
        head_hessian_query_query_formula_norm_le B V x a b j R β ρ
          hR hβ hρ hV hB hx
      _ ≤ K * ‖a j‖ * ‖b j‖ := by
        gcongr
  have hD4a : ‖∑ k : ι, head_hessian_query_key_formula B V x a b j k‖ ≤
      K * ‖a j‖ * (α j * ‖b j‖ + σb) := by
    calc
      _ ≤ ∑ k : ι, ‖head_hessian_query_key_formula B V x a b j k‖ := norm_sum_le _ _
      _ ≤ ∑ k : ι, K * α k * ‖a j‖ * ‖b k‖ := by
        apply Finset.sum_le_sum
        intro k hk
        simpa [K, α, mul_assoc, mul_left_comm, mul_comm] using
          head_hessian_query_key_formula_norm_le B V x a b j k R β ρ
            hR hβ hρ hV hB hx
      _ = K * ‖a j‖ * (∑ k : ι, α k * ‖b k‖) := by
        calc
          _ = ∑ k : ι, (K * ‖a j‖) * (α k * ‖b k‖) := by
            apply Finset.sum_congr rfl
            intro k hk
            ring
          _ = _ := by rw [Finset.mul_sum]
      _ = K * ‖a j‖ * (α j * ‖b j‖ + σb) := by rw [hsigB]
  have hD4b : ‖∑ k : ι, head_hessian_query_key_formula B V x b a j k‖ ≤
      K * ‖b j‖ * (α j * ‖a j‖ + σa) := by
    calc
      _ ≤ ∑ k : ι, ‖head_hessian_query_key_formula B V x b a j k‖ := norm_sum_le _ _
      _ ≤ ∑ k : ι, K * α k * ‖b j‖ * ‖a k‖ := by
        apply Finset.sum_le_sum
        intro k hk
        simpa [K, α, mul_assoc, mul_left_comm, mul_comm] using
          head_hessian_query_key_formula_norm_le B V x b a j k R β ρ
            hR hβ hρ hV hB hx
      _ = K * ‖b j‖ * (∑ k : ι, α k * ‖a k‖) := by
        calc
          _ = ∑ k : ι, (K * ‖b j‖) * (α k * ‖a k‖) := by
            apply Finset.sum_congr rfl
            intro k hk
            ring
          _ = _ := by rw [Finset.mul_sum]
      _ = K * ‖b j‖ * (α j * ‖a j‖ + σa) := by rw [hsigA]
  have hD5coeff : 2 * R * β * ρ * (1 + β * ρ ^ 2) ≤ K / 2 := by
    dsimp [K]
    nlinarith [hX, mul_nonneg (mul_nonneg hR hβ) hρ]
  have hD5 : ‖∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k‖ ≤
      (K / 2) * (α j * ‖a j‖ * ‖b j‖ + τ) := by
    calc
      _ ≤ ∑ k : ι, ‖head_hessian_key_diagonal_formula B V x a b j k‖ := norm_sum_le _ _
      _ ≤ ∑ k : ι, (K / 2) * α k * ‖a k‖ * ‖b k‖ := by
        apply Finset.sum_le_sum
        intro k hk
        calc
          _ ≤ (2 * R * β * ρ * (1 + β * ρ ^ 2)) * α k * ‖a k‖ * ‖b k‖ :=
            head_hessian_key_diagonal_formula_norm_le B V x a b j k R β ρ
              hR hβ hρ hV hB hx
          _ ≤ (K / 2) * α k * ‖a k‖ * ‖b k‖ := by
            have hαk : 0 < α k := by simpa [α] using weight_pos B (x j) x k
            have hnonneg : 0 ≤ α k * ‖a k‖ * ‖b k‖ := by positivity
            calc
              _ = (2 * R * β * ρ * (1 + β * ρ ^ 2)) *
                  (α k * ‖a k‖ * ‖b k‖) := by ring
              _ ≤ (K / 2) * (α k * ‖a k‖ * ‖b k‖) :=
                mul_le_mul_of_nonneg_right hD5coeff hnonneg
              _ = _ := by ring
      _ = (K / 2) * (∑ k : ι, α k * ‖a k‖ * ‖b k‖) := by
        calc
          _ = ∑ k : ι, (K / 2) * (α k * ‖a k‖ * ‖b k‖) := by
            apply Finset.sum_congr rfl
            intro k hk
            ring
          _ = _ := by rw [Finset.mul_sum]
      _ = (K / 2) * (α j * ‖a j‖ * ‖b j‖ + τ) := by rw [hpair]
  have hD6 :
      ‖∑ k : ι, ∑ m : ι, if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else 0‖ ≤
          (K / 2) * (α j * ‖a j‖ + σa) * (α j * ‖b j‖ + σb) := by
    have hcross : ∀ k m, ‖if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else (0 : E)‖ ≤
        (K / 2) * α k * α m * ‖a k‖ * ‖b m‖ := by
      intro k m
      by_cases hkm : k ≠ m
      · have hbound := head_hessian_key_cross_formula_norm_le B V x a b j k m hkm R β ρ
          hR hβ hρ hV hB hx
        have hbound' : ‖head_hessian_key_cross_formula B V x a b j k m‖ ≤
            (K / 2) * α k * α m * ‖a k‖ * ‖b m‖ := by
          calc
            _ ≤ 2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) *
                weight B (x j) x k * weight B (x j) x m * ‖a k‖ * ‖b m‖ := hbound
            _ = (K / 2) * α k * α m * ‖a k‖ * ‖b m‖ := by
              dsimp [K, α]
              ring
        rw [ite_eq_left hkm]
        exact hbound'
      · rw [ite_eq_right hkm]
        rw [norm_zero]
        have hαk : 0 ≤ α k := by
          dsimp [α]
          exact le_of_lt (weight_pos B (x j) x k)
        have hαm : 0 ≤ α m := by
          dsimp [α]
          exact le_of_lt (weight_pos B (x j) x m)
        positivity [hK0, hαk, hαm]
    have hdouble :
        (∑ k : ι, ∑ m : ι, α k * α m * ‖a k‖ * ‖b m‖) =
          (∑ k : ι, α k * ‖a k‖) * (∑ m : ι, α m * ‖b m‖) := by
      calc
        _ = ∑ k : ι, (α k * ‖a k‖) * (∑ m : ι, α m * ‖b m‖) := by
          apply Finset.sum_congr rfl
          intro k hk
          calc
            _ = ∑ m : ι, (α k * ‖a k‖) * (α m * ‖b m‖) := by
              apply Finset.sum_congr rfl
              intro m hm
              ring
            _ = (α k * ‖a k‖) * (∑ m : ι, α m * ‖b m‖) := by
              rw [← Finset.mul_sum]
        _ = _ := by rw [← Finset.sum_mul]
    calc
      _ ≤ ∑ k : ι, ‖∑ m : ι, if k ≠ m then
          head_hessian_key_cross_formula B V x a b j k m else 0‖ := norm_sum_le _ _
      _ ≤ ∑ k : ι, ∑ m : ι,
          (K / 2) * α k * α m * ‖a k‖ * ‖b m‖ := by
        apply Finset.sum_le_sum
        intro k hk
        calc
          _ ≤ ∑ m : ι, ‖if k ≠ m then
              head_hessian_key_cross_formula B V x a b j k m else (0 : E)‖ := norm_sum_le _ _
          _ ≤ ∑ m : ι, (K / 2) * α k * α m * ‖a k‖ * ‖b m‖ := by
            apply Finset.sum_le_sum
            intro m hm
            exact hcross k m
      _ = (K / 2) * (∑ k : ι, ∑ m : ι,
          α k * α m * ‖a k‖ * ‖b m‖) := by
        calc
          _ = ∑ k : ι, (K / 2) *
              (∑ m : ι, α k * α m * ‖a k‖ * ‖b m‖) := by
            apply Finset.sum_congr rfl
            intro k hk
            calc
              _ = ∑ m : ι, (K / 2) *
                  (α k * α m * ‖a k‖ * ‖b m‖) := by
                apply Finset.sum_congr rfl
                intro m hm
                ring
              _ = (K / 2) *
                  (∑ m : ι, α k * α m * ‖a k‖ * ‖b m‖) := by
                rw [← Finset.mul_sum]
          _ = _ := by rw [← Finset.mul_sum]
      _ = (K / 2) * (α j * ‖a j‖ + σa) * (α j * ‖b j‖ + σb) := by
        rw [hdouble, hsigA, hsigB]
        ring
  rw [head_hessian_action_eq_explicit_blocks]
  let d3 : E := head_hessian_query_query_formula B V x a b j
  let d4a : E := ∑ k : ι, head_hessian_query_key_formula B V x a b j k
  let d4b : E := ∑ k : ι, head_hessian_query_key_formula B V x b a j k
  let d5 : E := ∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k
  let d6 : E := ∑ k : ι, ∑ m : ι, if k ≠ m then
    head_hessian_key_cross_formula B V x a b j k m else 0
  let terms : Fin 5 → E := ![d3, d4a, d4b, d5, d6]
  have hsumTerms : (∑ i : Fin 5, terms i) = d3 + d4a + d4b + d5 + d6 := by
    simp [terms, Fin.sum_univ_succ]
    abel
  have hnormTerms : (∑ i : Fin 5, ‖terms i‖) =
      ‖d3‖ + ‖d4a‖ + ‖d4b‖ + ‖d5‖ + ‖d6‖ := by
    simp [terms, Fin.sum_univ_succ]
    ring
  have htri : ‖d3 + d4a + d4b + d5 + d6‖ ≤
      ‖d3‖ + ‖d4a‖ + ‖d4b‖ + ‖d5‖ + ‖d6‖ := by
    calc
      _ = ‖∑ i : Fin 5, terms i‖ := by rw [hsumTerms]
      _ ≤ ∑ i : Fin 5, ‖terms i‖ := norm_sum_le _ _
      _ = _ := hnormTerms
  have hscalar :
      ‖head_hessian_query_query_formula B V x a b j‖ +
        ‖∑ k : ι, head_hessian_query_key_formula B V x a b j k‖ +
        ‖∑ k : ι, head_hessian_query_key_formula B V x b a j k‖ +
        ‖∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k‖ +
        ‖∑ k : ι, ∑ m : ι, if k ≠ m then
          head_hessian_key_cross_formula B V x a b j k m else 0‖ ≤
      K * (4 * ‖a j‖ * ‖b j‖ + 2 * ‖a j‖ * σb +
        2 * ‖b j‖ * σa + τ + σa * σb) := by
    let r3 : ℝ := ‖head_hessian_query_query_formula B V x a b j‖
    let r4a : ℝ := ‖∑ k : ι, head_hessian_query_key_formula B V x a b j k‖
    let r4b : ℝ := ‖∑ k : ι, head_hessian_query_key_formula B V x b a j k‖
    let r5 : ℝ := ‖∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k‖
    let r6 : ℝ := ‖∑ k : ι, ∑ m : ι, if k ≠ m then
      head_hessian_key_cross_formula B V x a b j k m else 0‖
    change r3 + r4a + r4b + r5 + r6 ≤ _
    have ha : 0 ≤ ‖a j‖ := norm_nonneg _
    have hb : 0 ≤ ‖b j‖ := norm_nonneg _
    have hα0all (k : ι) : 0 ≤ α k := by
      dsimp [α]
      exact le_of_lt (weight_pos B (x j) x k)
    have hsa : 0 ≤ σa := by
      dsimp [σa, head_sigma]
      apply Finset.sum_nonneg
      intro k hk
      by_cases hkj : k = j
      · rw [ite_eq_left hkj]
      · rw [ite_eq_right hkj]
        exact mul_nonneg (le_of_lt (weight_pos B (x j) x k)) (norm_nonneg _)
    have hsb : 0 ≤ σb := by
      dsimp [σb, head_sigma]
      apply Finset.sum_nonneg
      intro k hk
      by_cases hkj : k = j
      · rw [ite_eq_left hkj]
      · rw [ite_eq_right hkj]
        exact mul_nonneg (le_of_lt (weight_pos B (x j) x k)) (norm_nonneg _)
    have hta : 0 ≤ τ := by
      dsimp [τ]
      apply Finset.sum_nonneg
      intro k hk
      by_cases hkj : k = j
      · rw [ite_eq_left hkj]
      · rw [ite_eq_right hkj]
        exact mul_nonneg (mul_nonneg (hα0all k) (norm_nonneg _)) (norm_nonneg _)
    have hα0 : 0 ≤ α j := by
      dsimp [α]
      exact le_of_lt (weight_pos B (x j) x j)
    have haNonneg : 0 ≤ α j * ‖a j‖ := mul_nonneg hα0 ha
    have hbNonneg : 0 ≤ α j * ‖b j‖ := mul_nonneg hα0 hb
    have hpairNonneg : 0 ≤ α j * ‖a j‖ * ‖b j‖ :=
      mul_nonneg haNonneg hb
    have hdiagNonneg : 0 ≤ τ := hta
    have hKsa : 0 ≤ K * σa := mul_nonneg hK0 hsa
    have hKsb : 0 ≤ K * σb := mul_nonneg hK0 hsb
    have hKA : 0 ≤ K * ‖a j‖ := mul_nonneg hK0 ha
    have hKB : 0 ≤ K * ‖b j‖ := mul_nonneg hK0 hb
    have hD4a' : K * ‖a j‖ * (α j * ‖b j‖ + σb) ≤
        K * ‖a j‖ * ‖b j‖ + K * ‖a j‖ * σb := by
      have hαb : α j * ‖b j‖ ≤ ‖b j‖ := by
        simpa using mul_le_mul_of_nonneg_right hjw hb
      calc
        _ ≤ K * ‖a j‖ * (‖b j‖ + σb) :=
          mul_le_mul_of_nonneg_left (add_le_add hαb le_rfl) hKA
        _ = _ := by ring
    have hD4b' : K * ‖b j‖ * (α j * ‖a j‖ + σa) ≤
        K * ‖b j‖ * ‖a j‖ + K * ‖b j‖ * σa := by
      have hαa : α j * ‖a j‖ ≤ ‖a j‖ := by
        simpa using mul_le_mul_of_nonneg_right hjw ha
      calc
        _ ≤ K * ‖b j‖ * (‖a j‖ + σa) :=
          mul_le_mul_of_nonneg_left (add_le_add hαa le_rfl) hKB
        _ = _ := by ring
    have hKhalf0 : 0 ≤ K / 2 := by positivity
    have hD5' : K / 2 * (α j * ‖a j‖ * ‖b j‖ + τ) ≤
        K / 2 * (‖a j‖ * ‖b j‖ + τ) := by
      have hαab : α j * ‖a j‖ * ‖b j‖ ≤ ‖a j‖ * ‖b j‖ := by
        simpa [mul_assoc] using mul_le_mul_of_nonneg_right hjw
          (mul_nonneg ha hb)
      exact mul_le_mul_of_nonneg_left
        (add_le_add hαab le_rfl) hKhalf0
    have hD6' : K / 2 * (α j * ‖a j‖ + σa) *
        (α j * ‖b j‖ + σb) ≤
        K / 2 * (‖a j‖ + σa) * (‖b j‖ + σb) := by
      have hαa : α j * ‖a j‖ ≤ ‖a j‖ := by
        simpa using mul_le_mul_of_nonneg_right hjw ha
      have hαb : α j * ‖b j‖ ≤ ‖b j‖ := by
        simpa using mul_le_mul_of_nonneg_right hjw hb
      have hfa : α j * ‖a j‖ + σa ≤ ‖a j‖ + σa := add_le_add hαa le_rfl
      have hfb : α j * ‖b j‖ + σb ≤ ‖b j‖ + σb := add_le_add hαb le_rfl
      have hfan : 0 ≤ α j * ‖a j‖ + σa := add_nonneg haNonneg hsa
      have hfbr : 0 ≤ ‖b j‖ + σb := add_nonneg hb hsb
      have hLowerB : 0 ≤ α j * ‖b j‖ + σb := add_nonneg hbNonneg hsb
      have hUpperA : 0 ≤ ‖a j‖ + σa := add_nonneg ha hsa
      have hprod := mul_le_mul hfa hfb hLowerB hUpperA
      simpa [mul_assoc] using mul_le_mul_of_nonneg_left hprod hKhalf0
    have h3' := hD3
    have h4a'' := hD4a.trans hD4a'
    have h4b'' := hD4b.trans hD4b'
    have h5' := hD5.trans hD5'
    have h6' := hD6.trans hD6'
    have hinner :
        ‖a j‖ * ‖b j‖ +
          (‖a j‖ * ‖b j‖ + ‖a j‖ * σb) +
          (‖b j‖ * ‖a j‖ + ‖b j‖ * σa) +
          (1 / 2 : ℝ) * (‖a j‖ * ‖b j‖ + τ) +
          (1 / 2 : ℝ) * (‖a j‖ + σa) * (‖b j‖ + σb) ≤
        4 * ‖a j‖ * ‖b j‖ + 2 * ‖a j‖ * σb +
          2 * ‖b j‖ * σa + τ + σa * σb := by
      have hterms1 := mul_nonneg ha hb
      have hterms2 := mul_nonneg ha hsb
      have hterms3 := mul_nonneg hb hsa
      have hterms4 := mul_nonneg hsa hsb
      have hsum : 0 ≤ ‖a j‖ * σb + ‖b j‖ * σa + τ + σa * σb := by
        positivity
      have hid :
          4 * ‖a j‖ * ‖b j‖ + 2 * ‖a j‖ * σb +
              2 * ‖b j‖ * σa + τ + σa * σb =
            (‖a j‖ * ‖b j‖ +
            (‖a j‖ * ‖b j‖ + ‖a j‖ * σb) +
            (‖b j‖ * ‖a j‖ + ‖b j‖ * σa) +
            (1 / 2 : ℝ) * (‖a j‖ * ‖b j‖ + τ) +
            (1 / 2 : ℝ) * (‖a j‖ + σa) * (‖b j‖ + σb)) +
              (1 / 2 : ℝ) * (‖a j‖ * σb + ‖b j‖ * σa + τ + σa * σb) := by ring
      rw [hid]
      exact le_add_of_nonneg_right
        (mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) hsum)
    have h3b : r3 ≤ K * ‖a j‖ * ‖b j‖ := by simpa [r3] using h3'
    have h4ab : r4a ≤ K * ‖a j‖ * ‖b j‖ + K * ‖a j‖ * σb := by
      simpa [r4a] using h4a''
    have h4bb : r4b ≤ K * ‖b j‖ * ‖a j‖ + K * ‖b j‖ * σa := by
      simpa [r4b] using h4b''
    have h5b : r5 ≤ K / 2 * (‖a j‖ * ‖b j‖ + τ) := by
      simpa [r5] using h5'
    have h6b : r6 ≤ K / 2 * (‖a j‖ + σa) * (‖b j‖ + σb) := by
      simpa [r6] using h6'
    let t3 : ℝ := K * ‖a j‖ * ‖b j‖
    let t4a : ℝ := K * ‖a j‖ * ‖b j‖ + K * ‖a j‖ * σb
    let t4b : ℝ := K * ‖b j‖ * ‖a j‖ + K * ‖b j‖ * σa
    let t5 : ℝ := K / 2 * (‖a j‖ * ‖b j‖ + τ)
    let t6 : ℝ := K / 2 * (‖a j‖ + σa) * (‖b j‖ + σb)
    have hsumUpper : r3 + r4a + r4b + r5 + r6 ≤ t3 + t4a + t4b + t5 + t6 := by
      dsimp [t3, t4a, t4b, t5, t6]
      gcongr
    calc
      _ ≤ t3 + t4a + t4b + t5 + t6 := hsumUpper
      _ = K * (‖a j‖ * ‖b j‖ +
          (‖a j‖ * ‖b j‖ + ‖a j‖ * σb) +
          (‖b j‖ * ‖a j‖ + ‖b j‖ * σa) +
          (1 / 2 : ℝ) * (‖a j‖ * ‖b j‖ + τ) +
          (1 / 2 : ℝ) * (‖a j‖ + σa) * (‖b j‖ + σb)) := by
        dsimp [t3, t4a, t4b, t5, t6]
        ring
      _ ≤ K * (4 * ‖a j‖ * ‖b j‖ + 2 * ‖a j‖ * σb +
          2 * ‖b j‖ * σa + τ + σa * σb) :=
        mul_le_mul_of_nonneg_left hinner hK0
  calc
    _ ≤ ‖d3‖ + ‖d4a‖ + ‖d4b‖ + ‖d5‖ + ‖d6‖ := by
      simpa [d3, d4a, d4b, d5, d6] using htri
    _ ≤ (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * ‖a j‖ * ‖b j‖ +
          2 * ‖a j‖ * head_sigma B (x j) x b j +
          2 * ‖b j‖ * head_sigma B (x j) x a j +
          (∑ k : ι, if k = j then 0 else
            weight B (x j) x k * ‖a k‖ * ‖b k‖) +
          head_sigma B (x j) x a j * head_sigma B (x j) x b j) := by
      change ‖head_hessian_query_query_formula B V x a b j‖ +
        ‖∑ k : ι, head_hessian_query_key_formula B V x a b j k‖ +
        ‖∑ k : ι, head_hessian_query_key_formula B V x b a j k‖ +
        ‖∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k‖ +
        ‖∑ k : ι, ∑ m : ι, if k ≠ m then
          head_hessian_key_cross_formula B V x a b j k m else 0‖ ≤ _
      simpa [K, σa, σb, τ, α] using hscalar

end AttentionHead

end
