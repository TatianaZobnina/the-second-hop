module

import Mathlib.Tactic.FinCases
import all Math.AttentionHead.SwiGLULowerFinite
import all Math.AttentionHead.SwiGLUCoordinate
import all Math.AttentionHead.SwiGLUFiniteDepth
import all Math.AttentionHead.SwiGLU
import all Math.AttentionHead.MLPFiniteDepth
import all Math.AttentionHead.RegroupNumeric
import all Math.AttentionHead.RegroupBudgets
public import Math.AttentionHead.SwiGLULowerFinite
public import Math.AttentionHead.RegroupNumeric

/-! # Applying both certified bounds to the same Appendix D decoder -/

public section
noncomputable section
namespace AttentionHead.Regroup.Budgets

open SwiGLULower FiniteCausalSwiGLUData FiniteCausalSmoothMLPData

theorem model_delta (i : Fin 2) :
    2 * (model (by decide : 0 < 5)).beta i *
      ((model (by decide : 0 < 5)).rho i.castSucc) ^ 2 ≤ delta := by
  change 2 * (1 / 20 : ℝ) * (stateRadius i.castSucc) ^ 2 ≤ _
  refine le_trans ?_ delta_box.1
  fin_cases i <;> norm_num [stateRadius, Fin.ext_iff]

theorem model_caps :
    (model (by decide : 0 < 5)).coefficients.Below common 2 := by
  have hp : 0 < 5 := by decide
  have below : (model hp).coefficients.Below (cap 0.21544346900) 2 := by
    intro i hi
    let j : Fin 2 := ⟨i, hi⟩
    have hcount := head_count hp j
    obtain ⟨h1, h2, h3⟩ := weight_norms hp j
    simp only [coefficients, RNat, betaNat, extendFiniteLayerParameter, dite_eq_left hi,
      rhoNat_eq_of_le _ i hi.le, layersNat, extendCausalSmoothMLPLayers_of_lt _ _ _ i hi,
      smoothMLPData, FiniteCausalSwiGLUData.layers, swigluSmoothResidualMLP]
    simp only [← show j = (⟨i, hi⟩ : Fin 2) from rfl, hcount, h1, h2, h3]
    rcases (show i = 0 ∨ i = 1 by omega) with rfl | rfl <;>
      norm_num [model, stateRadius, localRadius, Fin.ext_iff, cap, rho, lip, localR,
        beta, value, prod, pad, j]
  intro i hi
  obtain ⟨a, b, d, e, f, g, h⟩ := below i hi
  obtain ⟨A, B, D, E, F, G, I⟩ := cap_mono weight_box.1 i hi
  exact ⟨a.trans A, b.trans B, d.trans D, e.trans E, f.trans F, g.trans G, h.trans I⟩

theorem decoder_bounds : margin 5 ≤ original ∧ margin 5 ≤ improved := by
  have hp : 0 < 5 := by decide
  have hl : 4 * Real.exp delta ≤ ((5 + 1 : ℕ) : ℝ) := by norm_num; exact length_ok
  constructor
  · have h := pcSwiGLUDecoder_margin_coordinate_caps (by decide : 5 ≤ 5) (by decide)
      (model hp) embed readout (margin 5) delta hl model_delta embed_bound le_rfl
      readout_bound (finite_solves hp) common model_caps
    simpa only [original, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat, show (5 : ℝ) + 1 = 6 by
      norm_num] using h
  · have h := swiglu_margin_caps (by decide : 5 ≤ 5) (by decide)
      (model hp) embed readout (margin 5) delta hl model_delta embed_bound le_rfl
      readout_bound (finite_solves hp) common model_caps
    simpa only [improved, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat, show (5 : ℝ) + 1 = 6 by
      norm_num] using h

theorem certified : margin 5 < 5.7631 ∧ improved < original ∧ original < 28.1964 := by
  obtain ⟨l, u, _, v⟩ := bounds
  exact ⟨decoder_bounds.2.trans_lt (v.trans (by norm_num)), v.trans ((by norm_num :
    (5.76301588 : ℝ) < 28.19637440).trans l), u.trans (by norm_num)⟩

end AttentionHead.Regroup.Budgets
