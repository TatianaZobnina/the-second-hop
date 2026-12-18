module

import all Math.AttentionHead.RegroupBudgets
import all Math.AttentionHead.SwiGLUCoordinate
import all Math.AttentionHead.MLPResidual
public import Math.AttentionHead.RegroupBudgets

/-! # Certified rounding intervals for the common-budget comparison at N = 6 -/

public section
noncomputable section
namespace AttentionHead.Regroup.Budgets

set_option maxHeartbeats 2000000 in
-- Evaluate the two rational endpoint recurrences exactly in the kernel.
theorem endpoints :
    78.60806381 ≤ ((cap 0.21544346900).state 2).2.2 ∧
    ((cap 0.21544346901).state 2).2.2 ≤ 78.60806382 ∧
    16.06658759 ≤ (state (cap 0.21544346900) 2).2.2 ∧
    (state (cap 0.21544346901) 2).2.2 ≤ 16.06658760 := by
  norm_num [PaperCoefficients.state, smoothMLPPaperRecurrence, smoothMLPPaperStep,
    state, recurrence, step, cap, rho, lip, localR, prod, value, beta, pad]

theorem cap_nonneg {w : ℝ} (hw : 0 ≤ w) : (cap w).Nonneg := by
  intro i
  have hr : 0 ≤ rho i := by
    unfold rho
    split <;> norm_num [lip, localR, prod, value, pad]
  dsimp [cap, lip, localR, prod, beta, value, pad]
  exact ⟨by positivity, by positivity, by positivity, by positivity, by positivity,
    by positivity, by positivity⟩

theorem cap_mono {u v : ℝ} (h : u ≤ v) : (cap u).Below (cap v) 2 := by
  intro i _
  refine ⟨le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, ?_, le_rfl⟩
  have hr : 0 ≤ rho i := by
    unfold rho
    split <;> norm_num [lip, localR, prod, value, pad]
  dsimp [cap, prod, localR, value, pad]
  gcongr

def common := cap weight
def original : ℝ := 8 * (common.state 2).2.2 * Real.exp (2 * delta) / 6 ^ 2
def improved : ℝ := 8 * (state common 2).2.2 * Real.exp (2 * delta) / 6 ^ 2

theorem theta_boxes :
    78.60806381 ≤ (common.state 2).2.2 ∧ (common.state 2).2.2 ≤ 78.60806382 ∧
    16.06658759 ≤ (state common 2).2.2 ∧ (state common 2).2.2 ≤ 16.06658760 := by
  obtain ⟨l, u, l', u'⟩ := endpoints
  have hl := cap_nonneg (by norm_num : (0 : ℝ) ≤ 0.21544346900)
  have hw := cap_nonneg ((by norm_num : (0 : ℝ) ≤ 0.21544346900).trans weight_box.1)
  have lo := cap_mono weight_box.1
  have hi := cap_mono weight_box.2
  exact ⟨l.trans (PaperCoefficients.state_mono hl lo).2.2,
    (PaperCoefficients.state_mono hw hi).2.2.trans u,
    l'.trans (state_mono hl lo).2.2, (state_mono hw hi).2.2.trans u'⟩

theorem bounds :
    28.19637440 < original ∧ original < 28.19637445 ∧
    5.76301586 < improved ∧ improved < 5.76301588 := by
  obtain ⟨l, u, l', u'⟩ := theta_boxes
  obtain ⟨e, f⟩ := exp_box
  unfold original improved
  have hp := (by norm_num : (0 : ℝ) ≤ 78.60806381).trans l
  have hq := (by norm_num : (0 : ℝ) ≤ 16.06658759).trans l'
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact lt_of_lt_of_le (b := 8 * 78.60806381 * 1.614130646 / 6 ^ 2) (by norm_num) (by gcongr)
  · exact lt_of_le_of_lt (b := 8 * 78.60806382 * 1.614130648 / 6 ^ 2) (by gcongr) (by norm_num)
  · exact lt_of_lt_of_le (b := 8 * 16.06658759 * 1.614130646 / 6 ^ 2) (by norm_num) (by gcongr)
  · exact lt_of_le_of_lt (b := 8 * 16.06658760 * 1.614130648 / 6 ^ 2) (by gcongr) (by norm_num)

/-- Nearest four decimals and directed upper rounding have different meanings. -/
theorem rounding :
    |original - 28.1964| < 0.00005 ∧ |improved - 5.7630| < 0.00005 ∧
    original < 28.1964 ∧ 5.7630 < improved ∧ improved < 5.7631 ∧
    4.892 * improved < original ∧ original < 4.893 * improved := by
  obtain ⟨l, u, l', u'⟩ := bounds
  simp only [abs_lt]
  constructor <;> repeat' first | constructor | linarith

end AttentionHead.Regroup.Budgets
