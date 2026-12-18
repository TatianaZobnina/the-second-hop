module

import all Math.AttentionHead.SwiGLULowerAttention
import all Math.AttentionHead.SwiGLULowerMargin
public import Math.AttentionHead.SwiGLULowerFinite
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # Exact asymptotic margin of the two-layer decoder in Appendix D -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

open Filter Topology

private def len (n : ℕ) : ℝ := (n : ℝ) + 1

private theorem len_pos (n : ℕ) : 0 < len n := by unfold len; positivity

private theorem len_top : Tendsto len atTop atTop := by
  unfold len
  simpa [Function.comp_def] using
    (tendsto_natCast_atTop_atTop (R := ℝ)).comp (tendsto_add_atTop_nat 1)

/-- The normalized attention output is continuous in the ratio t/N at zero. -/
private theorem signal_ratio (n : ℕ) (a : ℝ) :
    let t := Real.exp (a / 40) - 1
    signal n a = (t / len n) / (8 * (1 + t / len n)) := by
  intro t
  change t / (8 * (len n + t)) = _
  rw [show 1 + t / len n = (len n + t) / len n by rw [add_div, div_self (len_pos n).ne'],
    ← mul_div_assoc, div_div_div_cancel_right₀ (len_pos n).ne']

/-- The gate changes the signal by a factor tending to one. -/
private theorem scaled_amplitude {a s : ℕ → ℝ} {b : ℝ}
    (ht : Tendsto (fun n => (Real.exp (a n / 40) - 1) / len n) atTop (𝓝 0))
    (hs : Tendsto (fun n => s n * (Real.exp (a n / 40) - 1)) atTop (𝓝 b)) :
    Tendsto (fun n => s n * len n * amplitude n (a n)) atTop (𝓝 (b / 8)) := by
  have hd := (ht.const_add 1).const_mul 8
  have hz : Tendsto (fun n => signal n (a n)) atTop (𝓝 0) := by
    simp_rw [signal_ratio]
    simpa [Pi.div_def] using ht.div hd (by norm_num)
  have hc : Tendsto (fun n => 1 + (signal n (a n) / 125) /
      (1 + Real.exp (-(signal n (a n) / 5)))) atTop (𝓝 1) := by
    simpa [Pi.div_def] using ((hz.div_const 125).div
      ((hz.div_const 5).neg.rexp.const_add 1) (by norm_num)).const_add 1
  have h := (hs.div hd (by norm_num)).mul hc
  norm_num only [add_zero, mul_one] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  have he : s n * (Real.exp (a n / 40) - 1) /
      (8 * (1 + (Real.exp (a n / 40) - 1) / len n)) =
      s n * len n * signal n (a n) := by
    rw [signal_ratio, ← mul_div_assoc, mul_assoc, mul_div_cancel₀ _ (len_pos n).ne']
  simp only [Pi.div_apply, he, amplitude]
  ring

theorem first_scaled :
    Tendsto (fun n : ℕ => ((n : ℝ) + 1) * amplitude n 1) atTop
      (𝓝 ((Real.exp (1 / 40) - 1) / 8)) := by
  have ht := (tendsto_const_nhds (x := Real.exp (1 / 40) - 1) (f := atTop (α := ℕ)))
  simpa only [one_mul, len] using scaled_amplitude (a := fun _ => 1) (s := fun _ => 1)
    (ht.div_atTop len_top) (by simp)

private theorem first_zero : Tendsto (fun n => amplitude n 1) atTop (𝓝 0) := by
  refine (first_scaled.div_atTop len_top).congr' (Eventually.of_forall fun n => ?_)
  exact mul_div_cancel_left₀ _ (len_pos n).ne'

private theorem second_exp :
    Tendsto (fun n => len n * (Real.exp (amplitude n 1 / 40) - 1)) atTop
      (𝓝 (((Real.exp (1 / 40) - 1) / 8) / 40)) := by
  have hq : Tendsto (fun t : ℝ => (Real.exp t - 1) / t) (𝓝[≠] 0) (𝓝 1) := by
    simpa [smul_eq_mul, div_eq_mul_inv, mul_comm] using
      hasDerivAt_iff_tendsto_slope_zero.mp (Real.hasDerivAt_exp 0)
  have hp (n : ℕ) : 0 < amplitude n 1 / 40 := div_pos (amplitude_pos n zero_lt_one) (by norm_num)
  have hg : Tendsto (fun n => amplitude n 1 / 40) atTop (𝓝[≠] 0) :=
    tendsto_nhdsWithin_iff.mpr ⟨by simpa using first_zero.div_const 40,
      Eventually.of_forall fun n => (hp n).ne'⟩
  have h := (first_scaled.div_const 40).mul (hq.comp hg)
  rw [mul_one] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  simp only [Function.comp_apply, len, mul_div_assoc]
  rw [mul_assoc, mul_div_cancel₀ _ (hp n).ne']

/-- Exact limiting constant for beta = 1/20 and R = 1/4. -/
theorem limit_pos : 0 < (Real.exp (1 / 40) - 1) / 2560 :=
  div_pos (sub_pos.mpr (Real.one_lt_exp_iff.mpr (by norm_num))) (by norm_num)

/-- N includes the final query row. The same margin is used in the two finite bounds. -/
theorem margin_limit :
    Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ)^2 * margin n) atTop
      (𝓝 ((Real.exp (1 / 40) - 1) / 2560)) := by
  have ht : Tendsto (fun n => Real.exp (amplitude n 1 / 40) - 1) atTop (𝓝 0) := by
    simpa using (first_zero.div_const 40).rexp.sub_const 1
  have h := scaled_amplitude (a := fun n => amplitude n 1) (s := len)
    (ht.div_atTop len_top) second_exp
  rw [show (Real.exp (1 / 40) - 1) / 8 / 40 / 8 =
      (Real.exp (1 / 40) - 1) / 2560 by ring] at h
  simpa only [Nat.cast_add, Nat.cast_one, pow_two, len, margin] using h

/-- A sequence specified only by the greatest guaranteed margin of the finite
decoder at admissible lengths has the same limit, regardless of its initial terms. -/
theorem finite_margin_limit (γ : ℕ → ℝ)
    (hγ : ∀ (n : ℕ) (hn : 5 ≤ n),
      IsGreatest {g : ℝ | (model (n := n) (by omega)).smoothMLPData.SmoothMLPPCFiniteMarginCorrect
        embed readout g} (γ n)) :
    Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ)^2 * γ n) atTop
      (𝓝 ((Real.exp (1 / 40) - 1) / 2560)) := by
  apply margin_limit.congr'
  filter_upwards [eventually_ge_atTop 5] with n hn
  rw [(finite_greatest (n := n) (by omega)).unique (hγ n hn)]

end AttentionHead.SwiGLULower
