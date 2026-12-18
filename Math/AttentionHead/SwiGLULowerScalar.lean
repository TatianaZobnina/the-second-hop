module

public import Mathlib.Analysis.Complex.Exponential
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! # Scalar estimates for the two-layer construction in Appendix D -/

public section
namespace SwiGLUScalarCheck
noncomputable section

def step (N x : ℝ) : ℝ :=
  let t := Real.exp (x / 40) - 1
  let z := t / (8 * (N + t))
  z + (1/5 : ℝ) * (z/5)^2 / (1 + Real.exp (-(z/5)))

theorem step_lower {N d x : ℝ} (hN : 0 < N) (hd : 0 < d)
    (hx : 1 / d ≤ x) : 1 / (8 * (40*N*d + 1)) ≤ step N x := by
  let t := Real.exp (x/40) - 1
  have ht : 1 / (40*d) ≤ t := by
    dsimp [t]
    rw [show 1 / (40*d) = (1 / d)/40 by ring]
    linarith [Real.add_one_le_exp (x/40)]
  have ht0 : 0 < t := lt_of_lt_of_le (by positivity) ht
  have ht1 := (div_le_iff₀ (by positivity : 0 < 40*d)).mp ht
  have hz : 1 / (8 * (40*N*d + 1)) ≤ t / (8 * (N+t)) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left ht1 hN.le]
  refine hz.trans ?_
  unfold step
  dsimp only [t]
  exact le_add_of_nonneg_right (by positivity)

theorem finite_lower {N : ℝ} (hN : 1 ≤ N) :
    1 / (104968*N^2) ≤ 1 / (102400*N^2 + 2560*N + 8) ∧
    1 / (102400*N^2 + 2560*N + 8) ≤ step N (step N 1) := by
  have hn : 0 < N := by linarith
  constructor
  · apply one_div_le_one_div_of_le (by positivity)
    nlinarith
  · have h1 := step_lower (N := N) (d := 1) (x := 1) hn (by norm_num) (by norm_num)
    have h2 := step_lower hn (by positivity) h1
    convert h2 using 1
    ring

-- Exact spectral norms give rho1 = (1 + 2.1 w^3 r1) r1.
theorem logit_caps :
    let r₁ : ℝ := 1 + 2 * (1/4)
    let ρ₁ := (1 + (21/10)*(1/5)^3*r₁)*r₁
    2*(1/20 : ℝ)*1^2 ≤ 1/4 ∧ 2*(1/20)*ρ₁^2 ≤ 1/4 := by
  norm_num

theorem length_ok {N : ℝ} (hN : 6 ≤ N) : 4 * Real.exp (1/4) ≤ N := by
  have h := Real.exp_bound_div_one_sub_of_interval
    (by norm_num : (0:ℝ) ≤ 1/4) (by norm_num : (1:ℝ)/4 < 1)
  norm_num at h
  linarith

end
end SwiGLUScalarCheck
