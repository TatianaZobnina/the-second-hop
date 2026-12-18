module

import all Math.AttentionHead.SwiGLUCoordinate
public import Math.AttentionHead.RegroupCoordinate

/-! # Exact common caps for the two-layer experiment in Appendix D -/
public section
noncomputable section
namespace AttentionHead.Regroup.Budgets

def pad : ℝ := 1 + 1 / 10 ^ 12
def beta : ℝ := pad / 20
def value : ℝ := pad / 4
def prod : ℝ := pad ^ 3 / 100
def localR (x : ℝ) := (1 + 2 * value) * x
def lip (x : ℝ) := 2.1 * prod * localR x
def rho (i : ℕ) : ℝ := if i = 0 then 1 else (1 + lip 1) * localR 1
def delta : ℝ := 2 * beta * rho 1 ^ 2

/-- w is the padded cube root. Its cube is already represented by prod. -/
def cap (w : ℝ) : PaperCoefficients where
  H _ := 2
  K i := 4 * value * beta * rho i * (1 + 2 * beta * rho i ^ 2)
  Kpaper i := 2 * value * (1 + 2 * beta * rho i ^ 2)
  O i := 2 * rho i
  lip i := lip (rho i)
  curv i := prod * (2.2 + 0.5 * w * localR (rho i))
  radius i := localR (rho i)

theorem weight_exists : ∃ w ∈ Set.Icc (0.21544346900 : ℝ) 0.21544346901, w ^ 3 = prod := by
  apply intermediate_value_Icc (by norm_num : (0.21544346900 : ℝ) ≤ 0.21544346901)
    (show ContinuousOn (fun w : ℝ => w ^ 3) _ from (continuous_id.pow 3).continuousOn)
  norm_num [Set.mem_Icc, prod, pad]

def weight := weight_exists.choose

theorem weight_box : weight ∈ Set.Icc (0.21544346900 : ℝ) 0.21544346901 :=
  weight_exists.choose_spec.1

theorem weight_cube : weight ^ 3 = prod := weight_exists.choose_spec.2

/-- Inflation applies to each of the three weight norms, before multiplication. -/
theorem padded_targets :
    beta = 0.05 * pad ∧ value = 0.25 * pad ∧
    0.2 < weight ∧ (weight / pad) ^ 3 = 0.01 := by
  refine ⟨by norm_num [beta, pad], by norm_num [value, pad],
    lt_of_lt_of_le (by norm_num) weight_box.1, ?_⟩
  rw [div_pow, weight_cube]
  norm_num [prod, pad]

theorem delta_max :
    max (2 * beta * rho 0 ^ 2) (2 * beta * rho 1 ^ 2) = delta := by
  apply max_eq_right
  norm_num [rho, lip, localR, prod, value, beta, pad]

theorem delta_box : 0.23939825625 ≤ delta ∧ delta ≤ 0.239398256251 := by
  norm_num [delta, beta, rho, lip, localR, prod, value, pad]

theorem exp_box : 1.614130646 ≤ Real.exp (2 * delta) ∧ Real.exp (2 * delta) ≤ 1.614130648 := by
  have approx (x : ℝ) (hx : |x| ≤ 1) := abs_le.mp (Real.exp_bound hx (by decide : 0 < 12))
  constructor
  · refine le_trans ?_ (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left delta_box.1
      (by norm_num : (0 : ℝ) ≤ 2)))
    have h := (approx (2 * 0.23939825625) (by norm_num)).1
    norm_num [Finset.sum_range_succ, Nat.factorial] at h
    linarith
  · refine le_trans (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left delta_box.2
      (by norm_num : (0 : ℝ) ≤ 2))) ?_
    have h := (approx (2 * 0.239398256251) (by norm_num)).2
    norm_num [Finset.sum_range_succ, Nat.factorial] at h
    linarith

theorem length_ok : 4 * Real.exp delta ≤ 6 := by
  have h := exp_box.2
  rw [two_mul, Real.exp_add] at h
  nlinarith

end AttentionHead.Regroup.Budgets
