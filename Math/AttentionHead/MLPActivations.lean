module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.SpecialFunctions.Sigmoid

/-!
# Scalar activation facts for smooth MLP bounds

This module starts the concrete activation branch with SiLU, used in SwiGLU.
-/

public section

namespace AttentionHead

/-- Ninth-degree Taylor polynomial for the exponential, used in a rational
certificate for the central SiLU derivative range. -/
private noncomputable def expTaylor9 (x : ℝ) : ℝ :=
  1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 +
    x ^ 6 / 720 + x ^ 7 / 5040 + x ^ 8 / 40320 + x ^ 9 / 362880

/-- Positive quotient polynomial for the tangent remainder of `expTaylor9`
at `12/5`. -/
private noncomputable def expTaylor9TangentRemainder (x : ℝ) : ℝ :=
  (15582011 : ℝ) / 5468750 + (2086601 / 3281250) * x +
    (320431 / 2625000) * x ^ 2 + (709 / 35000) * x ^ 3 +
    (263 / 90000) * x ^ 4 + (23 / 63000) * x ^ 5 +
    (23 / 604800) * x ^ 6 + x ^ 7 / 362880

private theorem expTaylor9_le_exp {x : ℝ} (hx : 0 ≤ x) :
    expTaylor9 x ≤ Real.exp x := by
  have h := Real.sum_le_exp_of_nonneg hx 10
  norm_num [expTaylor9, Finset.sum_range_succ] at h ⊢
  linarith

private theorem expTaylor9_tangent_identity (x : ℝ) :
    expTaylor9 x = (753385579 : ℝ) / 68359375 +
      (150577583 / 13671875) * (x - (12 : ℝ) / 5) +
      (x - (12 : ℝ) / 5) ^ 2 * expTaylor9TangentRemainder x := by
  unfold expTaylor9 expTaylor9TangentRemainder
  ring

private theorem expTaylor9_tangentRemainder_lower {x : ℝ} (hx : 0 ≤ x) :
    (1 : ℝ) / 2 ≤ expTaylor9TangentRemainder x := by
  unfold expTaylor9TangentRemainder
  have hc : (1 : ℝ) / 2 ≤ 15582011 / 5468750 := by norm_num
  have ht : 0 ≤ (2086601 / 3281250 : ℝ) * x +
      (320431 / 2625000) * x ^ 2 + (709 / 35000) * x ^ 3 +
      (263 / 90000) * x ^ 4 + (23 / 63000) * x ^ 5 +
      (23 / 604800) * x ^ 6 + x ^ 7 / 362880 := by positivity
  linarith

/-- SiLU (also called Swish): `x * sigmoid x`. -/
@[expose] noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- SiLU is twice continuously differentiable everywhere. -/
theorem contDiff_silu : ContDiff ℝ 2 silu := by
  unfold silu
  apply contDiff_id.div
  · exact contDiff_const.add (Real.contDiff_exp.comp contDiff_neg)
  · intro x
    positivity

/-- The SiLU output is bounded in absolute value by the input. -/
theorem abs_silu_le_abs (x : ℝ) : |silu x| ≤ |x| := by
  have hden : 1 ≤ 1 + Real.exp (-x) := by
    have hexp := Real.exp_pos (-x)
    linarith
  have hdenpos : 0 < 1 + Real.exp (-x) := by linarith
  calc
    |silu x| = |x| / |1 + Real.exp (-x)| := by
      simp [silu, abs_div]
    _ = |x| / (1 + Real.exp (-x)) := by
      rw [abs_of_pos hdenpos]
    _ ≤ |x| := div_le_self (abs_nonneg x) hden


/-- Pointwise first-derivative formula for SiLU. -/
theorem silu_hasDerivAt (x : ℝ) :
    HasDerivAt silu
      ((1 * (1 + Real.exp (-x)) - x * -Real.exp (-x)) /
        (1 + Real.exp (-x)) ^ 2) x := by
  have hexp : HasDerivAt (fun y : ℝ => Real.exp (-y))
      (-Real.exp (-x)) x := by
    convert (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_neg' x) using 1
    · ext y; rfl
    · ring_nf
  have hden : HasDerivAt (fun y : ℝ => 1 + Real.exp (-y))
      (-Real.exp (-x)) x := by
    convert (hasDerivAt_const x (1 : ℝ)).add hexp using 1
    ring
  have hden_ne : 1 + Real.exp (-x) ≠ 0 := by positivity
  have hdiv := (hasDerivAt_id x).div hden hden_ne
  convert hdiv using 1
  · ext y
    simp [silu, div_eq_mul_inv]
  · simp

/-- The first derivative in the usual sigmoid form. -/
theorem silu_hasDerivAt_simplified (x : ℝ) :
    HasDerivAt silu
      ((1 + Real.exp (-x))⁻¹ +
        x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2) x := by
  convert silu_hasDerivAt x using 1
  field_simp
  ring

/-- The derivative function itself, for use in global scalar estimates. -/
@[simp] theorem deriv_silu (x : ℝ) :
    deriv silu x =
      (1 + Real.exp (-x))⁻¹ +
        x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2 := by
  exact (silu_hasDerivAt_simplified x).deriv

private theorem deriv_silu_eq_sigmoid (x : ℝ) :
    deriv silu x = Real.sigmoid x +
      x * Real.sigmoid x * (1 - Real.sigmoid x) := by
  rw [deriv_silu, Real.sigmoid_def]
  field_simp
  ring

/-- Pointwise formula for the second derivative of SiLU. -/
theorem hasDerivAt_deriv_silu (x : ℝ) :
    HasDerivAt (deriv silu)
      (Real.sigmoid x * (1 - Real.sigmoid x) *
        (2 + x * (1 - 2 * Real.sigmoid x))) x := by
  have hfun : deriv silu = fun y : ℝ =>
      Real.sigmoid y + y * Real.sigmoid y * (1 - Real.sigmoid y) := by
    funext y
    exact deriv_silu_eq_sigmoid y
  rw [hfun]
  let s := Real.sigmoid x
  have hs : HasDerivAt Real.sigmoid (s * (1 - s)) x := by
    simpa [s] using Real.hasDerivAt_sigmoid x
  have hsub : HasDerivAt (fun y : ℝ => 1 - Real.sigmoid y)
      (-(s * (1 - s))) x := by
    convert (hasDerivAt_const x (1 : ℝ)).sub hs using 1
    ring
  have hmul : HasDerivAt (fun y : ℝ => y * Real.sigmoid y)
      (1 * s + x * (s * (1 - s))) x := by
    convert (hasDerivAt_id x).mul hs using 1
    · ext y
      rfl
    · simp [s, id_eq]
  have hterm := hmul.mul hsub
  have hsum := hs.add hterm
  convert hsum using 1
  dsimp [s]
  ring

@[simp] theorem deriv_deriv_silu (x : ℝ) :
    deriv (deriv silu) x =
      Real.sigmoid x * (1 - Real.sigmoid x) *
        (2 + x * (1 - 2 * Real.sigmoid x)) :=
  (hasDerivAt_deriv_silu x).deriv

private theorem sigmoid_factor_le_quarter (x : ℝ) :
    0 ≤ Real.sigmoid x * (1 - Real.sigmoid x) ∧
      Real.sigmoid x * (1 - Real.sigmoid x) ≤ (1 : ℝ) / 4 := by
  have hs0 := Real.sigmoid_pos x
  have hs1 := Real.sigmoid_le_one x
  constructor
  · positivity
  · nlinarith [sq_nonneg (Real.sigmoid x - (1 : ℝ) / 2)]

private theorem sigmoid_factor_le_exp_neg {x : ℝ} :
    Real.sigmoid x * (1 - Real.sigmoid x) ≤ Real.exp (-x) := by
  let q := Real.exp (-x)
  have hq : 0 < q := Real.exp_pos _
  have hform : Real.sigmoid x * (1 - Real.sigmoid x) = q / (1 + q) ^ 2 := by
    rw [Real.sigmoid_def]
    dsimp [q]
    field_simp
    ring
  rw [hform]
  have hden : 1 ≤ (1 + q) ^ 2 := by nlinarith
  rw [div_le_iff₀ (by positivity)]
  have hmul := mul_le_mul_of_nonneg_left hden hq.le
  have hdiff : 0 ≤ q ^ 2 * (2 + q) := by positivity
  nlinarith

/-- The second derivative is even, from the sigmoid complement identity. -/
theorem deriv_deriv_silu_neg (x : ℝ) :
    deriv (deriv silu) (-x) = deriv (deriv silu) x := by
  rw [deriv_deriv_silu, deriv_deriv_silu, Real.sigmoid_neg]
  ring

private theorem deriv_deriv_silu_abs_le_half_nonneg {x : ℝ} (hx : 0 ≤ x) :
    |deriv (deriv silu) x| ≤ (1 : ℝ) / 2 := by
  rw [deriv_deriv_silu]
  let s := Real.sigmoid x
  let r := s * (1 - s)
  let b := 2 + x * (1 - 2 * s)
  have hs0 : 0 < s := by dsimp [s]; exact Real.sigmoid_pos x
  have hs1 : s ≤ 1 := by dsimp [s]; exact Real.sigmoid_le_one x
  have hsHalf : (1 : ℝ) / 2 ≤ s := by
    have h := (Real.sigmoid_le_iff).2 hx
    simpa [Real.sigmoid_zero] using h
  have hr0 : 0 ≤ r := by dsimp [r]; positivity
  have hr4 : r ≤ (1 : ℝ) / 4 := by
    dsimp [r]
    nlinarith [sq_nonneg (s - (1 : ℝ) / 2)]
  have htlo : -1 ≤ 1 - 2 * s := by nlinarith
  have tshi : 1 - 2 * s ≤ 0 := by nlinarith
  have hupper : b ≤ 2 := by
    dsimp [b]
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hx tshi]
  by_cases hx4 : x ≤ 4
  · have hlo : 2 - x ≤ b := by
      dsimp [b]
      nlinarith [mul_le_mul_of_nonneg_left htlo hx]
    have hbabs : |b| ≤ 2 := by
      apply abs_le.mpr
      constructor <;> nlinarith
    have hprod : |r * b| ≤ (1 : ℝ) / 2 := by
      rw [abs_mul, abs_of_nonneg hr0]
      calc
        r * |b| ≤ (1 : ℝ) / 4 * |b| :=
          mul_le_mul_of_nonneg_right hr4 (abs_nonneg b)
        _ ≤ (1 : ℝ) / 4 * 2 :=
          mul_le_mul_of_nonneg_left hbabs (by norm_num)
        _ = (1 : ℝ) / 2 := by norm_num
    simpa [s, r, b] using hprod
  · have hx4' : 4 ≤ x := le_of_not_ge hx4
    let y := x - 2
    have hy : 0 ≤ y := by dsimp [y]; linarith
    have hlo : 2 - x ≤ b := by
      dsimp [b]
      nlinarith [mul_le_mul_of_nonneg_left htlo hx]
    have hbabs : |b| ≤ x - 2 := by
      apply abs_le.mpr
      constructor
      · nlinarith [hlo]
      · have : b ≤ 2 := hupper
        linarith
    have hfactor := sigmoid_factor_le_exp_neg (x := x)
    have hqeq : Real.exp (-x) = Real.exp (-2) * Real.exp (-y) := by
      rw [← Real.exp_add]
      congr 1
      dsimp [y]
      ring
    have htail0 := Real.mul_exp_neg_le_exp_neg_one y
    have htail : y * Real.exp (-y) ≤ (1 : ℝ) / 2 := by
      calc
        y * Real.exp (-y) ≤ Real.exp (-1) := htail0
        _ ≤ (1 : ℝ) / 2 := by
          rw [Real.exp_neg]
          have h := Real.add_one_le_exp (1 : ℝ)
          field_simp
          linarith
    have hexp2 : Real.exp (-2) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by norm_num)
    have hqtail : (x - 2) * Real.exp (-x) ≤ (1 : ℝ) / 2 := by
      rw [hqeq]
      dsimp [y] at htail ⊢
      calc
        (x - 2) * (Real.exp (-2) * Real.exp (-(x - 2)))
            = Real.exp (-2) * ((x - 2) * Real.exp (-(x - 2))) := by ring
        _ ≤ 1 * (1 / 2 : ℝ) := mul_le_mul hexp2 htail (by positivity) (by positivity)
        _ = (1 : ℝ) / 2 := by norm_num
    have hprod : |r * b| ≤ (1 : ℝ) / 2 := by
      rw [abs_mul, abs_of_nonneg hr0]
      calc
        r * |b| ≤ Real.exp (-x) * |b| :=
          mul_le_mul_of_nonneg_right hfactor (abs_nonneg b)
        _ ≤ Real.exp (-x) * (x - 2) :=
          mul_le_mul_of_nonneg_left hbabs (Real.exp_pos _).le
        _ ≤ (1 : ℝ) / 2 := by nlinarith [hqtail]
    simpa [s, r, b] using hprod

/-- Global second-derivative bound for SiLU. -/
theorem silu_second_deriv_abs_le_half (x : ℝ) :
    |deriv (deriv silu) x| ≤ (1 : ℝ) / 2 := by
  by_cases hx : 0 ≤ x
  · exact deriv_deriv_silu_abs_le_half_nonneg hx
  · have hpos : 0 ≤ -x := by linarith
    have h := deriv_deriv_silu_abs_le_half_nonneg hpos
    rw [← deriv_deriv_silu_neg x]
    exact h

/-- A basic exponential tail estimate used in controlling the derivative. -/
theorem abs_mul_exp_neg_abs_le_one (x : ℝ) :
    |x| * Real.exp (-|x|) ≤ 1 := by
  have ht : 0 ≤ |x| := abs_nonneg x
  have hlin := Real.add_one_le_exp |x|
  have he : 0 < Real.exp |x| := Real.exp_pos _
  rw [Real.exp_neg]
  rw [← div_eq_mul_inv]
  apply (div_le_one he).2
  linarith

/-- Sharper form of the exponential tail bound, using the global maximum of
`t * exp (-t)` at `t = 1`. -/
theorem abs_mul_exp_neg_abs_le_exp_neg_one (x : ℝ) :
    |x| * Real.exp (-|x|) ≤ Real.exp (-1) := by
  simpa using Real.mul_exp_neg_le_exp_neg_one |x|

/-- The logistic correction factor in the SiLU derivative is globally bounded. -/
theorem abs_mul_logisticKernel_le_exp_neg_one (x : ℝ) :
    |x| * Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 ≤ Real.exp (-1) := by
  by_cases hx : 0 ≤ x
  · have hq : Real.exp (-x) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by linarith)
    have hden : 1 ≤ (1 + Real.exp (-x)) ^ 2 := by
      nlinarith [Real.exp_pos (-x)]
    have hfrac : Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 ≤ Real.exp (-x) := by
      rw [div_le_iff₀ (by positivity)]
      have hqpos : 0 < Real.exp (-x) := Real.exp_pos _
      have hden1 : 1 ≤ (1 + Real.exp (-x)) ^ 2 := by nlinarith
      have hmul := mul_le_mul_of_nonneg_left hden1 hqpos.le
      nlinarith
    have htail := abs_mul_exp_neg_abs_le_exp_neg_one x
    rw [abs_of_nonneg hx] at htail
    calc
      |x| * Real.exp (-x) / (1 + Real.exp (-x)) ^ 2
          = x * (Real.exp (-x) / (1 + Real.exp (-x)) ^ 2) := by rw [abs_of_nonneg hx]; ring
      _ ≤ x * Real.exp (-x) := mul_le_mul_of_nonneg_left hfrac hx
      _ ≤ Real.exp (-1) := by
        simpa [mul_comm] using htail
  · have hx' : x < 0 := lt_of_not_ge hx
    have hq : 1 ≤ Real.exp (-x) := by
      exact Real.one_le_exp (by linarith)
    have hfrac : Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 ≤ (Real.exp (-x))⁻¹ := by
      rw [div_le_iff₀ (by positivity)]
      field_simp
      nlinarith [sq_nonneg (Real.exp (-x) - 1)]
    have htail := abs_mul_exp_neg_abs_le_exp_neg_one x
    have htail' := htail
    have hexp : Real.exp (-|x|) = (Real.exp (-x))⁻¹ := by
      rw [abs_of_neg hx']
      rw [Real.exp_neg]
    calc
      |x| * Real.exp (-x) / (1 + Real.exp (-x)) ^ 2
          = |x| * (Real.exp (-x) / (1 + Real.exp (-x)) ^ 2) := by ring
      _ ≤ |x| * (Real.exp (-x))⁻¹ := mul_le_mul_of_nonneg_left hfrac (abs_nonneg x)
      _ = |x| * Real.exp (-|x|) := by rw [← hexp]
      _ ≤ Real.exp (-1) := htail'

/-- A first global derivative bound; sharpening `1 + exp (-1)` to the paper's
`1.1` is the remaining scalar estimate. -/
theorem silu_deriv_abs_le_one_add_exp_neg_one (x : ℝ) :
    |deriv silu x| ≤ 1 + Real.exp (-1) := by
  rw [deriv_silu]
  have hden : 1 ≤ 1 + Real.exp (-x) := by
    have := Real.exp_pos (-x)
    linarith
  have hlog : |(1 + Real.exp (-x))⁻¹| ≤ 1 := by
    rw [abs_of_nonneg (inv_nonneg.mpr (by positivity))]
    exact (inv_le_one₀ (by positivity)).2 hden
  have hkernel :
      |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| ≤ Real.exp (-1) := by
    have hpos : 0 < Real.exp (-x) := Real.exp_pos _
    have heq :
        |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| =
          |x| * Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 := by
      simp only [abs_mul]
      rw [abs_of_pos hpos,
        abs_of_nonneg (sq_nonneg ((1 + Real.exp (-x))⁻¹))]
      field_simp
    rw [heq]
    exact abs_mul_logisticKernel_le_exp_neg_one x
  calc
    |(1 + Real.exp (-x))⁻¹ +
        x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2|
        ≤ |(1 + Real.exp (-x))⁻¹| +
          |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| := abs_add_le _ _
    _ ≤ 1 + Real.exp (-1) := add_le_add hlog hkernel

/-- On the nonpositive half-line, the derivative is bounded by one. -/
theorem silu_deriv_abs_le_one_of_nonpos {x : ℝ} (hx : x ≤ 0) :
    |deriv silu x| ≤ 1 := by
  rw [deriv_silu]
  have hq : 1 ≤ Real.exp (-x) := Real.one_le_exp (by linarith)
  have hsig : |(1 + Real.exp (-x))⁻¹| ≤ (1 : ℝ) / 2 := by
    rw [abs_of_nonneg (inv_nonneg.mpr (by positivity))]
    have hden : 2 ≤ 1 + Real.exp (-x) := by linarith
    have hrecip : (1 + Real.exp (-x))⁻¹ ≤ 1 / 2 := by
      simpa [one_div] using
        (one_div_le_one_div_of_le (by norm_num : (0 : ℝ) < 2) hden)
    exact hrecip
  have hkernel :
      |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| ≤ (1 : ℝ) / 2 := by
    have hpos : 0 < Real.exp (-x) := Real.exp_pos _
    have heq :
        |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| =
          |x| * Real.exp (-x) / (1 + Real.exp (-x)) ^ 2 := by
      simp only [abs_mul]
      rw [abs_of_pos hpos,
        abs_of_nonneg (sq_nonneg ((1 + Real.exp (-x))⁻¹))]
      field_simp
    rw [heq]
    have htail := abs_mul_logisticKernel_le_exp_neg_one x
    have hexp : Real.exp (-1) ≤ (1 : ℝ) / 2 := by
      rw [Real.exp_neg]
      have h := Real.add_one_le_exp (1 : ℝ)
      field_simp
      linarith
    exact le_trans htail hexp
  calc
    |(1 + Real.exp (-x))⁻¹ +
        x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2|
        ≤ |(1 + Real.exp (-x))⁻¹| +
          |x * Real.exp (-x) * ((1 + Real.exp (-x))⁻¹) ^ 2| := abs_add_le _ _
    _ ≤ (1 : ℝ) / 2 + 1 / 2 := add_le_add hsig hkernel
    _ = 1 := by norm_num

/-- Positive-side reduction: the `1.1` derivative bound follows from an
explicit scalar inequality for the exponential kernel. -/
theorem silu_deriv_abs_le_eleven_tenths_of_kernel_bound {x : ℝ} (hx : 0 ≤ x)
    (hkernel : 10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2) :
    |deriv silu x| ≤ (11 : ℝ) / 10 := by
  rw [deriv_silu, abs_of_nonneg]
  · let q := Real.exp (-x)
    have hq : 0 < q := Real.exp_pos _
    have hkernel' : 10 * x * q ≤ 1 + 12 * q + 11 * q ^ 2 := by
      simpa [q] using hkernel
    have hform :
        (1 + q)⁻¹ + x * q * ((1 + q)⁻¹) ^ 2 =
          (1 + q + x * q) / (1 + q) ^ 2 := by
      field_simp
    rw [hform]
    rw [div_le_iff₀ (by positivity : 0 < (1 + q) ^ 2)]
    norm_num
    nlinarith [hkernel']
  · positivity

/-- The scalar kernel inequality is immediate on the far positive tail. -/
theorem silu_kernel_bound_of_four_le {x : ℝ} (hx : 4 ≤ x) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  let y := x - 4
  have hy : 0 ≤ y := by dsimp [y]; linarith
  have htail := Real.mul_exp_neg_le_exp_neg_one y
  have hexp4lower : 48 ≤ Real.exp 4 := by
    have hs := Real.sum_le_exp_of_nonneg (x := (4 : ℝ)) (by norm_num) 7
    norm_num [Finset.sum_range_succ] at hs ⊢
    linarith
  have hexp4 : Real.exp (-4) ≤ (1 : ℝ) / 48 := by
    rw [Real.exp_neg]
    simpa [one_div] using
      (one_div_le_one_div_of_le (by norm_num : (0 : ℝ) < 48) hexp4lower)
  have hexpm : Real.exp (-y) ≤ 1 := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  have hsum : (y + 4) * Real.exp (-y) ≤ (1 : ℝ) / 2 + 4 := by
    have hfirst : y * Real.exp (-y) ≤ (1 : ℝ) / 2 := by
      calc
        y * Real.exp (-y) ≤ Real.exp (-1) := htail
        _ ≤ (1 : ℝ) / 2 := by
          rw [Real.exp_neg]
          have h := Real.add_one_le_exp (1 : ℝ)
          field_simp
          linarith
    have hsecond := mul_le_mul_of_nonneg_left hexpm (by norm_num : (0 : ℝ) ≤ 4)
    nlinarith
  have hidentity : x * Real.exp (-x) =
      Real.exp (-4) * ((y + 4) * Real.exp (-y)) := by
    dsimp [y]
    rw [show -x = (-4 : ℝ) + (-(x - 4)) by ring, Real.exp_add]
    ring
  have hsmall : x * Real.exp (-x) ≤ (3 : ℝ) / 32 := by
    rw [hidentity]
    calc
      Real.exp (-4) * ((y + 4) * Real.exp (-y))
          ≤ (1 / 48 : ℝ) * ((1 : ℝ) / 2 + 4) :=
            mul_le_mul hexp4 hsum (by positivity) (by positivity)
      _ = (3 : ℝ) / 32 := by norm_num
  have hq : 0 ≤ Real.exp (-x) := (Real.exp_pos _).le
  nlinarith [mul_nonneg hq hq]

/-- The scalar kernel inequality also holds on the initial interval `[0,1]`. -/
theorem silu_kernel_bound_of_le_one {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  have hexp1 : Real.exp 1 ≤ 3 := by
    have h := Real.exp_bound' (x := (1 : ℝ)) (by norm_num) (by norm_num)
      (n := 3) (by norm_num)
    norm_num [Finset.sum_range_succ] at h ⊢
    linarith
  have hq : (1 : ℝ) / 3 ≤ Real.exp (-x) := by
    have hbase : (1 : ℝ) / 3 ≤ Real.exp (-1) := by
      rw [Real.exp_neg]
      simpa [one_div] using
        (one_div_le_one_div (by norm_num : (0 : ℝ) < 3) (Real.exp_pos 1)).2 hexp1
    exact le_trans hbase (Real.exp_le_exp.mpr (by linarith))
  have htail : x * Real.exp (-x) ≤ (1 : ℝ) / 2 := by
    have h := abs_mul_exp_neg_abs_le_exp_neg_one x
    rw [abs_of_nonneg hx0] at h
    have he : Real.exp (-1) ≤ (1 : ℝ) / 2 := by
      rw [Real.exp_neg]
      have h := Real.add_one_le_exp (1 : ℝ)
      field_simp
      linarith
    exact le_trans h he
  have hqpos : 0 ≤ Real.exp (-x) := (Real.exp_pos _).le
  nlinarith [mul_nonneg hqpos hqpos]

/-- Linear lower bounds for `exp x` and `exp (-x)` extend the initial interval. -/
theorem silu_kernel_bound_of_le_six_fifths {x : ℝ}
    (hx : x ≤ (6 : ℝ) / 5) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  let q := Real.exp (-x)
  have hprod : Real.exp x * q = 1 := by
    dsimp [q]
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hscaled : 10 * x ≤ Real.exp x + 12 + 11 * q := by
    have hexp : 1 + x ≤ Real.exp x := by simpa [add_comm] using Real.add_one_le_exp x
    have hneg : 1 - x ≤ q := by
      dsimp [q]
      exact Real.one_sub_le_exp_neg x
    nlinarith
  have hmul := mul_le_mul_of_nonneg_right hscaled (Real.exp_nonneg (-x))
  have hrhs : (Real.exp x + 12 + 11 * q) * q = 1 + 12 * q + 11 * q ^ 2 := by
    rw [add_mul, add_mul, hprod]
    ring
  rw [hrhs] at hmul
  simpa [q, mul_assoc] using hmul

/-- A rational lower bound at the point near the positive-side maximum. -/
theorem exp_neg_twelve_fifths_lower :
    (9 : ℝ) / 100 ≤ Real.exp (-((12 : ℝ) / 5)) := by
  have h1 : Real.exp 1 ≤ (87 : ℝ) / 32 := by
    have h := Real.exp_bound' (x := (1 : ℝ)) (by norm_num) (by norm_num)
      (n := 4) (by norm_num)
    norm_num [Finset.sum_range_succ] at h ⊢
    linarith
  have h2 : Real.exp ((2 : ℝ) / 5) ≤ (3 : ℝ) / 2 := by
    have h := Real.exp_bound' (x := (2 : ℝ) / 5) (by norm_num) (by norm_num)
      (n := 6) (by norm_num)
    norm_num [Finset.sum_range_succ] at h ⊢
    linarith
  have hE : Real.exp ((12 : ℝ) / 5) ≤ (100 : ℝ) / 9 := by
    rw [show (12 : ℝ) / 5 = 1 + 1 + (2 : ℝ) / 5 by norm_num,
      Real.exp_add, Real.exp_add]
    have hprod : Real.exp 1 * Real.exp 1 * Real.exp ((2 : ℝ) / 5) ≤
        (87 : ℝ) / 32 * (87 / 32) * (3 / 2) := by
      gcongr
    norm_num at hprod ⊢
    nlinarith
  rw [Real.exp_neg]
  have hrecip := (one_div_le_one_div (by norm_num : (0 : ℝ) < 100 / 9)
    (Real.exp_pos ((12 : ℝ) / 5))).2 hE
  norm_num at hrecip ⊢
  exact hrecip

/-- Convexity of the exponential extends the pointwise lower bound to a
tangent-line estimate on the interval used for the central range. -/
theorem exp_neg_lower_tangent_twelve_fifths {x : ℝ} (hx : x ≤ (17 : ℝ) / 5) :
    (9 : ℝ) / 100 * ((17 : ℝ) / 5 - x) ≤ Real.exp (-x) := by
  have hdelta : 0 ≤ (17 : ℝ) / 5 - x := by linarith
  have hlin : 1 + ((12 : ℝ) / 5 - x) ≤ Real.exp ((12 : ℝ) / 5 - x) :=
    by simpa [add_comm] using Real.add_one_le_exp ((12 : ℝ) / 5 - x)
  have hmul := mul_le_mul_of_nonneg_left hlin
    (Real.exp_nonneg (-((12 : ℝ) / 5)))
  calc
    (9 : ℝ) / 100 * ((17 : ℝ) / 5 - x)
        ≤ Real.exp (-((12 : ℝ) / 5)) *
          (1 + ((12 : ℝ) / 5 - x)) := by
            have hq := exp_neg_twelve_fifths_lower
            nlinarith [mul_nonneg hdelta (Real.exp_nonneg (-((12 : ℝ) / 5)))]
    _ ≤ Real.exp (-((12 : ℝ) / 5)) *
          Real.exp ((12 : ℝ) / 5 - x) := hmul
    _ = Real.exp (-x) := by
      rw [← Real.exp_add]
      congr 1
      ring

private theorem silu_kernel_bound_of_le_seventeen_fifths {x : ℝ}
    (hx0 : 0 ≤ x) (hx : x ≤ (17 : ℝ) / 5) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  let t := x - (12 : ℝ) / 5
  let q := Real.exp (-x)
  have hqline := exp_neg_lower_tangent_twelve_fifths hx
  have htaylor := expTaylor9_le_exp hx0
  have htangent := expTaylor9_tangent_identity x
  have hrem := expTaylor9_tangentRemainder_lower hx0
  have hTaylorStrong :
      (753385579 : ℝ) / 68359375 +
        (150577583 / 13671875) * t + t ^ 2 / 2 ≤ expTaylor9 x := by
    rw [htangent]
    dsimp [t]
    nlinarith [mul_nonneg (sq_nonneg (x - (12 : ℝ) / 5)) (by linarith :
      0 ≤ expTaylor9TangentRemainder x - (1 : ℝ) / 2)]
  have hcentral :
      0 ≤ expTaylor9 x + 12 + 11 * q - 10 * x := by
    have hqline' : (99 : ℝ) / 100 * ((17 : ℝ) / 5 - x) ≤ 11 * q := by
      have h := hqline
      nlinarith
    have hbase :
        (2995441 : ℝ) / 273437500 +
          (1294707 / 54687500) * t + t ^ 2 / 2 ≤
          expTaylor9 x + 12 + (99 / 100) * ((17 : ℝ) / 5 - x) - 10 * x := by
      dsimp [t] at hTaylorStrong ⊢
      norm_num at hTaylorStrong ⊢
      nlinarith [hTaylorStrong]
    have hpos :
        0 ≤ (2995441 : ℝ) / 273437500 +
          (1294707 / 54687500) * t + t ^ 2 / 2 := by
      nlinarith [sq_nonneg (t + (1294707 : ℝ) / 54687500)]
    nlinarith [le_trans hbase (by nlinarith :
      expTaylor9 x + 12 + (99 / 100) * ((17 : ℝ) / 5 - x) - 10 * x ≤
        expTaylor9 x + 12 + 11 * q - 10 * x)]
  have hscaled : 10 * x ≤ Real.exp x + 12 + 11 * q := by
    dsimp [q] at hcentral
    nlinarith [htaylor]
  have hprod : Real.exp x * q = 1 := by
    dsimp [q]
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hmul := mul_le_mul_of_nonneg_right hscaled (Real.exp_nonneg (-x))
  have hrhs : (Real.exp x + 12 + 11 * q) * q = 1 + 12 * q + 11 * q ^ 2 := by
    rw [add_mul, add_mul, hprod]
    ring
  rw [hrhs] at hmul
  simpa [q, mul_assoc] using hmul

private theorem silu_kernel_bound_of_three_le_four {x : ℝ}
    (hx0 : 3 ≤ x) (hx1 : x ≤ 4) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  have hE1 : Real.exp 1 ≤ (87 : ℝ) / 32 := by
    have h := Real.exp_bound' (x := (1 : ℝ)) (by norm_num) (by norm_num)
      (n := 4) (by norm_num)
    norm_num [Finset.sum_range_succ] at h ⊢
    linarith
  have hE3upper : Real.exp 3 ≤ 21 := by
    rw [show (3 : ℝ) = 1 + 1 + 1 by norm_num, Real.exp_add, Real.exp_add]
    calc
      Real.exp 1 * Real.exp 1 * Real.exp 1 ≤
          (87 : ℝ) / 32 * (87 / 32) * (87 / 32) := by gcongr
      _ ≤ 21 := by norm_num
  have hE3lower : 18 ≤ Real.exp 3 := by
    have h := Real.sum_le_exp_of_nonneg (x := (3 : ℝ)) (by norm_num) 6
    norm_num [Finset.sum_range_succ] at h ⊢
    linarith
  have hq3 : (1 : ℝ) / 21 ≤ Real.exp (-3) := by
    rw [Real.exp_neg]
    simpa [one_div] using
      (one_div_le_one_div (by norm_num : (0 : ℝ) < 21) (Real.exp_pos 3)).2 hE3upper
  have hexpTan : Real.exp 3 * (x - 2) ≤ Real.exp x := by
    have hlin : 1 + (x - 3) ≤ Real.exp (x - 3) := by
      simpa [add_comm] using Real.add_one_le_exp (x - 3)
    have hmul := mul_le_mul_of_nonneg_left hlin (Real.exp_nonneg 3)
    calc
      Real.exp 3 * (x - 2) = Real.exp 3 * (1 + (x - 3)) := by ring
      _ ≤ Real.exp 3 * Real.exp (x - 3) := hmul
      _ = Real.exp x := by
        rw [← Real.exp_add]
        congr 1
        ring
  have hqTan : (1 : ℝ) / 21 * (4 - x) ≤ Real.exp (-x) := by
    have hlin : 4 - x ≤ Real.exp (-(x - 3)) := by
      have h := Real.one_sub_le_exp_neg (x - 3)
      linarith
    calc
      (1 : ℝ) / 21 * (4 - x) ≤ Real.exp (-3) * Real.exp (-(x - 3)) := by
        exact mul_le_mul hq3 hlin (by positivity) (by positivity)
      _ = Real.exp (-x) := by
        rw [← Real.exp_add]
        congr 1
        ring
  have hF : 10 * x ≤ Real.exp x + 12 + 11 * Real.exp (-x) := by
    have hExp : 18 * (x - 2) ≤ Real.exp x := by
      exact le_trans (mul_le_mul_of_nonneg_right hE3lower (by linarith)) hexpTan
    have hNeg : (11 : ℝ) / 21 * (4 - x) ≤ 11 * Real.exp (-x) := by
      nlinarith [hqTan]
    nlinarith
  have hprod : Real.exp x * Real.exp (-x) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hmul := mul_le_mul_of_nonneg_right hF (Real.exp_nonneg (-x))
  have hrhs : (Real.exp x + 12 + 11 * Real.exp (-x)) * Real.exp (-x) =
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
    rw [add_mul, add_mul, hprod]
    ring
  rw [hrhs] at hmul
  simpa [mul_assoc] using hmul

/-- The scalar inequality underlying the `1.1` SiLU derivative bound holds on
the whole nonnegative half-line. -/
theorem silu_kernel_bound_nonneg {x : ℝ} (hx : 0 ≤ x) :
    10 * x * Real.exp (-x) ≤
      1 + 12 * Real.exp (-x) + 11 * (Real.exp (-x)) ^ 2 := by
  by_cases hcentral : x ≤ (17 : ℝ) / 5
  · exact silu_kernel_bound_of_le_seventeen_fifths hx hcentral
  · by_cases hmiddle : x ≤ 4
    · exact silu_kernel_bound_of_three_le_four (by linarith) hmiddle
    · exact silu_kernel_bound_of_four_le (by linarith)

/-- Global first-derivative estimate for SiLU with the article's rounded
constant. -/
theorem silu_deriv_abs_le_eleven_tenths (x : ℝ) :
    |deriv silu x| ≤ (11 : ℝ) / 10 := by
  by_cases hx : 0 ≤ x
  · exact silu_deriv_abs_le_eleven_tenths_of_kernel_bound hx
      (silu_kernel_bound_nonneg hx)
  · have hneg : x ≤ 0 := le_of_not_ge hx
    have h := silu_deriv_abs_le_one_of_nonpos hneg
    norm_num at h ⊢
    linarith

/-- The target derivative estimate holds on the initial positive interval. -/
theorem silu_deriv_abs_le_eleven_tenths_of_le_one {x : ℝ}
    (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    |deriv silu x| ≤ (11 : ℝ) / 10 := by
  apply silu_deriv_abs_le_eleven_tenths_of_kernel_bound hx0
  exact silu_kernel_bound_of_le_one hx0 hx1

/-- The target derivative estimate holds through `x = 6/5`. -/
theorem silu_deriv_abs_le_eleven_tenths_of_le_six_fifths {x : ℝ}
    (hx0 : 0 ≤ x) (hx : x ≤ (6 : ℝ) / 5) :
    |deriv silu x| ≤ (11 : ℝ) / 10 := by
  apply silu_deriv_abs_le_eleven_tenths_of_kernel_bound hx0
  exact silu_kernel_bound_of_le_six_fifths hx

/-- The target derivative estimate holds on the far positive tail. -/
theorem silu_deriv_abs_le_eleven_tenths_of_four_le {x : ℝ} (hx : 4 ≤ x) :
    |deriv silu x| ≤ (11 : ℝ) / 10 := by
  apply silu_deriv_abs_le_eleven_tenths_of_kernel_bound (by linarith)
  exact silu_kernel_bound_of_four_le hx

/-- A numerical simplification of the preceding bound. -/
theorem silu_deriv_abs_le_three_halves (x : ℝ) :
    |deriv silu x| ≤ (3 : ℝ) / 2 := by
  have hexp : Real.exp (-1) ≤ (1 : ℝ) / 2 := by
    rw [Real.exp_neg]
    have h := Real.add_one_le_exp (1 : ℝ)
    field_simp
    linarith
  calc
    |deriv silu x| ≤ 1 + Real.exp (-1) := silu_deriv_abs_le_one_add_exp_neg_one x
    _ ≤ (3 : ℝ) / 2 := by linarith

/-- SiLU vanishes at zero, as required by the residual-MLP interface. -/
@[simp] theorem silu_zero : silu 0 = 0 := by
  simp [silu]

end AttentionHead
