/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.MLPActivations
public import Math.AttentionHead.MLPResidual
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Calculus.FDeriv.WithLp
public import Mathlib.Analysis.Calculus.ContDiff.WithLp

/-!
# Vector estimates for SwiGLU

The article's SwiGLU branch uses coordinatewise SiLU on Euclidean hidden
states. This module begins that lift from the already established scalar
activation estimates.
-/

public section

namespace AttentionHead

/-- Coordinatewise application of SiLU to a finite-dimensional Euclidean vector. -/
noncomputable def siluVec {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 (fun i => silu (x i))

/-- Coordinatewise SiLU is nonexpansive with respect to the origin in the
Euclidean norm. -/
theorem norm_siluVec_le {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    ‖siluVec x‖ ≤ ‖x‖ := by
  have hsum : (∑ i : Fin n, ‖siluVec x i‖ ^ (2 : ℝ)) ≤
      ∑ i : Fin n, ‖x i‖ ^ (2 : ℝ) := by
    apply Finset.sum_le_sum
    intro i hi
    have h := abs_silu_le_abs (x i)
    have hsq : |silu (x i)| ^ 2 ≤ |x i| ^ 2 := by
      nlinarith [abs_nonneg (silu (x i)), abs_nonneg (x i)]
    simpa [siluVec, Real.norm_eq_abs] using hsq
  have hs : 0 < (2 : ENNReal).toReal := by norm_num
  rw [PiLp.norm_eq_sum hs (siluVec x), PiLp.norm_eq_sum hs x]
  simp only [ENNReal.toReal_ofNat] at *
  have hroot := Real.sqrt_le_sqrt hsum
  simpa [Real.sqrt_eq_rpow] using hroot

/-- The diagonal action expected for the Fréchet derivative of coordinatewise
SiLU, applied to a direction. -/
noncomputable def siluVecSlope {n : ℕ} (x h : EuclideanSpace ℝ (Fin n)) :
    EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun i => deriv silu (x i) * h i)

/-- The diagonal derivative candidate has operator bound `11/10`, inherited
coordinatewise from the scalar SiLU derivative estimate. -/
theorem norm_siluVecSlope_le {n : ℕ} (x h : EuclideanSpace ℝ (Fin n)) :
    ‖siluVecSlope x h‖ ≤ (11 : ℝ) / 10 * ‖h‖ := by
  have hsum : (∑ i : Fin n, ‖siluVecSlope x h i‖ ^ (2 : ℝ)) ≤
      ((11 : ℝ) / 10) ^ 2 * ∑ i : Fin n, ‖h i‖ ^ (2 : ℝ) := by
    calc
      (∑ i : Fin n, ‖siluVecSlope x h i‖ ^ (2 : ℝ)) ≤
          ∑ i : Fin n, ((11 : ℝ) / 10) ^ 2 * ‖h i‖ ^ (2 : ℝ) := by
            apply Finset.sum_le_sum
            intro i hi
            have hd := silu_deriv_abs_le_eleven_tenths (x i)
            have hcoord : ‖siluVecSlope x h i‖ ≤ (11 : ℝ) / 10 * ‖h i‖ := by
              simp only [siluVecSlope, WithLp.ofLp_toLp, Real.norm_eq_abs, abs_mul]
              exact mul_le_mul_of_nonneg_right hd (abs_nonneg (h i))
            have hcoord0 : 0 ≤ ‖siluVecSlope x h i‖ := norm_nonneg _
            have hrhs0 : 0 ≤ (11 : ℝ) / 10 * ‖h i‖ := by positivity
            simpa [Real.rpow_natCast, mul_pow] using (sq_le_sq₀ hcoord0 hrhs0).2 hcoord
      _ = ((11 : ℝ) / 10) ^ 2 * ∑ i : Fin n, ‖h i‖ ^ (2 : ℝ) := by
            rw [Finset.mul_sum]
  have hs : 0 < (2 : ENNReal).toReal := by norm_num
  rw [PiLp.norm_eq_sum hs (siluVecSlope x h), PiLp.norm_eq_sum hs h]
  simp only [ENNReal.toReal_ofNat] at *
  have hroot := Real.sqrt_le_sqrt hsum
  have hc : 0 ≤ (11 : ℝ) / 10 := by norm_num
  rw [Real.sqrt_mul (sq_nonneg ((11 : ℝ) / 10)), Real.sqrt_sq_eq_abs,
    abs_of_nonneg hc] at hroot
  simpa [Real.sqrt_eq_rpow] using hroot

/-- Coordinatewise SiLU is Fréchet differentiable everywhere, since each
coordinate is a scalar SiLU composed with a continuous coordinate projection. -/
theorem differentiableAt_siluVec {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    DifferentiableAt ℝ siluVec x := by
  rw [differentiableAt_piLp]
  intro i
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin n => ℝ) i
  have h := (silu_hasDerivAt_simplified (x i)).hasFDerivAt.comp x π.hasFDerivAt
  simpa [siluVec, π, Function.comp_def] using h.differentiableAt

/-- Coordinatewise SiLU is `C²`, by scalar smoothness and finite-product
smoothness of `PiLp`. -/
theorem contDiff_siluVec {n : ℕ} : ContDiff ℝ 2 (@siluVec n) := by
  rw [contDiff_piLp]
  intro i
  exact ContDiff.comp AttentionHead.contDiff_silu (contDiff_piLp_apply (p := (2 : ENNReal))
    (𝕜 := ℝ) (E := fun _ : Fin n => ℝ) (i := i))

/-- The first derivative map of vector SiLU is differentiable everywhere, so
the iterated Fréchet second derivative is defined everywhere. -/
theorem differentiableAt_fderiv_siluVec {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    DifferentiableAt ℝ (fderiv ℝ siluVec) x := by
  have h₂ : ContDiffAt ℝ 2 siluVec x := contDiff_siluVec.contDiffAt
  have h₁ : ContDiffAt ℝ 1 (fderiv ℝ siluVec) x := by
    exact h₂.fderiv_right (by norm_num : (1 : WithTop ℕ∞) + 1 ≤ 2)
  exact h₁.differentiableAt (by norm_num : (1 : WithTop ℕ∞) ≠ 0)

/-- Any Fréchet derivative of the vector SiLU map acts coordinatewise by the
scalar SiLU derivative. This identifies the diagonal operator bounded above
with the actual derivative, once differentiability is established. -/
theorem fderiv_siluVec_apply {n : ℕ} (x h : EuclideanSpace ℝ (Fin n))
    (hd : DifferentiableAt ℝ siluVec x) (i : Fin n) :
    (fderiv ℝ siluVec x h) i = deriv silu (x i) * h i := by
  let F := fderiv ℝ siluVec x
  have hF : HasFDerivAt siluVec F x := hd.hasFDerivAt
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin n => ℝ) i
  have hcoord := π.hasFDerivAt.comp x hF
  let D := (ContinuousLinearMap.toSpanSingleton ℝ (deriv silu (x i))).comp π
  have hscalar : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin n) => silu (y i)) D x := by
    convert (silu_hasDerivAt_simplified (x i)).hasFDerivAt.comp x π.hasFDerivAt using 1
    · funext y
      simp [π]
    · ext y
      simp [D, deriv_silu]
  have hscalar' : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin n) => π (siluVec y)) D x := by
    simpa [π, PiLp.proj_apply, siluVec, D, deriv_silu] using hscalar
  have heq : π.comp F = D := hcoord.unique hscalar'
  have happly := congrArg (fun L : EuclideanSpace ℝ (Fin n) →L[ℝ] ℝ => L h) heq
  change (π (F h)) = D h at happly
  change (F h).ofLp i = h.ofLp i * deriv silu (x i) at happly
  change (F h).ofLp i = deriv silu (x i) * h.ofLp i
  calc
    (F h).ofLp i = h.ofLp i * deriv silu (x i) := by
      simpa [D, PiLp.proj_apply, deriv_silu] using happly
    _ = deriv silu (x i) * h.ofLp i := by ring

/-- The operator norm of the actual first derivative of vector SiLU is at most
`11/10`, in the Euclidean norm. -/
theorem norm_fderiv_siluVec_le {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    ‖fderiv ℝ siluVec x‖ ≤ (11 : ℝ) / 10 := by
  apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
  intro h
  have heq : fderiv ℝ siluVec x h = siluVecSlope x h := by
    ext i
    rw [fderiv_siluVec_apply x h (differentiableAt_siluVec x) i]
    rfl
  rw [heq]
  exact norm_siluVecSlope_le x h

/-- The coordinatewise action predicted for the second derivative of vector
SiLU. -/
noncomputable def siluVecSecondSlope {n : ℕ} (x a b : EuclideanSpace ℝ (Fin n)) :
    EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun i => deriv (deriv silu) (x i) * a i * b i)

/-- The second derivative candidate is bounded by `1/2` times the product of
the Euclidean norms of its two directions. -/
theorem norm_siluVecSecondSlope_le {n : ℕ} (x a b : EuclideanSpace ℝ (Fin n)) :
    ‖siluVecSecondSlope x a b‖ ≤ (1 : ℝ) / 2 * ‖a‖ * ‖b‖ := by
  have hs : 0 < (2 : ENNReal).toReal := by norm_num
  have hsum : (∑ i : Fin n, ‖siluVecSecondSlope x a b i‖ ^ (2 : ℝ)) ≤
      ((1 : ℝ) / 2 * ‖b‖) ^ 2 * ∑ i : Fin n, ‖a i‖ ^ (2 : ℝ) := by
    calc
      (∑ i : Fin n, ‖siluVecSecondSlope x a b i‖ ^ (2 : ℝ)) ≤
          ∑ i : Fin n, ((1 : ℝ) / 2 * ‖b‖) ^ 2 * ‖a i‖ ^ (2 : ℝ) := by
            apply Finset.sum_le_sum
            intro i hi
            have hd := silu_second_deriv_abs_le_half (x i)
            have hb : ‖b i‖ ≤ ‖b‖ := by
              rw [PiLp.norm_eq_sum hs b]
              have hterm : ‖b i‖ ^ 2 ≤ ∑ j : Fin n, ‖b j‖ ^ 2 :=
                Finset.single_le_sum (fun j hj => sq_nonneg ‖b j‖) (Finset.mem_univ i)
              have hsqrt := (Real.le_sqrt (norm_nonneg (b i)) (by positivity)).2 hterm
              simpa [Real.sqrt_eq_rpow] using hsqrt
            have hbabs : |b i| ≤ ‖b‖ := by simpa [Real.norm_eq_abs] using hb
            have hcoord : ‖siluVecSecondSlope x a b i‖ ≤
                (1 : ℝ) / 2 * ‖b‖ * ‖a i‖ := by
              simp only [siluVecSecondSlope, WithLp.ofLp_toLp, Real.norm_eq_abs, abs_mul]
              calc
                |deriv (deriv silu) (x i)| * |a i| * |b i| ≤
                    ((1 : ℝ) / 2) * |a i| * |b i| := by gcongr
                _ ≤ ((1 : ℝ) / 2) * ‖b‖ * ‖a i‖ := by
                    simpa [Real.norm_eq_abs, mul_comm, mul_left_comm, mul_assoc] using
                      (mul_le_mul_of_nonneg_left hbabs (by positivity : 0 ≤ (1 : ℝ) / 2 * |a i|))
            have hcoord0 : 0 ≤ ‖siluVecSecondSlope x a b i‖ := norm_nonneg _
            have hrhs0 : 0 ≤ (1 : ℝ) / 2 * ‖b‖ * ‖a i‖ := by positivity
            have hsq := (sq_le_sq₀ hcoord0 hrhs0).2 hcoord
            simpa [Real.rpow_natCast, mul_pow, mul_comm, mul_left_comm, mul_assoc] using hsq
      _ = ((1 : ℝ) / 2 * ‖b‖) ^ 2 * ∑ i : Fin n, ‖a i‖ ^ (2 : ℝ) := by
            rw [Finset.mul_sum]
  rw [PiLp.norm_eq_sum hs (siluVecSecondSlope x a b), PiLp.norm_eq_sum hs a]
  simp only [ENNReal.toReal_ofNat] at *
  have hroot := Real.sqrt_le_sqrt hsum
  have hc : 0 ≤ (1 : ℝ) / 2 * ‖b‖ := by positivity
  rw [Real.sqrt_mul (sq_nonneg ((1 : ℝ) / 2 * ‖b‖)), Real.sqrt_sq_eq_abs,
    abs_of_nonneg hc] at hroot
  simpa [Real.sqrt_eq_rpow, mul_assoc, mul_left_comm, mul_comm] using hroot

/-- Fixing one direction in the diagonal second-derivative candidate gives a
vector-valued map in the base point. -/
noncomputable def siluVecSlopeMap {n : ℕ} (a : EuclideanSpace ℝ (Fin n))
    (x : EuclideanSpace ℝ (Fin n)) : EuclideanSpace ℝ (Fin n) := siluVecSlope x a

/-- The fixed-direction slope map is differentiable everywhere. -/
theorem differentiableAt_siluVecSlopeMap {n : ℕ} (a x : EuclideanSpace ℝ (Fin n)) :
    DifferentiableAt ℝ (siluVecSlopeMap a) x := by
  rw [differentiableAt_piLp]
  intro i
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin n => ℝ) i
  have h := (hasDerivAt_deriv_silu (x i)).mul_const (a i)
  have h' := h.hasFDerivAt.comp x π.hasFDerivAt
  simpa [siluVecSlopeMap, siluVecSlope, π, Function.comp_def] using h'.differentiableAt

/-- Coordinate formula for the derivative of the fixed-direction slope map. -/
theorem fderiv_siluVecSlopeMap_apply {n : ℕ} (a x k : EuclideanSpace ℝ (Fin n))
    (i : Fin n) :
    (fderiv ℝ (siluVecSlopeMap a) x k) i =
      deriv (deriv silu) (x i) * a i * k i := by
  let F := fderiv ℝ (siluVecSlopeMap a) x
  have hF : HasFDerivAt (siluVecSlopeMap a) F x :=
    (differentiableAt_siluVecSlopeMap a x).hasFDerivAt
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin n => ℝ) i
  have hcoord := π.hasFDerivAt.comp x hF
  let D := (ContinuousLinearMap.toSpanSingleton ℝ
    (deriv (deriv silu) (x i) * a i)).comp π
  have hscalar : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin n) => deriv silu (y i) * a i) D x := by
    convert ((hasDerivAt_deriv_silu (x i)).mul_const (a i)).hasFDerivAt.comp x
      π.hasFDerivAt using 1
    · funext y
      simp [π]
    · ext y
      simp [D]
  have hscalar' : HasFDerivAt
      (fun y : EuclideanSpace ℝ (Fin n) => π (siluVecSlopeMap a y)) D x := by
    simpa [siluVecSlopeMap, siluVecSlope, π, D, PiLp.proj_apply] using hscalar
  have heq : π.comp F = D := hcoord.unique hscalar'
  have happly := congrArg (fun L : EuclideanSpace ℝ (Fin n) →L[ℝ] ℝ => L k) heq
  change (π (F k)) = D k at happly
  change (F k).ofLp i = k.ofLp i * (deriv (deriv silu) (x i) * a i) at happly
  calc
    (F k).ofLp i = k.ofLp i * (deriv (deriv silu) (x i) * a i) := by
      simpa [D, PiLp.proj_apply] using happly
    _ = deriv (deriv silu) (x i) * a i * k i := by ring

/-- The diagonal second-slope formula is the actual iterated Fréchet
derivative, coordinate by coordinate. -/
theorem iteratedFDeriv_siluVec_apply {n : ℕ} (x k a : EuclideanSpace ℝ (Fin n))
    (i : Fin n) :
    (fderiv ℝ (fderiv ℝ siluVec) x k a) i =
      deriv (deriv silu) (x i) * a i * k i := by
  let evalA := ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ (Fin n)) a
  have hG : HasFDerivAt (fderiv ℝ siluVec)
      (fderiv ℝ (fderiv ℝ siluVec) x) x :=
    (differentiableAt_fderiv_siluVec x).hasFDerivAt
  have hEval := evalA.hasFDerivAt.comp x hG
  have hEq : (fun y : EuclideanSpace ℝ (Fin n) => fderiv ℝ siluVec y a) =
      siluVecSlopeMap a := by
    funext y
    apply (PiLp.ext fun i => ?_)
    exact fderiv_siluVec_apply y a (differentiableAt_siluVec y) i
  have hSlope : DifferentiableAt ℝ (siluVecSlopeMap a) x :=
    differentiableAt_siluVecSlopeMap a x
  have hderiv : fderiv ℝ (siluVecSlopeMap a) x =
      evalA.comp (fderiv ℝ (fderiv ℝ siluVec) x) := by
    rw [← hEq]
    simpa [evalA, Function.comp_def] using hEval.fderiv
  calc
    (fderiv ℝ (fderiv ℝ siluVec) x k a) i =
        (fderiv ℝ (siluVecSlopeMap a) x k) i := by
          have hk := congrArg
            (fun L : EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin n) => L k)
            hderiv.symm
          simpa [evalA, ContinuousLinearMap.comp_apply,
            ContinuousLinearMap.apply_apply] using congrArg (fun v :
              EuclideanSpace ℝ (Fin n) => v i) hk
    _ = deriv (deriv silu) (x i) * a i * k i :=
      fderiv_siluVecSlopeMap_apply a x k i

/-- Operator-action bound for the actual iterated second Fréchet derivative of
vector SiLU. -/
theorem norm_iteratedFDeriv_siluVec_le {n : ℕ} (x k a : EuclideanSpace ℝ (Fin n)) :
    ‖fderiv ℝ (fderiv ℝ siluVec) x k a‖ ≤ (1 : ℝ) / 2 * ‖a‖ * ‖k‖ := by
  have heq : fderiv ℝ (fderiv ℝ siluVec) x k a = siluVecSecondSlope x a k := by
    ext i
    rw [iteratedFDeriv_siluVec_apply]
    rfl
  rw [heq]
  exact norm_siluVecSecondSlope_le x a k

/-- Coordinatewise product on a finite-dimensional Euclidean space. -/
noncomputable def hadamard {n : ℕ} (x y : EuclideanSpace ℝ (Fin n)) :
    EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 (fun i => x i * y i)

/-- The Euclidean norm of a coordinatewise product is bounded by the product
of the Euclidean norms, with no factor depending on dimension. -/
theorem norm_hadamard_le {n : ℕ} (x y : EuclideanSpace ℝ (Fin n)) :
    ‖hadamard x y‖ ≤ ‖x‖ * ‖y‖ := by
  have hs : 0 < (2 : ENNReal).toReal := by norm_num
  have hsum : (∑ i : Fin n, ‖hadamard x y i‖ ^ (2 : ℝ)) ≤
      (∑ i : Fin n, ‖x i‖ ^ (2 : ℝ)) *
        (∑ i : Fin n, ‖y i‖ ^ (2 : ℝ)) := by
    calc
      (∑ i : Fin n, ‖hadamard x y i‖ ^ (2 : ℝ)) ≤
          ∑ i : Fin n, ‖x i‖ ^ (2 : ℝ) *
            (∑ j : Fin n, ‖y j‖ ^ (2 : ℝ)) := by
              apply Finset.sum_le_sum
              intro i hi
              have hy : ‖y i‖ ^ 2 ≤ ∑ j : Fin n, ‖y j‖ ^ 2 :=
                Finset.single_le_sum (fun j hj => sq_nonneg ‖y j‖) (Finset.mem_univ i)
              have hcoord : ‖hadamard x y i‖ ^ 2 ≤ ‖x i‖ ^ 2 *
                  (∑ j : Fin n, ‖y j‖ ^ 2) := by
                simp only [hadamard, WithLp.ofLp_toLp, norm_mul]
                rw [mul_pow]
                exact mul_le_mul_of_nonneg_left hy (sq_nonneg ‖x i‖)
              simpa [Real.rpow_natCast, mul_pow] using hcoord
      _ = _ := by rw [Finset.sum_mul]
  rw [PiLp.norm_eq_sum hs (hadamard x y)]
  simp only [ENNReal.toReal_ofNat] at *
  have hroot := Real.sqrt_le_sqrt hsum
  have hx0 : 0 ≤ ∑ i : Fin n, ‖x i‖ ^ 2 := by positivity
  have hy0 : 0 ≤ ∑ i : Fin n, ‖y i‖ ^ 2 := by positivity
  calc
    (∑ i : Fin n, ‖hadamard x y i‖ ^ (2 : ℝ)) ^ ((1 : ℝ) / 2) ≤
        Real.sqrt ((∑ i : Fin n, ‖x i‖ ^ 2) * (∑ i : Fin n, ‖y i‖ ^ 2)) := by
          simpa [Real.sqrt_eq_rpow] using hroot
    _ = Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) *
        Real.sqrt (∑ i : Fin n, ‖y i‖ ^ 2) := Real.sqrt_mul hx0 _
    _ = ‖x‖ * ‖y‖ := by
          rw [PiLp.norm_eq_sum (p := (2 : ENNReal)) hs x,
            PiLp.norm_eq_sum (p := (2 : ENNReal)) hs y]
          simp [Real.sqrt_eq_rpow]

/-- SwiGLU gate before the output linear map. The input and hidden dimensions
are independent. -/
noncomputable def swigluGate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin m) :=
  hadamard (siluVec (W₁ x)) (W₃ x)

/-- The SwiGLU gate is differentiable everywhere. -/
theorem differentiableAt_swigluGate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x : EuclideanSpace ℝ (Fin d)) : DifferentiableAt ℝ (swigluGate W₁ W₃) x := by
  rw [differentiableAt_piLp]
  intro i
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  let L₁ := π.comp W₁
  let L₃ := π.comp W₃
  have hA : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i))
      ((ContinuousLinearMap.toSpanSingleton ℝ (deriv silu ((W₁ x) i))).comp L₁) x := by
    convert (silu_hasDerivAt_simplified ((W₁ x) i)).hasFDerivAt.comp x
      L₁.hasFDerivAt using 1
    · funext y
      simp [L₁, π]
    · ext y
      simp [L₁, π, deriv_silu]
  have hB : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => (W₃ y) i) L₃ x := by
    convert L₃.hasFDerivAt using 1
    funext y
    simp [L₃, π]
  have hmul := hA.differentiableAt.mul hB.differentiableAt
  change DifferentiableAt ℝ
    (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i) * (W₃ y) i) x
  exact hmul

/-- The generalized SwiGLU gate is twice continuously differentiable. -/
theorem contDiff_swigluGate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m)) :
    ContDiff ℝ 2 (swigluGate W₁ W₃) := by
  rw [contDiff_piLp]
  intro i
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  have hA : ContDiff ℝ 2 (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i)) := by
    have h := ContDiff.comp contDiff_silu (π.contDiff.comp W₁.contDiff)
    simpa [π, Function.comp_def] using h
  have hB : ContDiff ℝ 2 (fun y : EuclideanSpace ℝ (Fin d) => (W₃ y) i) := by
    simpa [π, Function.comp_def] using π.contDiff.comp W₃.contDiff
  have hmul := hA.mul hB
  change ContDiff ℝ 2 (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i) * (W₃ y) i)
  exact hmul

/-- The derivative map of the generalized SwiGLU gate is differentiable. -/
theorem differentiableAt_fderiv_swigluGate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x : EuclideanSpace ℝ (Fin d)) :
    DifferentiableAt ℝ (fderiv ℝ (swigluGate W₁ W₃)) x := by
  have h₂ : ContDiffAt ℝ 2 (swigluGate W₁ W₃) x := (contDiff_swigluGate W₁ W₃).contDiffAt
  have h₁ : ContDiffAt ℝ 1 (fderiv ℝ (swigluGate W₁ W₃)) x := by
    exact h₂.fderiv_right (by norm_num : (1 : WithTop ℕ∞) + 1 ≤ 2)
  exact h₁.differentiableAt (by norm_num : (1 : WithTop ℕ∞) ≠ 0)

/-- Applying the derivative of the full gate and then reading coordinate `i`
agrees with differentiating that scalar coordinate. -/
theorem fderiv_swigluGate_apply_coord {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h : EuclideanSpace ℝ (Fin d)) (i : Fin m) :
    (fderiv ℝ (swigluGate W₁ W₃) x h) i =
      fderiv ℝ (fun y => swigluGate W₁ W₃ y i) x h := by
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  let F := fderiv ℝ (swigluGate W₁ W₃) x
  have hF : HasFDerivAt (swigluGate W₁ W₃) F x :=
    (differentiableAt_swigluGate W₁ W₃ x).hasFDerivAt
  have hcomp := π.hasFDerivAt.comp x hF
  have hscalar : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => swigluGate W₁ W₃ y i)
      (fderiv ℝ (fun y => swigluGate W₁ W₃ y i) x) x :=
    ((differentiableAt_piLp (p := (2 : ENNReal)).mp
      (differentiableAt_swigluGate W₁ W₃ x)) i).hasFDerivAt
  have hfun : (fun y : EuclideanSpace ℝ (Fin d) => π (swigluGate W₁ W₃ y)) =
      fun y => swigluGate W₁ W₃ y i := by
    funext y
    simp [π, PiLp.proj_apply]
  have heq : π.comp F = fderiv ℝ (fun y => swigluGate W₁ W₃ y i) x := by
    apply hcomp.unique
    simpa [hfun, Function.comp_def] using hscalar
  have happly := congrArg (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ => L h) heq
  change (π (F h)) = _ at happly
  simpa [F, π, PiLp.proj_apply] using happly

/-- Coordinate formula for the first derivative of the SwiGLU gate. The two
summands are the derivatives of the SiLU branch and the linear gate branch. -/
theorem fderiv_swigluGate_coord {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h : EuclideanSpace ℝ (Fin d)) (i : Fin m) :
    fderiv ℝ (fun y => swigluGate W₁ W₃ y i) x h =
      deriv silu ((W₁ x) i) * (W₃ x) i * (W₁ h) i +
        silu ((W₁ x) i) * (W₃ h) i := by
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  let L₁ := π.comp W₁
  let L₃ := π.comp W₃
  let A := (ContinuousLinearMap.toSpanSingleton ℝ (deriv silu ((W₁ x) i))).comp L₁
  have hA : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i)) A x := by
    convert (silu_hasDerivAt_simplified ((W₁ x) i)).hasFDerivAt.comp x
      L₁.hasFDerivAt using 1
    · funext y
      simp [L₁, π, PiLp.proj_apply]
    · ext y
      simp [A, deriv_silu]
  have hB : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin d) => (W₃ y) i) L₃ x := by
    convert L₃.hasFDerivAt using 1
    funext y
    simp [L₃, π, PiLp.proj_apply]
  have hmul := fderiv_fun_mul hA.differentiableAt hB.differentiableAt
  have hAd : fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i)) x = A :=
    hA.fderiv
  have hBd : fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => (W₃ y) i) x = L₃ :=
    hB.fderiv
  have hformula := congrArg (fun D : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ => D h)
    (hmul.trans (by rw [hAd, hBd]))
  have hcoord : (fun y : EuclideanSpace ℝ (Fin d) => swigluGate W₁ W₃ y i) =
      fun y => silu ((W₁ y) i) * (W₃ y) i := by
    funext y
    rfl
  rw [hcoord]
  change fderiv ℝ (fun y => silu ((W₁ y) i) * (W₃ y) i) x h = _
  calc
    _ = silu ((W₁ x) i) * (W₃ h) i +
        (W₃ x) i * ((W₁ h) i * deriv silu ((W₁ x) i)) := by
          simpa [A, L₁, L₃, π, ContinuousLinearMap.comp_apply,
            PiLp.proj_apply, smul_eq_mul] using hformula
    _ = deriv silu ((W₁ x) i) * (W₃ x) i * (W₁ h) i +
        silu ((W₁ x) i) * (W₃ h) i := by ring

/-- Coordinate formula obtained by differentiating the first-derivative formula
of the gate in the base point. -/
theorem fderiv_swigluGate_coord_second {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h k : EuclideanSpace ℝ (Fin d)) (i : Fin m) :
    fderiv ℝ (fun y => fderiv ℝ (fun z => swigluGate W₁ W₃ z i) y h) x k =
      deriv (deriv silu) ((W₁ x) i) * (W₁ k) i * (W₃ x) i * (W₁ h) i +
        deriv silu ((W₁ x) i) * (W₃ k) i * (W₁ h) i +
        deriv silu ((W₁ x) i) * (W₁ k) i * (W₃ h) i := by
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  let L₁ := π.comp W₁
  let L₃ := π.comp W₃
  let A := fun y : EuclideanSpace ℝ (Fin d) => silu ((W₁ y) i)
  let A' := fun y : EuclideanSpace ℝ (Fin d) => deriv silu ((W₁ y) i)
  let B := fun y : EuclideanSpace ℝ (Fin d) => (W₃ y) i
  let c := (W₁ h) i
  let e := (W₃ h) i
  let DA := (ContinuousLinearMap.toSpanSingleton ℝ (deriv silu ((W₁ x) i))).comp L₁
  let DA' := (ContinuousLinearMap.toSpanSingleton ℝ
    (deriv (deriv silu) ((W₁ x) i))).comp L₁
  have hA : HasFDerivAt A DA x := by
    convert (silu_hasDerivAt_simplified ((W₁ x) i)).hasFDerivAt.comp x
      L₁.hasFDerivAt using 1
    · funext y
      simp [A, L₁, π]
    · ext y
      simp [DA, deriv_silu]
  have hA' : HasFDerivAt A' DA' x := by
    convert (hasDerivAt_deriv_silu ((W₁ x) i)).hasFDerivAt.comp x
      L₁.hasFDerivAt using 1
    · funext y
      simp [A', L₁, π]
    · ext y
      simp [DA']
  have hB : HasFDerivAt B L₃ x := by
    convert L₃.hasFDerivAt using 1
    funext y
    simp [B, L₃, π]
  have hfirst : (fun y : EuclideanSpace ℝ (Fin d) =>
      fderiv ℝ (fun z => swigluGate W₁ W₃ z i) y h) =
      fun y => A' y * B y * c + A y * e := by
    funext y
    rw [fderiv_swigluGate_coord W₁ W₃ y h i]
  rw [hfirst]
  have ht₁ := (hA'.mul hB).mul_const c
  have ht₂ := hA.mul_const e
  have hsum := ht₁.add ht₂
  have hEval := congrArg (fun D : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ => D k) hsum.fderiv
  convert hEval using 1
  simp [A', B, c, e, DA, DA', L₁, L₃, π,
    ContinuousLinearMap.comp_apply, smul_eq_mul, deriv_silu]
  ring

/-- Reading a coordinate after applying the actual iterated second derivative
of the full gate agrees with differentiating its scalar coordinate derivative. -/
theorem iteratedFDeriv_swigluGate_apply_coord {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x k a : EuclideanSpace ℝ (Fin d)) (i : Fin m) :
    (fderiv ℝ (fderiv ℝ (swigluGate W₁ W₃)) x k a) i =
      fderiv ℝ (fun y => fderiv ℝ (fun z => swigluGate W₁ W₃ z i) y a) x k := by
  let π := PiLp.proj (𝕜 := ℝ) (2 : ENNReal) (fun _ : Fin m => ℝ) i
  let F := fderiv ℝ (swigluGate W₁ W₃)
  let evalA := ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ (Fin m)) a
  have hF : HasFDerivAt F (fderiv ℝ F x) x :=
    (differentiableAt_fderiv_swigluGate W₁ W₃ x).hasFDerivAt
  have hEval := evalA.hasFDerivAt.comp x hF
  have hcomp := π.hasFDerivAt.comp x hEval
  have hfun : (fun y : EuclideanSpace ℝ (Fin d) => π (evalA (F y))) =
      fun y => fderiv ℝ (fun z => swigluGate W₁ W₃ z i) y a := by
    funext y
    simp [F, evalA, π, PiLp.proj_apply, fderiv_swigluGate_apply_coord]
  have hderiv := hcomp.fderiv
  have happly := congrArg (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ => L k) hderiv
  have hscalar : fderiv ℝ
      (fun y => fderiv ℝ (fun z => swigluGate W₁ W₃ z i) y a) x k =
        π (evalA (fderiv ℝ F x k)) := by
    calc
      _ = fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => π (evalA (F y))) x k := by
        rw [← hfun]
      _ = π (evalA (fderiv ℝ F x k)) := by
        simpa [F, evalA, π, Function.comp_def, ContinuousLinearMap.comp_apply,
          ContinuousLinearMap.apply_apply, PiLp.proj_apply] using happly
  simpa [π, evalA, F, ContinuousLinearMap.apply_apply, PiLp.proj_apply] using hscalar.symm

/-- Coordinate formula for the actual iterated second derivative of the
generalized SwiGLU gate. -/
theorem iteratedFDeriv_swigluGate_coord {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x k a : EuclideanSpace ℝ (Fin d)) (i : Fin m) :
    (fderiv ℝ (fderiv ℝ (swigluGate W₁ W₃)) x k a) i =
      deriv (deriv silu) ((W₁ x) i) * (W₁ k) i * (W₃ x) i * (W₁ a) i +
        deriv silu ((W₁ x) i) * (W₃ k) i * (W₁ a) i +
        deriv silu ((W₁ x) i) * (W₁ k) i * (W₃ a) i := by
  rw [iteratedFDeriv_swigluGate_apply_coord,
    fderiv_swigluGate_coord_second]

/-- Euclidean norm estimate for the actual first derivative of the SwiGLU
gate. The dependence on the state norm is explicit. -/
theorem norm_fderiv_swigluGate_le {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h : EuclideanSpace ℝ (Fin d)) :
    ‖fderiv ℝ (swigluGate W₁ W₃) x h‖ ≤
      (21 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by
  have hformula : fderiv ℝ (swigluGate W₁ W₃) x h =
      hadamard (siluVecSlope (W₁ x) (W₁ h)) (W₃ x) +
        hadamard (siluVec (W₁ x)) (W₃ h) := by
    ext i
    rw [fderiv_swigluGate_apply_coord, fderiv_swigluGate_coord]
    simp [hadamard, siluVec, siluVecSlope]
    ring
  have hfirst : ‖hadamard (siluVecSlope (W₁ x) (W₁ h)) (W₃ x)‖ ≤
      (11 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by
    calc
      _ ≤ ‖siluVecSlope (W₁ x) (W₁ h)‖ * ‖W₃ x‖ := norm_hadamard_le _ _
      _ ≤ ((11 : ℝ) / 10 * (‖W₁‖ * ‖h‖)) * (‖W₃‖ * ‖x‖) := by
        apply mul_le_mul
        · calc
            ‖siluVecSlope (W₁ x) (W₁ h)‖ ≤ (11 : ℝ) / 10 * ‖W₁ h‖ :=
              norm_siluVecSlope_le _ _
            _ ≤ (11 : ℝ) / 10 * (‖W₁‖ * ‖h‖) := by
              gcongr
              exact W₁.le_opNorm h
        · exact W₃.le_opNorm x
        · positivity
        · positivity
      _ = _ := by ring
  have hsecond : ‖hadamard (siluVec (W₁ x)) (W₃ h)‖ ≤
      ‖W₁‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by
    calc
      _ ≤ ‖siluVec (W₁ x)‖ * ‖W₃ h‖ := norm_hadamard_le _ _
      _ ≤ ‖W₁ x‖ * (‖W₃‖ * ‖h‖) := by
        gcongr
        · exact norm_siluVec_le _
        · exact W₃.le_opNorm h
      _ ≤ (‖W₁‖ * ‖x‖) * (‖W₃‖ * ‖h‖) := by
        gcongr
        exact W₁.le_opNorm x
      _ = _ := by ring
  calc
    ‖fderiv ℝ (swigluGate W₁ W₃) x h‖ =
        ‖hadamard (siluVecSlope (W₁ x) (W₁ h)) (W₃ x) +
          hadamard (siluVec (W₁ x)) (W₃ h)‖ := by rw [hformula]
    _ ≤ ‖hadamard (siluVecSlope (W₁ x) (W₁ h)) (W₃ x)‖ +
        ‖hadamard (siluVec (W₁ x)) (W₃ h)‖ := norm_add_le _ _
    _ ≤ (21 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by
      rw [show (21 : ℝ) / 10 = (11 : ℝ) / 10 + 1 by norm_num]
      nlinarith [hfirst, hsecond]

/-- Full SwiGLU map, including the output linear transformation. -/
noncomputable def swiglu {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  W₂ (swigluGate W₁ W₃ x)

/-- Full SwiGLU is twice continuously differentiable in finite dimensions. -/
theorem contDiff_swiglu {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m)) :
    ContDiff ℝ 2 (swiglu W₁ W₂ W₃) := by
  change ContDiff ℝ 2 (fun x => W₂ (swigluGate W₁ W₃ x))
  exact W₂.contDiff.comp (contDiff_swigluGate W₁ W₃)

/-- The derivative map of full SwiGLU is differentiable. -/
theorem differentiableAt_fderiv_swiglu {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x : EuclideanSpace ℝ (Fin d)) : DifferentiableAt ℝ (fderiv ℝ (swiglu W₁ W₂ W₃)) x := by
  have h₂ : ContDiffAt ℝ 2 (swiglu W₁ W₂ W₃) x := (contDiff_swiglu W₁ W₂ W₃).contDiffAt
  have h₁ : ContDiffAt ℝ 1 (fderiv ℝ (swiglu W₁ W₂ W₃)) x := by
    exact h₂.fderiv_right (by norm_num : (1 : WithTop ℕ∞) + 1 ≤ 2)
  exact h₁.differentiableAt (by norm_num : (1 : WithTop ℕ∞) ≠ 0)

/-- The derivative of the full SwiGLU map is the output linear map applied to
the derivative of its gate. -/
theorem fderiv_swiglu_apply {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h : EuclideanSpace ℝ (Fin d)) :
    fderiv ℝ (swiglu W₁ W₂ W₃) x h = W₂ (fderiv ℝ (swigluGate W₁ W₃) x h) := by
  have hgate := (differentiableAt_swigluGate W₁ W₃ x).hasFDerivAt
  have hcomp := W₂.hasFDerivAt.comp x hgate
  have hEq := congrArg (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ]
      EuclideanSpace ℝ (Fin d) => L h) hcomp.fderiv
  change fderiv ℝ (fun y => W₂ (swigluGate W₁ W₃ y)) x h = _
  exact hEq

/-- The actual second derivative of SwiGLU is the output linear map applied to
the actual second derivative of its gate. -/
theorem iteratedFDeriv_swiglu_apply {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x k a : EuclideanSpace ℝ (Fin d)) :
    fderiv ℝ (fderiv ℝ (swiglu W₁ W₂ W₃)) x k a =
      W₂ (fderiv ℝ (fderiv ℝ (swigluGate W₁ W₃)) x k a) := by
  let gateEval := ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ (Fin m)) a
  let outEval := ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ (Fin d)) a
  have hGate : HasFDerivAt (fderiv ℝ (swigluGate W₁ W₃))
      (fderiv ℝ (fderiv ℝ (swigluGate W₁ W₃)) x) x :=
    (differentiableAt_fderiv_swigluGate W₁ W₃ x).hasFDerivAt
  have hOut : HasFDerivAt (fderiv ℝ (swiglu W₁ W₂ W₃))
      (fderiv ℝ (fderiv ℝ (swiglu W₁ W₂ W₃)) x) x :=
    (differentiableAt_fderiv_swiglu W₁ W₂ W₃ x).hasFDerivAt
  have hGateEval := gateEval.hasFDerivAt.comp x hGate
  have hGateOut := W₂.hasFDerivAt.comp x hGateEval
  have hOutEval := outEval.hasFDerivAt.comp x hOut
  have hfun : (fun y : EuclideanSpace ℝ (Fin d) =>
      outEval (fderiv ℝ (swiglu W₁ W₂ W₃) y)) =
      fun y => W₂ (gateEval (fderiv ℝ (swigluGate W₁ W₃) y)) := by
    funext y
    simpa [outEval, gateEval, ContinuousLinearMap.apply_apply] using
      fderiv_swiglu_apply W₁ W₂ W₃ y a
  have hEq := hOutEval.unique (by simpa [hfun, Function.comp_def] using hGateOut)
  have happly := congrArg
    (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) => L k) hEq
  simpa [outEval, gateEval, ContinuousLinearMap.apply_apply] using happly

/-- Global derivative bound for the full SwiGLU map, with state norm explicit. -/
theorem norm_fderiv_swiglu_le {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x h : EuclideanSpace ℝ (Fin d)) :
    ‖fderiv ℝ (swiglu W₁ W₂ W₃) x h‖ ≤
      (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by
  rw [fderiv_swiglu_apply]
  calc
    ‖W₂ (fderiv ℝ (swigluGate W₁ W₃) x h)‖ ≤
        ‖W₂‖ * ‖fderiv ℝ (swigluGate W₁ W₃) x h‖ := W₂.le_opNorm _
    _ ≤ ‖W₂‖ * ((21 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖x‖ * ‖h‖) := by
        gcongr
        exact norm_fderiv_swigluGate_le W₁ W₃ x h
    _ = (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ‖x‖ * ‖h‖ := by ring

/-- Local first-derivative constant for SwiGLU on a ball of radius `ρ`, in the
same form used by the article. -/
theorem norm_fderiv_swiglu_le_on_ball {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (x h : EuclideanSpace ℝ (Fin d)) (hx : ‖x‖ ≤ ρ) :
    ‖fderiv ℝ (swiglu W₁ W₂ W₃) x h‖ ≤
      (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ρ * ‖h‖ := by
  calc
    ‖fderiv ℝ (swiglu W₁ W₂ W₃) x h‖ ≤
        (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ‖x‖ * ‖h‖ :=
      norm_fderiv_swiglu_le W₁ W₂ W₃ x h
    _ ≤ (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ρ * ‖h‖ := by
      gcongr

/-- The coordinatewise expression predicted for the second derivative of the
SwiGLU gate. -/
noncomputable def swigluGateSecondCandidate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x a b : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin m) :=
  hadamard (siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)) (W₃ x) +
    hadamard (siluVecSlope (W₁ x) (W₁ a)) (W₃ b) +
    hadamard (siluVecSlope (W₁ x) (W₁ b)) (W₃ a)

/-- Bound on the second-derivative expression for the SwiGLU gate. -/
theorem norm_swigluGateSecondCandidate_le {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x a b : EuclideanSpace ℝ (Fin d)) :
    ‖swigluGateSecondCandidate W₁ W₃ x a b‖ ≤
      ‖W₁‖ * ‖W₃‖ * ((1 : ℝ) / 2 * ‖W₁‖ * ‖x‖ + (11 : ℝ) / 5) *
        ‖a‖ * ‖b‖ := by
  have hcurv :
      ‖hadamard (siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)) (W₃ x)‖ ≤
        (1 : ℝ) / 2 * ‖W₁‖ ^ 2 * ‖W₃‖ * ‖x‖ * ‖a‖ * ‖b‖ := by
    calc
      _ ≤ ‖siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)‖ * ‖W₃ x‖ :=
        norm_hadamard_le _ _
      _ ≤ ((1 : ℝ) / 2 * (‖W₁ a‖ * ‖W₁ b‖)) * (‖W₃‖ * ‖x‖) := by
        apply mul_le_mul
        · calc
            ‖siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)‖ ≤
                (1 : ℝ) / 2 * ‖W₁ a‖ * ‖W₁ b‖ := norm_siluVecSecondSlope_le _ _ _
            _ = (1 : ℝ) / 2 * (‖W₁ a‖ * ‖W₁ b‖) := by ring
        · exact W₃.le_opNorm x
        · positivity
        · positivity
      _ ≤ ((1 : ℝ) / 2 * ((‖W₁‖ * ‖a‖) * (‖W₁‖ * ‖b‖))) *
          (‖W₃‖ * ‖x‖) := by
        gcongr
        · exact W₁.le_opNorm a
        · exact W₁.le_opNorm b
      _ = (1 : ℝ) / 2 * ‖W₁‖ ^ 2 * ‖W₃‖ * ‖x‖ * ‖a‖ * ‖b‖ := by ring_nf
  have hcross₁ :
      ‖hadamard (siluVecSlope (W₁ x) (W₁ a)) (W₃ b)‖ ≤
        (11 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖a‖ * ‖b‖ := by
    calc
      _ ≤ ‖siluVecSlope (W₁ x) (W₁ a)‖ * ‖W₃ b‖ := norm_hadamard_le _ _
      _ ≤ ((11 : ℝ) / 10 * (‖W₁‖ * ‖a‖)) * (‖W₃‖ * ‖b‖) := by
        apply mul_le_mul
        · calc
            ‖siluVecSlope (W₁ x) (W₁ a)‖ ≤ (11 : ℝ) / 10 * ‖W₁ a‖ :=
              norm_siluVecSlope_le _ _
            _ ≤ (11 : ℝ) / 10 * (‖W₁‖ * ‖a‖) := by gcongr; exact W₁.le_opNorm a
        · exact W₃.le_opNorm b
        · positivity
        · positivity
      _ = _ := by ring
  have hcross₂ :
      ‖hadamard (siluVecSlope (W₁ x) (W₁ b)) (W₃ a)‖ ≤
        (11 : ℝ) / 10 * ‖W₁‖ * ‖W₃‖ * ‖a‖ * ‖b‖ := by
    calc
      _ ≤ ‖siluVecSlope (W₁ x) (W₁ b)‖ * ‖W₃ a‖ := norm_hadamard_le _ _
      _ ≤ ((11 : ℝ) / 10 * (‖W₁‖ * ‖b‖)) * (‖W₃‖ * ‖a‖) := by
        apply mul_le_mul
        · calc
            ‖siluVecSlope (W₁ x) (W₁ b)‖ ≤ (11 : ℝ) / 10 * ‖W₁ b‖ :=
              norm_siluVecSlope_le _ _
            _ ≤ (11 : ℝ) / 10 * (‖W₁‖ * ‖b‖) := by gcongr; exact W₁.le_opNorm b
        · exact W₃.le_opNorm a
        · positivity
        · positivity
      _ = _ := by ring
  calc
    ‖swigluGateSecondCandidate W₁ W₃ x a b‖ ≤
        ‖hadamard (siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)) (W₃ x)‖ +
          ‖hadamard (siluVecSlope (W₁ x) (W₁ a)) (W₃ b)‖ +
          ‖hadamard (siluVecSlope (W₁ x) (W₁ b)) (W₃ a)‖ := by
            dsimp [swigluGateSecondCandidate]
            calc
              _ ≤ ‖hadamard (siluVecSecondSlope (W₁ x) (W₁ a) (W₁ b)) (W₃ x) +
                    hadamard (siluVecSlope (W₁ x) (W₁ a)) (W₃ b)‖ +
                    ‖hadamard (siluVecSlope (W₁ x) (W₁ b)) (W₃ a)‖ := norm_add_le _ _
              _ ≤ _ := by gcongr; exact norm_add_le _ _
    _ ≤ _ := by
      rw [show (11 : ℝ) / 5 = (11 : ℝ) / 10 + (11 : ℝ) / 10 by norm_num]
      nlinarith [hcurv, hcross₁, hcross₂]

/-- Local bound for the full SwiGLU second-derivative expression on a ball. -/
theorem norm_swigluSecondCandidate_le_on_ball {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (x a b : EuclideanSpace ℝ (Fin d)) (hx : ‖x‖ ≤ ρ) :
    ‖W₂ (swigluGateSecondCandidate W₁ W₃ x a b)‖ ≤
      ‖W₁‖ * ‖W₂‖ * ‖W₃‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁‖ * ρ) * ‖a‖ * ‖b‖ := by
  calc
    _ ≤ ‖W₂‖ * ‖swigluGateSecondCandidate W₁ W₃ x a b‖ := W₂.le_opNorm _
    _ ≤ ‖W₂‖ * (‖W₁‖ * ‖W₃‖ *
        ((1 : ℝ) / 2 * ‖W₁‖ * ‖x‖ + (11 : ℝ) / 5) * ‖a‖ * ‖b‖) := by
          gcongr
          exact norm_swigluGateSecondCandidate_le W₁ W₃ x a b
    _ = ‖W₁‖ * ‖W₂‖ * ‖W₃‖ *
        ((1 : ℝ) / 2 * ‖W₁‖ * ‖x‖ + (11 : ℝ) / 5) * ‖a‖ * ‖b‖ := by ring
    _ ≤ _ := by
      have hcoef : (1 : ℝ) / 2 * ‖W₁‖ * ‖x‖ + (11 : ℝ) / 5 ≤
          (11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁‖ * ρ := by
        nlinarith [norm_nonneg W₁, hx]
      have hfac : 0 ≤ ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ‖a‖ * ‖b‖ := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hcoef hfac]

/-- The coordinate second-derivative expression is the actual iterated second
Fréchet derivative of the generalized gate. -/
theorem iteratedFDeriv_swigluGate_eq_candidate {d m : ℕ}
    (W₁ W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (x k a : EuclideanSpace ℝ (Fin d)) :
    fderiv ℝ (fderiv ℝ (swigluGate W₁ W₃)) x k a =
      swigluGateSecondCandidate W₁ W₃ x a k := by
  ext i
  rw [iteratedFDeriv_swigluGate_coord]
  simp [swigluGateSecondCandidate, siluVecSecondSlope, siluVecSlope,
    hadamard, WithLp.ofLp_toLp]
  ring

/-- Actual local curvature bound for full SwiGLU, now with independent input
and hidden dimensions. -/
theorem norm_iteratedFDeriv_swiglu_le_on_ball {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (x k a : EuclideanSpace ℝ (Fin d)) (hx : ‖x‖ ≤ ρ) :
    ‖fderiv ℝ (fderiv ℝ (swiglu W₁ W₂ W₃)) x k a‖ ≤
      ‖W₁‖ * ‖W₂‖ * ‖W₃‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁‖ * ρ) * ‖a‖ * ‖k‖ := by
  rw [iteratedFDeriv_swiglu_apply, iteratedFDeriv_swigluGate_eq_candidate]
  exact norm_swigluSecondCandidate_le_on_ball W₁ W₂ W₃ ρ x a k hx

/-- Package the proven local SwiGLU estimates as the smooth residual-MLP
interface used by the propagation theorem. -/
@[expose]
noncomputable def swigluSmoothResidualMLP {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (hρ : 0 ≤ ρ) : SmoothResidualMLP (EuclideanSpace ℝ (Fin d)) where
  f := swiglu W₁ W₂ W₃
  radius := ρ
  lipschitz := (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ρ
  curvature := ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁‖ * ρ)
  radius_nonneg := hρ
  lipschitz_nonneg := by positivity
  curvature_nonneg := by positivity
  map_zero := by
    have hgate : swigluGate W₁ W₃ 0 = 0 := by
      ext i
      simp [swigluGate, hadamard, siluVec, silu]
    simp [swiglu, hgate]
  smoothAt := by
    intro x hx
    exact (contDiff_swiglu W₁ W₂ W₃).contDiffAt
  deriv_bound := by
    intro x hx
    apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
    intro h
    exact (norm_fderiv_swiglu_le_on_ball W₁ W₂ W₃ ρ x h hx)
  second_deriv_action_bound := by
    intro x hx a b
    have hD (z : EuclideanSpace ℝ (Fin d)) :
        fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => y + swiglu W₁ W₂ W₃ y) z =
          ContinuousLinearMap.id ℝ _ + fderiv ℝ (swiglu W₁ W₂ W₃) z := by
      change fderiv ℝ ((id : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)) +
        swiglu W₁ W₂ W₃) z = _
      rw [fderiv_add differentiableAt_id
        ((contDiff_swiglu W₁ W₂ W₃).contDiffAt.differentiableAt (by norm_num))]
      simp [fderiv_id]
    have hResidualFun : (fun z : EuclideanSpace ℝ (Fin d) =>
        fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => y + swiglu W₁ W₂ W₃ y) z a) =
        fun z => a + fderiv ℝ (swiglu W₁ W₂ W₃) z a := by
      funext z
      rw [hD z]
      simp
    let evalA := ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ (Fin d)) a
    have hEvalDiff : DifferentiableAt ℝ (fun z : EuclideanSpace ℝ (Fin d) =>
        fderiv ℝ (swiglu W₁ W₂ W₃) z a) x := by
      have h := evalA.differentiableAt.comp x
        (differentiableAt_fderiv_swiglu W₁ W₂ W₃ x)
      simpa [evalA, Function.comp_def] using h
    have hResidualSecond :
        fderiv ℝ (fun z : EuclideanSpace ℝ (Fin d) =>
          fderiv ℝ (fun y : EuclideanSpace ℝ (Fin d) => y + swiglu W₁ W₂ W₃ y) z a) x b =
        fderiv ℝ (fderiv ℝ (swiglu W₁ W₂ W₃)) x b a := by
      rw [hResidualFun, fderiv_fun_add (differentiableAt_const a) hEvalDiff]
      simp
      have hF := (differentiableAt_fderiv_swiglu W₁ W₂ W₃ x).hasFDerivAt
      have hEval := evalA.hasFDerivAt.comp x hF
      have happly := congrArg (fun L : EuclideanSpace ℝ (Fin d) →L[ℝ]
        EuclideanSpace ℝ (Fin d) => L b) hEval.fderiv
      simpa [evalA, Function.comp_def, ContinuousLinearMap.comp_apply,
        ContinuousLinearMap.apply_apply] using happly
    rw [hResidualSecond]
    exact norm_iteratedFDeriv_swiglu_le_on_ball W₁ W₂ W₃ ρ x b a hx

@[simp] theorem swigluSmoothResidualMLP_radius {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (swigluSmoothResidualMLP W₁ W₂ W₃ ρ hρ).radius = ρ := rfl

@[simp] theorem swigluSmoothResidualMLP_lipschitz {d m : ℕ}
    (W₁ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (swigluSmoothResidualMLP W₁ W₂ W₃ ρ hρ).lipschitz =
      (21 : ℝ) / 10 * ‖W₁‖ * ‖W₂‖ * ‖W₃‖ * ρ := rfl

/-- Build an attention-plus-SwiGLU layer sequence using the already proved
smooth-MLP interface. -/
noncomputable def causalSwiGLUNetworkLayers {d m N : ℕ} {κ : Type*}
    [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) N κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (hρ : ∀ n, 0 ≤ ρ n) :
    ℕ → CausalSmoothMLPLayer (EuclideanSpace ℝ (Fin d)) N κ :=
  fun n => ⟨attention n,
    swigluSmoothResidualMLP (W₁ n) (W₂ n) (W₃ n) (ρ n) (hρ n)⟩

/-- The first-derivative coefficient read by the generic network recurrence
for a SwiGLU layer. -/
@[simp] theorem causalSwiGLUNetworkLayers_lipschitz {d m N : ℕ} {κ : Type*}
    [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) N κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (hρ : ∀ n, 0 ≤ ρ n) (n : ℕ) :
    ((causalSwiGLUNetworkLayers attention W₁ W₂ W₃ ρ hρ n).mlp.lipschitz) =
      (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * ρ n := by
  rfl

/-- The curvature coefficient read by the generic network recurrence for a
SwiGLU layer. -/
@[simp] theorem causalSwiGLUNetworkLayers_curvature {d m N : ℕ} {κ : Type*}
    [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) N κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (hρ : ∀ n, 0 ≤ ρ n) (n : ℕ) :
    ((causalSwiGLUNetworkLayers attention W₁ W₂ W₃ ρ hρ n).mlp.curvature) =
      ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * ρ n) := by
  rfl

/-- Paper recurrence specialized to SwiGLU layers.  The attention-side
coefficients remain supplied by the existing attention estimates; the MLP
coefficients are the explicit first- and second-derivative bounds above. -/
noncomputable def swigluPaperRecurrence {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) : ℕ → ℝ × ℝ × ℝ :=
  smoothMLPPaperRecurrence H K Kpaper O
    (fun n => (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * ρ n)
    (fun n => ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * ρ n)) Omlp

/-- The specialized recurrence is exactly the generic network recurrence
after inserting the SwiGLU adapter.  In particular its θ coordinate gives
the depth-wise mixed-difference coefficient with SwiGLU constants exposed. -/
theorem swigluPaperRecurrence_eq_network {d m N : ℕ} {κ : Type*}
    [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) N κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (hρ : ∀ n, 0 ≤ ρ n)
    (H K Kpaper O Omlp : ℕ → ℝ) :
    swigluPaperRecurrence H K Kpaper O Omlp W₁ W₂ W₃ ρ =
      smoothMLPPaperRecurrence H K Kpaper O
        (fun n => (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ ρ hρ n).mlp.lipschitz)
        (fun n => (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ ρ hρ n).mlp.curvature)
        Omlp := by
  funext n
  simp [swigluPaperRecurrence]

/-- Explicit θ_L supplied by SwiGLU's local derivative bounds. -/
noncomputable def swigluTheta {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (L : ℕ) : ℝ :=
  (swigluPaperRecurrence H K Kpaper O Omlp W₁ W₂ W₃ ρ L).2.2

/-- The generic quadratic-step factor after inserting the proven SwiGLU
first- and second-derivative coefficients. -/
noncomputable def swigluPaperStepQuadraticFactor {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (n : ℕ) : ℝ :=
  smoothMLPPaperStepQuadraticFactor H K Kpaper O
    (fun ℓ => (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ)
    (fun ℓ => ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ ℓ‖ * r ℓ)) Omlp n

/-- Finite-depth explicit θ bound for the SwiGLU recurrence. The hypotheses
expose exactly the two finite caps needed by the generic argument: the
attention radius `O≤B₀` and the SwiGLU-specialized one-step factor `≤A`. -/
theorem swigluTheta_finite_quadratic_bound {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (A B₀ : ℝ) (L : ℕ)
    (hA : 1 ≤ A) (hB₀ : 1 ≤ B₀)
    (hr : ∀ n, 0 ≤ r n)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hFactor : ∀ n < L,
      swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r n ≤ A) :
    swigluTheta H K Kpaper O Omlp W₁ W₂ W₃ r L ≤
      A ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  have hm : ∀ n, 0 ≤ (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n := by
    intro n
    have hrn := hr n
    positivity
  have hc : ∀ n, 0 ≤ ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) := by
    intro n
    have hrn := hr n
    positivity
  have hbound := smoothMLPPaperRecurrence_theta_finite_quadratic_bound
    H K Kpaper O
    (fun n => (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n)
    (fun n => ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n)) Omlp A B₀ L
    hA hB₀ hH hK hKpaper hO hm hc hOmlp hOcap (by
      intro n hn
      simpa [swigluPaperStepQuadraticFactor] using hFactor n hn)
  simpa [swigluTheta, swigluPaperRecurrence] using hbound

/-- Finite-depth SwiGLU bound with a separate explicit quadratic factor for
each layer. The resulting envelope preserves the actual factor sequence and
does not require a common coefficient cap. -/
theorem swigluTheta_finite_layerwise_bound {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (B₀ : ℝ) (L : ℕ)
    (hB₀ : 1 ≤ B₀) (hr : ∀ n, 0 ≤ r n)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀) :
    swigluTheta H K Kpaper O Omlp W₁ W₂ W₃ r L ≤
      smoothMLPQuadraticEnvelopeLayerwise
        (swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r) B₀ L := by
  let mLip : ℕ → ℝ := fun n =>
    (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n
  let curvature : ℕ → ℝ := fun n =>
    ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n)
  have hm : ∀ n, 0 ≤ mLip n := by
    intro n
    have hrn := hr n
    dsimp [mLip]
    positivity
  have hc : ∀ n, 0 ≤ curvature n := by
    intro n
    have hrn := hr n
    dsimp [curvature]
    positivity
  have hA : ∀ n < L,
      1 ≤ swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r n := by
    intro n hn
    have hmn := hm n
    have hcn := hc n
    have hHn := hH n
    have hKn := hK n
    have hKpn := hKpaper n
    have hOn := hO n
    have hOmlpn := hOmlp n
    have hd : 0 ≤ H n * Kpaper n := mul_nonneg hHn hKpn
    have hf : 0 ≤ H n * K n := mul_nonneg hHn hKn
    have he : 0 ≤ H n * K n * O n := mul_nonneg hf hOn
    have hg : 0 ≤ curvature n * Omlp n := mul_nonneg hcn hOmlpn
    have ht1 : 0 ≤ (1 + mLip n) * (1 + 2 * (H n * Kpaper n)) := by positivity
    have ht2 : 0 ≤ (1 + mLip n) *
        (1 + 3 * (H n * Kpaper n) + 26 * (H n * K n * O n)) := by positivity
    have ht3 : 0 ≤ 2 * (curvature n * Omlp n) *
        (1 + 2 * (H n * Kpaper n)) := by positivity
    have ht4 : 0 ≤ (1 + mLip n) *
        (1 + 2 * (H n * Kpaper n) + 40 * (H n * K n)) := by positivity
    have ht5 : 0 ≤ curvature n * (1 + 2 * (H n * Kpaper n)) ^ 2 := by positivity
    have ht1' : 0 ≤ (1 + (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n) *
        (1 + 2 * (H n * Kpaper n)) := by simpa [mLip] using ht1
    have ht2' : 0 ≤ (1 + (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n) *
        (1 + 3 * (H n * Kpaper n) + 26 * (H n * K n * O n)) := by simpa [mLip] using ht2
    have ht3' : 0 ≤ 2 * (‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) * Omlp n) *
        (1 + 2 * (H n * Kpaper n)) := by simpa [curvature] using ht3
    have ht4' : 0 ≤ (1 + (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n) *
        (1 + 2 * (H n * Kpaper n) + 40 * (H n * K n)) := by simpa [mLip] using ht4
    have ht5' : 0 ≤ ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) *
        (1 + 2 * (H n * Kpaper n)) ^ 2 := by simpa [curvature] using ht5
    have hnonneg : 0 ≤
        swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r n - 1 := by
      dsimp [swigluPaperStepQuadraticFactor, smoothMLPPaperStepQuadraticFactor]
      nlinarith [ht1', ht2', ht3', ht4', ht5']
    linarith
  have hbound := smoothMLPPaperRecurrence_theta_finite_layerwise_bound
    H K Kpaper O mLip curvature Omlp
    (swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r)
    B₀ L hB₀ hH hK hKpaper hO hm hc hOmlp hOcap hA (by
      intro n hn
      rfl)
  simpa [swigluTheta, swigluPaperRecurrence, mLip, curvature,
    swigluPaperStepQuadraticFactor] using hbound

/-- Uniform-coefficient SwiGLU corollary. The per-layer derivative constants
are inserted directly into the cap hypotheses; the resulting universal step
factor is `168 M^5`. -/
theorem swigluTheta_finite_uniform_bound {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (M B₀ : ℝ) (L : ℕ)
    (hM : 1 ≤ M) (hB₀ : 1 ≤ B₀) (hr : ∀ n, 0 ≤ r n)
    (hH0 : ∀ n, 0 ≤ H n) (hK0 : ∀ n, 0 ≤ K n)
    (hKpaper0 : ∀ n, 0 ≤ Kpaper n) (hO0 : ∀ n, 0 ≤ O n)
    (hOmlp0 : ∀ n, 0 ≤ Omlp n)
    (hCaps : ∀ n < L,
      H n ≤ M ∧ K n ≤ M ∧ Kpaper n ≤ M ∧ O n ≤ M ∧
      (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n ≤ M ∧
      ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) ≤ M ∧
      Omlp n ≤ M)
    (hOcap : ∀ n < L, O n ≤ B₀) :
    swigluTheta H K Kpaper O Omlp W₁ W₂ W₃ r L ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  have hM0 : 0 ≤ M := le_trans (by norm_num) hM
  have hM2 : 1 ≤ M ^ 2 := by nlinarith [sq_nonneg (M - 1)]
  have hM4 : 1 ≤ M ^ 4 := by nlinarith [sq_nonneg (M ^ 2 - 1)]
  have hM5 : 1 ≤ M ^ 5 := by
    calc
      1 ≤ M ^ 4 := hM4
      _ = M ^ 4 * 1 := by ring
      _ ≤ M ^ 4 * M := mul_le_mul_of_nonneg_left hM (pow_nonneg hM0 4)
      _ = M ^ 5 := by ring
  have hA : 1 ≤ 168 * M ^ 5 := by nlinarith
  have hm0 : ∀ n, 0 ≤ (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n := by
    intro n
    have hrn := hr n
    positivity
  have hc0 : ∀ n, 0 ≤ ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) := by
    intro n
    have hrn := hr n
    positivity
  have hfactor : ∀ n < L,
      swigluPaperStepQuadraticFactor H K Kpaper O Omlp W₁ W₂ W₃ r n ≤
        168 * M ^ 5 := by
    intro n hn
    rcases hCaps n hn with
      ⟨hHcap, hKcap, hKpcap, hOcapM, hMcap, hcCap, hOmlpcap⟩
    exact smoothMLPPaperStepQuadraticFactor_le_uniform H K Kpaper O
      (fun ℓ => (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ)
      (fun ℓ => ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ ℓ‖ * r ℓ)) Omlp M n hM
      ⟨hH0 n, hHcap⟩ ⟨hK0 n, hKcap⟩ ⟨hKpaper0 n, hKpcap⟩
      ⟨hO0 n, hOcapM⟩ ⟨hm0 n, hMcap⟩ ⟨hc0 n, hcCap⟩
      ⟨hOmlp0 n, hOmlpcap⟩
  exact swigluTheta_finite_quadratic_bound H K Kpaper O Omlp W₁ W₂ W₃ r
    (168 * M ^ 5) B₀ L hA hB₀ hr hH0 hK0 hKpaper0 hO0 hOmlp0 hOcap hfactor

/-- The uniform SwiGLU theorem with its derivative caps derived from bounds
on the three weight norms and the local smoothness radius. Attention/state
caps remain explicit inputs. -/
theorem swigluTheta_finite_weight_radius_bound {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (W R M B₀ : ℝ) (L : ℕ)
    (hW : 0 ≤ W) (hM : 1 ≤ M) (hB₀ : 1 ≤ B₀)
    (hr0 : ∀ n, 0 ≤ r n) (hrCap : ∀ n < L, r n ≤ R)
    (hW₁ : ∀ n < L, ‖W₁ n‖ ≤ W)
    (hW₂ : ∀ n < L, ‖W₂ n‖ ≤ W)
    (hW₃ : ∀ n < L, ‖W₃ n‖ ≤ W)
    (hMLip : (21 : ℝ) / 10 * W ^ 3 * R ≤ M)
    (hMSecond : W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * R) ≤ M)
    (hH0 : ∀ n, 0 ≤ H n) (hK0 : ∀ n, 0 ≤ K n)
    (hKpaper0 : ∀ n, 0 ≤ Kpaper n) (hO0 : ∀ n, 0 ≤ O n)
    (hOmlp0 : ∀ n, 0 ≤ Omlp n)
    (hAttentionCaps : ∀ n < L,
      H n ≤ M ∧ K n ≤ M ∧ Kpaper n ≤ M ∧ O n ≤ M ∧ Omlp n ≤ M)
    (hOcap : ∀ n < L, O n ≤ B₀) :
    swigluTheta H K Kpaper O Omlp W₁ W₂ W₃ r L ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  apply swigluTheta_finite_uniform_bound H K Kpaper O Omlp W₁ W₂ W₃ r M B₀ L
    hM hB₀ hr0 hH0 hK0 hKpaper0 hO0 hOmlp0
  · intro n hn
    rcases hAttentionCaps n hn with ⟨hH, hK, hKp, hO, hOm⟩
    have hw1 := hW₁ n hn
    have hw2 := hW₂ n hn
    have hw3 := hW₃ n hn
    have hrn := hrCap n hn
    have hrn0 := hr0 n
    have hprod : ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ ≤ W ^ 3 := by
      calc
        ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ ≤ W * W * W := by
          gcongr
        _ = W ^ 3 := by ring
    have hm : (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n ≤ M := by
      calc
        (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n ≤
            (21 : ℝ) / 10 * (W ^ 3) * R := by
          rw [show (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n =
            (21 : ℝ) / 10 * (‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖) * r n by ring]
          calc
            (21 : ℝ) / 10 * (‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖) * r n ≤
                (21 : ℝ) / 10 * W ^ 3 * r n :=
              mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left hprod (by norm_num)) hrn0
            _ ≤ (21 : ℝ) / 10 * W ^ 3 * R :=
              mul_le_mul_of_nonneg_left hrn (by positivity)
        _ ≤ M := hMLip
    have hc : ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
        ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * r n) ≤ M := by
      calc
        _ ≤ W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * R) := by
          have hn1 : ‖W₁ n‖ ≤ W := hw1
          have hn2 : ‖W₂ n‖ ≤ W := hw2
          have hn3 : ‖W₃ n‖ ≤ W := hw3
          have hnR : r n ≤ R := hrn
          gcongr
        _ ≤ M := hMSecond
    exact ⟨hH, hK, hKp, hO, hm, hc, hOm⟩
  · exact hOcap

/-- A uniform finite-layer bound for the state-radius recurrence used by the
SwiGLU decoder. `Q` dominates the per-layer multiplier
`(1 + mₙ) (1 + Hₙ Rₙ)`. -/
theorem swigluStateRadius_le_pow {L : ℕ} (ρ H R m : ℕ → ℝ) (Q ρ₀ : ℝ)
    (hρ₀ : ρ 0 ≤ ρ₀) (hρnonneg : ∀ n, 0 ≤ ρ n) (hQ : 0 ≤ Q)
    (hStep : ∀ n < L,
      ρ (n + 1) = (1 + m n) * (ρ n + H n * (R n * ρ n)))
    (hMultiplier : ∀ n < L,
      (1 + m n) * (1 + H n * R n) ≤ Q) :
    ∀ n ≤ L, ρ n ≤ Q ^ n * ρ₀ := by
  have hρ₀0 : 0 ≤ ρ₀ := le_trans (hρnonneg 0) hρ₀
  intro n hn
  induction n with
  | zero => simpa using hρ₀
  | succ n ih =>
      have hnlt : n < L := Nat.lt_of_succ_le hn
      have ihn : ρ n ≤ Q ^ n * ρ₀ := ih (Nat.le_of_succ_le hn)
      have hstep := hStep n hnlt
      have hmul := hMultiplier n hnlt
      calc
        ρ (n + 1) = (1 + m n) * (1 + H n * R n) * ρ n := by
          rw [hstep]
          ring
        _ ≤ Q * ρ n := mul_le_mul_of_nonneg_right hmul (hρnonneg n)
        _ ≤ Q * (Q ^ n * ρ₀) :=
          mul_le_mul_of_nonneg_left ihn hQ
        _ = Q ^ (n + 1) * ρ₀ := by rw [pow_succ]; ring

/-- Radius growth from separate uniform caps on the attention multiplier,
head count, and value norm. This exposes the one-step factor explicitly. -/
theorem swigluStateRadius_le_uniform_pow {L : ℕ}
    (ρ H R m : ℕ → ℝ) (H₀ R₀ m₀ ρ₀ : ℝ)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hm₀ : 0 ≤ m₀)
    (hρ₀ : ρ 0 ≤ ρ₀) (hρnonneg : ∀ n, 0 ≤ ρ n)
    (hStep : ∀ n < L,
      ρ (n + 1) = (1 + m n) * (ρ n + H n * (R n * ρ n)))
    (hMCaps : ∀ n < L, 0 ≤ m n ∧ m n ≤ m₀)
    (hHCaps : ∀ n < L, 0 ≤ H n ∧ H n ≤ H₀)
    (hRCaps : ∀ n < L, 0 ≤ R n ∧ R n ≤ R₀) :
    ∀ n ≤ L, ρ n ≤ ((1 + m₀) * (1 + H₀ * R₀)) ^ n * ρ₀ := by
  have hQ : 0 ≤ (1 + m₀) * (1 + H₀ * R₀) := by positivity
  apply swigluStateRadius_le_pow ρ H R m ((1 + m₀) * (1 + H₀ * R₀)) ρ₀
    hρ₀ hρnonneg hQ hStep ?_ 
  intro n hn
  rcases hMCaps n hn with ⟨hm0, hm⟩
  rcases hHCaps n hn with ⟨hH0, hH⟩
  rcases hRCaps n hn with ⟨hR0, hR⟩
  calc
    (1 + m n) * (1 + H n * R n) ≤
        (1 + m₀) * (1 + H₀ * R₀) := by
      gcongr

/-- Once a finite state-radius cap is known, the attention and MLP-radius
terms appearing in the paper recurrence admit explicit caps from layerwise
head, value, and logit bounds. -/
theorem swigluPaperInputCaps_of_radius {L : ℕ}
    (ρ H R β : ℕ → ℝ) (S H₀ R₀ β₀ : ℝ)
    (hS : 0 ≤ S) (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hβ₀ : 0 ≤ β₀)
    (hCaps : ∀ n < L,
      0 ≤ ρ n ∧ ρ n ≤ S ∧ 0 ≤ H n ∧ H n ≤ H₀ ∧
      0 ≤ R n ∧ R n ≤ R₀ ∧ 0 ≤ β n ∧ β n ≤ β₀) :
    ∀ n < L,
      H n ≤ H₀ ∧
      4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2) ≤
        4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) ∧
      2 * R n * (1 + 2 * β n * ρ n ^ 2) ≤
        2 * R₀ * (1 + 2 * β₀ * S ^ 2) ∧
      2 * ρ n ≤ 2 * S ∧
      ρ n + H n * (R n * ρ n) ≤ S + H₀ * (R₀ * S) := by
  intro n hn
  rcases hCaps n hn with ⟨hρ0, hρS, hH0, hH, hR0, hR, hβ0, hβ⟩
  refine ⟨hH, ?_, ?_, ?_, ?_⟩
  · gcongr
  · gcongr
  · exact mul_le_mul_of_nonneg_left hρS (by norm_num)
  · calc
      ρ n + H n * (R n * ρ n) ≤ S + H₀ * (R₀ * S) := by gcongr

/-- Assemble the radius-derived attention caps and weight/radius derivative
caps into one explicit finite-depth bound for the SwiGLU paper recurrence. -/
theorem swigluTheta_finite_from_input_caps {d m L : ℕ}
    (H R β ρ : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (S H₀ R₀ β₀ W r₀ M : ℝ)
    (hS : 0 ≤ S) (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hβ₀ : 0 ≤ β₀)
    (hW : 0 ≤ W) (hM : 1 ≤ M)
    (hr : ∀ n, 0 ≤ r n) (hrCap : ∀ n < L, r n ≤ r₀)
    (hρnonneg : ∀ n, 0 ≤ ρ n) (hHnonneg : ∀ n, 0 ≤ H n)
    (hRnonneg : ∀ n, 0 ≤ R n) (hβnonneg : ∀ n, 0 ≤ β n)
    (hInputCaps : ∀ n < L,
      ρ n ≤ S ∧ H n ≤ H₀ ∧ R n ≤ R₀ ∧ β n ≤ β₀)
    (hW₁ : ∀ n < L, ‖W₁ n‖ ≤ W)
    (hW₂ : ∀ n < L, ‖W₂ n‖ ≤ W)
    (hW₃ : ∀ n < L, ‖W₃ n‖ ≤ W)
    (hMHead : H₀ ≤ M)
    (hMK : 4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) ≤ M)
    (hMKpaper : 2 * R₀ * (1 + 2 * β₀ * S ^ 2) ≤ M)
    (hMO : 2 * S ≤ M)
    (hMOmlp : S + H₀ * (R₀ * S) ≤ M)
    (hMLip : (21 : ℝ) / 10 * W ^ 3 * r₀ ≤ M)
    (hMSecond : W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) ≤ M)
    (hB₀ : 1 ≤ 2 * S) :
    swigluTheta
      H
      (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
      (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
      (fun n => 2 * ρ n)
      (fun n => ρ n + H n * (R n * ρ n)) W₁ W₂ W₃ r L ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) * (2 * S) ^ (2 ^ L) := by
  let K : ℕ → ℝ := fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
  let Kpaper : ℕ → ℝ := fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2)
  let O : ℕ → ℝ := fun n => 2 * ρ n
  let Omlp : ℕ → ℝ := fun n => ρ n + H n * (R n * ρ n)
  have hK0 : ∀ n, 0 ≤ K n := by
    intro n
    dsimp [K]
    have hρn := hρnonneg n
    have hRn := hRnonneg n
    have hβn := hβnonneg n
    positivity
  have hKpaper0 : ∀ n, 0 ≤ Kpaper n := by
    intro n
    dsimp [Kpaper]
    have hρn := hρnonneg n
    have hRn := hRnonneg n
    have hβn := hβnonneg n
    positivity
  have hO0 : ∀ n, 0 ≤ O n := by
    intro n
    dsimp [O]
    have hρn := hρnonneg n
    positivity
  have hOmlp0 : ∀ n, 0 ≤ Omlp n := by
    intro n
    dsimp [Omlp]
    have hρn := hρnonneg n
    have hHn := hHnonneg n
    have hRn := hRnonneg n
    positivity
  have hCaps := swigluPaperInputCaps_of_radius ρ H R β S H₀ R₀ β₀
    hS hH₀ hR₀ hβ₀ (by
      intro n hn
      rcases hInputCaps n hn with ⟨hρ, hH, hR, hβ⟩
      exact ⟨hρnonneg n, hρ, hHnonneg n, hH,
        hRnonneg n, hR, hβnonneg n, hβ⟩)
  have hAttentionCaps : ∀ n < L,
      H n ≤ M ∧ K n ≤ M ∧ Kpaper n ≤ M ∧ O n ≤ M ∧ Omlp n ≤ M := by
    intro n hn
    rcases hCaps n hn with ⟨hH, hK, hKp, hO, hOm⟩
    exact ⟨le_trans hH hMHead,
      le_trans (by simpa [K] using hK) hMK,
      le_trans (by simpa [Kpaper] using hKp) hMKpaper,
      le_trans (by simpa [O] using hO) hMO,
      le_trans (by simpa [Omlp] using hOm) hMOmlp⟩
  have hOcap : ∀ n < L, O n ≤ 2 * S := by
    intro n hn
    rcases hInputCaps n hn with ⟨hρ, -, -, -⟩
    dsimp [O]
    exact mul_le_mul_of_nonneg_left hρ (by norm_num)
  simpa [K, Kpaper, O, Omlp] using
    (swigluTheta_finite_weight_radius_bound H K Kpaper O Omlp W₁ W₂ W₃ r
      W r₀ M (2 * S) L hW hM hB₀ hr hrCap hW₁ hW₂ hW₃ hMLip hMSecond
      hHnonneg hK0 hKpaper0 hO0 hOmlp0 hAttentionCaps hOcap)

/-- Close the state-radius cap inside the finite-depth SwiGLU bound. The
radius sequence need only satisfy the stated recurrence and finite caps on
heads, value norms, and the MLP multiplier. -/
theorem swigluTheta_finite_from_radius_recurrence {d m L : ℕ}
    (H R β ρ : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (r : ℕ → ℝ) (ρ₀ H₀ R₀ β₀ W r₀ M : ℝ)
    (hρ₀ : 1 ≤ ρ₀) (hρinit : ρ 0 ≤ ρ₀)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hβ₀ : 0 ≤ β₀)
    (hW : 0 ≤ W) (hr₀ : 0 ≤ r₀) (hM : 1 ≤ M)
    (hr : ∀ n, 0 ≤ r n) (hrCap : ∀ n < L, r n ≤ r₀)
    (hρnonneg : ∀ n, 0 ≤ ρ n) (hHnonneg : ∀ n, 0 ≤ H n)
    (hRnonneg : ∀ n, 0 ≤ R n) (hβnonneg : ∀ n, 0 ≤ β n)
    (hHCaps : ∀ n < L, H n ≤ H₀)
    (hRCaps : ∀ n < L, R n ≤ R₀)
    (hβCaps : ∀ n < L, β n ≤ β₀)
    (hW₁ : ∀ n < L, ‖W₁ n‖ ≤ W)
    (hW₂ : ∀ n < L, ‖W₂ n‖ ≤ W)
    (hW₃ : ∀ n < L, ‖W₃ n‖ ≤ W)
    (hRadiusStep : ∀ n < L,
      ρ (n + 1) =
        (1 + (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n) *
          (ρ n + H n * (R n * ρ n)))
    (hMHead : H₀ ≤ M)
    (hMK : 4 * R₀ * β₀ *
      (((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)) ^ L * ρ₀) *
      (1 + 2 * β₀ * (((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) *
        (1 + H₀ * R₀)) ^ L * ρ₀) ^ 2) ≤ M)
    (hMKpaper : 2 * R₀ * (1 + 2 * β₀ *
      (((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)) ^ L * ρ₀) ^ 2) ≤ M)
    (hMO : 2 * ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) *
      (1 + H₀ * R₀)) ^ L * ρ₀ ≤ M)
    (hMOmlp : ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) *
      (1 + H₀ * R₀)) ^ L * ρ₀ + H₀ * (R₀ *
      (((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)) ^ L * ρ₀)) ≤ M)
    (hMLip : (21 : ℝ) / 10 * W ^ 3 * r₀ ≤ M)
    (hMSecond : W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) ≤ M) :
    swigluTheta
      H
      (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
      (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
      (fun n => 2 * ρ n)
      (fun n => ρ n + H n * (R n * ρ n)) W₁ W₂ W₃ r L ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) *
        (2 * ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)) ^ L * ρ₀) ^ (2 ^ L) := by
  let mLip : ℕ → ℝ := fun n =>
    (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n
  let Q : ℝ := (1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)
  let S : ℝ := Q ^ L * ρ₀
  have hQ1 : 1 ≤ Q := by
    dsimp [Q]
    have ha : 0 ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
    have hb : 0 ≤ H₀ * R₀ := mul_nonneg hH₀ hR₀
    have hleft : 1 ≤ 1 + (21 : ℝ) / 10 * W ^ 3 * r₀ := by linarith
    have hright : 1 ≤ 1 + H₀ * R₀ := by linarith
    have hprod : 0 ≤
        ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) - 1) * ((1 + H₀ * R₀) - 1) :=
      mul_nonneg (sub_nonneg.mpr hleft) (sub_nonneg.mpr hright)
    nlinarith
  have hQ0 : 0 ≤ Q := le_trans (by norm_num) hQ1
  have hmLipCap : ∀ n < L, 0 ≤ mLip n ∧ mLip n ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by
    intro n hn
    dsimp [mLip]
    constructor
    · have hrn := hr n
      positivity
    · have hw1 := hW₁ n hn
      have hw2 := hW₂ n hn
      have hw3 := hW₃ n hn
      have hrn := hr n
      have hrcap := hrCap n hn
      have hprod : ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ ≤ W ^ 3 := by
        calc
          ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ ≤ W * W * W := by gcongr
          _ = W ^ 3 := by ring
      calc
        (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * r n =
            (21 : ℝ) / 10 * (‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖) * r n := by ring
        _ ≤ (21 : ℝ) / 10 * W ^ 3 * r n :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hprod (by norm_num)) hrn
        _ ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ :=
          mul_le_mul_of_nonneg_left hrcap (by positivity)
  have hRhoBound := swigluStateRadius_le_uniform_pow ρ H R mLip
    H₀ R₀ ((21 : ℝ) / 10 * W ^ 3 * r₀) ρ₀ hH₀ hR₀
    (by positivity) hρinit hρnonneg hRadiusStep hmLipCap
    (fun n hn => ⟨hHnonneg n, hHCaps n hn⟩)
    (fun n hn => ⟨hRnonneg n, hRCaps n hn⟩)
  have hInputCaps : ∀ n < L, ρ n ≤ S ∧ H n ≤ H₀ ∧ R n ≤ R₀ ∧ β n ≤ β₀ := by
    intro n hn
    have hρpow := hRhoBound n (Nat.le_of_lt hn)
    have hpow : Q ^ n ≤ Q ^ L := by
      dsimp [Q]
      gcongr
    have hρS : ρ n ≤ S := by
      dsimp [S]
      calc
        ρ n ≤ Q ^ n * ρ₀ := hρpow
        _ ≤ Q ^ L * ρ₀ := mul_le_mul_of_nonneg_right hpow (le_trans (hρnonneg 0) hρinit)
    exact ⟨hρS, hHCaps n hn, hRCaps n hn, hβCaps n hn⟩
  have hS0 : 0 ≤ S := by dsimp [S]; positivity
  have h2S : 1 ≤ 2 * S := by
    dsimp [S]
    have hQpow : 1 ≤ Q ^ L := one_le_pow₀ hQ1
    have hρ0nonneg : 0 ≤ ρ₀ := le_trans (by norm_num) hρ₀
    have hprod : 0 ≤ (Q ^ L - 1) * (ρ₀ - 1) :=
      mul_nonneg (sub_nonneg.mpr hQpow) (sub_nonneg.mpr hρ₀)
    nlinarith
  have hMK' : 4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) ≤ M := by
    simpa [S, Q] using hMK
  have hMKpaper' : 2 * R₀ * (1 + 2 * β₀ * S ^ 2) ≤ M := by
    simpa [S, Q] using hMKpaper
  have hMO' : 2 * S ≤ M := by
    calc
      2 * S = 2 * Q ^ L * ρ₀ := by dsimp [S]; ring
      _ ≤ M := by simpa [Q] using hMO
  have hMOmlp' : S + H₀ * (R₀ * S) ≤ M := by
    simpa [S, Q] using hMOmlp
  simpa [S, Q, mul_assoc] using
    (swigluTheta_finite_from_input_caps H R β ρ W₁ W₂ W₃ r S H₀ R₀ β₀
      W r₀ M hS0 hH₀ hR₀ hβ₀ hW hM hr hrCap hρnonneg hHnonneg hRnonneg
      hβnonneg hInputCaps hW₁ hW₂ hW₃ hMHead hMK' hMKpaper' hMO' hMOmlp'
      hMLip hMSecond h2S)

/-- Propagate a common quadratic one-step majorant to every coordinate of
the paper recurrence. -/
theorem smoothMLPPaperRecurrence_le_quadraticEnvelope
    (H K Kpaper O m c Omlp : ℕ → ℝ) (A B₀ : ℝ)
    (hB₀ : 0 ≤ B₀)
    (hstep : ∀ n,
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).1 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 ∧
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).2.1 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 ∧
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).2.2 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2) :
    ∀ n,
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).1 ≤
        smoothMLPQuadraticEnvelope A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.1 ≤
        smoothMLPQuadraticEnvelope A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.2 ≤
        smoothMLPQuadraticEnvelope A B₀ n := by
  intro n
  induction n with
  | zero =>
      simp only [smoothMLPPaperRecurrence_zero, smoothMLPQuadraticEnvelope]
      exact ⟨hB₀, hB₀, hB₀⟩
  | succ n ih =>
      simpa only [smoothMLPPaperRecurrence_succ, smoothMLPQuadraticEnvelope] using
        hstep n

/-- Closed-form depth bound obtained from the scalar quadratic envelope. -/
theorem smoothMLPPaperRecurrence_theta_explicit_bound
    (H K Kpaper O m c Omlp : ℕ → ℝ) (A B₀ : ℝ)
    (hB₀ : 0 ≤ B₀)
    (hstep : ∀ n,
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).1 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 ∧
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).2.1 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 ∧
      (smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)).2.2 ≤
          A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2)
    (L : ℕ) :
    (smoothMLPPaperRecurrence H K Kpaper O m c Omlp L).2.2 ≤
      A ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  have h := smoothMLPPaperRecurrence_le_quadraticEnvelope
    H K Kpaper O m c Omlp A B₀ hB₀ hstep L
  calc
    _ ≤ smoothMLPQuadraticEnvelope A B₀ L := h.2.2
    _ = A ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) :=
      smoothMLPQuadraticEnvelope_eq_pow A B₀ L

/-- Pointer-chasing decoder margin bound for a causal attention network whose
residual MLP is the explicit SwiGLU adapter.  `ρ` bounds token states and
`r` is the (possibly larger) local radius on which SwiGLU derivative bounds
are used. -/
theorem pcSwiGLUDecoder_margin_bound
    {d m n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) (n + 1) κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ r : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ)
    (hρ : ∀ ℓ, 0 ≤ ρ ℓ) (hr : ∀ ℓ, 0 ≤ r ℓ)
    (hV : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).logits h‖ ≤ β ℓ)
    (hLocalRadius : ∀ ℓ, ρ ℓ +
      ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ) ≤ r ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ) *
        (ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect
      (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr)
      embed readout L gamma) :
    gamma ≤ 8 * swigluTheta
      (fun ℓ => ((attention ℓ).heads.card : ℝ))
      (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * ρ ℓ)
      (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
      W₁ W₂ W₃ r L * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let layers := causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr
  have hBound := pcSmoothMLPDecoder_margin_bound hn layers embed readout L gamma Delta
    R β ρ hLength hDelta hR hβ hρ hV hB hLocalRadius hRadiusStep hEmbed hρ₀
    hReadout hSolve
  simpa [layers, swigluTheta, swigluPaperRecurrence,
    causalSwiGLUNetworkLayers, swigluSmoothResidualMLP] using hBound

/-- Replace the SwiGLU recurrence coefficient in the decoder margin theorem
by any proved finite-depth upper bound, preserving the paper's margin factor. -/
theorem pcSwiGLUDecoder_margin_of_theta_bound
    {d m n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) (n + 1) κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta T : ℝ) (R β ρ r : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ)
    (hρ : ∀ ℓ, 0 ≤ ρ ℓ) (hr : ∀ ℓ, 0 ≤ r ℓ)
    (hV : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).logits h‖ ≤ β ℓ)
    (hLocalRadius : ∀ ℓ, ρ ℓ +
      ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ) ≤ r ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ) *
        (ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect
      (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr)
      embed readout L gamma)
    (hTheta : swigluTheta
      (fun ℓ => ((attention ℓ).heads.card : ℝ))
      (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * ρ ℓ)
      (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
      W₁ W₂ W₃ r L ≤ T) :
    gamma ≤ 8 * T * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let C : ℝ := 8 * Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2)
  have hMargin := pcSwiGLUDecoder_margin_bound hn attention W₁ W₂ W₃
    embed readout L gamma Delta R β ρ r hLength hDelta hR hβ hρ hr hV hB
    hLocalRadius hRadiusStep hEmbed hρ₀ hReadout hSolve
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hBound : gamma ≤ C * swigluTheta
      (fun ℓ => ((attention ℓ).heads.card : ℝ))
      (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * ρ ℓ)
      (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
      W₁ W₂ W₃ r L := by
    calc
      gamma ≤ 8 * swigluTheta
        (fun ℓ => ((attention ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ)
        (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
        W₁ W₂ W₃ r L * Real.exp (2 * Delta) /
        (((n + 1 : ℕ) : ℝ) ^ 2) := hMargin
      _ = C * swigluTheta
          (fun ℓ => ((attention ℓ).heads.card : ℝ))
          (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * ρ ℓ)
          (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
          W₁ W₂ W₃ r L := by dsimp [C]; ring
  calc
    gamma ≤ C * swigluTheta
        (fun ℓ => ((attention ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ)
        (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
        W₁ W₂ W₃ r L := hBound
    _ ≤ C * T := mul_le_mul_of_nonneg_left hTheta hC
    _ = 8 * T * Real.exp (2 * Delta) /
        (((n + 1 : ℕ) : ℝ) ^ 2) := by dsimp [C]; ring

/-- Fully composed finite-depth SwiGLU margin estimate. The state cap is
closed by the radius recurrence, the recurrence coefficient is bounded by
`168 M^5`, and the decoder margin factor remains the one from the paper. -/
theorem pcSwiGLUDecoder_margin_finite_explicit
    {d m n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) (n + 1) κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ r : ℕ → ℝ)
    (ρ₀ H₀ R₀ β₀ W r₀ M S : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ)
    (hρ : ∀ ℓ, 0 ≤ ρ ℓ) (hr : ∀ ℓ, 0 ≤ r ℓ)
    (hV : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).logits h‖ ≤ β ℓ)
    (hLocalRadius : ∀ ℓ, ρ ℓ +
      ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ) ≤ r ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ) *
        (ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hρinit : ρ 0 ≤ ρ₀)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect
      (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr)
      embed readout L gamma)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hβ₀ : 0 ≤ β₀)
    (hW : 0 ≤ W) (hr₀ : 0 ≤ r₀) (hM : 1 ≤ M)
    (hrCap : ∀ ℓ < L, r ℓ ≤ r₀)
    (hHCaps : ∀ ℓ < L, ((attention ℓ).heads.card : ℝ) ≤ H₀)
    (hRCaps : ∀ ℓ < L, R ℓ ≤ R₀)
    (hβCaps : ∀ ℓ < L, β ℓ ≤ β₀)
    (hW₁ : ∀ ℓ < L, ‖W₁ ℓ‖ ≤ W)
    (hW₂ : ∀ ℓ < L, ‖W₂ ℓ‖ ≤ W)
    (hW₃ : ∀ ℓ < L, ‖W₃ ℓ‖ ≤ W)
    (hS : S = ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) *
      (1 + H₀ * R₀)) ^ L * ρ₀)
    (hMHead : H₀ ≤ M)
    (hMK : 4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) ≤ M)
    (hMKpaper : 2 * R₀ * (1 + 2 * β₀ * S ^ 2) ≤ M)
    (hMO : 2 * S ≤ M)
    (hMOmlp : S + H₀ * (R₀ * S) ≤ M)
    (hMLip : (21 : ℝ) / 10 * W ^ 3 * r₀ ≤ M)
    (hMSecond : W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) ≤ M) :
    gamma ≤ 8 * ((168 * M ^ 5) ^ (2 ^ L - 1) *
      (2 * S) ^ (2 ^ L)) * Real.exp (2 * Delta) /
        (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let H : ℕ → ℝ := fun ℓ => ((attention ℓ).heads.card : ℝ)
  have hρ₀cap : 1 ≤ ρ₀ := le_trans hρ₀ hρinit
  have hHnonneg : ∀ ℓ, 0 ≤ H ℓ := by
    intro ℓ
    dsimp [H]
    positivity
  have hThetaRaw := swigluTheta_finite_from_radius_recurrence H R β ρ
    W₁ W₂ W₃ r ρ₀ H₀ R₀ β₀ W r₀ M
    hρ₀cap hρinit hH₀ hR₀ hβ₀ hW hr₀ hM hr hrCap hρ hHnonneg hR hβ
    hHCaps hRCaps hβCaps hW₁ hW₂ hW₃
    (fun ℓ hℓ => hRadiusStep ℓ)
    hMHead (by simpa [hS] using hMK) (by simpa [hS] using hMKpaper)
    (by simpa [hS, mul_assoc] using hMO) (by simpa [hS] using hMOmlp) hMLip hMSecond
  have hTheta : swigluTheta H
      (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * ρ ℓ)
      (fun ℓ => ρ ℓ + H ℓ * (R ℓ * ρ ℓ)) W₁ W₂ W₃ r L ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) * (2 * S) ^ (2 ^ L) := by
    simpa [hS, mul_assoc] using hThetaRaw
  exact pcSwiGLUDecoder_margin_of_theta_bound hn attention W₁ W₂ W₃
    embed readout L gamma Delta
    ((168 * M ^ 5) ^ (2 ^ L - 1) * (2 * S) ^ (2 ^ L))
    R β ρ r hLength hDelta hR hβ hρ hr hV hB hLocalRadius hRadiusStep
    hEmbed hρ₀ hReadout hSolve (by simpa [H] using hTheta)


end AttentionHead
