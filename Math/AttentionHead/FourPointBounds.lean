/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.HessianBounds
public import Math.AttentionHead.FourPoint

/-!
# Norm bounds for the four-point identity of one attention head
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [CompleteSpace E] in
private theorem head_sigma_nonneg (B : BilinearLogit (E := E))
    (q : E) (x a : ι → E) [DecidableEq ι] (j : ι) :
    0 ≤ head_sigma B q x a j := by
  classical
  dsimp [head_sigma]
  apply Finset.sum_nonneg
  intro k hk
  by_cases hkj : k = j
  · rw [ite_eq_left hkj]
  · rw [ite_eq_right hkj]
    exact mul_nonneg (le_of_lt (weight_pos B q x k)) (norm_nonneg _)

/-- Apply the one-head estimates (G) and (H) under uniform scalar bounds on
all quantities appearing in their right-hand sides. The interpolation points
are kept explicit so later layer arguments can use the appropriate groupwise
weighted bounds without replacing them by a global maximum. -/
theorem head_state_output_fourPoint_norm_le
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (x00 x10 x01 x11 : ι → E) [DecidableEq ι]
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (rj rw aj bj sa sb cab : ℝ)
    (haj : 0 ≤ aj) (hbj : 0 ≤ bj) (hsa : 0 ≤ sa)
    (hY : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k, ‖FourPoint.fourPointY x01 x11 u k‖ ≤ ρ)
    (hW : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ k,
      ‖FourPoint.fourPointW x00 x10 x01 x11 u t k‖ ≤ ρ)
    (hrj_bound : ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤ rj)
    (hrw_bound : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      (∑ k : ι, weight B (FourPoint.fourPointY x01 x11 u j)
        (FourPoint.fourPointY x01 x11 u) k *
          ‖FourPoint.fourPointR x00 x10 x01 x11 k‖) ≤ rw)
    (haj_bound : ‖FourPoint.fourPointA x00 x10 j‖ ≤ aj)
    (hbj_bound : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ‖((1 - u) • FourPoint.fourPointB x00 x01 +
          u • FourPoint.fourPointB' x10 x11) j‖ ≤ bj)
    (hsa_bound : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t)
        (FourPoint.fourPointA x00 x10) j ≤ sa)
    (hsb_bound : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t)
        (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
          u • FourPoint.fourPointB' x10 x11 k) j ≤ sb)
    (hcab_bound : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      (∑ k : ι, if k = j then 0 else
        weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
          (FourPoint.fourPointW x00 x10 x01 x11 u t) k *
          ‖FourPoint.fourPointA x00 x10 k‖ *
          ‖(fun m => (1 - u) • FourPoint.fourPointB x00 x01 m +
            u • FourPoint.fourPointB' x10 x11 m) k‖) ≤ cab) :
    ‖FourPoint.mixedDiff (head_state_output B V j) x00 x10 x01 x11‖ ≤
      (2 * R * β * ρ ^ 2 * rj + R * (1 + 2 * β * ρ ^ 2) * rw) +
        (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (4 * aj * bj + 2 * aj * sb + 2 * bj * sa + cab + sa * sb) := by
  classical
  let G := head_state_output B V j
  let r := FourPoint.fourPointR x00 x10 x01 x11
  let A := FourPoint.fourPointA x00 x10
  let C := fun u : ℝ => fun k =>
    (1 - u) • FourPoint.fourPointB x00 x01 k +
      u • FourPoint.fourPointB' x10 x11 k
  let Y := fun u : ℝ => FourPoint.fourPointY x01 x11 u
  let W := fun u t : ℝ => FourPoint.fourPointW x00 x10 x01 x11 u t
  let gBound := 2 * R * β * ρ ^ 2 * rj + R * (1 + 2 * β * ρ ^ 2) * rw
  let hBound := (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
    (4 * aj * bj + 2 * aj * sb + 2 * bj * sa + cab + sa * sb)
  have hG2 : ContDiff ℝ 2 G := by
    dsimp [G]
    exact (head_state_output_contDiff B V j).of_le (by norm_num)
  have hGderiv : Continuous (fderiv ℝ G) :=
    hG2.continuous_fderiv (by norm_num)
  have hFirstCont : Continuous (fun u : ℝ => fderiv ℝ G (Y u) r) := by
    have hYcont : Continuous Y := by
      dsimp [Y, FourPoint.fourPointY, FourPoint.upperPath]
      fun_prop
    exact (hGderiv.comp hYcont).clm_apply continuous_const
  have hFirstInt : IntervalIntegrable
      (fun u : ℝ => fderiv ℝ G (Y u) r) MeasureTheory.volume 0 1 :=
    hFirstCont.intervalIntegrable 0 1
  have hFirstPoint : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ‖fderiv ℝ G (Y u) r‖ ≤ gBound := by
    intro u hu
    rw [head_state_output_fderiv_apply_eq_gradient_action]
    dsimp [G, Y, r]
    calc
      _ ≤ 2 * R * β * ρ ^ 2 * ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ +
          R * (1 + 2 * β * ρ ^ 2) *
            (∑ k : ι, weight B
              (FourPoint.fourPointY x01 x11 u j)
              (FourPoint.fourPointY x01 x11 u) k *
                ‖FourPoint.fourPointR x00 x10 x01 x11 k‖) := by
        exact head_gradient_action_norm_le B V (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11) j R β ρ hR hβ hρ hV hB
          (hY u hu)
      _ ≤ gBound := by
        dsimp [gBound]
        apply add_le_add
        · exact mul_le_mul_of_nonneg_left hrj_bound (by positivity)
        · exact mul_le_mul_of_nonneg_left (hrw_bound u hu) (by positivity)
  have hFirstNorm : ‖∫ u in (0 : ℝ)..1, fderiv ℝ G (Y u) r‖ ≤ gBound := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := gBound) (f := fun u => fderiv ℝ G (Y u) r)
        (by
          intro u hu
          have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 :=
            by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
          exact hFirstPoint u (Set.Ioc_subset_Icc_self huIoc))
    simpa [gBound] using h
  let Hfun := fun z : (ι → E) => fderiv ℝ G z A
  have hHfun : ContDiff ℝ 1 Hfun := by
    dsimp [Hfun, G, A]
    have hG2 : ContDiff ℝ 2 (head_state_output B V j) :=
      (head_state_output_contDiff B V j).of_le (by norm_num)
    have hF : ContDiff ℝ 1 (fun z => fderiv ℝ (head_state_output B V j) z) :=
      hG2.fderiv_right (by norm_num)
    exact hF.clm_apply contDiff_const
  have hHderivCont : Continuous (fderiv ℝ Hfun) :=
    hHfun.continuous_fderiv (by norm_num)
  have hCCont : Continuous C := by
    dsimp [C]
    fun_prop
  have hWCont : Continuous (Function.uncurry W) := by
    dsimp [W, FourPoint.fourPointW, FourPoint.betweenPaths,
      FourPoint.lowerPath, FourPoint.upperPath]
    fun_prop
  have hSecondCont : Continuous (Function.uncurry fun u t =>
      fderiv ℝ Hfun (W u t) (C u)) := by
    exact (hHderivCont.comp hWCont).clm_apply (hCCont.comp continuous_fst)
  have hInnerCont (u : ℝ) : Continuous (fun t : ℝ =>
      fderiv ℝ Hfun (W u t) (C u)) := by
    have hpair : Continuous (fun t : ℝ => (u, t)) := by fun_prop
    exact hSecondCont.comp hpair
  have hSecondPoint : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖fderiv ℝ Hfun (W u t) (C u)‖ ≤ hBound := by
    intro u hu t ht
    rw [head_state_output_hessian_integrand_eq_hessian_action]
    dsimp [Hfun, G, A, W, C]
    have hbase := head_hessian_action_norm_le B V
      (FourPoint.fourPointW x00 x10 x01 x11 u t)
      (FourPoint.fourPointA x00 x10)
      (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
        u • FourPoint.fourPointB' x10 x11 k) j R β ρ hR hβ hρ hV hB
      (hW u hu t ht)
    calc
      _ ≤ (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (4 * ‖FourPoint.fourPointA x00 x10 j‖ *
              ‖((1 - u) • FourPoint.fourPointB x00 x01 +
                u • FourPoint.fourPointB' x10 x11) j‖ +
            2 * ‖FourPoint.fourPointA x00 x10 j‖ *
              head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
                (FourPoint.fourPointW x00 x10 x01 x11 u t)
                (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
                  u • FourPoint.fourPointB' x10 x11 k) j +
            2 * ‖((1 - u) • FourPoint.fourPointB x00 x01 +
                u • FourPoint.fourPointB' x10 x11) j‖ *
              head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
                (FourPoint.fourPointW x00 x10 x01 x11 u t)
                (FourPoint.fourPointA x00 x10) j +
            (∑ k : ι, if k = j then 0 else
              weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
                (FourPoint.fourPointW x00 x10 x01 x11 u t) k *
                ‖FourPoint.fourPointA x00 x10 k‖ *
                ‖(fun m => (1 - u) • FourPoint.fourPointB x00 x01 m +
                  u • FourPoint.fourPointB' x10 x11 m) k‖) +
            head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
              (FourPoint.fourPointW x00 x10 x01 x11 u t)
              (FourPoint.fourPointA x00 x10) j *
            head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
              (FourPoint.fourPointW x00 x10 x01 x11 u t)
              (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
                u • FourPoint.fourPointB' x10 x11 k) j) := by
        simpa [FourPoint.fourPointA, FourPoint.fourPointB, FourPoint.fourPointB']
          using hbase
      _ ≤ hBound := by
        dsimp [hBound]
        have hK0 : 0 ≤ 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) := by positivity
        have hsa0 := head_sigma_nonneg B
          (FourPoint.fourPointW x00 x10 x01 x11 u t j)
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          (FourPoint.fourPointA x00 x10) j
        have hsb0 := head_sigma_nonneg B
          (FourPoint.fourPointW x00 x10 x01 x11 u t j)
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
            u • FourPoint.fourPointB' x10 x11 k) j
        gcongr
        · simpa [FourPoint.fourPointB, FourPoint.fourPointB'] using hbj_bound u hu
        · exact hsb_bound u hu t ht
        · simpa [FourPoint.fourPointB, FourPoint.fourPointB'] using hbj_bound u hu
        · exact hsa_bound u hu t ht
        · exact hcab_bound u hu t ht
        · exact hsa_bound u hu t ht
        · exact hsb_bound u hu t ht
  have hSecondNorm : ‖∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
      fderiv ℝ Hfun (W u t) (C u)‖ ≤ hBound := by
    have hInnerBound (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
        ‖∫ t in (0 : ℝ)..1, fderiv ℝ Hfun (W u t) (C u)‖ ≤ hBound := by
      have h := intervalIntegral.norm_integral_le_of_norm_le_const
        (a := (0 : ℝ)) (b := 1) (C := hBound)
        (f := fun t => fderiv ℝ Hfun (W u t) (C u))
        (by
          intro t ht
          have htIoc : t ∈ Set.Ioc (0 : ℝ) 1 :=
            by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using ht
          exact hSecondPoint u hu t (Set.Ioc_subset_Icc_self htIoc))
      simpa using h
    have hOuterCont : Continuous (fun u : ℝ =>
        ∫ t in (0 : ℝ)..1, fderiv ℝ Hfun (W u t) (C u)) := by
      exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
        hSecondCont 0 1
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := hBound)
      (f := fun u => ∫ t in (0 : ℝ)..1, fderiv ℝ Hfun (W u t) (C u))
      (by
        intro u hu
        have hu' : u ∈ Set.Icc (0 : ℝ) 1 := by
          have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 :=
            by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
          exact Set.Ioc_subset_Icc_self huIoc
        exact hInnerBound u hu')
    simpa using h
  have hIdentity := head_state_output_fourPoint_identity_smooth B V j x00 x10 x01 x11
  rw [hIdentity]
  calc
    _ ≤ ‖∫ u in (0 : ℝ)..1, fderiv ℝ G (Y u) r‖ +
        ‖∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ Hfun (W u t) (C u)‖ := by
      exact norm_add_le _ _
    _ ≤ gBound + hBound := add_le_add hFirstNorm hSecondNorm

end AttentionHead

end
