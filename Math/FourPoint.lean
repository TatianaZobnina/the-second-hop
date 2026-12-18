/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Mathlib.Analysis.Calculus.TaylorIntegral

/-!
# Four-point calculus

An abstract setup for the mixed difference identity used in the proof of
the two-hop bound.  The domain and codomain are complete normed real vector
spaces so that Fréchet derivatives and Bochner interval integrals are
available.
-/

public section

noncomputable section

namespace FourPoint

variable {E F : Type*}
  [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F]

/-- The signed mixed difference of a function at four corners. -/
@[expose]
def mixedDiff (G : E → F) (x00 x10 x01 x11 : E) : F :=
  G x00 - G x10 - G x01 + G x11

omit [CompleteSpace E] in
/-- Fundamental theorem of calculus along a segment, in a form convenient for
the four-point argument. -/
theorem lineIntegral_eq_sub {G : E → F} {x y : E}
    (hG : ∀ t ∈ Set.Icc (0 : ℝ) 1, ContDiffAt ℝ 1 G (x + t • y)) :
    G (x + y) - G x =
      ∫ t in (0 : ℝ)..1, fderiv ℝ G (x + t • y) y := by
  have h := map_add_eq_sum_add_integral_iteratedFDeriv
    (f := G) (x := x) (y := y) (n := 0) hG
  have h' : G (x + y) = G x +
      ∫ t in (0 : ℝ)..1, fderiv ℝ G (x + t • y) y := by
    simpa using h
  rw [h']
  abel

omit [CompleteSpace E] in
/-- Change of a directional derivative along a segment, expressed through the
derivative of the Fréchet derivative. -/
theorem fderiv_apply_lineIntegral {G : E → F} {x y a : E}
    (hG : ∀ t ∈ Set.Icc (0 : ℝ) 1, ContDiffAt ℝ 2 G (x + t • y)) :
    (fderiv ℝ G (x + y)) a - (fderiv ℝ G x) a =
      ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z => (fderiv ℝ G z) a) (x + t • y) y := by
  change (fun z : E => (fderiv ℝ G z) a) (x + y) -
    (fun z : E => (fderiv ℝ G z) a) x = _
  exact lineIntegral_eq_sub (G := fun z => (fderiv ℝ G z) a) (x := x) (y := y) (by
    intro t ht
    have hderiv : ContDiffAt ℝ 1 (fderiv ℝ G) (x + t • y) :=
      (hG t ht).fderiv_right (by norm_num)
    exact ContDiffAt.continuousLinearMap_comp
      (ContinuousLinearMap.apply ℝ F a) hderiv)

omit [CompleteSpace E] in
/-- The four-point identity in affine coordinates.  The four corners are
`x`, `x + a`, `x + b`, and `x + b + (a + r)`; `r` is the mixed increment. -/
theorem mixedDiff_integral_identity {G : E → F} (x a b r : E)
    (hTop : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 1 G (x + b + u • (a + r)))
    (hBottom : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 1 G (x + u • a))
    (hBridge : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (x + u • a + t • (b + u • r)))
    (hTopARInt : IntervalIntegrable
      (fun u => fderiv ℝ G (x + b + u • (a + r)) (a + r)) MeasureTheory.volume 0 1)
    (hTopRInt : IntervalIntegrable
      (fun u => fderiv ℝ G (x + b + u • (a + r)) r) MeasureTheory.volume 0 1)
    (hBottomAInt : IntervalIntegrable
      (fun u => fderiv ℝ G (x + u • a) a) MeasureTheory.volume 0 1)
    (hGradDiffInt : IntervalIntegrable
      (fun u => fderiv ℝ G (x + b + u • (a + r)) a -
        fderiv ℝ G (x + u • a) a) MeasureTheory.volume 0 1) :
    mixedDiff G x (x + a) (x + b) (x + b + (a + r)) =
      (∫ u in (0 : ℝ)..1, fderiv ℝ G (x + b + u • (a + r)) r) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) a)
            (x + u • a + t • (b + u • r)) (b + u • r)) := by
  have htop := lineIntegral_eq_sub (G := G) (x := x + b) (y := a + r) hTop
  have hbottom := lineIntegral_eq_sub (G := G) (x := x) (y := a) hBottom
  have hmid (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      (fderiv ℝ G (x + b + u • (a + r))) a -
        (fderiv ℝ G (x + u • a)) a =
      ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z => (fderiv ℝ G z) a)
          (x + u • a + t • (b + u • r)) (b + u • r) := by
    have h := fderiv_apply_lineIntegral (G := G) (x := x + u • a)
      (y := b + u • r) (a := a) (hBridge u hu)
    convert h using 1
    · congr 1
      simp [smul_add, add_assoc, add_left_comm]
  have halg : mixedDiff G x (x + a) (x + b) (x + b + (a + r)) =
      (G (x + b + (a + r)) - G (x + b)) - (G (x + a) - G x) := by
    simp [mixedDiff]
    abel
  rw [halg, htop, hbottom]
  have hsplit :
      (∫ u in (0 : ℝ)..1, fderiv ℝ G (x + b + u • (a + r)) (a + r)) -
        ∫ u in (0 : ℝ)..1, fderiv ℝ G (x + u • a) a =
      (∫ u in (0 : ℝ)..1, fderiv ℝ G (x + b + u • (a + r)) r) +
        ∫ u in (0 : ℝ)..1,
          (fderiv ℝ G (x + b + u • (a + r)) a -
            fderiv ℝ G (x + u • a) a) := by
    rw [← intervalIntegral.integral_sub hTopARInt hBottomAInt,
      ← intervalIntegral.integral_add hTopRInt hGradDiffInt]
    apply intervalIntegral.integral_congr
    intro u hu
    simp only [map_add]
    abel
  have hdouble :
      (∫ u in (0 : ℝ)..1,
        (fderiv ℝ G (x + b + u • (a + r)) a -
          fderiv ℝ G (x + u • a) a)) =
      ∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z => (fderiv ℝ G z) a)
          (x + u • a + t • (b + u • r)) (b + u • r) := by
    apply intervalIntegral.integral_congr
    intro u hu
    exact hmid u (by simpa [Set.uIcc_of_le (show (0 : ℝ) ≤ 1 by norm_num)] using hu)
  rw [hsplit, hdouble]

omit [CompleteSpace E] [CompleteSpace F] in
/-- A derivative evaluated along a line is interval-integrable when the map is
globally twice continuously differentiable. -/
theorem fderiv_line_intervalIntegrable {G : E → F} (hG : ContDiff ℝ 2 G)
    (x v w : E) :
    IntervalIntegrable (fun u => fderiv ℝ G (x + u • v) w)
      MeasureTheory.volume 0 1 := by
  have hDf : Continuous (fderiv ℝ G) := hG.continuous_fderiv (by norm_num)
  have hPath : Continuous (fun u : ℝ => x + u • v) := by fun_prop
  have hEval : Continuous (fun u : ℝ => fderiv ℝ G (x + u • v) w) :=
    hDf.comp hPath |>.clm_apply continuous_const
  exact hEval.continuousOn.intervalIntegrable_of_Icc (by norm_num)

omit [CompleteSpace E] [CompleteSpace F] in
/-- Local `C²` regularity along a segment suffices for integrability of the
directional derivative along that segment. -/
theorem fderiv_line_intervalIntegrable_of_contDiffAt {G : E → F}
    {x v : E} (hG : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (x + u • v)) (w : E) :
    IntervalIntegrable (fun u => fderiv ℝ G (x + u • v) w)
      MeasureTheory.volume 0 1 := by
  have hImage : ContinuousOn (fderiv ℝ G)
      ((fun u : ℝ => x + u • v) '' Set.Icc (0 : ℝ) 1) := by
    intro z hz
    rcases hz with ⟨u, hu, rfl⟩
    exact ((hG u hu).fderiv_right (m := 0) (by norm_num)).continuousAt.continuousWithinAt
  have hPath : ContinuousOn (fun u : ℝ => x + u • v) (Set.Icc 0 1) := by
    fun_prop
  have hLine : ContinuousOn (fun u : ℝ => fderiv ℝ G (x + u • v))
      (Set.Icc 0 1) := by
    apply hImage.comp (t := (fun u : ℝ => x + u • v) '' Set.Icc 0 1) hPath
    intro u hu
    exact ⟨u, hu, rfl⟩
  have hEval : ContinuousOn (fun u : ℝ => fderiv ℝ G (x + u • v) w)
      (Set.Icc 0 1) := hLine.clm_apply continuousOn_const
  exact hEval.intervalIntegrable_of_Icc (by norm_num)

omit [CompleteSpace E] in
/-- The affine four-point identity for a globally `C²` map.  Integrability
conditions are discharged from continuity of the Fréchet derivative. -/
theorem mixedDiff_integral_identity_of_contDiff {G : E → F}
    (hG : ContDiff ℝ 2 G) (x a b r : E) :
    mixedDiff G x (x + a) (x + b) (x + b + (a + r)) =
      (∫ u in (0 : ℝ)..1, fderiv ℝ G (x + b + u • (a + r)) r) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) a)
            (x + u • a + t • (b + u • r)) (b + u • r)) := by
  apply mixedDiff_integral_identity x a b r
  · intro u hu
    exact (hG.contDiffAt (x := x + b + u • (a + r))).of_le (by norm_num)
  · intro u hu
    exact (hG.contDiffAt (x := x + u • a)).of_le (by norm_num)
  · intro u hu t ht
    exact hG.contDiffAt (x := x + u • a + t • (b + u • r))
  · exact fderiv_line_intervalIntegrable hG (x + b) (a + r) (a + r)
  · exact fderiv_line_intervalIntegrable hG (x + b) (a + r) r
  · exact fderiv_line_intervalIntegrable hG x a a
  · have h₁ := fderiv_line_intervalIntegrable hG (x + b) (a + r) a
    have h₂ := fderiv_line_intervalIntegrable hG x a a
    exact h₁.sub h₂

omit [CompleteSpace E] in
/-- The four-point identity assuming `C²` regularity only on the interpolating
surface used by the proof. All interval-integrability obligations follow from
that local regularity. -/
theorem mixedDiff_integral_identity_of_local_contDiffAt {G : E → F}
    (x a b r : E)
    (hBridge : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (x + u • a + t • (b + u • r))) :
    mixedDiff G x (x + a) (x + b) (x + b + (a + r)) =
      (∫ u in (0 : ℝ)..1, fderiv ℝ G (x + b + u • (a + r)) r) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) a)
            (x + u • a + t • (b + u • r)) (b + u • r)) := by
  have hTop2 : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (x + b + u • (a + r)) := by
    intro u hu
    have h := hBridge u hu 1 (by norm_num)
    simpa [smul_add, add_assoc, add_comm, add_left_comm] using h
  have hBottom2 : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (x + u • a) := by
    intro u hu
    simpa using hBridge u hu 0 (by norm_num)
  apply mixedDiff_integral_identity x a b r
  · intro u hu
    exact (hTop2 u hu).of_le (by norm_num)
  · intro u hu
    exact (hBottom2 u hu).of_le (by norm_num)
  · exact hBridge
  · exact fderiv_line_intervalIntegrable_of_contDiffAt
      (hTop2) (a + r)
  · exact fderiv_line_intervalIntegrable_of_contDiffAt
      (hTop2) r
  · exact fderiv_line_intervalIntegrable_of_contDiffAt
      (hBottom2) a
  · have h₁ := fderiv_line_intervalIntegrable_of_contDiffAt (hTop2) a
    have h₂ := fderiv_line_intervalIntegrable_of_contDiffAt (hBottom2) a
    exact h₁.sub h₂

/-- The first interpolation, between the `00` and `10` corners. -/
@[expose]
def lowerPath (x00 x10 : E) (u : ℝ) : E :=
  (1 - u) • x00 + u • x10

/-- The opposite interpolation, between the `01` and `11` corners. -/
@[expose]
def upperPath (x01 x11 : E) (u : ℝ) : E :=
  (1 - u) • x01 + u • x11

/-- Interpolation between the two paths at a fixed parameter `u`. -/
@[expose]
def betweenPaths (x00 x10 x01 x11 : E) (u t : ℝ) : E :=
  (1 - t) • lowerPath x00 x10 u + t • upperPath x01 x11 u

/-- The increment between the two upper corners, relative to the lower edge. -/
@[expose]
def upperIncrement (x00 x10 x01 x11 : E) : E :=
  x11 - x10 - x01 + x00

omit [CompleteSpace E] in
theorem upperPath_eq_affine (x00 x10 x01 x11 : E) (u : ℝ) :
    upperPath x01 x11 u =
      x00 + (x01 - x00) + u • ((x10 - x00) + upperIncrement x00 x10 x01 x11) := by
  simp [upperPath, upperIncrement, sub_eq_add_neg, smul_add, add_assoc,
    add_comm, add_left_comm]
  module

omit [CompleteSpace E] in
theorem betweenPaths_eq_affine (x00 x10 x01 x11 : E) (u t : ℝ) :
    betweenPaths x00 x10 x01 x11 u t =
      x00 + u • (x10 - x00) +
        t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11) := by
  simp [betweenPaths, lowerPath, upperPath, upperIncrement, sub_eq_add_neg,
    smul_add, add_smul, add_assoc, add_comm, add_left_comm]

omit [CompleteSpace E] in
theorem betweenIncrement_eq_affine (x00 x10 x01 x11 : E) (u : ℝ) :
    (1 - u) • (x01 - x00) + u • (x11 - x10) =
      (x01 - x00) + u • upperIncrement x00 x10 x01 x11 := by
  simp [upperIncrement, sub_eq_add_neg, smul_add, add_smul,
    add_assoc, add_comm, add_left_comm]

omit [CompleteSpace E] in
/-- The four-point identity indexed by arbitrary corners, written in affine
coordinates. The smoothness assumption is local to the interpolation surface. -/
theorem fourPoint_identity_affine {G : E → F} (x00 x10 x01 x11 : E)
    (hG : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G
        (x00 + u • (x10 - x00) +
          t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11))) :
    mixedDiff G x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ G
          (x01 + u • ((x10 - x00) + upperIncrement x00 x10 x01 x11))
          (upperIncrement x00 x10 x01 x11)) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
            (x00 + u • (x10 - x00) +
              t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11))
            ((x01 - x00) + u • upperIncrement x00 x10 x01 x11)) := by
  have hMain := mixedDiff_integral_identity_of_local_contDiffAt x00
    (x10 - x00) (x01 - x00) (upperIncrement x00 x10 x01 x11) hG
  have h10 : x00 + (x10 - x00) = x10 := by abel
  have h01 : x00 + (x01 - x00) = x01 := by abel
  have h11' : x01 +
      ((x10 - x00) + upperIncrement x00 x10 x01 x11) = x11 := by
    simp only [upperIncrement]
    abel
  rw [h10, h01, h11'] at hMain
  exact hMain

omit [CompleteSpace E] in
/-- The four-point identity using the path notation of the paper. -/
theorem fourPoint_identity {G : E → F} (x00 x10 x01 x11 : E)
    (hG : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (betweenPaths x00 x10 x01 x11 u t)) :
    mixedDiff G x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ G (upperPath x01 x11 u)
          (upperIncrement x00 x10 x01 x11)) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
            (betweenPaths x00 x10 x01 x11 u t)
            ((1 - u) • (x01 - x00) + u • (x11 - x10))) := by
  have hAffine : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G
        (x00 + u • (x10 - x00) +
          t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11)) := by
    intro u hu t ht
    rw [← betweenPaths_eq_affine x00 x10 x01 x11 u t]
    exact hG u hu t ht
  have hMain := fourPoint_identity_affine x00 x10 x01 x11 hAffine
  have h01 : x00 + (x01 - x00) = x01 := by abel
  have hTopPath (u : ℝ) :
      x01 + u • ((x10 - x00) + upperIncrement x00 x10 x01 x11) =
        upperPath x01 x11 u := by
    rw [upperPath_eq_affine x00 x10 x01 x11 u]
    rw [h01]
  have hTopIntegral :
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ G
          (x01 + u • ((x10 - x00) + upperIncrement x00 x10 x01 x11))
          (upperIncrement x00 x10 x01 x11)) =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ G (upperPath x01 x11 u)
          (upperIncrement x00 x10 x01 x11)) := by
    apply intervalIntegral.integral_congr
    intro u hu
    change fderiv ℝ G
        (x01 + u • ((x10 - x00) + upperIncrement x00 x10 x01 x11))
        (upperIncrement x00 x10 x01 x11) =
      fderiv ℝ G (upperPath x01 x11 u)
        (upperIncrement x00 x10 x01 x11)
    rw [hTopPath u]
  have hBridgePath (u t : ℝ) :
      x00 + u • (x10 - x00) +
        t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11) =
      betweenPaths x00 x10 x01 x11 u t :=
    (betweenPaths_eq_affine x00 x10 x01 x11 u t).symm
  have hIncrementPath (u : ℝ) :
      (x01 - x00) + u • upperIncrement x00 x10 x01 x11 =
        (1 - u) • (x01 - x00) + u • (x11 - x10) :=
    (betweenIncrement_eq_affine x00 x10 x01 x11 u).symm
  have hDoubleIntegral :
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
          (x00 + u • (x10 - x00) +
            t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11))
          ((x01 - x00) + u • upperIncrement x00 x10 x01 x11)) =
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
          (betweenPaths x00 x10 x01 x11 u t)
          ((1 - u) • (x01 - x00) + u • (x11 - x10))) := by
    apply intervalIntegral.integral_congr
    intro u hu
    apply intervalIntegral.integral_congr
    intro t ht
    change fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
        (x00 + u • (x10 - x00) +
          t • ((x01 - x00) + u • upperIncrement x00 x10 x01 x11))
        ((x01 - x00) + u • upperIncrement x00 x10 x01 x11) =
      fderiv ℝ (fun z => (fderiv ℝ G z) (x10 - x00))
        (betweenPaths x00 x10 x01 x11 u t)
        ((1 - u) • (x01 - x00) + u • (x11 - x10))
    rw [hBridgePath u t, hIncrementPath u]
  rw [hTopIntegral, hDoubleIntegral] at hMain
  exact hMain

/-- The lower-edge increment `A` in the paper's four-point identity. -/
@[expose]
def fourPointA (x00 x10 : E) : E := x10 - x00

/-- The left-edge increment `B` in the paper's four-point identity. -/
@[expose]
def fourPointB (x00 x01 : E) : E := x01 - x00

/-- The right-edge increment `B'` in the paper's four-point identity. -/
@[expose]
def fourPointB' (x10 x11 : E) : E := x11 - x10

/-- The mixed increment `r = B' - B` in the paper's four-point identity. -/
@[expose]
def fourPointR (x00 x10 x01 x11 : E) : E :=
  upperIncrement x00 x10 x01 x11

/-- The lower interpolation `z_u` from equation (4). -/
@[expose]
def fourPointZ (x00 x10 : E) (u : ℝ) : E :=
  lowerPath x00 x10 u

/-- The upper interpolation `y_u` from equation (4). -/
@[expose]
def fourPointY (x01 x11 : E) (u : ℝ) : E :=
  upperPath x01 x11 u

/-- The interpolation `w_{u,t}` from equation (4). -/
@[expose]
def fourPointW (x00 x10 x01 x11 : E) (u t : ℝ) : E :=
  betweenPaths x00 x10 x01 x11 u t

omit [NormedSpace ℝ E] [CompleteSpace E] in
theorem fourPointR_eq (x00 x10 x01 x11 : E) :
    fourPointR x00 x10 x01 x11 =
      fourPointB' x10 x11 - fourPointB x00 x01 := by
  simp [fourPointR, fourPointB', fourPointB, upperIncrement,
    sub_eq_add_neg, add_assoc, add_comm, add_left_comm]

omit [CompleteSpace E] in
theorem fourPointZ_eq (x00 x10 : E) (u : ℝ) :
    fourPointZ x00 x10 u = (1 - u) • x00 + u • x10 := rfl

omit [CompleteSpace E] in
theorem fourPointY_eq (x01 x11 : E) (u : ℝ) :
    fourPointY x01 x11 u = (1 - u) • x01 + u • x11 := rfl

omit [CompleteSpace E] in
theorem fourPointW_eq (x00 x10 x01 x11 : E) (u t : ℝ) :
    fourPointW x00 x10 x01 x11 u t =
      (1 - t) • fourPointZ x00 x10 u + t • fourPointY x01 x11 u := rfl

omit [CompleteSpace E] in
/-- Equation (4) in the notation of the paper: `A`, `B`, `B'`, `r`,
`z_u`, `y_u`, and `w_{u,t}` are named explicitly, and the second integral
uses the iterated Fréchet derivative in the order `[A, (1-u)B+uB']`. The
`C²` assumption is only required on the interpolation surface. The Hessian
entry `[A, v]` is written as the derivative, in direction `v`, of
`z ↦ DG(z)[A]`; this fixes the argument order without invoking Hessian
symmetry. -/
theorem fourPoint_identity_paper_notation {G : E → F}
    (x00 x10 x01 x11 : E)
    (hG : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (fourPointW x00 x10 x01 x11 u t)) :
    mixedDiff G x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ G (fourPointY x01 x11 u)
          (fourPointR x00 x10 x01 x11)) +
        (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          fderiv ℝ (fun z => (fderiv ℝ G z) (fourPointA x00 x10))
            (fourPointW x00 x10 x01 x11 u t)
            ((1 - u) • fourPointB x00 x01 + u • fourPointB' x10 x11)) := by
  have hPath : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ContDiffAt ℝ 2 G (betweenPaths x00 x10 x01 x11 u t) := by
    simpa [fourPointW] using hG
  have hbase := fourPoint_identity x00 x10 x01 x11 hPath
  simpa [fourPointA, fourPointB, fourPointB', fourPointR,
    fourPointY, fourPointW, fourPointZ] using hbase

omit [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
  [NormedSpace ℝ F] [CompleteSpace F] in
theorem mixedDiff_def (G : E → F) (x00 x10 x01 x11 : E) :
    mixedDiff G x00 x10 x01 x11 = G x00 - G x10 - G x01 + G x11 := rfl

omit [NormedSpace ℝ E] [CompleteSpace E] in
theorem upperIncrement_eq (x00 x10 x01 x11 : E) :
    upperIncrement x00 x10 x01 x11 = (x11 - x10) - (x01 - x00) := by
  simp [upperIncrement, sub_eq_add_neg, add_assoc, add_left_comm, add_comm]

end FourPoint
