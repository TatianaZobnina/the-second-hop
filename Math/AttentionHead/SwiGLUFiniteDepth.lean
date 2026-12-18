/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.SwiGLU
public import Math.AttentionHead.MLPFiniteDepth

/-!
# Finite-depth SwiGLU decoder interface

The finite smooth-MLP adapter supplies an empty attention/identity-MLP tail.
This module packages actual finite SwiGLU layers and derives an explicit
margin estimate using hypotheses only on those actual layers.
-/

public section

namespace AttentionHead

/-- Finite causal attention layers equipped with actual SwiGLU parameters,
local smoothness radii, and the radius envelope used in the proof. -/
structure FiniteCausalSwiGLUData (N L : ℕ) (κ : Type*)
    [DecidableEq κ] (d m : ℕ) where
  attention : Fin L → CausalMaskedLayerConfig
    (EuclideanSpace ℝ (Fin d)) N κ
  W₁ : Fin L → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m)
  W₂ : Fin L → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d)
  W₃ : Fin L → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m)
  smoothRadius : Fin L → ℝ
  R : Fin L → ℝ
  beta : Fin L → ℝ
  rho : Fin (L + 1) → ℝ
  hSmoothRadius : ∀ i, 0 ≤ smoothRadius i
  hR : ∀ i, 0 ≤ R i
  hBeta : ∀ i, 0 ≤ beta i
  hRho : ∀ i, 0 ≤ rho i
  hV : ∀ i h, h ∈ (attention i).heads →
    ‖(attention i).values h‖ ≤ R i
  hB : ∀ i h, h ∈ (attention i).heads →
    ‖(attention i).logits h‖ ≤ beta i
  hLocalRadius : ∀ i,
    rho i.castSucc + ((attention i).heads.card : ℝ) *
      (R i * rho i.castSucc) ≤ smoothRadius i
  hRadiusStep : ∀ i,
    rho i.succ =
      (1 + (21 : ℝ) / 10 * ‖W₁ i‖ * ‖W₂ i‖ * ‖W₃ i‖ * smoothRadius i) *
        (rho i.castSucc + ((attention i).heads.card : ℝ) *
          (R i * rho i.castSucc))

namespace FiniteCausalSwiGLUData

/-- Actual finite attention-plus-SwiGLU layers. -/
noncomputable def layers {N L : ℕ} {κ : Type*} [DecidableEq κ]
    {d m : ℕ} (D : FiniteCausalSwiGLUData N L κ d m) :
    Fin L → CausalSmoothMLPLayer (EuclideanSpace ℝ (Fin d)) N κ :=
  fun i => ⟨D.attention i,
    swigluSmoothResidualMLP (D.W₁ i) (D.W₂ i) (D.W₃ i)
      (D.smoothRadius i) (D.hSmoothRadius i)⟩

/-- Convert to the established finite smooth-MLP padding adapter. Its tail is
empty attention and the identity residual MLP, which is exactly the zero-weight
SwiGLU tail. -/
noncomputable def smoothMLPData {N L : ℕ} {κ : Type*} [DecidableEq κ]
    {d m : ℕ} (D : FiniteCausalSwiGLUData N L κ d m) :
    FiniteCausalSmoothMLPData (E := EuclideanSpace ℝ (Fin d)) N L κ where
  layers := D.layers
  R := D.R
  beta := D.beta
  rho := D.rho
  hR := D.hR
  hBeta := D.hBeta
  hRho := D.hRho
  hV := D.hV
  hB := D.hB
  hMLPradius := by
    intro i
    simpa [layers] using D.hLocalRadius i
  hRadiusStep := by
    intro i
    simpa [layers] using D.hRadiusStep i

theorem smoothMLPData_beta {N L : ℕ} {κ : Type*} [DecidableEq κ]
    {d m : ℕ} (D : FiniteCausalSwiGLUData N L κ d m) :
    D.smoothMLPData.beta = D.beta := by simp [smoothMLPData]

theorem smoothMLPData_rho {N L : ℕ} {κ : Type*} [DecidableEq κ]
    {d m : ℕ} (D : FiniteCausalSwiGLUData N L κ d m) :
    D.smoothMLPData.rho = D.rho := by simp [smoothMLPData]

@[simp] theorem layersNat_tail {N L : ℕ} {κ : Type*} [DecidableEq κ]
    {d m : ℕ} (D : FiniteCausalSwiGLUData N L κ d m)
    (n : ℕ) (hn : L ≤ n) :
    D.smoothMLPData.layersNat n =
      emptyCausalSmoothMLPLayer (N := N) κ
        (D.rho ⟨L, by omega⟩) (D.hRho ⟨L, by omega⟩) :=
  D.smoothMLPData.layersNat_eq_tail n hn

/-- Explicit finite-depth SwiGLU decoder margin bound. Every network, radius,
and coefficient cap in the hypotheses refers only to the `L` actual layers;
the generic finite adapter proves the padded tail obligations internally. -/
theorem pcSwiGLUDecoder_margin_bound_finite_explicit
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta M B₀ : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma)
    (hM : 1 ≤ M) (hB₀ : 1 ≤ B₀)
    (hCaps : ∀ i : Fin L,
      ((D.attention i).heads.card : ℝ) ≤ M ∧
      4 * D.R i * D.beta i * D.rho i.castSucc *
        (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤ M ∧
      2 * D.R i * (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤ M ∧
      2 * D.rho i.castSucc ≤ M ∧
      (D.layers i).mlp.lipschitz ≤ M ∧
      (D.layers i).mlp.curvature ≤ M ∧
      D.rho i.castSucc + ((D.attention i).heads.card : ℝ) *
        (D.R i * D.rho i.castSucc) ≤ M)
    (hOcap : ∀ i : Fin L, 2 * D.rho i.castSucc ≤ B₀) :
    gamma ≤ 8 * ((168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L)) *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let E := D.smoothMLPData
  let H : ℕ → ℝ := fun k => ((E.layersNat k).attention.heads.card : ℝ)
  let K : ℕ → ℝ := fun k =>
    4 * E.RNat k * E.betaNat k * E.rhoNat k *
      (1 + 2 * E.betaNat k * E.rhoNat k ^ 2)
  let Kpaper : ℕ → ℝ := fun k =>
    2 * E.RNat k * (1 + 2 * E.betaNat k * E.rhoNat k ^ 2)
  let O : ℕ → ℝ := fun k => 2 * E.rhoNat k
  let mLip : ℕ → ℝ := fun k => (E.layersNat k).mlp.lipschitz
  let curvature : ℕ → ℝ := fun k => (E.layersNat k).mlp.curvature
  let Omlp : ℕ → ℝ := fun k => E.rhoNat k +
    ((E.layersNat k).attention.heads.card : ℝ) * (E.RNat k * E.rhoNat k)
  have hH0 : ∀ k, 0 ≤ H k := by
    intro k
    dsimp [H]
    exact_mod_cast (Nat.zero_le ((E.layersNat k).attention.heads.card))
  have hK0 : ∀ k, 0 ≤ K k := by
    intro k
    dsimp [K]
    positivity [E.RNat_nonneg k, E.betaNat_nonneg k, E.rhoNat_nonneg k]
  have hKpaper0 : ∀ k, 0 ≤ Kpaper k := by
    intro k
    dsimp [Kpaper]
    positivity [E.RNat_nonneg k, E.betaNat_nonneg k, E.rhoNat_nonneg k]
  have hO0 : ∀ k, 0 ≤ O k := by
    intro k
    dsimp [O]
    positivity [E.rhoNat_nonneg k]
  have hm0 : ∀ k, 0 ≤ mLip k := by
    intro k
    exact (E.layersNat k).mlp.lipschitz_nonneg
  have hc0 : ∀ k, 0 ≤ curvature k := by
    intro k
    exact (E.layersNat k).mlp.curvature_nonneg
  have hOmlp0 : ∀ k, 0 ≤ Omlp k := by
    intro k
    dsimp [Omlp]
    positivity [E.RNat_nonneg k, E.rhoNat_nonneg k]
  have hCapsNat : ∀ k < L,
      0 ≤ H k ∧ H k ≤ M ∧ 0 ≤ K k ∧ K k ≤ M ∧
      0 ≤ Kpaper k ∧ Kpaper k ≤ M ∧ 0 ≤ O k ∧ O k ≤ M ∧
      0 ≤ mLip k ∧ mLip k ≤ M ∧
      0 ≤ curvature k ∧ curvature k ≤ M ∧
      0 ≤ Omlp k ∧ Omlp k ≤ M := by
    intro k hk
    let i : Fin L := ⟨k, hk⟩
    rcases hCaps i with ⟨hH, hK, hKp, hO, hm, hc, hOm⟩
    have hRnat : E.RNat k = D.R i := by
      simp [E, i, FiniteCausalSmoothMLPData.RNat, extendFiniteLayerParameter,
        FiniteCausalSwiGLUData.smoothMLPData, hk]
    have hBetanat : E.betaNat k = D.beta i := by
      simp [E, i, FiniteCausalSmoothMLPData.betaNat, extendFiniteLayerParameter,
        FiniteCausalSwiGLUData.smoothMLPData, hk]
    have hrhonat : E.rhoNat k = D.rho i.castSucc := by
      rw [E.rhoNat_eq_of_le k (Nat.le_of_lt hk)]
      rfl
    have hlayers : E.layersNat k = D.layers i := by
      simp [E, i, FiniteCausalSmoothMLPData.layersNat,
        FiniteCausalSwiGLUData.smoothMLPData, extendCausalSmoothMLPLayers, layers, hk]
    refine ⟨hH0 k, ?_, hK0 k, ?_, hKpaper0 k, ?_, hO0 k, ?_,
      hm0 k, ?_, hc0 k, ?_, hOmlp0 k, ?_⟩
    · simpa [H, E, i, hlayers, layers] using hH
    · simpa [K, hRnat, hBetanat, hrhonat] using hK
    · simpa [Kpaper, hRnat, hBetanat, hrhonat] using hKp
    · simpa [O, hrhonat] using hO
    · simpa [mLip, hlayers] using hm
    · simpa [curvature, hlayers] using hc
    · simpa [Omlp, hRnat, hrhonat, hlayers, layers] using hOm
  have hOcapNat : ∀ k < L, O k ≤ B₀ := by
    intro k hk
    let i : Fin L := ⟨k, hk⟩
    have hrhonat : E.rhoNat k = D.rho i.castSucc := by
      rw [E.rhoNat_eq_of_le k (Nat.le_of_lt hk)]
      rfl
    simpa [O, hrhonat] using hOcap i
  have hTheta := smoothMLPPaperRecurrence_theta_finite_uniform_bound
    H K Kpaper O mLip curvature Omlp M B₀ L hM hB₀
    hH0 hK0 hKpaper0 hO0 hm0 hc0 hOmlp0
    (fun k hk => ⟨(hCapsNat k hk).1, (hCapsNat k hk).2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.1, (hCapsNat k hk).2.2.2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.2.2.1, (hCapsNat k hk).2.2.2.2.2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.2.2.2.2.1,
      (hCapsNat k hk).2.2.2.2.2.2.2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.2.2.2.2.2.2.1,
      (hCapsNat k hk).2.2.2.2.2.2.2.2.2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.2.2.2.2.2.2.2.2.1,
      (hCapsNat k hk).2.2.2.2.2.2.2.2.2.2.2.1⟩)
    (fun k hk => ⟨(hCapsNat k hk).2.2.2.2.2.2.2.2.2.2.2.2.1,
      (hCapsNat k hk).2.2.2.2.2.2.2.2.2.2.2.2.2⟩)
    hOcapNat
  have hMargin := FiniteCausalSmoothMLPData.pcSmoothMLPDecoder_margin_bound_finite
    (E := EuclideanSpace ℝ (Fin d)) (n := n) (L := L) (κ := κ)
    hn hL E embed readout gamma Delta hLength hDelta hEmbed hρ₀ hReadout hSolve
  let C : ℝ := 8 * Real.exp (2 * Delta) /
    (((n + 1 : ℕ) : ℝ) ^ 2)
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hMargin' : gamma ≤ C *
      (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := by
    calc
      gamma ≤ 8 * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 *
          Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
        simpa [E, H, K, Kpaper, O, mLip, curvature, Omlp,
          FiniteCausalSmoothMLPData.RNat, FiniteCausalSmoothMLPData.betaNat,
          FiniteCausalSmoothMLPData.rhoNat] using hMargin
      _ = C * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := by
        dsimp [C]
        ring
  calc
    gamma ≤ C * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := hMargin'
    _ ≤ C * ((168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L)) :=
      mul_le_mul_of_nonneg_left hTheta hC
    _ = 8 * ((168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L)) *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
      dsimp [C]
      ring

/-- Exact quadratic factor sequence induced by finite SwiGLU layer data. -/
noncomputable def swigluFiniteDepthLayerwiseFactor
    {N L : ℕ} {κ : Type*} [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData N L κ d m) : ℕ → ℝ := by
  let E := D.smoothMLPData
  exact fun k => smoothMLPPaperStepQuadraticFactor
    (fun j => ((E.layersNat j).attention.heads.card : ℝ))
    (fun j => 4 * E.RNat j * E.betaNat j * E.rhoNat j *
      (1 + 2 * E.betaNat j * E.rhoNat j ^ 2))
    (fun j => 2 * E.RNat j * (1 + 2 * E.betaNat j * E.rhoNat j ^ 2))
    (fun j => 2 * E.rhoNat j)
    (fun j => (E.layersNat j).mlp.lipschitz)
    (fun j => (E.layersNat j).mlp.curvature)
    (fun j => E.rhoNat j +
      ((E.layersNat j).attention.heads.card : ℝ) *
        (E.RNat j * E.rhoNat j)) k

/-- Finite-depth SwiGLU decoder margin bound with the exact layerwise
quadratic factors. There is no shared coefficient cap: the factor at index
`k` is computed from the actual padded layer data, and only the finite radius
bound `Oₖ≤B₀` is supplied separately. -/
theorem pcSwiGLUDecoder_margin_bound_finite_layerwise
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta B₀ : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma)
    (hB₀ : 1 ≤ B₀)
    (hOcap : ∀ i : Fin L, 2 * D.rho i.castSucc ≤ B₀) :
    gamma ≤ 8 * smoothMLPQuadraticEnvelopeLayerwise
      (swigluFiniteDepthLayerwiseFactor D)
      B₀ L * Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let E := D.smoothMLPData
  let H : ℕ → ℝ := fun k => ((E.layersNat k).attention.heads.card : ℝ)
  let K : ℕ → ℝ := fun k => 4 * E.RNat k * E.betaNat k * E.rhoNat k *
    (1 + 2 * E.betaNat k * E.rhoNat k ^ 2)
  let Kpaper : ℕ → ℝ := fun k => 2 * E.RNat k *
    (1 + 2 * E.betaNat k * E.rhoNat k ^ 2)
  let O : ℕ → ℝ := fun k => 2 * E.rhoNat k
  let mLip : ℕ → ℝ := fun k => (E.layersNat k).mlp.lipschitz
  let curvature : ℕ → ℝ := fun k => (E.layersNat k).mlp.curvature
  let Omlp : ℕ → ℝ := fun k => E.rhoNat k +
    ((E.layersNat k).attention.heads.card : ℝ) * (E.RNat k * E.rhoNat k)
  let A : ℕ → ℝ := fun k =>
    smoothMLPPaperStepQuadraticFactor H K Kpaper O mLip curvature Omlp k
  have hAdef : A = swigluFiniteDepthLayerwiseFactor D := by
    funext k
    rfl
  have hH0 : ∀ k, 0 ≤ H k := by
    intro k
    dsimp [H]
    exact_mod_cast (Nat.zero_le ((E.layersNat k).attention.heads.card))
  have hK0 : ∀ k, 0 ≤ K k := by
    intro k
    dsimp [K]
    positivity [E.RNat_nonneg k, E.betaNat_nonneg k, E.rhoNat_nonneg k]
  have hKpaper0 : ∀ k, 0 ≤ Kpaper k := by
    intro k
    dsimp [Kpaper]
    positivity [E.RNat_nonneg k, E.betaNat_nonneg k, E.rhoNat_nonneg k]
  have hO0 : ∀ k, 0 ≤ O k := by
    intro k
    dsimp [O]
    positivity [E.rhoNat_nonneg k]
  have hm0 : ∀ k, 0 ≤ mLip k := by
    intro k
    exact (E.layersNat k).mlp.lipschitz_nonneg
  have hc0 : ∀ k, 0 ≤ curvature k := by
    intro k
    exact (E.layersNat k).mlp.curvature_nonneg
  have hOmlp0 : ∀ k, 0 ≤ Omlp k := by
    intro k
    dsimp [Omlp]
    positivity [E.RNat_nonneg k, E.rhoNat_nonneg k]
  have hOcapNat : ∀ k < L, O k ≤ B₀ := by
    intro k hk
    let i : Fin L := ⟨k, hk⟩
    have hrhonat : E.rhoNat k = D.rho i.castSucc := by
      rw [E.rhoNat_eq_of_le k (Nat.le_of_lt hk)]
      rfl
    simpa [O, hrhonat] using hOcap i
  have hTheta := smoothMLPPaperRecurrence_theta_finite_layerwise_bound
    H K Kpaper O mLip curvature Omlp A B₀ L hB₀
    hH0 hK0 hKpaper0 hO0 hm0 hc0 hOmlp0 hOcapNat
    (fun k hk => smoothMLPPaperStepQuadraticFactor_ge_one H K Kpaper O
      mLip curvature Omlp k (hH0 k) (hK0 k) (hKpaper0 k) (hO0 k)
      (hm0 k) (hc0 k) (hOmlp0 k))
    (by intro k hk; rfl)
  have hMargin := FiniteCausalSmoothMLPData.pcSmoothMLPDecoder_margin_bound_finite
    (E := EuclideanSpace ℝ (Fin d)) (n := n) (L := L) (κ := κ)
    hn hL E embed readout gamma Delta hLength hDelta hEmbed hρ₀ hReadout hSolve
  let C : ℝ := 8 * Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2)
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hMargin' : gamma ≤ C *
      (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := by
    calc
      gamma ≤ 8 * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 *
          Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
        simpa [E, H, K, Kpaper, O, mLip, curvature, Omlp,
          FiniteCausalSmoothMLPData.RNat, FiniteCausalSmoothMLPData.betaNat,
          FiniteCausalSmoothMLPData.rhoNat] using hMargin
      _ = C * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := by
        dsimp [C]
        ring
  have hTheta' : (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 ≤
      smoothMLPQuadraticEnvelopeLayerwise A B₀ L := by
    exact hTheta
  calc
    gamma ≤ C * (smoothMLPPaperRecurrence H K Kpaper O mLip curvature Omlp L).2.2 := hMargin'
    _ ≤ C * smoothMLPQuadraticEnvelopeLayerwise A B₀ L :=
      mul_le_mul_of_nonneg_left hTheta' hC
    _ = 8 * smoothMLPQuadraticEnvelopeLayerwise A B₀ L *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
      dsimp [C]
      ring
    _ = 8 * smoothMLPQuadraticEnvelopeLayerwise
        (swigluFiniteDepthLayerwiseFactor D) B₀ L *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by rw [hAdef]

/-! ### Basic-parameter cap closure -/

/-- Uniform state radius from uniform layer parameter bounds. -/
noncomputable def swigluFiniteDepthRadiusFactor (H₀ R₀ W r₀ : ℝ) : ℝ :=
  (1 + (21 : ℝ) / 10 * W ^ 3 * r₀) * (1 + H₀ * R₀)

noncomputable def swigluFiniteDepthRadiusCap (L : ℕ) (ρ₀ H₀ R₀ W r₀ : ℝ) : ℝ :=
  swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ L * ρ₀

/-- Common cap: the maximum of the eight coefficient bounds, including the
unit lower bound required by the quadratic-envelope theorem. -/
noncomputable def swigluFiniteDepthCoefficientCap (S H₀ R₀ β₀ W r₀ : ℝ) : ℝ :=
  max 1 (max H₀ (max
    (4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2))
    (max (2 * R₀ * (1 + 2 * β₀ * S ^ 2))
    (max (2 * S)
    (max ((21 : ℝ) / 10 * W ^ 3 * r₀)
    (max (W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀))
      (S + H₀ * (R₀ * S))))))))

/-- The finite state-radius recurrence is bounded by the geometric envelope
whose one-step factor follows from uniform parameter caps. -/
theorem stateRadius_le_factor_pow
    {N L : ℕ} {κ : Type*} [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData N L κ d m)
    (ρ₀ H₀ R₀ W r₀ : ℝ)
    (hinit : D.rho ⟨0, by omega⟩ ≤ ρ₀)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hW : 0 ≤ W) (hr₀ : 0 ≤ r₀)
    (hHead : ∀ i, ((D.attention i).heads.card : ℝ) ≤ H₀)
    (hR : ∀ i, D.R i ≤ R₀)
    (hW₁ : ∀ i, ‖D.W₁ i‖ ≤ W) (hW₂ : ∀ i, ‖D.W₂ i‖ ≤ W)
    (hW₃ : ∀ i, ‖D.W₃ i‖ ≤ W)
    (hr : ∀ i, D.smoothRadius i ≤ r₀) :
    ∀ k (hk : k ≤ L), D.rho ⟨k, Nat.lt_succ_of_le hk⟩ ≤
      swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ k * ρ₀ := by
  let Q := swigluFiniteDepthRadiusFactor H₀ R₀ W r₀
  have hQ1 : 1 ≤ Q := by
    dsimp [Q, swigluFiniteDepthRadiusFactor]
    have ha : 0 ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
    have hb : 0 ≤ H₀ * R₀ := mul_nonneg hH₀ hR₀
    nlinarith [mul_nonneg ha hb]
  have hQ0 : 0 ≤ Q := le_trans (by norm_num) hQ1
  intro k hk
  induction k with
  | zero => simpa using hinit
  | succ k ih =>
      have hkL : k < L := by omega
      let i : Fin L := ⟨k, hkL⟩
      have hprev : D.rho i.castSucc ≤ Q ^ k * ρ₀ := by
        simpa [i, Q] using ih (by omega)
      have hw1 := hW₁ i
      have hw2 := hW₂ i
      have hw3 := hW₃ i
      have hWprod : ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ ≤ W ^ 3 := by
        calc _ ≤ W * W * W := by gcongr
             _ = W ^ 3 := by ring
      have hmlp : (21 : ℝ) / 10 * ‖D.W₁ i‖ * ‖D.W₂ i‖ *
          ‖D.W₃ i‖ * D.smoothRadius i ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by
        calc
          _ = (21 : ℝ) / 10 *
              (‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖) * D.smoothRadius i := by ring
          _ ≤ (21 : ℝ) / 10 * W ^ 3 * D.smoothRadius i :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hWprod (by norm_num)) (D.hSmoothRadius i)
          _ ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ :=
            mul_le_mul_of_nonneg_left (hr i) (by positivity)
      have hmult :
          1 + (21 : ℝ) / 10 * ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ *
              D.smoothRadius i ≤ 1 + (21 : ℝ) / 10 * W ^ 3 * r₀ := by linarith
      have hatt :
          1 + ((D.attention i).heads.card : ℝ) * D.R i ≤ 1 + H₀ * R₀ := by
        have hCard : 0 ≤ ((D.attention i).heads.card : ℝ) := by positivity
        have hRi : 0 ≤ D.R i := D.hR i
        have hhi := hHead i
        have hri := hR i
        gcongr
      have hstep := D.hRadiusStep i
      have hρnonneg : 0 ≤ D.rho i.castSucc := D.hRho i.castSucc
      have hrewrite : D.rho i.castSucc +
          ((D.attention i).heads.card : ℝ) * (D.R i * D.rho i.castSucc) =
          (1 + ((D.attention i).heads.card : ℝ) * D.R i) * D.rho i.castSucc := by ring
      calc
        D.rho ⟨k + 1, by omega⟩ ≤ Q * D.rho i.castSucc := by
          rw [show D.rho ⟨k + 1, by omega⟩ = D.rho i.succ by rfl, hstep, hrewrite]
          dsimp [Q, swigluFiniteDepthRadiusFactor]
          have hAttActual0 :
              0 ≤ 1 + ((D.attention i).heads.card : ℝ) * D.R i :=
            add_nonneg (by norm_num) (mul_nonneg (by positivity) (D.hR i))
          have hMLipCap0 : 0 ≤ 1 + (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
          have hab := mul_le_mul hmult hatt hAttActual0 hMLipCap0
          calc
            (1 + (21 : ℝ) / 10 * ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ *
                D.smoothRadius i) *
                ((1 + ((D.attention i).heads.card : ℝ) * D.R i) * D.rho i.castSucc) =
              ((1 + (21 : ℝ) / 10 * ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ *
                D.smoothRadius i) * (1 + ((D.attention i).heads.card : ℝ) * D.R i)) *
                D.rho i.castSucc := by ring
            _ ≤ ((1 + (21 : ℝ) / 10 * W ^ 3 * r₀) *
                (1 + H₀ * R₀)) * D.rho i.castSucc :=
              mul_le_mul_of_nonneg_right hab hρnonneg
            _ = _ := by ring
        _ ≤ Q * (Q ^ k * ρ₀) := mul_le_mul_of_nonneg_left hprev hQ0
        _ = Q ^ (k + 1) * ρ₀ := by rw [pow_succ]; ring

/-- Close the explicit finite-depth margin estimate using only elementary
uniform bounds on layer parameters. `S` is generated from the state-radius
recurrence; `M` is the maximum of the resulting coefficient bounds. -/
theorem pcSwiGLUDecoder_margin_from_basic_layer_caps
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta ρ₀ H₀ R₀ β₀ W r₀ : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ ρ₀) (hρinit : D.rho ⟨0, by omega⟩ ≤ ρ₀)
    (hρState : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀) (hβ₀ : 0 ≤ β₀)
    (hW : 0 ≤ W) (hr₀ : 0 ≤ r₀)
    (hHeads : ∀ i : Fin L, ((D.attention i).heads.card : ℝ) ≤ H₀)
    (hRcap : ∀ i : Fin L, D.R i ≤ R₀)
    (hβcap : ∀ i : Fin L, D.beta i ≤ β₀)
    (hW₁ : ∀ i : Fin L, ‖D.W₁ i‖ ≤ W)
    (hW₂ : ∀ i : Fin L, ‖D.W₂ i‖ ≤ W)
    (hW₃ : ∀ i : Fin L, ‖D.W₃ i‖ ≤ W)
    (hrCap : ∀ i : Fin L, D.smoothRadius i ≤ r₀) :
    let S := swigluFiniteDepthRadiusCap L ρ₀ H₀ R₀ W r₀
    let M := swigluFiniteDepthCoefficientCap S H₀ R₀ β₀ W r₀
    gamma ≤ 8 * ((168 * M ^ 5) ^ (2 ^ L - 1) * (2 * S) ^ (2 ^ L)) *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let Q := swigluFiniteDepthRadiusFactor H₀ R₀ W r₀
  let S := swigluFiniteDepthRadiusCap L ρ₀ H₀ R₀ W r₀
  let M := swigluFiniteDepthCoefficientCap S H₀ R₀ β₀ W r₀
  have hQ1 : 1 ≤ Q := by
    dsimp [Q, swigluFiniteDepthRadiusFactor]
    have ha : 0 ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
    have hb : 0 ≤ H₀ * R₀ := mul_nonneg hH₀ hR₀
    nlinarith [mul_nonneg ha hb]
  have hS0 : 0 ≤ S := by dsimp [S, swigluFiniteDepthRadiusCap, Q]; positivity
  have h2S : 1 ≤ 2 * S := by
    dsimp [S, swigluFiniteDepthRadiusCap, Q]
    have hpow : 1 ≤
        swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ L := by
      exact one_le_pow₀ hQ1
    have hρ0nonneg : 0 ≤ ρ₀ := le_trans (by norm_num) hρ₀
    nlinarith [mul_nonneg (sub_nonneg.mpr hpow) (sub_nonneg.mpr hρ₀)]
  have hRhoCap : ∀ i : Fin L, D.rho i.castSucc ≤ S := by
    intro i
    have hi := stateRadius_le_factor_pow D ρ₀ H₀ R₀ W r₀ hρinit
      hH₀ hR₀ hW hr₀ hHeads hRcap hW₁ hW₂ hW₃ hrCap i.val
      (by omega)
    have hi' : D.rho i.castSucc ≤
        swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ i.val * ρ₀ := by
      have hidx : i.castSucc = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
        apply Fin.ext
        rfl
      rw [hidx]
      exact hi
    have hpow : swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ i.val ≤
        swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ L := by
      gcongr
      omega
    dsimp [S, swigluFiniteDepthRadiusCap]
    exact le_trans hi' (mul_le_mul_of_nonneg_right hpow
      (le_trans (by norm_num) hρ₀))
  have hM : 1 ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_max_left _ _
  have hHM : H₀ ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _) (le_max_right _ _)
  have hKcap : 4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _)
      (le_trans (le_max_right _ _) (le_max_right _ _))
  have hKpcap : 2 * R₀ * (1 + 2 * β₀ * S ^ 2) ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _)
      (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
        (le_max_right _ _)))
  have hOcapM : 2 * S ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _)
      (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
        (le_trans (le_max_right _ _) (le_max_right _ _))))
  have hLipcap : (21 : ℝ) / 10 * W ^ 3 * r₀ ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _)
      (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
        (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
          (le_max_right _ _)))))
  have hCurvcap : W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_left _ _)
      (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
        (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
          (le_trans (le_max_right _ _) (le_max_right _ _))))))
  have hOmcap : S + H₀ * (R₀ * S) ≤ M := by
    dsimp [M, swigluFiniteDepthCoefficientCap]
    exact le_trans (le_max_right _ _)
      (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
        (le_trans (le_max_right _ _) (le_trans (le_max_right _ _)
          (le_trans (le_max_right _ _) (le_max_right _ _))))))
  have hCaps : ∀ i : Fin L,
      ((D.attention i).heads.card : ℝ) ≤ M ∧
      4 * D.R i * D.beta i * D.rho i.castSucc *
        (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤ M ∧
      2 * D.R i * (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤ M ∧
      2 * D.rho i.castSucc ≤ M ∧
      (D.layers i).mlp.lipschitz ≤ M ∧
      (D.layers i).mlp.curvature ≤ M ∧
      D.rho i.castSucc + ((D.attention i).heads.card : ℝ) *
        (D.R i * D.rho i.castSucc) ≤ M := by
    intro i
    have hH := hHeads i
    have hR := hRcap i
    have hβ := hβcap i
    have hρ := hRhoCap i
    have hw1 := hW₁ i
    have hw2 := hW₂ i
    have hw3 := hW₃ i
    have hr := hrCap i
    have hρnonneg : 0 ≤ D.rho i.castSucc := D.hRho i.castSucc
    have hβnonneg : 0 ≤ D.beta i := D.hBeta i
    have hRnonneg : 0 ≤ D.R i := D.hR i
    have hHeads0 : 0 ≤ ((D.attention i).heads.card : ℝ) := by positivity
    have hSmooth0 : 0 ≤ D.smoothRadius i := D.hSmoothRadius i
    have hK : 4 * D.R i * D.beta i * D.rho i.castSucc *
        (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤
        4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) := by
      have hfactor : 0 ≤ 1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2 := by positivity
      have hfactor' : 0 ≤ 1 + 2 * β₀ * S ^ 2 := by positivity
      gcongr
    have hKp : 2 * D.R i * (1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2) ≤
        2 * R₀ * (1 + 2 * β₀ * S ^ 2) := by
      have hfactor : 0 ≤ 1 + 2 * D.beta i * (D.rho i.castSucc) ^ 2 := by positivity
      have hfactor' : 0 ≤ 1 + 2 * β₀ * S ^ 2 := by positivity
      gcongr
    have hO : 2 * D.rho i.castSucc ≤ 2 * S :=
      mul_le_mul_of_nonneg_left hρ (by norm_num)
    have hLip : (D.layers i).mlp.lipschitz ≤
        (21 : ℝ) / 10 * W ^ 3 * r₀ := by
      have hp : ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ ≤ W ^ 3 := by
        calc _ ≤ W * W * W := by gcongr
             _ = W ^ 3 := by ring
      simpa [FiniteCausalSwiGLUData.layers, swigluSmoothResidualMLP_lipschitz] using
        (calc
          (21 : ℝ) / 10 * ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ * D.smoothRadius i =
              (21 : ℝ) / 10 * (‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖) *
                D.smoothRadius i := by ring
          _ ≤ (21 : ℝ) / 10 * W ^ 3 * D.smoothRadius i :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hp (by norm_num))
              (D.hSmoothRadius i)
          _ ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ :=
            mul_le_mul_of_nonneg_left hr (by positivity))
    have hCurv : (D.layers i).mlp.curvature ≤
        W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) := by
      have hp : ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ ≤ W ^ 3 := by
        calc _ ≤ W * W * W := by gcongr
             _ = W ^ 3 := by ring
      simpa [FiniteCausalSwiGLUData.layers, swigluSmoothResidualMLP] using
        (calc
          ‖D.W₁ i‖ * ‖D.W₂ i‖ * ‖D.W₃ i‖ *
              ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖D.W₁ i‖ * D.smoothRadius i) ≤
            W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) := by
              have hA : 0 ≤ (11 : ℝ) / 5 + (1 : ℝ) / 2 *
                  ‖D.W₁ i‖ * D.smoothRadius i := by positivity
              gcongr)
    have hOm : D.rho i.castSucc + ((D.attention i).heads.card : ℝ) *
        (D.R i * D.rho i.castSucc) ≤ S + H₀ * (R₀ * S) := by
      have hMain : 0 ≤ ((D.attention i).heads.card : ℝ) *
          (D.R i * D.rho i.castSucc) := by positivity
      gcongr
    have hK₀ : 0 ≤ 4 * R₀ * β₀ * S * (1 + 2 * β₀ * S ^ 2) := by positivity
    have hKp₀ : 0 ≤ 2 * R₀ * (1 + 2 * β₀ * S ^ 2) := by positivity
    have hO₀ : 0 ≤ 2 * S := by positivity
    have hLip₀ : 0 ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
    have hCurv₀ : 0 ≤ W ^ 3 * ((11 : ℝ) / 5 + (1 : ℝ) / 2 * W * r₀) := by positivity
    have hOm₀ : 0 ≤ S + H₀ * (R₀ * S) := by positivity
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact le_trans hH hHM
    · exact le_trans hK hKcap
    · exact le_trans hKp hKpcap
    · exact le_trans hO hOcapM
    · exact le_trans hLip hLipcap
    · exact le_trans hCurv hCurvcap
    · exact le_trans hOm hOmcap
  have hOcap : ∀ i : Fin L, 2 * D.rho i.castSucc ≤ 2 * S := by
    intro i
    exact mul_le_mul_of_nonneg_left (hRhoCap i) (by norm_num)
  have hMargin := pcSwiGLUDecoder_margin_bound_finite_explicit hn hL D embed
    readout gamma Delta M (2 * S) hLength hDelta hEmbed
    hρState hReadout hSolve hM h2S
    hCaps hOcap
  simpa [M, S, swigluFiniteDepthCoefficientCap,
    swigluFiniteDepthRadiusCap] using hMargin

/-- Basic-parameter corollary with the layerwise envelope. It retains the
usual bounds on heads, attention parameters, weights, and local radii, but
does not form a shared coefficient cap `M`. -/
theorem pcSwiGLUDecoder_margin_from_basic_layer_caps_layerwise
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta ρ₀ H₀ R₀ W r₀ : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ ρ₀) (hρinit : D.rho ⟨0, by omega⟩ ≤ ρ₀)
    (hρState : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma)
    (hH₀ : 0 ≤ H₀) (hR₀ : 0 ≤ R₀)
    (hW : 0 ≤ W) (hr₀ : 0 ≤ r₀)
    (hHeads : ∀ i : Fin L, ((D.attention i).heads.card : ℝ) ≤ H₀)
    (hRcap : ∀ i : Fin L, D.R i ≤ R₀)
    (hW₁ : ∀ i : Fin L, ‖D.W₁ i‖ ≤ W)
    (hW₂ : ∀ i : Fin L, ‖D.W₂ i‖ ≤ W)
    (hW₃ : ∀ i : Fin L, ‖D.W₃ i‖ ≤ W)
    (hrCap : ∀ i : Fin L, D.smoothRadius i ≤ r₀) :
    let S := swigluFiniteDepthRadiusCap L ρ₀ H₀ R₀ W r₀
    gamma ≤ 8 * smoothMLPQuadraticFactorProduct
      (swigluFiniteDepthLayerwiseFactor D) L * (2 * S) ^ (2 ^ L) *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let Q := swigluFiniteDepthRadiusFactor H₀ R₀ W r₀
  let S := swigluFiniteDepthRadiusCap L ρ₀ H₀ R₀ W r₀
  have hQ1 : 1 ≤ Q := by
    dsimp [Q, swigluFiniteDepthRadiusFactor]
    have ha : 0 ≤ (21 : ℝ) / 10 * W ^ 3 * r₀ := by positivity
    have hb : 0 ≤ H₀ * R₀ := mul_nonneg hH₀ hR₀
    nlinarith [mul_nonneg ha hb]
  have h2S : 1 ≤ 2 * S := by
    dsimp [S, swigluFiniteDepthRadiusCap, Q]
    have hpow : 1 ≤ swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ L :=
      one_le_pow₀ hQ1
    have hρ0nonneg : 0 ≤ ρ₀ := le_trans (by norm_num) hρ₀
    nlinarith [mul_nonneg (sub_nonneg.mpr hpow) (sub_nonneg.mpr hρ₀)]
  have hRhoCap : ∀ i : Fin L, D.rho i.castSucc ≤ S := by
    intro i
    have hi := stateRadius_le_factor_pow D ρ₀ H₀ R₀ W r₀ hρinit
      hH₀ hR₀ hW hr₀ hHeads hRcap hW₁ hW₂ hW₃ hrCap i.val (by omega)
    have hi' : D.rho i.castSucc ≤
        swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ i.val * ρ₀ := by
      have hidx : i.castSucc = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
        apply Fin.ext
        rfl
      rw [hidx]
      exact hi
    have hpow : swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ i.val ≤
        swigluFiniteDepthRadiusFactor H₀ R₀ W r₀ ^ L := by
      gcongr
      omega
    dsimp [S, swigluFiniteDepthRadiusCap]
    exact le_trans hi' (mul_le_mul_of_nonneg_right hpow
      (le_trans (by norm_num) hρ₀))
  have hOcap : ∀ i : Fin L, 2 * D.rho i.castSucc ≤ 2 * S := by
    intro i
    exact mul_le_mul_of_nonneg_left (hRhoCap i) (by norm_num)
  have hMargin := pcSwiGLUDecoder_margin_bound_finite_layerwise hn hL D
    embed readout gamma Delta (2 * S) hLength hDelta hEmbed hρState
    hReadout hSolve h2S hOcap
  calc
    gamma ≤ 8 * smoothMLPQuadraticEnvelopeLayerwise
        (swigluFiniteDepthLayerwiseFactor D) (2 * S) L *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
      simpa [S, swigluFiniteDepthRadiusCap] using hMargin
    _ = 8 * smoothMLPQuadraticFactorProduct
        (swigluFiniteDepthLayerwiseFactor D) L * (2 * S) ^ (2 ^ L) *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
      rw [smoothMLPQuadraticEnvelopeLayerwise_eq_factorProduct]
      ring

end FiniteCausalSwiGLUData

end AttentionHead
