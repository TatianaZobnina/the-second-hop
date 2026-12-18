/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.PointerChasing
public import Math.FourPoint
public import Mathlib.Analysis.Calculus.MeanValue

/-!
# Positional smooth residual MLP maps

This module records the pointwise residual map used after attention and the
local smoothness bounds from the smooth-MLP branch of the paper.
-/

public section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A residual MLP map with local first- and second-derivative bounds on the
state ball used by the layer. The map is centered at zero, as required by the
radius recurrence in the paper. -/
structure SmoothResidualMLP (E : Type*) [NormedAddCommGroup E]
    [NormedSpace ℝ E] where
  f : E → E
  radius : ℝ
  lipschitz : ℝ
  curvature : ℝ
  radius_nonneg : 0 ≤ radius
  lipschitz_nonneg : 0 ≤ lipschitz
  curvature_nonneg : 0 ≤ curvature
  map_zero : f 0 = 0
  smoothAt : ∀ x, ‖x‖ ≤ radius → ContDiffAt ℝ 2 f x
  deriv_bound : ∀ x, ‖x‖ ≤ radius → ‖fderiv ℝ f x‖ ≤ lipschitz
  second_deriv_action_bound : ∀ x, ‖x‖ ≤ radius → ∀ a b,
    ‖fderiv ℝ (fun z =>
      (fderiv ℝ (fun y : E => y + f y) z) a) x b‖ ≤
        curvature * ‖a‖ * ‖b‖

/-- Apply the residual MLP independently at each position. -/
def mlpResidualState {ι : Type*} (M : SmoothResidualMLP E)
    (x : ι → E) : ι → E := fun i => x i + M.f (x i)

@[simp] theorem mlpResidualState_apply {ι : Type*}
    (M : SmoothResidualMLP E) (x : ι → E) (i : ι) :
    mlpResidualState M x i = x i + M.f (x i) := by
  rfl

/-- A pointwise residual MLP preserves equality at every unchanged position. -/
theorem mlpResidualState_eq_of_eq {ι : Type*}
    (M : SmoothResidualMLP E) {x y : ι → E} {i : ι}
    (h : x i = y i) : mlpResidualState M x i = mlpResidualState M y i := by
  simp [mlpResidualState, h]

/-- One decoder layer in the smooth-MLP model: causal residual attention,
followed by an independent residual MLP at every position. -/
structure CausalSmoothMLPLayer (E : Type*) [NormedAddCommGroup E]
    [NormedSpace ℝ E] (N : ℕ) (κ : Type*) [DecidableEq κ] where
  attention : CausalMaskedLayerConfig E N κ
  mlp : SmoothResidualMLP E

/-- The complete attention-then-MLP map for one decoder layer. -/
noncomputable def causalSmoothMLPLayerMap {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalSmoothMLPLayer E N κ) (x : Fin N → E) : Fin N → E :=
  mlpResidualState L.mlp (causalMaskedLayerMap L.attention x)

/-- Run a depth-varying stack of causal attention-plus-MLP layers. -/
noncomputable def causalSmoothMLPNetworkState {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (x : Fin N → E) : ℕ → Fin N → E
  | 0 => x
  | n + 1 => causalSmoothMLPLayerMap (layers n)
      (causalSmoothMLPNetworkState layers x n)

@[simp] theorem causalSmoothMLPNetworkState_zero {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ) (x : Fin N → E) :
    causalSmoothMLPNetworkState layers x 0 = x := by
  simp [causalSmoothMLPNetworkState]

@[simp] theorem causalSmoothMLPNetworkState_succ {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (x : Fin N → E) (n : ℕ) :
    causalSmoothMLPNetworkState layers x (n + 1) =
      causalSmoothMLPLayerMap (layers n)
        (causalSmoothMLPNetworkState layers x n) := by
  simp [causalSmoothMLPNetworkState]

/-- Actual `P` envelope along four trajectories of a causal attention-plus-MLP
network. -/
noncomputable def causalSmoothMLPNetworkFourPointP {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointP S T
    (causalSmoothMLPNetworkState layers x00 n)
    (causalSmoothMLPNetworkState layers x10 n)
    (causalSmoothMLPNetworkState layers x01 n)
    (causalSmoothMLPNetworkState layers x11 n)

/-- Actual outside-group `Q` envelope along the four network trajectories. -/
noncomputable def causalSmoothMLPNetworkFourPointQ {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ S T
    (causalSmoothMLPNetworkState layers x00 n)
    (causalSmoothMLPNetworkState layers x10 n)
    (causalSmoothMLPNetworkState layers x01 n)
    (causalSmoothMLPNetworkState layers x11 n)

/-- Actual changed-group `Q′` envelope along the four network trajectories. -/
noncomputable def causalSmoothMLPNetworkFourPointQ' {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ' S T
    (causalSmoothMLPNetworkState layers x00 n)
    (causalSmoothMLPNetworkState layers x10 n)
    (causalSmoothMLPNetworkState layers x01 n)
    (causalSmoothMLPNetworkState layers x11 n)

/-- One scalar transition for the smooth-MLP branch. `H,K,K',O` encode the
attention bounds and `m,c,Omlp` encode the MLP step. -/
def smoothMLPEnvelopeStep (a : ℝ)
    (H K K' O m c Omlp : ℕ → ℝ) (n : ℕ)
    (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let p := s.1
  let q := s.2.1
  let q' := s.2.2
  let pAtt := p + H n * (2 * K' n) * (p + a * O n)
  let qAtt := q + H n *
    (2 * K' n * (q + a * q') + 10 * K n * (p + a * O n) ^ 2)
  let qAtt' := q' + H n *
    (4 * K' n * q' + 2 * K' n * q + 13 * K n * O n * (p + a * O n))
  ((1 + m n) * pAtt,
    (1 + m n) * qAtt + c n * pAtt ^ 2,
    (1 + m n) * qAtt' + c n * (2 * Omlp n) * pAtt)

/-- Scalar majorants for the smooth-MLP branch. The first three coefficient
sequences describe the attention update; `m` and `c` are the MLP first- and
second-derivative bounds, while `Omlp` is the actual post-attention radius. -/
def smoothMLPEnvelopeSequence (a : ℝ)
    (H K K' O m c Omlp : ℕ → ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | n + 1 =>
      smoothMLPEnvelopeStep a H K K' O m c Omlp n
        (smoothMLPEnvelopeSequence a H K K' O m c Omlp n)

/-! The paper's recurrence stores normalized coefficients in the order
`(p,p',θ)`. Its `K'` is twice the `Khalf` used above. -/

@[expose] def smoothMLPPaperStep
    (H K Kpaper O m c Omlp : ℕ → ℝ) (n : ℕ)
    (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let p := s.1
  let p' := s.2.1
  let θ := s.2.2
  let pAtt := (1 + H n * Kpaper n) * p + H n * Kpaper n * O n
  let pAtt' := (1 + 2 * H n * Kpaper n) * p' +
    H n * Kpaper n * θ +
    13 * H n * K n * O n * (p + O n)
  let θAtt := (1 + H n * Kpaper n) * θ +
    H n * Kpaper n * p' +
    10 * H n * K n * (p + O n) ^ 2
  ((1 + m n) * pAtt,
    (1 + m n) * pAtt' + 2 * c n * Omlp n * pAtt,
    (1 + m n) * θAtt + c n * pAtt ^ 2)

/-- Normalized coefficient recurrence from the paper's `rec` followed by
`recmlp`, stored in the order `(p,p',θ)`. -/
@[expose] def smoothMLPPaperRecurrence
    (H K Kpaper O m c Omlp : ℕ → ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | n + 1 => smoothMLPPaperStep H K Kpaper O m c Omlp n
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)

@[simp] theorem smoothMLPPaperRecurrence_zero
    (H K Kpaper O m c Omlp : ℕ → ℝ) :
    smoothMLPPaperRecurrence H K Kpaper O m c Omlp 0 = (0, 0, 0) := rfl

@[simp] theorem smoothMLPPaperRecurrence_succ
    (H K Kpaper O m c Omlp : ℕ → ℝ) (n : ℕ) :
    smoothMLPPaperRecurrence H K Kpaper O m c Omlp (n + 1) =
      smoothMLPPaperStep H K Kpaper O m c Omlp n
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n) := rfl

/-- Explicit coefficient for a quadratic majorant of one smooth-MLP paper
recurrence step. The summands dominate respectively the `p`, `p′`, and `θ`
coordinates. -/
@[expose] def smoothMLPPaperStepQuadraticFactor
    (H K Kpaper O m c Omlp : ℕ → ℝ) (n : ℕ) : ℝ :=
  let d := H n * Kpaper n
  let f := H n * K n
  let e := f * O n
  let g := c n * Omlp n
  1 + (1 + m n) * (1 + 2 * d) +
    (1 + m n) * (1 + 3 * d + 26 * e) +
    2 * g * (1 + 2 * d) +
    (1 + m n) * (1 + 2 * d + 40 * f) +
    c n * (1 + 2 * d) ^ 2

set_option maxHeartbeats 600000 in
-- The explicit polynomial comparison expands several degree-five inequalities.
/-- A single uniform coefficient cap `M≥1` bounds the explicit one-step
factor by `168 M^5`, using the coefficientwise sum of the displayed terms. -/
theorem smoothMLPPaperStepQuadraticFactor_le_uniform
    (H K Kpaper O m c Omlp : ℕ → ℝ) (M : ℝ) (n : ℕ)
    (hM : 1 ≤ M)
    (hH : 0 ≤ H n ∧ H n ≤ M) (hK : 0 ≤ K n ∧ K n ≤ M)
    (hKpaper : 0 ≤ Kpaper n ∧ Kpaper n ≤ M)
    (hO : 0 ≤ O n ∧ O n ≤ M)
    (hm : 0 ≤ m n ∧ m n ≤ M) (hc : 0 ≤ c n ∧ c n ≤ M)
    (hOmlp : 0 ≤ Omlp n ∧ Omlp n ≤ M) :
    smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤
      168 * M ^ 5 := by
  let d := H n * Kpaper n
  let f := H n * K n
  let e := f * O n
  let g := c n * Omlp n
  have hM0 : 0 ≤ M := le_trans (by norm_num) hM
  have hM2 : 1 ≤ M ^ 2 := by nlinarith [sq_nonneg (M - 1)]
  have hM3 : 0 ≤ M ^ 3 := by positivity
  have hM3le : M ^ 3 ≤ M ^ 5 := by
    calc
      M ^ 3 = M ^ 3 * 1 := by ring
      _ ≤ M ^ 3 * M ^ 2 := mul_le_mul_of_nonneg_left hM2 hM3
      _ = M ^ 5 := by ring
  have hM4 : 0 ≤ M ^ 4 := by positivity
  have hM4le : M ^ 4 ≤ M ^ 5 := by
    calc
      M ^ 4 = M ^ 4 * 1 := by ring
      _ ≤ M ^ 4 * M := mul_le_mul_of_nonneg_left hM hM4
      _ = M ^ 5 := by ring
  have hd : 0 ≤ d ∧ d ≤ M ^ 2 := by
    constructor
    · exact mul_nonneg hH.1 hKpaper.1
    · dsimp [d]
      exact (mul_le_mul hH.2 hKpaper.2 hKpaper.1 hM0).trans_eq (by ring)
  have hf : 0 ≤ f ∧ f ≤ M ^ 2 := by
    constructor
    · exact mul_nonneg hH.1 hK.1
    · dsimp [f]
      exact (mul_le_mul hH.2 hK.2 hK.1 hM0).trans_eq (by ring)
  have he : 0 ≤ e ∧ e ≤ M ^ 3 := by
    constructor
    · exact mul_nonneg hf.1 hO.1
    · dsimp [e, f]
      calc
        H n * K n * O n ≤ M ^ 2 * O n :=
          mul_le_mul_of_nonneg_right hf.2 hO.1
        _ ≤ M ^ 2 * M := mul_le_mul_of_nonneg_left hO.2 (sq_nonneg M)
        _ = M ^ 3 := by ring
  have hg : 0 ≤ g ∧ g ≤ M ^ 2 := by
    constructor
    · exact mul_nonneg hc.1 hOmlp.1
    · dsimp [g]
      exact (mul_le_mul hc.2 hOmlp.2 hOmlp.1 hM0).trans_eq (by ring)
  have hU : 0 ≤ 1 + 2 * d ∧ 1 + 2 * d ≤ 3 * M ^ 2 := by
    constructor <;> nlinarith [hd.1, hd.2, hM2]
  have hV : 0 ≤ 1 + 3 * d + 26 * e ∧
      1 + 3 * d + 26 * e ≤ 30 * M ^ 3 := by
    constructor <;> nlinarith [hd.1, hd.2, he.1, he.2, hM2, hM3le]
  have hW : 0 ≤ 1 + 2 * d + 40 * f ∧
      1 + 2 * d + 40 * f ≤ 43 * M ^ 2 := by
    constructor <;> nlinarith [hd.1, hd.2, hf.1, hf.2, hM2]
  have h1m : 0 ≤ 1 + m n ∧ 1 + m n ≤ 2 * M := by
    constructor <;> nlinarith [hm.1, hm.2, hM]
  have hpTerm : (1 + m n) * (1 + 2 * d) ≤ 6 * M ^ 3 := by
    calc
      _ ≤ (1 + m n) * (3 * M ^ 2) :=
        mul_le_mul_of_nonneg_left hU.2 h1m.1
      _ ≤ (2 * M) * (3 * M ^ 2) :=
        mul_le_mul_of_nonneg_right h1m.2 (by positivity)
      _ = 6 * M ^ 3 := by ring
  have hqTerm : (1 + m n) * (1 + 3 * d + 26 * e) ≤
      60 * M ^ 4 := by
    calc
      _ ≤ (1 + m n) * (30 * M ^ 3) :=
        mul_le_mul_of_nonneg_left hV.2 h1m.1
      _ ≤ (2 * M) * (30 * M ^ 3) :=
        mul_le_mul_of_nonneg_right h1m.2 (by positivity)
      _ = 60 * M ^ 4 := by ring
  have hgTerm : 2 * g * (1 + 2 * d) ≤ 6 * M ^ 4 := by
    calc
      _ ≤ 2 * M ^ 2 * (1 + 2 * d) :=
        mul_le_mul_of_nonneg_right (by nlinarith [hg.2]) (hU.1)
      _ ≤ 2 * M ^ 2 * (3 * M ^ 2) :=
        mul_le_mul_of_nonneg_left hU.2 (by positivity)
      _ = 6 * M ^ 4 := by ring
  have hθTerm₁ : (1 + m n) * (1 + 2 * d + 40 * f) ≤
      86 * M ^ 3 := by
    calc
      _ ≤ (1 + m n) * (43 * M ^ 2) :=
        mul_le_mul_of_nonneg_left hW.2 h1m.1
      _ ≤ (2 * M) * (43 * M ^ 2) :=
        mul_le_mul_of_nonneg_right h1m.2 (by positivity)
      _ = 86 * M ^ 3 := by ring
  have hθTerm₂ : c n * (1 + 2 * d) ^ 2 ≤ 9 * M ^ 5 := by
    have hUsq : (1 + 2 * d) ^ 2 ≤ (3 * M ^ 2) ^ 2 :=
      (sq_le_sq₀ hU.1 (by positivity)).2 hU.2
    calc
      _ ≤ M * (1 + 2 * d) ^ 2 :=
        mul_le_mul_of_nonneg_right hc.2 (sq_nonneg _)
      _ ≤ M * (3 * M ^ 2) ^ 2 :=
        mul_le_mul_of_nonneg_left hUsq hM0
      _ = 9 * M ^ 5 := by ring
  dsimp [smoothMLPPaperStepQuadraticFactor, d, f, e, g]
  have hM4one : 1 ≤ M ^ 4 := by nlinarith [sq_nonneg (M ^ 2 - 1)]
  have hM5one : 1 ≤ M ^ 5 := by
    calc
      1 ≤ M ^ 4 := hM4one
      _ = M ^ 4 * 1 := by ring
      _ ≤ M ^ 4 * M := mul_le_mul_of_nonneg_left hM (pow_nonneg hM0 4)
      _ = M ^ 5 := by ring
  have hpTerm5 : (1 + m n) * (1 + 2 * d) ≤ 6 * M ^ 5 :=
    le_trans hpTerm (mul_le_mul_of_nonneg_left hM3le (by norm_num))
  have hqTerm5 : (1 + m n) * (1 + 3 * d + 26 * e) ≤ 60 * M ^ 5 :=
    le_trans hqTerm (mul_le_mul_of_nonneg_left hM4le (by norm_num))
  have hgTerm5 : 2 * g * (1 + 2 * d) ≤ 6 * M ^ 5 :=
    le_trans hgTerm (mul_le_mul_of_nonneg_left hM4le (by norm_num))
  have hθTerm15 : (1 + m n) * (1 + 2 * d + 40 * f) ≤ 86 * M ^ 5 :=
    le_trans hθTerm₁ (mul_le_mul_of_nonneg_left hM3le (by norm_num))
  nlinarith [hpTerm5, hqTerm5, hgTerm5, hθTerm15, hθTerm₂, hM5one]

/-- Scalar envelope with a uniform quadratic one-step growth factor. -/
@[expose] def smoothMLPQuadraticEnvelope (A B₀ : ℝ) : ℕ → ℝ
  | 0 => B₀
  | n + 1 => A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2

theorem smoothMLPQuadraticEnvelope_eq_pow (A B₀ : ℝ) (n : ℕ) :
    smoothMLPQuadraticEnvelope A B₀ n =
      A ^ (2 ^ n - 1) * B₀ ^ (2 ^ n) := by
  induction n with
  | zero => simp [smoothMLPQuadraticEnvelope]
  | succ n ih =>
      have hpow : 0 < 2 ^ n := pow_pos (by norm_num) _
      have hAexp : 2 ^ (n + 1) - 1 = 1 + (2 ^ n - 1) * 2 := by
        rw [Nat.pow_succ]
        omega
      have hBexp : 2 ^ (n + 1) = 2 ^ n * 2 := by
        rw [Nat.pow_succ]
      change A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 =
        A ^ (2 ^ (n + 1) - 1) * B₀ ^ (2 ^ (n + 1))
      rw [ih, hAexp, hBexp, pow_add, pow_mul, pow_mul]
      ring

/-- One paper-recurrence step is bounded by an explicit quadratic function of
the incoming envelope. It only requires the incoming coordinates and the
attention radius `O n` to be at most `B`; the coefficient factor remains
layer-dependent and is shown explicitly. -/
theorem smoothMLPPaperStep_le_quadratic
    (H K Kpaper O m c Omlp : ℕ → ℝ) (n : ℕ) (B : ℝ)
    (hH : 0 ≤ H n) (hK : 0 ≤ K n) (hKpaper : 0 ≤ Kpaper n)
    (hO : 0 ≤ O n) (hm : 0 ≤ m n) (hc : 0 ≤ c n)
    (hOmlp : 0 ≤ Omlp n) (hB : 1 ≤ B) (hOB : O n ≤ B)
    (s : ℝ × ℝ × ℝ)
    (hs : 0 ≤ s.1 ∧ s.1 ≤ B ∧ 0 ≤ s.2.1 ∧ s.2.1 ≤ B ∧
      0 ≤ s.2.2 ∧ s.2.2 ≤ B) :
    (smoothMLPPaperStep H K Kpaper O m c Omlp n s).1 ≤
        smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 ∧
    (smoothMLPPaperStep H K Kpaper O m c Omlp n s).2.1 ≤
        smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 ∧
    (smoothMLPPaperStep H K Kpaper O m c Omlp n s).2.2 ≤
        smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 := by
  rcases hs with ⟨hp0, hpB, hp'0, hp'B, hθ0, hθB⟩
  let d := H n * Kpaper n
  let f := H n * K n
  let e := f * O n
  let g := c n * Omlp n
  have hd0 : 0 ≤ d := mul_nonneg hH hKpaper
  have hf0 : 0 ≤ f := mul_nonneg hH hK
  have he0 : 0 ≤ e := mul_nonneg hf0 hO
  have hg0 : 0 ≤ g := mul_nonneg hc hOmlp
  have hsum : 0 ≤ s.1 + O n ∧ s.1 + O n ≤ 2 * B := by
    constructor
    · exact add_nonneg hp0 hO
    · linarith [hOB, hpB]
  have hdp : d * s.1 ≤ d * B := mul_le_mul_of_nonneg_left hpB hd0
  have hdo : d * O n ≤ d * B := mul_le_mul_of_nonneg_left hOB hd0
  have hpAtt : (1 + d) * s.1 + d * O n ≤ (1 + 2 * d) * B := by
    nlinarith [hdp, hdo]
  have hdp' : d * s.2.1 ≤ d * B := mul_le_mul_of_nonneg_left hp'B hd0
  have hdθ : d * s.2.2 ≤ d * B := mul_le_mul_of_nonneg_left hθB hd0
  have hecross : e * (s.1 + O n) ≤ 2 * e * B := by
    calc
      _ ≤ e * (2 * B) := mul_le_mul_of_nonneg_left hsum.2 he0
      _ = 2 * e * B := by ring
  have hpAtt' :
      (1 + 2 * d) * s.2.1 + d * s.2.2 + 13 * e * (s.1 + O n) ≤
        (1 + 3 * d + 26 * e) * B := by
    nlinarith [hdp', hdθ, hecross]
  have hsumSq : (s.1 + O n) ^ 2 ≤ (2 * B) ^ 2 := by
    exact (sq_le_sq₀ hsum.1 (by positivity)).2 hsum.2
  have hfquad : f * (s.1 + O n) ^ 2 ≤ f * (2 * B) ^ 2 :=
    mul_le_mul_of_nonneg_left hsumSq hf0
  have hθAtt :
      (1 + d) * s.2.2 + d * s.2.1 + 10 * f * (s.1 + O n) ^ 2 ≤
        (1 + 2 * d + 40 * f) * B ^ 2 := by
    have hBsq : B ≤ B ^ 2 := by nlinarith [hB]
    nlinarith [hdp', hdθ, hfquad]
  have hAtt0 : 0 ≤ (1 + d) * s.1 + d * O n := by positivity
  have hpAttSq : ((1 + d) * s.1 + d * O n) ^ 2 ≤
      ((1 + 2 * d) * B) ^ 2 := by
    exact (sq_le_sq₀ hAtt0 (by positivity)).2 hpAtt
  have hBsq : B ≤ B ^ 2 := by nlinarith [hB]
  have hP : (1 + m n) * ((1 + d) * s.1 + d * O n) ≤
      (1 + m n) * (1 + 2 * d) * B ^ 2 := by
    calc
      _ ≤ (1 + m n) * ((1 + 2 * d) * B) :=
        mul_le_mul_of_nonneg_left hpAtt (by positivity)
      _ ≤ (1 + m n) * ((1 + 2 * d) * B ^ 2) := by gcongr
      _ = _ := by ring
  have hP' :
      (1 + m n) * ((1 + 2 * d) * s.2.1 + d * s.2.2 +
        13 * e * (s.1 + O n)) + 2 * g * ((1 + d) * s.1 + d * O n) ≤
      ((1 + m n) * (1 + 3 * d + 26 * e) +
        2 * g * (1 + 2 * d)) * B ^ 2 := by
    calc
      _ ≤ (1 + m n) * ((1 + 3 * d + 26 * e) * B) +
          2 * g * ((1 + 2 * d) * B) := by gcongr
      _ ≤ ((1 + m n) * (1 + 3 * d + 26 * e) +
          2 * g * (1 + 2 * d)) * B ^ 2 := by
        have hcoef₁ : 0 ≤ (1 + m n) * (1 + 3 * d + 26 * e) := by positivity
        have hcoef₂ : 0 ≤ 2 * g * (1 + 2 * d) := by positivity
        nlinarith [mul_nonneg hcoef₁ (sub_nonneg.mpr hBsq),
          mul_nonneg hcoef₂ (sub_nonneg.mpr hBsq)]
  have hθ :
      (1 + m n) * ((1 + d) * s.2.2 + d * s.2.1 +
        10 * f * (s.1 + O n) ^ 2) + c n * ((1 + d) * s.1 + d * O n) ^ 2 ≤
      ((1 + m n) * (1 + 2 * d + 40 * f) +
        c n * (1 + 2 * d) ^ 2) * B ^ 2 := by
    have hcurv := mul_le_mul_of_nonneg_left hpAttSq hc
    calc
      _ ≤ (1 + m n) * ((1 + 2 * d + 40 * f) * B ^ 2) +
          c n * ((1 + 2 * d) * B) ^ 2 :=
        add_le_add (mul_le_mul_of_nonneg_left hθAtt (by positivity)) hcurv
      _ = _ := by ring
  refine ⟨?_, ?_, ?_⟩
  · simp only [smoothMLPPaperStep]
    calc
      _ ≤ (1 + m n) * (1 + 2 * d) * B ^ 2 := hP
      _ ≤ smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 :=
        mul_le_mul_of_nonneg_right (calc
          _ ≤ (1 + m n) * (1 + 2 * d) +
              (1 + (1 + m n) * (1 + 3 * d + 26 * e) +
                2 * g * (1 + 2 * d) +
                (1 + m n) * (1 + 2 * d + 40 * f) +
                c n * (1 + 2 * d) ^ 2) := by
                  exact le_add_of_nonneg_right (by positivity)
          _ = smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n := by
            simp [smoothMLPPaperStepQuadraticFactor, d, f, e, g]
            ring) (sq_nonneg B)
  · simp only [smoothMLPPaperStep]
    calc
      _ ≤ ((1 + m n) * (1 + 3 * H n * Kpaper n +
          26 * H n * K n * O n) +
        2 * (c n * Omlp n) * (1 + 2 * H n * Kpaper n)) * B ^ 2 := by
          simpa [d, f, e, g, mul_assoc] using hP'
      _ ≤ smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 := by
        apply mul_le_mul_of_nonneg_right _ (sq_nonneg B)
        have hrem : 0 ≤ 1 + (1 + m n) * (1 + 2 * d) +
            (1 + m n) * (1 + 2 * d + 40 * f) +
            c n * (1 + 2 * d) ^ 2 := by positivity
        have hcoeff :
            (1 + m n) * (1 + 3 * H n * Kpaper n + 26 * H n * K n * O n) +
              2 * (c n * Omlp n) * (1 + 2 * H n * Kpaper n) =
            (1 + m n) * (1 + 3 * d + 26 * e) + 2 * g * (1 + 2 * d) := by
          simp [d, f, e, g, mul_assoc]
        calc
          _ ≤ (1 + m n) * (1 + 3 * d + 26 * e) +
              2 * g * (1 + 2 * d) +
              (1 + (1 + m n) * (1 + 2 * d) +
                (1 + m n) * (1 + 2 * d + 40 * f) +
                c n * (1 + 2 * d) ^ 2) := by
                  exact hcoeff ▸ le_add_of_nonneg_right hrem
          _ = smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n := by
            simp [smoothMLPPaperStepQuadraticFactor, d, f, e, g]
            ring
  · simp only [smoothMLPPaperStep]
    calc
      _ ≤ ((1 + m n) * (1 + 2 * H n * Kpaper n +
          40 * H n * K n) +
        c n * (1 + 2 * H n * Kpaper n) ^ 2) * B ^ 2 := by
          simpa [d, f, e, g, mul_assoc] using hθ
      _ ≤ smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n * B ^ 2 := by
        apply mul_le_mul_of_nonneg_right _ (sq_nonneg B)
        have hrem : 0 ≤ 1 + (1 + m n) * (1 + 2 * d) +
            (1 + m n) * (1 + 3 * d + 26 * e) +
            2 * g * (1 + 2 * d) := by positivity
        have hcoeff :
            (1 + m n) * (1 + 2 * H n * Kpaper n + 40 * H n * K n) +
              c n * (1 + 2 * H n * Kpaper n) ^ 2 =
            (1 + m n) * (1 + 2 * d + 40 * f) + c n * (1 + 2 * d) ^ 2 := by
          simp [d, f, mul_assoc]
        calc
          _ ≤ (1 + m n) * (1 + 2 * d + 40 * f) +
              c n * (1 + 2 * d) ^ 2 +
              (1 + (1 + m n) * (1 + 2 * d) +
                (1 + m n) * (1 + 3 * d + 26 * e) +
                2 * g * (1 + 2 * d)) := by
                  exact hcoeff ▸ le_add_of_nonneg_right hrem
          _ = smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n := by
            simp [smoothMLPPaperStepQuadraticFactor, d, f, e, g]
            ring

/-- One actual-envelope update is bounded by the correspondingly scaled paper
update. The `Q′` attention term uses `a θ ≤ θ`, the exact smallness step in
the article's normalized recurrence. -/
theorem smoothMLPEnvelopeStep_le_scaled_paper
    (a : ℝ) (H K Khalf O m c Omlp : ℕ → ℝ) (n : ℕ)
    (s : ℝ × ℝ × ℝ)
    (ha : 0 ≤ a) (haone : a ≤ 1)
    (hH : 0 ≤ H n) (hKhalf : 0 ≤ Khalf n) (hm : 0 ≤ m n)
    (hs : 0 ≤ s.1 ∧ 0 ≤ s.2.1 ∧ 0 ≤ s.2.2) :
    (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
      (a * s.1, a ^ 2 * s.2.2, a * s.2.1)).1 ≤
        a * (smoothMLPPaperStep H K (fun n => 2 * Khalf n) O m c Omlp n s).1 ∧
    (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
      (a * s.1, a ^ 2 * s.2.2, a * s.2.1)).2.1 ≤
        a ^ 2 * (smoothMLPPaperStep H K (fun n => 2 * Khalf n) O m c Omlp n s).2.2 ∧
    (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
      (a * s.1, a ^ 2 * s.2.2, a * s.2.1)).2.2 ≤
        a * (smoothMLPPaperStep H K (fun n => 2 * Khalf n) O m c Omlp n s).2.1 := by
  rcases hs with ⟨hp, hp', hθ⟩
  have haθ : a * s.2.2 ≤ s.2.2 := by nlinarith
  have haSq : a ^ 2 ≤ a := by
    have hprod := mul_nonneg ha (sub_nonneg.mpr haone)
    nlinarith
  refine ⟨?_, ?_, ?_⟩
  · simp only [smoothMLPEnvelopeStep, smoothMLPPaperStep]
    exact le_of_eq (by ring)
  · simp only [smoothMLPEnvelopeStep, smoothMLPPaperStep]
    exact le_of_eq (by ring)
  · simp only [smoothMLPEnvelopeStep, smoothMLPPaperStep]
    calc
      _ = (1 + m n) *
          (a * (s.2.1 + H n *
            (4 * Khalf n * s.2.1 + 2 * Khalf n * (a * s.2.2) +
              13 * K n * O n * (s.1 + O n)))) +
          c n * (2 * Omlp n) *
            (a * ((1 + H n * (2 * Khalf n)) * s.1 +
              H n * (2 * Khalf n) * O n)) := by ring
      _ ≤ (1 + m n) *
          (a * (s.2.1 + H n *
            (4 * Khalf n * s.2.1 + 2 * Khalf n * s.2.2 +
              13 * K n * O n * (s.1 + O n)))) +
          c n * (2 * Omlp n) *
            (a * ((1 + H n * (2 * Khalf n)) * s.1 +
              H n * (2 * Khalf n) * O n)) := by
        gcongr
      _ = a * (smoothMLPPaperStep H K (fun n => 2 * Khalf n)
          O m c Omlp n s).2.1 := by
        simp only [smoothMLPPaperStep]
        ring

theorem smoothMLPPaperRecurrence_nonneg
    (H K Kpaper O m c Omlp : ℕ → ℝ)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n) :
    ∀ n, 0 ≤ (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).1 ∧
      0 ≤ (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.1 ∧
      0 ≤ (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.2 := by
  intro n
  induction n with
  | zero => simp [smoothMLPPaperRecurrence]
  | succ n ih =>
      rcases ih with ⟨hp, hp', hθ⟩
      have hHn := hH n
      have hKn := hK n
      have hKpn := hKpaper n
      have hOn := hO n
      have hmn := hm n
      have hcn := hc n
      have hOmlpn := hOmlp n
      simp only [smoothMLPPaperRecurrence, smoothMLPPaperStep]
      constructor
      · positivity
      · constructor <;> positivity

/-- If the explicit one-step factors and the attention radii are bounded up
to a finite depth, all three paper-recurrence coordinates are bounded by the
quadratic scalar envelope through that depth. -/
theorem smoothMLPPaperRecurrence_le_finite_quadraticEnvelope
    (H K Kpaper O m c Omlp : ℕ → ℝ) (A B₀ : ℝ) (L : ℕ)
    (hA : 1 ≤ A) (hB₀ : 1 ≤ B₀)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hfactor : ∀ n < L,
      smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤ A) :
    ∀ n ≤ L,
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).1 ≤
        smoothMLPQuadraticEnvelope A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.1 ≤
        smoothMLPQuadraticEnvelope A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.2 ≤
        smoothMLPQuadraticEnvelope A B₀ n := by
  have hnonneg := smoothMLPPaperRecurrence_nonneg H K Kpaper O m c Omlp
    hH hK hKpaper hO hm hc hOmlp
  have hEnv : ∀ n, 1 ≤ smoothMLPQuadraticEnvelope A B₀ n ∧
      B₀ ≤ smoothMLPQuadraticEnvelope A B₀ n := by
    intro n
    induction n with
    | zero => simp [smoothMLPQuadraticEnvelope, hB₀]
    | succ n ih =>
        have hmono : smoothMLPQuadraticEnvelope A B₀ n ≤
            smoothMLPQuadraticEnvelope A B₀ (n + 1) := by
          rw [smoothMLPQuadraticEnvelope]
          have hsq : smoothMLPQuadraticEnvelope A B₀ n ≤
              (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 := by nlinarith [ih.1]
          calc
            _ ≤ (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 := hsq
            _ = 1 * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 := by ring
            _ ≤ A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 :=
              mul_le_mul_of_nonneg_right hA (sq_nonneg _)
        exact ⟨le_trans ih.1 hmono, le_trans ih.2 hmono⟩
  intro n hn
  induction n with
  | zero =>
      simp only [smoothMLPPaperRecurrence_zero, smoothMLPQuadraticEnvelope]
      exact ⟨by linarith, by linarith, by linarith⟩
  | succ n ih =>
      have hnL : n < L := by omega
      have hs := hnonneg n
      have hPrev := ih (by omega)
      have hObound := (hOcap n hnL).trans (hEnv n).2
      have hstep := smoothMLPPaperStep_le_quadratic H K Kpaper O m c Omlp n
        (smoothMLPQuadraticEnvelope A B₀ n)
        (hH n) (hK n) (hKpaper n) (hO n) (hm n) (hc n) (hOmlp n)
        (hEnv n).1 hObound
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)
        ⟨hs.1, hPrev.1, hs.2.1, hPrev.2.1, hs.2.2, hPrev.2.2⟩
      have hcoeff := hfactor n hnL
      have hscale : smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n *
          (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 ≤
        A * (smoothMLPQuadraticEnvelope A B₀ n) ^ 2 :=
        mul_le_mul_of_nonneg_right hcoeff (sq_nonneg _)
      have hnext := smoothMLPPaperRecurrence_succ H K Kpaper O m c Omlp n
      rw [hnext]
      refine ⟨?_, ?_, ?_⟩
      · exact le_trans hstep.1 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelope]))
      · exact le_trans hstep.2.1 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelope]))
      · exact le_trans hstep.2.2 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelope]))

/-- Layerwise quadratic envelope: step `n` uses its own coefficient `A n`.
The recurrence expands as `E (n+1) = A n * E n^2`, so no common
finite-depth coefficient cap is needed. -/
@[expose] def smoothMLPQuadraticEnvelopeLayerwise (A : ℕ → ℝ) (B₀ : ℝ) : ℕ → ℝ
  | 0 => B₀
  | n + 1 => A n * (smoothMLPQuadraticEnvelopeLayerwise A B₀ n) ^ 2

/-- Weighted product accumulating the exact layerwise quadratic factors. -/
@[expose] def smoothMLPQuadraticFactorProduct (A : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | n + 1 => A n * (smoothMLPQuadraticFactorProduct A n) ^ 2

/-- Closed form of the layerwise envelope:
`E_L = (∏ᵢ Aᵢ^(2^(L-1-i))) * B₀^(2^L)`. -/
theorem smoothMLPQuadraticEnvelopeLayerwise_eq_factorProduct
    (A : ℕ → ℝ) (B₀ : ℝ) (L : ℕ) :
    smoothMLPQuadraticEnvelopeLayerwise A B₀ L =
      smoothMLPQuadraticFactorProduct A L * B₀ ^ (2 ^ L) := by
  induction L with
  | zero => simp [smoothMLPQuadraticEnvelopeLayerwise,
      smoothMLPQuadraticFactorProduct]
  | succ L ih =>
      calc
        smoothMLPQuadraticEnvelopeLayerwise A B₀ (L + 1) =
            A L * (smoothMLPQuadraticEnvelopeLayerwise A B₀ L) ^ 2 := rfl
        _ = A L * (smoothMLPQuadraticFactorProduct A L * B₀ ^ (2 ^ L)) ^ 2 := by
          rw [ih]
        _ = (A L * (smoothMLPQuadraticFactorProduct A L) ^ 2) *
            B₀ ^ (2 ^ L * 2) := by
          rw [mul_pow, ← pow_mul]
          ring
        _ = smoothMLPQuadraticFactorProduct A (L + 1) * B₀ ^ (2 ^ (L + 1)) := by
          rw [smoothMLPQuadraticFactorProduct, Nat.pow_succ]

/-- The displayed one-step factor is at least one whenever its coefficient
sequences are nonnegative. -/
theorem smoothMLPPaperStepQuadraticFactor_ge_one
    (H K Kpaper O m c Omlp : ℕ → ℝ) (n : ℕ)
    (hH : 0 ≤ H n) (hK : 0 ≤ K n) (hKpaper : 0 ≤ Kpaper n)
    (hO : 0 ≤ O n) (hm : 0 ≤ m n) (hc : 0 ≤ c n)
    (hOmlp : 0 ≤ Omlp n) :
    1 ≤ smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n := by
  have hd : 0 ≤ H n * Kpaper n := mul_nonneg hH hKpaper
  have hf : 0 ≤ H n * K n := mul_nonneg hH hK
  have he : 0 ≤ H n * K n * O n := mul_nonneg hf hO
  have hg : 0 ≤ c n * Omlp n := mul_nonneg hc hOmlp
  have ht1 : 0 ≤ (1 + m n) * (1 + 2 * (H n * Kpaper n)) := by positivity
  have ht2 : 0 ≤ (1 + m n) *
      (1 + 3 * (H n * Kpaper n) + 26 * (H n * K n * O n)) := by positivity
  have ht3 : 0 ≤ 2 * (c n * Omlp n) * (1 + 2 * (H n * Kpaper n)) := by positivity
  have ht4 : 0 ≤ (1 + m n) *
      (1 + 2 * (H n * Kpaper n) + 40 * (H n * K n)) := by positivity
  have ht5 : 0 ≤ c n * (1 + 2 * (H n * Kpaper n)) ^ 2 := by positivity
  have hsum : 0 ≤ (1 + m n) * (1 + 2 * (H n * Kpaper n)) +
      (1 + m n) * (1 + 3 * (H n * Kpaper n) + 26 * (H n * K n * O n)) +
      2 * (c n * Omlp n) * (1 + 2 * (H n * Kpaper n)) +
      (1 + m n) * (1 + 2 * (H n * Kpaper n) + 40 * (H n * K n)) +
      c n * (1 + 2 * (H n * Kpaper n)) ^ 2 := by linarith
  unfold smoothMLPPaperStepQuadraticFactor
  dsimp
  linarith

/-- Finite-depth recurrence bound with the exact coefficient factor at each
layer. -/
theorem smoothMLPPaperRecurrence_le_finite_layerwise_quadraticEnvelope
    (H K Kpaper O m c Omlp A : ℕ → ℝ) (B₀ : ℝ) (L : ℕ)
    (hB₀ : 1 ≤ B₀)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hA : ∀ n < L, 1 ≤ A n)
    (hfactor : ∀ n < L,
      smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤ A n) :
    ∀ n ≤ L,
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).1 ≤
        smoothMLPQuadraticEnvelopeLayerwise A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.1 ≤
        smoothMLPQuadraticEnvelopeLayerwise A B₀ n ∧
      (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n).2.2 ≤
        smoothMLPQuadraticEnvelopeLayerwise A B₀ n := by
  have hnonneg := smoothMLPPaperRecurrence_nonneg H K Kpaper O m c Omlp
    hH hK hKpaper hO hm hc hOmlp
  have hEnv : ∀ n ≤ L,
      1 ≤ smoothMLPQuadraticEnvelopeLayerwise A B₀ n ∧
      B₀ ≤ smoothMLPQuadraticEnvelopeLayerwise A B₀ n := by
    intro n hn
    induction n with
    | zero => simpa [smoothMLPQuadraticEnvelopeLayerwise] using hB₀
    | succ n ih =>
        have hnL : n < L := by omega
        have hA_n := hA n hnL
        have ihn := ih (by omega)
        have hmono : smoothMLPQuadraticEnvelopeLayerwise A B₀ n ≤
            smoothMLPQuadraticEnvelopeLayerwise A B₀ (n + 1) := by
          rw [smoothMLPQuadraticEnvelopeLayerwise]
          calc
            _ ≤ 1 * (smoothMLPQuadraticEnvelopeLayerwise A B₀ n) ^ 2 := by
              nlinarith [ihn.1]
            _ ≤ A n * (smoothMLPQuadraticEnvelopeLayerwise A B₀ n) ^ 2 :=
              mul_le_mul_of_nonneg_right hA_n (sq_nonneg _)
        exact ⟨le_trans ihn.1 hmono, le_trans ihn.2 hmono⟩
  intro n hn
  induction n with
  | zero =>
      simp only [smoothMLPPaperRecurrence_zero,
        smoothMLPQuadraticEnvelopeLayerwise]
      exact ⟨by linarith, by linarith, by linarith⟩
  | succ n ih =>
      have hnL : n < L := by omega
      have hs := hnonneg n
      have hPrev := ih (by omega)
      have hEnvn := hEnv n (by omega)
      have hObound := (hOcap n hnL).trans hEnvn.2
      have hstep := smoothMLPPaperStep_le_quadratic H K Kpaper O m c Omlp n
        (smoothMLPQuadraticEnvelopeLayerwise A B₀ n)
        (hH n) (hK n) (hKpaper n) (hO n) (hm n) (hc n) (hOmlp n)
        hEnvn.1 hObound
        (smoothMLPPaperRecurrence H K Kpaper O m c Omlp n)
        ⟨hs.1, hPrev.1, hs.2.1, hPrev.2.1, hs.2.2, hPrev.2.2⟩
      have hscale : smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n *
          (smoothMLPQuadraticEnvelopeLayerwise A B₀ n) ^ 2 ≤
        A n * (smoothMLPQuadraticEnvelopeLayerwise A B₀ n) ^ 2 :=
        mul_le_mul_of_nonneg_right (hfactor n hnL) (sq_nonneg _)
      have hnext := smoothMLPPaperRecurrence_succ H K Kpaper O m c Omlp n
      rw [hnext]
      refine ⟨?_, ?_, ?_⟩
      · exact le_trans hstep.1 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelopeLayerwise]))
      · exact le_trans hstep.2.1 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelopeLayerwise]))
      · exact le_trans hstep.2.2 (le_trans hscale (by
          rw [smoothMLPQuadraticEnvelopeLayerwise]))

/-- The layerwise envelope bounds the θ coordinate at depth `L`. -/
theorem smoothMLPPaperRecurrence_theta_finite_layerwise_bound
    (H K Kpaper O m c Omlp A : ℕ → ℝ) (B₀ : ℝ) (L : ℕ)
    (hB₀ : 1 ≤ B₀)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hA : ∀ n < L, 1 ≤ A n)
    (hfactor : ∀ n < L,
      smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤ A n) :
    (smoothMLPPaperRecurrence H K Kpaper O m c Omlp L).2.2 ≤
      smoothMLPQuadraticEnvelopeLayerwise A B₀ L := by
  exact (smoothMLPPaperRecurrence_le_finite_layerwise_quadraticEnvelope
    H K Kpaper O m c Omlp A B₀ L hB₀ hH hK hKpaper hO hm hc hOmlp
    hOcap hA hfactor L (le_rfl)).2.2

/-- Closed-form θ bound using the weighted product of actual layer factors. -/
theorem smoothMLPPaperRecurrence_theta_finite_layerwise_product_bound
    (H K Kpaper O m c Omlp A : ℕ → ℝ) (B₀ : ℝ) (L : ℕ)
    (hB₀ : 1 ≤ B₀)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hA : ∀ n < L, 1 ≤ A n)
    (hfactor : ∀ n < L,
      smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤ A n) :
    (smoothMLPPaperRecurrence H K Kpaper O m c Omlp L).2.2 ≤
      smoothMLPQuadraticFactorProduct A L * B₀ ^ (2 ^ L) := by
  calc
    _ ≤ smoothMLPQuadraticEnvelopeLayerwise A B₀ L :=
      smoothMLPPaperRecurrence_theta_finite_layerwise_bound
        H K Kpaper O m c Omlp A B₀ L hB₀ hH hK hKpaper hO hm hc hOmlp
        hOcap hA hfactor
    _ = smoothMLPQuadraticFactorProduct A L * B₀ ^ (2 ^ L) :=
      smoothMLPQuadraticEnvelopeLayerwise_eq_factorProduct A B₀ L

/-- Closed-form finite-depth θ bound under the finite coefficient caps. -/
theorem smoothMLPPaperRecurrence_theta_finite_quadratic_bound
    (H K Kpaper O m c Omlp : ℕ → ℝ) (A B₀ : ℝ) (L : ℕ)
    (hA : 1 ≤ A) (hB₀ : 1 ≤ B₀)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKpaper : ∀ n, 0 ≤ Kpaper n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hOcap : ∀ n < L, O n ≤ B₀)
    (hfactor : ∀ n < L,
      smoothMLPPaperStepQuadraticFactor H K Kpaper O m c Omlp n ≤ A) :
    (smoothMLPPaperRecurrence H K Kpaper O m c Omlp L).2.2 ≤
      A ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  have h := smoothMLPPaperRecurrence_le_finite_quadraticEnvelope
    H K Kpaper O m c Omlp A B₀ L hA hB₀ hH hK hKpaper hO hm hc hOmlp
    hOcap hfactor L (le_rfl)
  calc
    _ ≤ smoothMLPQuadraticEnvelope A B₀ L := h.2.2
    _ = _ := by
      rw [smoothMLPQuadraticEnvelope_eq_pow]

/-- Uniform finite-depth corollary: if every coefficient sequence is bounded
by one `M≥1` through depth `L`, the explicit factor `168 M^5` suffices. -/
theorem smoothMLPPaperRecurrence_theta_finite_uniform_bound
    (H K Kpaper O m c Omlp : ℕ → ℝ) (M B₀ : ℝ) (L : ℕ)
    (hM : 1 ≤ M) (hB₀ : 1 ≤ B₀)
    (hH0 : ∀ n, 0 ≤ H n) (hK0 : ∀ n, 0 ≤ K n)
    (hKpaper0 : ∀ n, 0 ≤ Kpaper n) (hO0 : ∀ n, 0 ≤ O n)
    (hm0 : ∀ n, 0 ≤ m n) (hc0 : ∀ n, 0 ≤ c n)
    (hOmlp0 : ∀ n, 0 ≤ Omlp n)
    (hH : ∀ n < L, 0 ≤ H n ∧ H n ≤ M)
    (hK : ∀ n < L, 0 ≤ K n ∧ K n ≤ M)
    (hKpaper : ∀ n < L, 0 ≤ Kpaper n ∧ Kpaper n ≤ M)
    (hOcoeff : ∀ n < L, 0 ≤ O n ∧ O n ≤ M)
    (hm : ∀ n < L, 0 ≤ m n ∧ m n ≤ M)
    (hc : ∀ n < L, 0 ≤ c n ∧ c n ≤ M)
    (hOmlp : ∀ n < L, 0 ≤ Omlp n ∧ Omlp n ≤ M)
    (hOcap : ∀ n < L, O n ≤ B₀) :
    (smoothMLPPaperRecurrence H K Kpaper O m c Omlp L).2.2 ≤
      (168 * M ^ 5) ^ (2 ^ L - 1) * B₀ ^ (2 ^ L) := by
  have hM0 : 0 ≤ M := le_trans (by norm_num) hM
  have hM5 : 1 ≤ M ^ 5 := by
    have hM2 : 1 ≤ M ^ 2 := by nlinarith [sq_nonneg (M - 1)]
    have hM4 : 1 ≤ M ^ 4 := by nlinarith [sq_nonneg (M ^ 2 - 1)]
    calc
      1 ≤ M ^ 4 := hM4
      _ = M ^ 4 * 1 := by ring
      _ ≤ M ^ 4 * M := mul_le_mul_of_nonneg_left hM (pow_nonneg hM0 4)
      _ = M ^ 5 := by ring
  have hA : 1 ≤ 168 * M ^ 5 := by nlinarith
  apply smoothMLPPaperRecurrence_theta_finite_quadratic_bound
    H K Kpaper O m c Omlp (168 * M ^ 5) B₀ L hA hB₀
    hH0 hK0 hKpaper0 hO0 hm0 hc0 hOmlp0
  · exact hOcap
  · intro n hn
    have h := smoothMLPPaperStepQuadraticFactor_le_uniform
      H K Kpaper O m c Omlp M n hM (hH n hn) (hK n hn)
      (hKpaper n hn) (hOcoeff n hn) (hm n hn) (hc n hn) (hOmlp n hn)
    have hfactor := h
    dsimp [smoothMLPPaperStepQuadraticFactor] at hfactor
    exact le_trans hfactor (by nlinarith)


@[simp] theorem smoothMLPEnvelopeSequence_zero (a : ℝ)
    (H K K' O m c Omlp : ℕ → ℝ) :
    smoothMLPEnvelopeSequence a H K K' O m c Omlp 0 = (0, 0, 0) := by
  simp [smoothMLPEnvelopeSequence]

theorem smoothMLPEnvelopeSequence_nonneg (a : ℝ)
    (H K K' O m c Omlp : ℕ → ℝ)
    (ha : 0 ≤ a) (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hK' : ∀ n, 0 ≤ K' n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n) :
    ∀ n, 0 ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).1 ∧
      0 ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).2.1 ∧
      0 ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).2.2 := by
  intro n
  induction n with
  | zero => simp [smoothMLPEnvelopeSequence]
  | succ n ih =>
      rcases ih with ⟨hp, hq, hq'⟩
      have hHn := hH n
      have hKn := hK n
      have hK'n := hK' n
      have hOn := hO n
      have hmn := hm n
      have hcn := hc n
      have hOmlpn := hOmlp n
      simp only [smoothMLPEnvelopeSequence, smoothMLPEnvelopeStep]
      constructor
      · positivity
      · constructor <;> positivity

/-- The one-step scalar update is coordinatewise monotone on nonnegative
envelopes. This is the comparison lemma used in the network-depth induction. -/
theorem smoothMLPEnvelopeStep_mono (a : ℝ)
    (H K K' O m c Omlp : ℕ → ℝ) (n : ℕ)
    (s t : ℝ × ℝ × ℝ)
    (ha : 0 ≤ a) (hH : 0 ≤ H n) (hK : 0 ≤ K n)
    (hK' : 0 ≤ K' n) (hO : 0 ≤ O n) (hm : 0 ≤ m n)
    (hc : 0 ≤ c n) (hOmlp : 0 ≤ Omlp n)
    (hs : 0 ≤ s.1 ∧ 0 ≤ s.2.1 ∧ 0 ≤ s.2.2)
    (hst : s.1 ≤ t.1 ∧ s.2.1 ≤ t.2.1 ∧ s.2.2 ≤ t.2.2) :
    (smoothMLPEnvelopeStep a H K K' O m c Omlp n s).1 ≤
        (smoothMLPEnvelopeStep a H K K' O m c Omlp n t).1 ∧
    (smoothMLPEnvelopeStep a H K K' O m c Omlp n s).2.1 ≤
        (smoothMLPEnvelopeStep a H K K' O m c Omlp n t).2.1 ∧
    (smoothMLPEnvelopeStep a H K K' O m c Omlp n s).2.2 ≤
        (smoothMLPEnvelopeStep a H K K' O m c Omlp n t).2.2 := by
  rcases hs with ⟨hsp, hsq, hsq'⟩
  rcases hst with ⟨htp, htq, htq'⟩
  refine ⟨?_, ?_, ?_⟩ <;> simp only [smoothMLPEnvelopeStep] <;> gcongr

/-- Any nonnegative actual envelope triple satisfying the full attention→MLP
one-step inequalities is bounded by `smoothMLPEnvelopeSequence`. -/
theorem smoothMLPEnvelope_propagate
    (a : ℝ) (H K K' O m c Omlp P Q Q' : ℕ → ℝ)
    (ha : 0 ≤ a) (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hK' : ∀ n, 0 ≤ K' n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n)
    (hPnonneg : ∀ n, 0 ≤ P n) (hQnonneg : ∀ n, 0 ≤ Q n)
    (hQ'nonneg : ∀ n, 0 ≤ Q' n)
    (hPzero : P 0 = 0) (hQzero : Q 0 = 0) (hQ'zero : Q' 0 = 0)
    (hstep : ∀ n,
      P (n + 1) ≤
          (smoothMLPEnvelopeStep a H K K' O m c Omlp n
            (P n, Q n, Q' n)).1 ∧
      Q (n + 1) ≤
          (smoothMLPEnvelopeStep a H K K' O m c Omlp n
            (P n, Q n, Q' n)).2.1 ∧
      Q' (n + 1) ≤
          (smoothMLPEnvelopeStep a H K K' O m c Omlp n
            (P n, Q n, Q' n)).2.2) :
    ∀ n,
      P n ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).1 ∧
      Q n ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).2.1 ∧
      Q' n ≤ (smoothMLPEnvelopeSequence a H K K' O m c Omlp n).2.2 := by
  intro n
  induction n with
  | zero => simp [smoothMLPEnvelopeSequence, hPzero, hQzero, hQ'zero]
  | succ n ih =>
      rcases ih with ⟨hPbound, hQbound, hQ'bound⟩
      have hseq := smoothMLPEnvelopeSequence_nonneg a H K K' O m c Omlp
        ha hH hK hK' hO hm hc hOmlp n
      have hmono := smoothMLPEnvelopeStep_mono a H K K' O m c Omlp n
        (P n, Q n, Q' n)
        (smoothMLPEnvelopeSequence a H K K' O m c Omlp n)
        ha (hH n) (hK n) (hK' n) (hO n) (hm n) (hc n) (hOmlp n)
        ⟨hPnonneg n, hQnonneg n, hQ'nonneg n⟩
        ⟨hPbound, hQbound, hQ'bound⟩
      rcases hstep n with ⟨hPstep, hQstep, hQ'step⟩
      refine ⟨?_, ?_, ?_⟩
      · exact le_trans hPstep (by
          simpa [smoothMLPEnvelopeSequence] using hmono.1)
      · exact le_trans hQstep (by
          simpa [smoothMLPEnvelopeSequence] using hmono.2.1)
      · exact le_trans hQ'step (by
          simpa [smoothMLPEnvelopeSequence] using hmono.2.2)

/-- Proposition expressing one explicit scalar-envelope transition at depth
`n`, including the attention part and the subsequent residual MLP part. -/
def causalSmoothMLPNetworkFourPointStepSpec {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (n μ : ℕ) (R β ρ abar : ℝ) : Prop := by
  let P := causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 n
  let Q := causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 n
  let Q' := causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 n
  let O := 2 * ρ
  let PAtt := P + ((layers n).attention.heads.card : ℝ) *
    (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
  let QAtt := Q + ((layers n).attention.heads.card : ℝ) *
    ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
      10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (P + (μ : ℝ) * abar * O) ^ 2)
  let QAtt' := Q' + ((layers n).attention.heads.card : ℝ) *
    (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O))
  let tildeRho := ρ + ((layers n).attention.heads.card : ℝ) * (R * ρ)
  exact
    causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * PAtt ∧
    causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * QAtt +
        (layers n).mlp.curvature * PAtt ^ 2 ∧
    causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * QAtt' +
        (layers n).mlp.curvature * (2 * tildeRho) * PAtt

/-- Prefix equality is preserved through the full causal attention-plus-MLP
network. Attention is causal, and the MLP acts independently at each position. -/
theorem causalSmoothMLPNetworkState_congr_prefix
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (x y : Fin N → E) (j : Fin N)
    (hxy : ∀ k ≤ j, x k = y k) (n : ℕ) :
    ∀ k ≤ j,
      causalSmoothMLPNetworkState layers x n k =
        causalSmoothMLPNetworkState layers y n k := by
  induction n with
  | zero =>
      simpa [causalSmoothMLPNetworkState] using hxy
  | succ n ih =>
      intro k hkj
      rw [causalSmoothMLPNetworkState_succ, causalSmoothMLPNetworkState_succ]
      change mlpResidualState (layers n).mlp
        (causalMaskedLayerMap (layers n).attention
          (causalSmoothMLPNetworkState layers x n)) k =
        mlpResidualState (layers n).mlp
          (causalMaskedLayerMap (layers n).attention
            (causalSmoothMLPNetworkState layers y n)) k
      apply mlpResidualState_eq_of_eq
      exact causalMaskedLayerMap_congr_prefix (layers n).attention k
        (causalSmoothMLPNetworkState layers x n)
        (causalSmoothMLPNetworkState layers y n)
        (fun m hmk => ih m (le_trans hmk hkj))

/-- Early-prefix agreement needed by the causal four-point step survives at
every depth of an attention-plus-MLP network. -/
theorem causalSmoothMLPNetworkState_fourPoint_early_agreement
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (x00 x10 x01 x11 : Fin N → E)
    (hInitial : ∀ k : Fin N, (k.val : ℝ) + 1 < (N : ℝ) / 2 →
      x10 k = x00 k ∧ x01 k = x00 k ∧ x11 k = x00 k)
    (n : ℕ) :
    ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j,
        causalSmoothMLPNetworkState layers x10 n k =
          causalSmoothMLPNetworkState layers x00 n k) ∧
      (∀ k ≤ j,
        causalSmoothMLPNetworkState layers x01 n k =
          causalSmoothMLPNetworkState layers x00 n k) ∧
      (∀ k ≤ j,
        causalSmoothMLPNetworkState layers x11 n k =
          causalSmoothMLPNetworkState layers x00 n k) := by
  intro j hj
  have hInitialPrefix : ∀ m ≤ j,
      x10 m = x00 m ∧ x01 m = x00 m ∧ x11 m = x00 m := by
    intro m hm
    have hmNat : m.val ≤ j.val := by omega
    have hmReal : (m.val : ℝ) + 1 ≤ (j.val : ℝ) + 1 := by
      exact_mod_cast Nat.succ_le_succ hmNat
    exact hInitial m (lt_of_le_of_lt hmReal hj)
  refine ⟨?_, ?_, ?_⟩
  · intro k hkj
    exact causalSmoothMLPNetworkState_congr_prefix layers x10 x00 j
      (fun m hm => (hInitialPrefix m hm).1) n k hkj
  · intro k hkj
    exact causalSmoothMLPNetworkState_congr_prefix layers x01 x00 j
      (fun m hm => (hInitialPrefix m hm).2.1) n k hkj
  · intro k hkj
    exact causalSmoothMLPNetworkState_congr_prefix layers x11 x00 j
      (fun m hm => (hInitialPrefix m hm).2.2) n k hkj

/-- The derivative bound and `f(0)=0` imply the local Lipschitz estimate
`‖f(x)‖ ≤ M‖x‖` on the declared ball. -/
theorem SmoothResidualMLP.map_norm_le {M : SmoothResidualMLP E} {x : E}
    (hx : ‖x‖ ≤ M.radius) : ‖M.f x‖ ≤ M.lipschitz * ‖x‖ := by
  have hxmem : x ∈ Metric.closedBall (0 : E) M.radius := by
    simpa [Metric.mem_closedBall, dist_eq_norm] using hx
  have h0mem : (0 : E) ∈ Metric.closedBall (0 : E) M.radius := by
    simp [Metric.mem_closedBall, M.radius_nonneg]
  have hmv := (convex_closedBall (0 : E) M.radius).norm_image_sub_le_of_norm_fderiv_le
    (f := M.f) (C := M.lipschitz) (s := Metric.closedBall 0 M.radius)
    (fun y hy => (M.smoothAt y (by
      simpa [Metric.mem_closedBall, dist_eq_norm] using hy)).differentiableAt (by norm_num))
    (fun y hy => M.deriv_bound y (by
      simpa [Metric.mem_closedBall, dist_eq_norm] using hy))
    h0mem hxmem
  simpa [M.map_zero, dist_eq_norm] using hmv

/-- The pointwise radius after an attention-plus-MLP layer. The MLP's local
regularity radius must contain the attention output radius, matching the
order of operations in the paper. -/
theorem causalSmoothMLPLayerMap_norm_le
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalSmoothMLPLayer E N κ) (x : Fin N → E)
    (R ρ : ℝ) (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hV : ∀ h ∈ L.attention.heads, ‖L.attention.values h‖ ≤ R)
    (hx : ∀ k, ‖x k‖ ≤ ρ)
    (hRadius : ρ + (L.attention.heads.card : ℝ) * (R * ρ) ≤
      L.mlp.radius) (j : Fin N) :
    ‖causalSmoothMLPLayerMap L x j‖ ≤
      (1 + L.mlp.lipschitz) *
        (ρ + (L.attention.heads.card : ℝ) * (R * ρ)) := by
  have hAtt := causalMaskedLayerMap_norm_le L.attention x R ρ hR hρ hV hx j
  have hAttRadius : ‖causalMaskedLayerMap L.attention x j‖ ≤ L.mlp.radius := by
    exact le_trans hAtt hRadius
  have hMLP := L.mlp.map_norm_le hAttRadius
  rw [causalSmoothMLPLayerMap, mlpResidualState_apply]
  calc
    ‖causalMaskedLayerMap L.attention x j +
        L.mlp.f (causalMaskedLayerMap L.attention x j)‖ ≤
      ‖causalMaskedLayerMap L.attention x j‖ +
        ‖L.mlp.f (causalMaskedLayerMap L.attention x j)‖ := norm_add_le _ _
    _ ≤ (1 + L.mlp.lipschitz) *
        ‖causalMaskedLayerMap L.attention x j‖ := by
      nlinarith [hMLP, L.mlp.lipschitz_nonneg,
        norm_nonneg (causalMaskedLayerMap L.attention x j)]
    _ ≤ (1 + L.mlp.lipschitz) *
        (ρ + (L.attention.heads.card : ℝ) * (R * ρ)) := by
      exact mul_le_mul_of_nonneg_left hAtt
        (by linarith [L.mlp.lipschitz_nonneg])

/-- Radius propagation for a stack of attention-plus-MLP layers. The sequence
`ρ` follows the paper's order: attention first, then the residual MLP. -/
theorem causalSmoothMLPNetworkState_radius_le
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (R ρ : ℕ → ℝ) (x : Fin N → E)
    (hx : ∀ j, ‖x j‖ ≤ ρ 0)
    (hR : ∀ n, 0 ≤ R n)
    (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.values h‖ ≤ R n)
    (hMLPradius : ∀ n, ρ n +
      ((layers n).attention.heads.card : ℝ) * (R n * ρ n) ≤
        (layers n).mlp.radius)
    (hρstep : ∀ n, ρ (n + 1) =
      (1 + (layers n).mlp.lipschitz) *
        (ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n))) :
    ∀ n j, ‖causalSmoothMLPNetworkState layers x n j‖ ≤ ρ n := by
  intro n
  induction n with
  | zero =>
      intro j
      simpa using hx j
  | succ n ih =>
      intro j
      rw [causalSmoothMLPNetworkState_succ]
      rw [hρstep n]
      exact causalSmoothMLPLayerMap_norm_le (layers n)
        (causalSmoothMLPNetworkState layers x n) (R n) (ρ n)
        (hR n) (hρ n) (hV n) ih (hMLPradius n) j

/-- The derivative bound gives the corresponding two-point Lipschitz estimate
on the local regularity ball. -/
theorem SmoothResidualMLP.map_lipschitz {M : SmoothResidualMLP E} {x y : E}
    (hx : ‖x‖ ≤ M.radius) (hy : ‖y‖ ≤ M.radius) :
    ‖M.f x - M.f y‖ ≤ M.lipschitz * ‖x - y‖ := by
  have hxmem : x ∈ Metric.closedBall (0 : E) M.radius := by
    simpa [Metric.mem_closedBall, dist_eq_norm] using hx
  have hymem : y ∈ Metric.closedBall (0 : E) M.radius := by
    simpa [Metric.mem_closedBall, dist_eq_norm] using hy
  have hmv := (convex_closedBall (0 : E) M.radius).norm_image_sub_le_of_norm_fderiv_le
    (f := M.f) (C := M.lipschitz) (s := Metric.closedBall 0 M.radius)
    (fun z hz => (M.smoothAt z (by
      simpa [Metric.mem_closedBall, dist_eq_norm] using hz)).differentiableAt (by norm_num))
    (fun z hz => M.deriv_bound z (by
      simpa [Metric.mem_closedBall, dist_eq_norm] using hz))
    hxmem hymem
  calc
    ‖M.f x - M.f y‖ = ‖M.f y - M.f x‖ := by
      rw [show M.f x - M.f y = -(M.f y - M.f x) by abel, norm_neg]
    _ ≤ M.lipschitz * ‖y - x‖ := hmv
    _ = M.lipschitz * ‖x - y‖ := by rw [norm_sub_rev]

/-- The pointwise residual map is `(1+M)`-Lipschitz on the same ball. -/
theorem SmoothResidualMLP.residual_difference_le {M : SmoothResidualMLP E}
    {x y : E} (hx : ‖x‖ ≤ M.radius) (hy : ‖y‖ ≤ M.radius) :
    ‖(x + M.f x) - (y + M.f y)‖ ≤ (1 + M.lipschitz) * ‖x - y‖ := by
  have hf := M.map_lipschitz hx hy
  calc
    ‖(x + M.f x) - (y + M.f y)‖ ≤ ‖x - y‖ + ‖M.f x - M.f y‖ := by
      rw [show (x + M.f x) - (y + M.f y) = (x - y) + (M.f x - M.f y) by abel]
      exact norm_add_le _ _
    _ ≤ (1 + M.lipschitz) * ‖x - y‖ := by nlinarith [norm_nonneg (x - y)]

/-- Convex combinations of two states in the radius ball remain in the ball. -/
theorem mlp_norm_convex_mix_le {x y : E} {u radius : ℝ}
    (hu : u ∈ Set.Icc (0 : ℝ) 1) (hx : ‖x‖ ≤ radius) (hy : ‖y‖ ≤ radius) :
    ‖(1 - u) • x + u • y‖ ≤ radius := by
  have hu0 : 0 ≤ u := hu.1
  have hu1 : u ≤ 1 := hu.2
  have h1u : 0 ≤ 1 - u := by linarith
  calc
    ‖(1 - u) • x + u • y‖ ≤ ‖(1 - u) • x‖ + ‖u • y‖ := norm_add_le _ _
    _ = (1 - u) * ‖x‖ + u * ‖y‖ := by
      simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg h1u,
        abs_of_nonneg hu0]
    _ ≤ (1 - u) * radius + u * radius :=
      add_le_add (mul_le_mul_of_nonneg_left hx h1u)
        (mul_le_mul_of_nonneg_left hy hu0)
    _ = radius := by ring

/-- The full four-point interpolation surface stays in a norm ball whenever
its four corners do. -/
theorem mlp_fourPoint_surface_radius_bound {x00 x10 x01 x11 : E}
    {u t radius : ℝ} (hu : u ∈ Set.Icc (0 : ℝ) 1)
    (ht : t ∈ Set.Icc (0 : ℝ) 1)
    (h00 : ‖x00‖ ≤ radius) (h10 : ‖x10‖ ≤ radius)
    (h01 : ‖x01‖ ≤ radius) (h11 : ‖x11‖ ≤ radius) :
    ‖FourPoint.fourPointW x00 x10 x01 x11 u t‖ ≤ radius := by
  apply mlp_norm_convex_mix_le ht
  · exact mlp_norm_convex_mix_le hu h00 h10
  · exact mlp_norm_convex_mix_le hu h01 h11

/-- Radius growth for one positional residual MLP step, with exactly the
`(1+M) r` factor used in the paper. -/
theorem SmoothResidualMLP.residual_norm_le {M : SmoothResidualMLP E} {x : E}
    (hx : ‖x‖ ≤ M.radius) : ‖x + M.f x‖ ≤ (1 + M.lipschitz) * M.radius := by
  calc
    ‖x + M.f x‖ ≤ ‖x‖ + ‖M.f x‖ := norm_add_le _ _
    _ ≤ ‖x‖ + M.lipschitz * ‖x‖ := add_le_add_right (M.map_norm_le hx) _
    _ ≤ (1 + M.lipschitz) * M.radius := by
      have hprod : M.lipschitz * ‖x‖ ≤ M.lipschitz * M.radius :=
        mul_le_mul_of_nonneg_left hx M.lipschitz_nonneg
      nlinarith [norm_nonneg x, M.lipschitz_nonneg, M.radius_nonneg, hprod]

/-- The pointwise residual map inherits local `C²` regularity from its MLP
component. -/
theorem SmoothResidualMLP.residual_contDiffAt {M : SmoothResidualMLP E} {x : E}
    (hx : ‖x‖ ≤ M.radius) :
    ContDiffAt ℝ 2 (fun y : E => y + M.f y) x := by
  exact contDiffAt_id.add (M.smoothAt x hx)

/-- Apply the paper's exact four-point identity to the positional residual MLP
map. The later envelope estimate will bound its first and second integral
terms using `lipschitz` and `curvature`. -/
theorem SmoothResidualMLP.residual_fourPoint_identity
    [CompleteSpace E] (M : SmoothResidualMLP E)
    (x00 x10 x01 x11 : E)
    (hSurface : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖FourPoint.fourPointW x00 x10 x01 x11 u t‖ ≤ M.radius) :
    FourPoint.mixedDiff (fun y : E => y + M.f y) x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ (fun y : E => y + M.f y)
          (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11)) +
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (fun y : E => y + M.f y) z)
            (FourPoint.fourPointA x00 x10))
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11)) := by
  apply FourPoint.fourPoint_identity_paper_notation
  intro u hu t ht
  exact M.residual_contDiffAt (hSurface u hu t ht)

/-- Quantitative smooth-MLP step (equation (4′)): the residual map contributes
`(1+M)‖r‖` from its first derivative and `M'‖A‖ max(‖B‖,‖B'‖)` from
curvature. The interpolation surface is required to remain in the local
regularity ball. -/
theorem SmoothResidualMLP.residual_mixedDiff_bound
    [CompleteSpace E] (M : SmoothResidualMLP E)
    (x00 x10 x01 x11 : E)
    (hSurface : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖FourPoint.fourPointW x00 x10 x01 x11 u t‖ ≤ M.radius) :
    ‖FourPoint.mixedDiff (fun y : E => y + M.f y) x00 x10 x01 x11‖ ≤
      (1 + M.lipschitz) * ‖FourPoint.fourPointR x00 x10 x01 x11‖ +
        M.curvature * ‖FourPoint.fourPointA x00 x10‖ *
          max ‖FourPoint.fourPointB x00 x01‖ ‖FourPoint.fourPointB' x10 x11‖ := by
  let A := FourPoint.fourPointA x00 x10
  let B := FourPoint.fourPointB x00 x01
  let B' := FourPoint.fourPointB' x10 x11
  let r := FourPoint.fourPointR x00 x10 x01 x11
  let Y := fun u => FourPoint.fourPointY x01 x11 u
  let W := fun u t => FourPoint.fourPointW x00 x10 x01 x11 u t
  let C : ℝ → E := fun u => (1 - u) • B + u • B'
  have hY (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) : ‖Y u‖ ≤ M.radius := by
    have h := hSurface u hu 1 (by norm_num)
    simpa [Y, W, FourPoint.fourPointW, FourPoint.betweenPaths,
      FourPoint.upperPath, FourPoint.fourPointY, FourPoint.fourPointZ] using h
  have hD (x : E) (hx : ‖x‖ ≤ M.radius) :
      fderiv ℝ (fun y : E => y + M.f y) x =
        ContinuousLinearMap.id ℝ E + fderiv ℝ M.f x := by
    change fderiv ℝ ((id : E → E) + M.f) x = _
    rw [fderiv_add (differentiableAt_id) ((M.smoothAt x hx).differentiableAt (by norm_num))]
    simp [fderiv_id]
  have hDnorm (x : E) (hx : ‖x‖ ≤ M.radius) :
      ‖fderiv ℝ (fun y : E => y + M.f y) x‖ ≤ 1 + M.lipschitz := by
    rw [hD x hx]
    calc
      ‖ContinuousLinearMap.id ℝ E + fderiv ℝ M.f x‖ ≤
          ‖ContinuousLinearMap.id ℝ E‖ + ‖fderiv ℝ M.f x‖ := norm_add_le _ _
      _ ≤ 1 + M.lipschitz := by
        have hid : ‖ContinuousLinearMap.id ℝ E‖ ≤ 1 :=
          ContinuousLinearMap.opNorm_le_bound _ (by norm_num) (by intro y; simp)
        exact add_le_add hid (M.deriv_bound x hx)
  have hFirstPoint (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      ‖fderiv ℝ (fun y : E => y + M.f y) (Y u) r‖ ≤
        (1 + M.lipschitz) * ‖r‖ := by
    calc
      _ ≤ ‖fderiv ℝ (fun y : E => y + M.f y) (Y u)‖ * ‖r‖ :=
        ContinuousLinearMap.le_opNorm _ _
      _ ≤ (1 + M.lipschitz) * ‖r‖ :=
        mul_le_mul_of_nonneg_right (hDnorm (Y u) (hY u hu)) (norm_nonneg _)
  have hFirstInt :
      ‖∫ u in (0 : ℝ)..1,
        fderiv ℝ (fun y : E => y + M.f y) (Y u) r‖ ≤
          (1 + M.lipschitz) * ‖r‖ := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := (1 + M.lipschitz) * ‖r‖)
      (f := fun u => fderiv ℝ (fun y : E => y + M.f y) (Y u) r) (by
        intro u hu
        have huIcc : u ∈ Set.Icc (0 : ℝ) 1 := by
          have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 := by
            simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
          exact Set.Ioc_subset_Icc_self huIoc
        exact hFirstPoint u huIcc)
    simpa using h
  have hC (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      ‖C u‖ ≤ max ‖B‖ ‖B'‖ := by
    have hu0 : 0 ≤ u := hu.1
    have hu1 : u ≤ 1 := hu.2
    have h1u : 0 ≤ 1 - u := by linarith
    calc
      ‖C u‖ ≤ ‖(1 - u) • B‖ + ‖u • B'‖ := norm_add_le _ _
      _ = (1 - u) * ‖B‖ + u * ‖B'‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg h1u]
        simp [abs_of_nonneg hu0]
      _ ≤ max ‖B‖ ‖B'‖ := by
        have hB : ‖B‖ ≤ max ‖B‖ ‖B'‖ := le_max_left _ _
        have hB' : ‖B'‖ ≤ max ‖B‖ ‖B'‖ := le_max_right _ _
        nlinarith
  have hSecondPoint (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1)
      (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      ‖fderiv ℝ (fun z =>
        (fderiv ℝ (fun y : E => y + M.f y) z) A)
        (W u t) (C u)‖ ≤ M.curvature * ‖A‖ * max ‖B‖ ‖B'‖ := by
    calc
      _ ≤ M.curvature * ‖A‖ * ‖C u‖ :=
        M.second_deriv_action_bound (W u t) (hSurface u hu t ht) A (C u)
      _ ≤ M.curvature * ‖A‖ * max ‖B‖ ‖B'‖ := by
        exact mul_le_mul_of_nonneg_left (hC u hu)
          (mul_nonneg M.curvature_nonneg (norm_nonneg A))
  have hInnerBound (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      ‖∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (fun y : E => y + M.f y) z) A)
          (W u t) (C u)‖ ≤ M.curvature * ‖A‖ * max ‖B‖ ‖B'‖ := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1)
      (C := M.curvature * ‖A‖ * max ‖B‖ ‖B'‖)
      (f := fun t => fderiv ℝ (fun z =>
        (fderiv ℝ (fun y : E => y + M.f y) z) A) (W u t) (C u)) (by
        intro t ht
        have htIcc : t ∈ Set.Icc (0 : ℝ) 1 := by
          have htIoc : t ∈ Set.Ioc (0 : ℝ) 1 := by
            simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using ht
          exact Set.Ioc_subset_Icc_self htIoc
        exact hSecondPoint u t hu htIcc)
    simpa using h
  have hSecondInt :
      ‖∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (fun y : E => y + M.f y) z) A)
          (W u t) (C u)‖ ≤ M.curvature * ‖A‖ * max ‖B‖ ‖B'‖ := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1)
      (C := M.curvature * ‖A‖ * max ‖B‖ ‖B'‖)
      (f := fun u => ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (fun y : E => y + M.f y) z) A)
          (W u t) (C u)) (by
        intro u hu
        have huIcc : u ∈ Set.Icc (0 : ℝ) 1 := by
          have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 := by
            simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
          exact Set.Ioc_subset_Icc_self huIoc
        exact hInnerBound u huIcc)
    simpa using h
  have hid := M.residual_fourPoint_identity x00 x10 x01 x11 hSurface
  rw [hid]
  calc
    ‖(∫ u in (0 : ℝ)..1,
        fderiv ℝ (fun y : E => y + M.f y) (Y u) r) +
      ∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          (fderiv ℝ (fun y : E => y + M.f y) z) A)
          (W u t) (C u)‖ ≤
        (1 + M.lipschitz) * ‖r‖ + M.curvature * ‖A‖ * max ‖B‖ ‖B'‖ :=
          (norm_add_le _ _).trans (add_le_add hFirstInt hSecondInt)
    _ = (1 + M.lipschitz) * ‖FourPoint.fourPointR x00 x10 x01 x11‖ +
        M.curvature * ‖FourPoint.fourPointA x00 x10‖ *
          max ‖FourPoint.fourPointB x00 x01‖ ‖FourPoint.fourPointB' x10 x11‖ := rfl


/-- One positional MLP step updates the three scalar four-point envelopes.
The input envelopes are the actual finite maxima defined for the four corners;
`O = 2ρ` bounds all first-difference directions on the changed groups. -/
theorem SmoothResidualMLP.causalFourPoint_envelope_step
    [CompleteSpace E] {N : ℕ} (M : SmoothResidualMLP E)
    (S T : Finset (Fin N)) (hST : Disjoint S T)
    (x00 x10 x01 x11 : Fin N → E) (P Q Q' : ℝ)
    (r : ℝ) (hr : 0 ≤ r)
    (h00 : ∀ j, ‖x00 j‖ ≤ M.radius) (h10 : ∀ j, ‖x10 j‖ ≤ M.radius)
    (h01 : ∀ j, ‖x01 j‖ ≤ M.radius) (h11 : ∀ j, ‖x11 j‖ ≤ M.radius)
    (h00r : ∀ j, ‖x00 j‖ ≤ r) (h10r : ∀ j, ‖x10 j‖ ≤ r)
    (h01r : ∀ j, ‖x01 j‖ ≤ r) (h11r : ∀ j, ‖x11 j‖ ≤ r)
    (hP : P = causalFourPointP S T x00 x10 x01 x11)
    (hQ : Q = causalFourPointQ S T x00 x10 x01 x11)
    (hQ' : Q' = causalFourPointQ' S T x00 x10 x01 x11) :
    causalFourPointP S T
        (mlpResidualState M x00) (mlpResidualState M x10)
        (mlpResidualState M x01) (mlpResidualState M x11) ≤
      (1 + M.lipschitz) * P ∧
    causalFourPointQ S T
        (mlpResidualState M x00) (mlpResidualState M x10)
        (mlpResidualState M x01) (mlpResidualState M x11) ≤
      (1 + M.lipschitz) * Q + M.curvature * P ^ 2 ∧
    causalFourPointQ' S T
        (mlpResidualState M x00) (mlpResidualState M x10)
        (mlpResidualState M x01) (mlpResidualState M x11) ≤
      (1 + M.lipschitz) * Q' + M.curvature * (2 * r) * P := by
  classical
  let Pnext := (1 + M.lipschitz) * P
  let Qnext := (1 + M.lipschitz) * Q + M.curvature * P ^ 2
  let Q'next := (1 + M.lipschitz) * Q' + M.curvature * (2 * r) * P
  have hsc := causalFourPointScalars_nonneg S T x00 x10 x01 x11
  rcases hsc with ⟨hPnonneg, hQnonneg, hQ'nonneg⟩
  have hPval_nonneg : 0 ≤ P := by rw [hP]; exact hPnonneg
  have hQval_nonneg : 0 ≤ Q := by rw [hQ]; exact hQnonneg
  have hQ'val_nonneg : 0 ≤ Q' := by rw [hQ']; exact hQ'nonneg
  have hPnext : 0 ≤ Pnext := by
    dsimp [Pnext]
    exact mul_nonneg (by linarith [M.lipschitz_nonneg]) hPval_nonneg
  have hQnext : 0 ≤ Qnext := by
    dsimp [Qnext]
    exact add_nonneg
      (mul_nonneg (by linarith [M.lipschitz_nonneg]) hQval_nonneg)
      (mul_nonneg M.curvature_nonneg (sq_nonneg P))
  have hQ'next : 0 ≤ Q'next := by
    dsimp [Q'next]
    exact add_nonneg
      (mul_nonneg (by linarith [M.lipschitz_nonneg]) hQ'val_nonneg)
      (mul_nonneg
        (mul_nonneg M.curvature_nonneg (mul_nonneg (by norm_num) hr))
        hPval_nonneg)
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  rcases hpos with ⟨hAout, hA'out, hBout, hB'out, hRout, hRgroup⟩
  have hdirs := causalFourPoint_directions_le_two_radius r
    x00 x10 x01 x11 h00r h10r h01r h11r
  rcases hdirs with ⟨hAall, hA'all, hBall, hB'all⟩
  have hPstep₁ : ∀ j ∉ S,
      ‖FourPoint.fourPointA (mlpResidualState M x00)
        (mlpResidualState M x10) j‖ ≤ Pnext := by
    intro j hj
    calc
      _ = ‖(x10 j + M.f (x10 j)) - (x00 j + M.f (x00 j))‖ := by
        simp [FourPoint.fourPointA, mlpResidualState]
      _ ≤ (1 + M.lipschitz) * ‖x10 j - x00 j‖ :=
        M.residual_difference_le (h10 j) (h00 j)
      _ ≤ Pnext := by
        calc
          _ ≤ (1 + M.lipschitz) * causalFourPointP S T x00 x10 x01 x11 :=
            mul_le_mul_of_nonneg_left (hAout j hj)
              (by linarith [M.lipschitz_nonneg])
          _ = Pnext := by simp [Pnext, hP]
  have hPstep₂ : ∀ j ∉ S,
      ‖FourPoint.fourPointA (mlpResidualState M x01)
        (mlpResidualState M x11) j‖ ≤ Pnext := by
    intro j hj
    calc
      _ = ‖(x11 j + M.f (x11 j)) - (x01 j + M.f (x01 j))‖ := by
        simp [FourPoint.fourPointA, mlpResidualState]
      _ ≤ (1 + M.lipschitz) * ‖x11 j - x01 j‖ :=
        M.residual_difference_le (h11 j) (h01 j)
      _ ≤ Pnext := by
        calc
          _ ≤ (1 + M.lipschitz) * causalFourPointP S T x00 x10 x01 x11 :=
            mul_le_mul_of_nonneg_left (hA'out j hj)
              (by linarith [M.lipschitz_nonneg])
          _ = Pnext := by simp [Pnext, hP]
  have hPstep₃ : ∀ j ∉ T,
      ‖FourPoint.fourPointB (mlpResidualState M x00)
        (mlpResidualState M x01) j‖ ≤ Pnext := by
    intro j hj
    calc
      _ = ‖(x01 j + M.f (x01 j)) - (x00 j + M.f (x00 j))‖ := by
        simp [FourPoint.fourPointB, mlpResidualState]
      _ ≤ (1 + M.lipschitz) * ‖x01 j - x00 j‖ :=
        M.residual_difference_le (h01 j) (h00 j)
      _ ≤ Pnext := by
        calc
          _ ≤ (1 + M.lipschitz) * causalFourPointP S T x00 x10 x01 x11 :=
            mul_le_mul_of_nonneg_left (hBout j hj)
              (by linarith [M.lipschitz_nonneg])
          _ = Pnext := by simp [Pnext, hP]
  have hPstep₄ : ∀ j ∉ T,
      ‖FourPoint.fourPointB' (mlpResidualState M x10)
        (mlpResidualState M x11) j‖ ≤ Pnext := by
    intro j hj
    calc
      _ = ‖(x11 j + M.f (x11 j)) - (x10 j + M.f (x10 j))‖ := by
        simp [FourPoint.fourPointB', mlpResidualState]
      _ ≤ (1 + M.lipschitz) * ‖x11 j - x10 j‖ :=
        M.residual_difference_le (h11 j) (h10 j)
      _ ≤ Pnext := by
        calc
          _ ≤ (1 + M.lipschitz) * causalFourPointP S T x00 x10 x01 x11 :=
            mul_le_mul_of_nonneg_left (hB'out j hj)
              (by linarith [M.lipschitz_nonneg])
          _ = Pnext := by simp [Pnext, hP]
  have hPbound : causalFourPointP S T
      (mlpResidualState M x00) (mlpResidualState M x10)
      (mlpResidualState M x01) (mlpResidualState M x11) ≤ Pnext := by
    unfold causalFourPointP
    apply max_le
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext hPstep₁
      · exact causalPositionEnvelope_le _ _ Pnext hPnext hPstep₂
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext hPstep₃
      · exact causalPositionEnvelope_le _ _ Pnext hPnext hPstep₄
  have hQpoint : ∀ j ∉ S ∪ T,
      ‖FourPoint.fourPointR (mlpResidualState M x00)
        (mlpResidualState M x10) (mlpResidualState M x01)
        (mlpResidualState M x11) j‖ ≤ Qnext := by
    intro j hj
    have hSurface : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
        ‖FourPoint.fourPointW (x00 j) (x10 j) (x01 j) (x11 j) u t‖ ≤ M.radius := by
      intro u hu t ht
      exact mlp_fourPoint_surface_radius_bound hu ht
        (h00 j) (h10 j) (h01 j) (h11 j)
    have hmixed := M.residual_mixedDiff_bound
      (x00 j) (x10 j) (x01 j) (x11 j) hSurface
    have hEq : FourPoint.fourPointR (mlpResidualState M x00)
        (mlpResidualState M x10) (mlpResidualState M x01)
        (mlpResidualState M x11) j =
        FourPoint.mixedDiff (fun z : E => z + M.f z)
          (x00 j) (x10 j) (x01 j) (x11 j) := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement, mlpResidualState]
      abel
    rw [hEq]
    have hR : ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤ Q := by
      rw [hQ]
      exact hRout j hj
    have hjS : j ∉ S := by intro hs; exact hj (Finset.mem_union_left T hs)
    have hjT : j ∉ T := by intro ht; exact hj (Finset.mem_union_right S ht)
    have hA : ‖FourPoint.fourPointA x00 x10 j‖ ≤ P := (hAout j hjS).trans_eq hP.symm
    have hB : ‖FourPoint.fourPointB x00 x01 j‖ ≤ P := (hBout j hjT).trans_eq hP.symm
    have hB' : ‖FourPoint.fourPointB' x10 x11 j‖ ≤ P := (hB'out j hjT).trans_eq hP.symm
    have hmax : max ‖FourPoint.fourPointB x00 x01 j‖
        ‖FourPoint.fourPointB' x10 x11 j‖ ≤ P := max_le hB hB'
    calc
      _ ≤ (1 + M.lipschitz) * ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ +
          M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ *
            max ‖FourPoint.fourPointB x00 x01 j‖
              ‖FourPoint.fourPointB' x10 x11 j‖ := hmixed
      _ ≤ Qnext := by
        dsimp [Qnext]
        have hcurA : M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ ≤
            M.curvature * P := mul_le_mul_of_nonneg_left hA M.curvature_nonneg
        have hmaxnonneg : 0 ≤ max ‖FourPoint.fourPointB x00 x01 j‖
            ‖FourPoint.fourPointB' x10 x11 j‖ :=
          le_trans (norm_nonneg _) (le_max_left _ _)
        have hsecond := mul_le_mul hcurA hmax hmaxnonneg
          (mul_nonneg M.curvature_nonneg hPval_nonneg)
        have hsecond' : M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ *
            max ‖FourPoint.fourPointB x00 x01 j‖
              ‖FourPoint.fourPointB' x10 x11 j‖ ≤ M.curvature * P ^ 2 := by
          calc
            _ ≤ M.curvature * P * P := hsecond
            _ = M.curvature * P ^ 2 := by ring
        have hfirst : (1 + M.lipschitz) *
            ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤
            (1 + M.lipschitz) * Q :=
          mul_le_mul_of_nonneg_left hR (by linarith [M.lipschitz_nonneg])
        exact add_le_add hfirst hsecond'
  have hQpoint' : ∀ j ∈ S ∪ T,
      ‖FourPoint.fourPointR (mlpResidualState M x00)
        (mlpResidualState M x10) (mlpResidualState M x01)
        (mlpResidualState M x11) j‖ ≤ Q'next := by
    intro j hj
    have hSurface : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
        ‖FourPoint.fourPointW (x00 j) (x10 j) (x01 j) (x11 j) u t‖ ≤ M.radius := by
      intro u hu t ht
      exact mlp_fourPoint_surface_radius_bound hu ht
        (h00 j) (h10 j) (h01 j) (h11 j)
    have hmixed := M.residual_mixedDiff_bound
      (x00 j) (x10 j) (x01 j) (x11 j) hSurface
    have hEq : FourPoint.fourPointR (mlpResidualState M x00)
        (mlpResidualState M x10) (mlpResidualState M x01)
        (mlpResidualState M x11) j =
        FourPoint.mixedDiff (fun z : E => z + M.f z)
          (x00 j) (x10 j) (x01 j) (x11 j) := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement, mlpResidualState]
      abel
    rw [hEq]
    have hR : ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤ Q' := by
      rw [hQ']
      exact hRgroup j hj
    have hA : ‖FourPoint.fourPointA x00 x10 j‖ ≤ 2 * r := hAall j
    by_cases hjS : j ∈ S
    · have hjT : j ∉ T := (Finset.disjoint_left.mp hST) hjS
      have hB : ‖FourPoint.fourPointB x00 x01 j‖ ≤ P := by
        rw [hP]
        exact hBout j hjT
      have hB' : ‖FourPoint.fourPointB' x10 x11 j‖ ≤ P := by
        rw [hP]
        exact hB'out j hjT
      have hmax : max ‖FourPoint.fourPointB x00 x01 j‖
          ‖FourPoint.fourPointB' x10 x11 j‖ ≤ P := max_le hB hB'
      calc
        _ ≤ (1 + M.lipschitz) * ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ +
            M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ *
              max ‖FourPoint.fourPointB x00 x01 j‖
                ‖FourPoint.fourPointB' x10 x11 j‖ := hmixed
        _ ≤ Q'next := by
          dsimp [Q'next]
          have hfirst : (1 + M.lipschitz) *
              ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤
              (1 + M.lipschitz) * Q' :=
            mul_le_mul_of_nonneg_left hR (by linarith [M.lipschitz_nonneg])
          have hcoeff : M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ ≤
              M.curvature * (2 * r) :=
            mul_le_mul_of_nonneg_left hA M.curvature_nonneg
          have hmaxnonneg : 0 ≤ max ‖FourPoint.fourPointB x00 x01 j‖
              ‖FourPoint.fourPointB' x10 x11 j‖ :=
            le_trans (norm_nonneg _) (le_max_left _ _)
          have hcoeff_nonneg : 0 ≤ M.curvature * (2 * r) :=
            mul_nonneg M.curvature_nonneg
              (mul_nonneg (by norm_num) hr)
          have hcross := mul_le_mul hcoeff hmax hmaxnonneg hcoeff_nonneg
          exact add_le_add hfirst hcross
    · have hjT : j ∈ T := (Finset.mem_union.mp hj).resolve_left hjS
      have hA' : ‖FourPoint.fourPointA x00 x10 j‖ ≤ P := by
        rw [hP]
        exact hAout j hjS
      have hB : ‖FourPoint.fourPointB x00 x01 j‖ ≤ 2 * r := hBall j
      have hB' : ‖FourPoint.fourPointB' x10 x11 j‖ ≤ 2 * r := hB'all j
      have hmax : max ‖FourPoint.fourPointB x00 x01 j‖
          ‖FourPoint.fourPointB' x10 x11 j‖ ≤ 2 * r := max_le hB hB'
      calc
        _ ≤ (1 + M.lipschitz) * ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ +
            M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ *
              max ‖FourPoint.fourPointB x00 x01 j‖
                ‖FourPoint.fourPointB' x10 x11 j‖ := hmixed
        _ ≤ Q'next := by
          dsimp [Q'next]
          calc
            _ ≤ (1 + M.lipschitz) * Q' + M.curvature * P * (2 * r) := by
              have hfirst : (1 + M.lipschitz) *
                  ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤
                  (1 + M.lipschitz) * Q' :=
                mul_le_mul_of_nonneg_left hR (by linarith [M.lipschitz_nonneg])
              have hcoeff : M.curvature * ‖FourPoint.fourPointA x00 x10 j‖ ≤
                  M.curvature * P :=
                mul_le_mul_of_nonneg_left hA' M.curvature_nonneg
              have htwoR : 0 ≤ 2 * r :=
                mul_nonneg (by norm_num) hr
              have hmaxnonneg : 0 ≤ max
                  ‖FourPoint.fourPointB x00 x01 j‖
                  ‖FourPoint.fourPointB' x10 x11 j‖ :=
                le_trans (norm_nonneg _) (le_max_left _ _)
              have hcross := mul_le_mul hcoeff hmax hmaxnonneg
                (mul_nonneg M.curvature_nonneg hPval_nonneg)
              exact add_le_add hfirst hcross
            _ = (1 + M.lipschitz) * Q' +
                M.curvature * (2 * r) * P := by ring
  refine ⟨?_, ?_, ?_⟩
  · simpa [Pnext, hP] using hPbound
  · unfold causalFourPointQ
    apply causalPositionEnvelope_le _ _ Qnext hQnext
    exact hQpoint
  · unfold causalFourPointQ'
    apply causalPositionEnvelope_le _ _ Q'next hQ'next
    exact hQpoint'

/-- Compose an already-proved attention envelope step with the positional MLP
step. This interface keeps the two proof obligations explicit: attention
produces the intermediate envelopes, and all four intermediate states must
lie in the MLP's local regularity ball. -/
theorem causalSmoothMLPLayer_fourPoint_envelope_compose
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalSmoothMLPLayer E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (hST : Disjoint S T) (pAtt qAtt qAtt' : ℝ)
    (r : ℝ) (hr : 0 ≤ r) (hradius : r ≤ L.mlp.radius)
    (hAttP : causalFourPointP S T
        (causalMaskedLayerMap L.attention x00)
        (causalMaskedLayerMap L.attention x10)
        (causalMaskedLayerMap L.attention x01)
        (causalMaskedLayerMap L.attention x11) ≤ pAtt)
    (hAttQ : causalFourPointQ S T
        (causalMaskedLayerMap L.attention x00)
        (causalMaskedLayerMap L.attention x10)
        (causalMaskedLayerMap L.attention x01)
        (causalMaskedLayerMap L.attention x11) ≤ qAtt)
    (hAttQ' : causalFourPointQ' S T
        (causalMaskedLayerMap L.attention x00)
        (causalMaskedLayerMap L.attention x10)
        (causalMaskedLayerMap L.attention x01)
        (causalMaskedLayerMap L.attention x11) ≤ qAtt')
    (h00r : ∀ j, ‖causalMaskedLayerMap L.attention x00 j‖ ≤ r)
    (h10r : ∀ j, ‖causalMaskedLayerMap L.attention x10 j‖ ≤ r)
    (h01r : ∀ j, ‖causalMaskedLayerMap L.attention x01 j‖ ≤ r)
    (h11r : ∀ j, ‖causalMaskedLayerMap L.attention x11 j‖ ≤ r) :
    causalFourPointP S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * pAtt ∧
    causalFourPointQ S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * qAtt + L.mlp.curvature * pAtt ^ 2 ∧
    causalFourPointQ' S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * qAtt' +
            L.mlp.curvature * (2 * r) * pAtt := by
  let y00 := causalMaskedLayerMap L.attention x00
  let y10 := causalMaskedLayerMap L.attention x10
  let y01 := causalMaskedLayerMap L.attention x01
  let y11 := causalMaskedLayerMap L.attention x11
  let Pmid := causalFourPointP S T y00 y10 y01 y11
  let Qmid := causalFourPointQ S T y00 y10 y01 y11
  let Qmid' := causalFourPointQ' S T y00 y10 y01 y11
  have h00ball : ∀ j, ‖y00 j‖ ≤ L.mlp.radius := fun j => le_trans (h00r j) hradius
  have h10ball : ∀ j, ‖y10 j‖ ≤ L.mlp.radius := fun j => le_trans (h10r j) hradius
  have h01ball : ∀ j, ‖y01 j‖ ≤ L.mlp.radius := fun j => le_trans (h01r j) hradius
  have h11ball : ∀ j, ‖y11 j‖ ≤ L.mlp.radius := fun j => le_trans (h11r j) hradius
  change Pmid ≤ pAtt at hAttP
  change Qmid ≤ qAtt at hAttQ
  change Qmid' ≤ qAtt' at hAttQ'
  have hmid := L.mlp.causalFourPoint_envelope_step S T hST y00 y10 y01 y11
    Pmid Qmid Qmid' r hr h00ball h10ball h01ball h11ball
      h00r h10r h01r h11r rfl rfl rfl
  rcases hmid with ⟨hP, hQ, hQ'⟩
  have hpnonneg : 0 ≤ pAtt := le_trans
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11 |>.1) hAttP
  have hqnonneg : 0 ≤ qAtt := le_trans
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11 |>.2.1) hAttQ
  have hq'nonneg : 0 ≤ qAtt' := le_trans
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11 |>.2.2) hAttQ'
  have hPmid_nonneg : 0 ≤ Pmid :=
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11).1
  have hQmid_nonneg : 0 ≤ Qmid :=
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11).2.1
  have hQmid'_nonneg : 0 ≤ Qmid' :=
    (causalFourPointScalars_nonneg S T y00 y10 y01 y11).2.2
  have hScale_nonneg : 0 ≤ 1 + L.mlp.lipschitz := by
    linarith [L.mlp.lipschitz_nonneg]
  have hCross_nonneg : 0 ≤ L.mlp.curvature * (2 * r) :=
    mul_nonneg L.mlp.curvature_nonneg
      (mul_nonneg (by norm_num) hr)
  have hCurvature_nonneg : 0 ≤ L.mlp.curvature := L.mlp.curvature_nonneg
  refine ⟨?_, ?_, ?_⟩
  · calc
      causalFourPointP S T
          (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
          (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11)
          ≤ (1 + L.mlp.lipschitz) * Pmid := by
            simpa [causalSmoothMLPLayerMap, mlpResidualState, y00, y10, y01, y11,
              Pmid] using hP
      _ ≤ (1 + L.mlp.lipschitz) * pAtt :=
        mul_le_mul_of_nonneg_left hAttP (by linarith [L.mlp.lipschitz_nonneg])
  · have hQcomp : causalFourPointQ S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
        (1 + L.mlp.lipschitz) * Qmid + L.mlp.curvature * Pmid ^ 2 := by
          simpa [causalSmoothMLPLayerMap, mlpResidualState, y00, y10, y01, y11,
            Qmid, Pmid] using hQ
    calc
      _ ≤ (1 + L.mlp.lipschitz) * Qmid + L.mlp.curvature * Pmid ^ 2 := hQcomp
      _ ≤ (1 + L.mlp.lipschitz) * qAtt + L.mlp.curvature * pAtt ^ 2 := by
        gcongr
  · have hQ'comp : causalFourPointQ' S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
        (1 + L.mlp.lipschitz) * Qmid' +
          L.mlp.curvature * (2 * r) * Pmid := by
          simpa [causalSmoothMLPLayerMap, mlpResidualState, y00, y10, y01, y11,
            Qmid', Pmid] using hQ'
    calc
        _ ≤ (1 + L.mlp.lipschitz) * Qmid' +
          L.mlp.curvature * (2 * r) * Pmid := hQ'comp
      _ ≤ (1 + L.mlp.lipschitz) * qAtt' +
            L.mlp.curvature * (2 * r) * pAtt := by
        gcongr

/-- Full one-layer four-point recurrence for causal attention followed by a
smooth positional residual MLP. This theorem invokes the causal attention
bound itself, then feeds its three output envelopes into the MLP step. -/
theorem causalSmoothMLPLayer_fourPoint_envelope_step
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : CausalSmoothMLPLayer E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.attention.heads, ‖L.attention.values h‖ ≤ R)
    (hB : ∀ h ∈ L.attention.heads, ‖L.attention.logits h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hEarly : ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j, x10 k = x00 k) ∧
      (∀ k ≤ j, x01 k = x00 k) ∧
      (∀ k ≤ j, x11 k = x00 k))
    (hMLPradius : ρ + (L.attention.heads.card : ℝ) * (R * ρ) ≤
      L.mlp.radius) :
    let P := causalFourPointP S T x00 x10 x01 x11
    let Q := causalFourPointQ S T x00 x10 x01 x11
    let Q' := causalFourPointQ' S T x00 x10 x01 x11
    let O := 2 * ρ
    let PAtt := P + (L.attention.heads.card : ℝ) *
      (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
    let QAtt := Q + (L.attention.heads.card : ℝ) *
      ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2)
    let QAtt' := Q' + (L.attention.heads.card : ℝ) *
      (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O))
    let tildeRho := ρ + (L.attention.heads.card : ℝ) * (R * ρ)
    causalFourPointP S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * PAtt ∧
    causalFourPointQ S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * QAtt + L.mlp.curvature * PAtt ^ 2 ∧
    causalFourPointQ' S T
        (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
        (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11) ≤
          (1 + L.mlp.lipschitz) * QAtt' +
            L.mlp.curvature * (2 * tildeRho) * PAtt := by
  classical
  let P := causalFourPointP S T x00 x10 x01 x11
  let Q := causalFourPointQ S T x00 x10 x01 x11
  let Q' := causalFourPointQ' S T x00 x10 x01 x11
  let O := 2 * ρ
  let PAtt := P + (L.attention.heads.card : ℝ) *
    (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
  let QAtt := Q + (L.attention.heads.card : ℝ) *
    ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
      10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (P + (μ : ℝ) * abar * O) ^ 2)
  let QAtt' := Q' + (L.attention.heads.card : ℝ) *
    (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O))
  let tildeRho := ρ + (L.attention.heads.card : ℝ) * (R * ρ)
  have hAtt := causalMaskedLayer_fourPoint_envelope_step hN L.attention
    x00 x10 x01 x11 S T μ R β ρ abar hR hβ hρ hbar hsmall hV hB hAlpha
    hSsize hTsize hSlate hTlate hST hx00 hx10 hx01 hx11 hEarly
  have hAttActualRadius (x : Fin N → E) (hx : ∀ k, ‖x k‖ ≤ ρ) :
      ∀ j, ‖causalMaskedLayerMap L.attention x j‖ ≤ tildeRho := by
    intro j
    simpa [tildeRho] using
      causalMaskedLayerMap_norm_le L.attention x R ρ hR hρ hV hx j
  have htildeRho : 0 ≤ tildeRho := by
    dsimp [tildeRho]
    positivity
  have hComp := causalSmoothMLPLayer_fourPoint_envelope_compose L
    x00 x10 x01 x11 S T hST PAtt QAtt QAtt'
    tildeRho htildeRho hMLPradius
    (by simpa [PAtt, P, O] using hAtt.1)
    (by simpa [QAtt, Q, Q', O] using hAtt.2.1)
    (by simpa [QAtt', Q', Q, O] using hAtt.2.2)
    (by simpa [tildeRho] using hAttActualRadius x00 hx00)
    (by simpa [tildeRho] using hAttActualRadius x10 hx10)
    (by simpa [tildeRho] using hAttActualRadius x01 hx01)
    (by simpa [tildeRho] using hAttActualRadius x11 hx11)
  simpa [P, Q, Q', O, PAtt, QAtt, QAtt', tildeRho] using hComp

/-- Depth-wise one-step bounds for the actual four network trajectories.
All hypotheses are the single-layer assumptions at depth `n`; early-prefix
agreement and radius propagation are supplied by the preceding network lemmas. -/
theorem causalSmoothMLPNetworkFourPoint_step
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (n μ : ℕ) (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ (layers n).attention.heads,
      ‖(layers n).attention.values h‖ ≤ R)
    (hB : ∀ h ∈ (layers n).attention.heads,
      ‖(layers n).attention.logits h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖causalSmoothMLPNetworkState layers x00 n k‖ ≤ ρ)
    (hx10 : ∀ k, ‖causalSmoothMLPNetworkState layers x10 n k‖ ≤ ρ)
    (hx01 : ∀ k, ‖causalSmoothMLPNetworkState layers x01 n k‖ ≤ ρ)
    (hx11 : ∀ k, ‖causalSmoothMLPNetworkState layers x11 n k‖ ≤ ρ)
    (hEarly : ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j, causalSmoothMLPNetworkState layers x10 n k =
        causalSmoothMLPNetworkState layers x00 n k) ∧
      (∀ k ≤ j, causalSmoothMLPNetworkState layers x01 n k =
        causalSmoothMLPNetworkState layers x00 n k) ∧
      (∀ k ≤ j, causalSmoothMLPNetworkState layers x11 n k =
        causalSmoothMLPNetworkState layers x00 n k))
    (hMLPradius : ρ + ((layers n).attention.heads.card : ℝ) * (R * ρ) ≤
      (layers n).mlp.radius) :
    let P := causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 n
    let Q := causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 n
    let Q' := causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 n
    let O := 2 * ρ
    let PAtt := P + ((layers n).attention.heads.card : ℝ) *
      (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
    let QAtt := Q + ((layers n).attention.heads.card : ℝ) *
      ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2)
    let QAtt' := Q' + ((layers n).attention.heads.card : ℝ) *
      (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O))
    let tildeRho := ρ + ((layers n).attention.heads.card : ℝ) * (R * ρ)
    causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * PAtt ∧
    causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * QAtt +
        (layers n).mlp.curvature * PAtt ^ 2 ∧
    causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 (n + 1) ≤
      (1 + (layers n).mlp.lipschitz) * QAtt' +
        (layers n).mlp.curvature * (2 * tildeRho) * PAtt := by
  let P := causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 n
  let Q := causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 n
  let Q' := causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 n
  let O := 2 * ρ
  let PAtt := P + ((layers n).attention.heads.card : ℝ) *
    (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
  let QAtt := Q + ((layers n).attention.heads.card : ℝ) *
    ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
      10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (P + (μ : ℝ) * abar * O) ^ 2)
  let QAtt' := Q' + ((layers n).attention.heads.card : ℝ) *
    (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O))
  let tildeRho := ρ + ((layers n).attention.heads.card : ℝ) * (R * ρ)
  have hstep := causalSmoothMLPLayer_fourPoint_envelope_step hN (layers n)
    (causalSmoothMLPNetworkState layers x00 n)
    (causalSmoothMLPNetworkState layers x10 n)
    (causalSmoothMLPNetworkState layers x01 n)
    (causalSmoothMLPNetworkState layers x11 n) S T μ R β ρ abar
    hR hβ hρ hbar hsmall hV hB hAlpha hSsize hTsize hSlate hTlate hST
    hx00 hx10 hx01 hx11 hEarly hMLPradius
  simpa [causalSmoothMLPNetworkFourPointP, causalSmoothMLPNetworkFourPointQ,
    causalSmoothMLPNetworkFourPointQ', causalSmoothMLPNetworkState_succ,
    P, Q, Q', O, PAtt, QAtt, QAtt', tildeRho] using hstep

/-- Global per-layer assumptions discharge the radius and early-agreement
conditions in the depth-wise one-step bound. The conclusion is the scalar
transition for every layer of the full smooth-MLP network. -/
theorem causalSmoothMLPNetworkFourPoint_step_of_global_bounds
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n) (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.logits h‖ ≤ β n)
    (hAlpha : ∀ n, 2 * Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤ abar)
    (hMLPradius : ∀ n, ρ n +
      ((layers n).attention.heads.card : ℝ) * (R n * ρ n) ≤
        (layers n).mlp.radius)
    (hρstep : ∀ n, ρ (n + 1) = (1 + (layers n).mlp.lipschitz) *
      (ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)))
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T) :
    ∀ n, causalSmoothMLPNetworkFourPointStepSpec layers S T
      x00 x10 x01 x11 n μ (R n) (β n) (ρ n) abar := by
  have hradius00 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x00 hx00 hR hρ hV hMLPradius hρstep
  have hradius10 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x10 hx10 hR hρ hV hMLPradius hρstep
  have hradius01 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x01 hx01 hR hρ hV hMLPradius hρstep
  have hradius11 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x11 hx11 hR hρ hV hMLPradius hρstep
  have hInitialEarly : ∀ k : Fin N, (k.val : ℝ) + 1 < (N : ℝ) / 2 →
      x10 k = x00 k ∧ x01 k = x00 k ∧ x11 k = x00 k := by
    intro k hk
    have hkS : k ∉ S := by
      intro hmem
      linarith [hSlate k hmem]
    have hkT : k ∉ T := by
      intro hmem
      linarith [hTlate k hmem]
    exact ⟨h10Initial k hkS, h01Initial k hkT,
      (h11SInitial k hkS).trans (h01Initial k hkT)⟩
  have hEarly := causalSmoothMLPNetworkState_fourPoint_early_agreement
    layers x00 x10 x01 x11 hInitialEarly
  intro n
  have hstep := causalSmoothMLPNetworkFourPoint_step hN layers S T
    x00 x10 x01 x11 n μ (R n) (β n) (ρ n) abar
    (hR n) (hβ n) (hρ n) hbar hsmall
    (hV n) (hB n) (hAlpha n) hSsize hTsize hSlate hTlate hST
    (fun j => hradius00 n j) (fun j => hradius10 n j)
    (fun j => hradius01 n j) (fun j => hradius11 n j)
    (hEarly n) (hMLPradius n)
  simpa [causalSmoothMLPNetworkFourPointStepSpec] using hstep

/-- Compare the directly propagated actual envelopes with the paper's
normalized recurrence. The only loosened term is the `Q′` contribution noted
in `smoothMLPEnvelopeStep_le_scaled_paper`. -/
theorem smoothMLPEnvelopeSequence_le_scaled_paper
    (a : ℝ) (H K Khalf O m c Omlp : ℕ → ℝ)
    (ha : 0 ≤ a) (haone : a ≤ 1)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hKhalf : ∀ n, 0 ≤ Khalf n) (hO : ∀ n, 0 ≤ O n)
    (hm : ∀ n, 0 ≤ m n) (hc : ∀ n, 0 ≤ c n)
    (hOmlp : ∀ n, 0 ≤ Omlp n) :
    ∀ n,
      (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n).1 ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp n).1 ∧
      (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n).2.1 ≤
        a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp n).2.2 ∧
      (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n).2.2 ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp n).2.1 := by
  intro n
  induction n with
  | zero => simp [smoothMLPEnvelopeSequence, smoothMLPPaperRecurrence]
  | succ n ih =>
      have hactual := smoothMLPEnvelopeSequence_nonneg a H K Khalf O m c Omlp
        ha hH hK hKhalf hO hm hc hOmlp n
      have hpaper := smoothMLPPaperRecurrence_nonneg H K
        (fun n => 2 * Khalf n) O m c Omlp
        hH hK (fun n => mul_nonneg (by norm_num) (hKhalf n))
        hO hm hc hOmlp n
      have hmono := smoothMLPEnvelopeStep_mono a H K Khalf O m c Omlp n
        (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n)
        (a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
            O m c Omlp n).1,
          a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
            O m c Omlp n).2.2,
          a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
            O m c Omlp n).2.1)
        ha (hH n) (hK n) (hKhalf n) (hO n) (hm n) (hc n) (hOmlp n)
        hactual ih
      have hpaperStep := smoothMLPEnvelopeStep_le_scaled_paper
        a H K Khalf O m c Omlp n
        (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp n)
        ha haone (hH n) (hKhalf n) (hm n) hpaper
      refine ⟨?_, ?_, ?_⟩
      · calc
          _ = (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n)).1 := by
              simp [smoothMLPEnvelopeSequence]
          _ ≤ (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).1,
              a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.2,
              a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.1)).1 := hmono.1
          _ ≤ a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
              O m c Omlp (n + 1)).1 := by
                simpa [smoothMLPPaperRecurrence] using hpaperStep.1
      · calc
          _ = (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n)).2.1 := by
              simp [smoothMLPEnvelopeSequence]
          _ ≤ (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).1,
              a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.2,
              a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.1)).2.1 := hmono.2.1
          _ ≤ a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
              O m c Omlp (n + 1)).2.2 := by
                simpa [smoothMLPPaperRecurrence] using hpaperStep.2.1
      · calc
          _ = (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (smoothMLPEnvelopeSequence a H K Khalf O m c Omlp n)).2.2 := by
              simp [smoothMLPEnvelopeSequence]
          _ ≤ (smoothMLPEnvelopeStep a H K Khalf O m c Omlp n
            (a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).1,
              a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.2,
              a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
                O m c Omlp n).2.1)).2.2 := hmono.2.2
          _ ≤ a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
              O m c Omlp (n + 1)).2.1 := by
                simpa [smoothMLPPaperRecurrence] using hpaperStep.2.2


/-- Full depth-wise scalar majorization for a causal smooth-MLP network. -/
theorem causalSmoothMLPNetworkFourPoint_majorized_by_sequence
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n) (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.logits h‖ ≤ β n)
    (hAlpha : ∀ n, 2 * Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤ abar)
    (hMLPradius : ∀ n, ρ n +
      ((layers n).attention.heads.card : ℝ) * (R n * ρ n) ≤
        (layers n).mlp.radius)
    (hρstep : ∀ n, ρ (n + 1) = (1 + (layers n).mlp.lipschitz) *
      (ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)))
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (h11TInitial : ∀ k ∉ T, x11 k = x10 k)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T) :
    let a := (μ : ℝ) * abar
    let H : ℕ → ℝ := fun n => ((layers n).attention.heads.card : ℝ)
    let K : ℕ → ℝ := fun n =>
      4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
    let K' : ℕ → ℝ := fun n => R n * (1 + 2 * β n * ρ n ^ 2)
    let O : ℕ → ℝ := fun n => 2 * ρ n
    let m : ℕ → ℝ := fun n => (layers n).mlp.lipschitz
    let c : ℕ → ℝ := fun n => (layers n).mlp.curvature
    let Omlp : ℕ → ℝ := fun n =>
      ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)
    ∀ n,
      causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 n ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * K' n) O m c Omlp n).1 ∧
      causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤
        a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * K' n) O m c Omlp n).2.2 ∧
      causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 n ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * K' n) O m c Omlp n).2.1 := by
  classical
  let a : ℝ := (μ : ℝ) * abar
  let H : ℕ → ℝ := fun n => ((layers n).attention.heads.card : ℝ)
  let K : ℕ → ℝ := fun n =>
    4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
  let K' : ℕ → ℝ := fun n => R n * (1 + 2 * β n * ρ n ^ 2)
  let O : ℕ → ℝ := fun n => 2 * ρ n
  let m : ℕ → ℝ := fun n => (layers n).mlp.lipschitz
  let c : ℕ → ℝ := fun n => (layers n).mlp.curvature
  let Omlp : ℕ → ℝ := fun n =>
    ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)
  let P : ℕ → ℝ := causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11
  let Q : ℕ → ℝ := causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11
  let Q' : ℕ → ℝ := causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11
  have ha : 0 ≤ a := by dsimp [a]; positivity
  have hH : ∀ n, 0 ≤ H n := by intro n; dsimp [H]; positivity
  have hK : ∀ n, 0 ≤ K n := by
    intro n
    have hRn := hR n
    have hβn := hβ n
    have hρn := hρ n
    dsimp [K]
    positivity
  have hK' : ∀ n, 0 ≤ K' n := by
    intro n
    have hRn := hR n
    have hβn := hβ n
    have hρn := hρ n
    dsimp [K']
    positivity
  have hO : ∀ n, 0 ≤ O n := by
    intro n
    have hρn := hρ n
    dsimp [O]
    positivity
  have hm : ∀ n, 0 ≤ m n := by intro n; dsimp [m]; exact (layers n).mlp.lipschitz_nonneg
  have hc : ∀ n, 0 ≤ c n := by intro n; dsimp [c]; exact (layers n).mlp.curvature_nonneg
  have hOmlp : ∀ n, 0 ≤ Omlp n := by
    intro n
    have hRn := hR n
    have hρn := hρ n
    dsimp [Omlp]
    positivity
  have hscalars : ∀ n, 0 ≤ P n ∧ 0 ≤ Q n ∧ 0 ≤ Q' n := by
    intro n
    exact causalFourPointScalars_nonneg S T
      (causalSmoothMLPNetworkState layers x00 n)
      (causalSmoothMLPNetworkState layers x10 n)
      (causalSmoothMLPNetworkState layers x01 n)
      (causalSmoothMLPNetworkState layers x11 n)
  have hzeros := causalFourPoint_initial_scalars_zero S T hST
    x00 x10 x01 x11 h10Initial h01Initial h11SInitial h11TInitial
  have hPzero : P 0 = 0 := by
    simpa [P, causalSmoothMLPNetworkFourPointP, causalSmoothMLPNetworkState_zero,
      causalFourPointP] using hzeros.1
  have hQzero : Q 0 = 0 := by
    simpa [Q, causalSmoothMLPNetworkFourPointQ, causalSmoothMLPNetworkState_zero,
      causalFourPointQ] using hzeros.2.1
  have hQ'zero : Q' 0 = 0 := by
    simpa [Q', causalSmoothMLPNetworkFourPointQ', causalSmoothMLPNetworkState_zero,
      causalFourPointQ'] using hzeros.2.2
  have hglobal := causalSmoothMLPNetworkFourPoint_step_of_global_bounds
    hN layers S T x00 x10 x01 x11 μ abar R β ρ hbar hsmall hR hβ hρ hV hB
    hAlpha hMLPradius hρstep hx00 hx10 hx01 hx11 h10Initial h01Initial h11SInitial
    hSsize hTsize hSlate hTlate hST
  have hstep : ∀ n,
      P (n + 1) ≤ (smoothMLPEnvelopeStep a H K K' O m c Omlp n
        (P n, Q n, Q' n)).1 ∧
      Q (n + 1) ≤ (smoothMLPEnvelopeStep a H K K' O m c Omlp n
        (P n, Q n, Q' n)).2.1 ∧
      Q' (n + 1) ≤ (smoothMLPEnvelopeStep a H K K' O m c Omlp n
        (P n, Q n, Q' n)).2.2 := by
    intro n
    have hs := hglobal n
    simpa [causalSmoothMLPNetworkFourPointStepSpec, smoothMLPEnvelopeStep,
      P, Q, Q', a, H, K, K', O, m, c, Omlp, mul_assoc] using hs
  have hresult := smoothMLPEnvelope_propagate a H K K' O m c Omlp P Q Q'
    ha hH hK hK' hO hm hc hOmlp
    (fun n => (hscalars n).1) (fun n => (hscalars n).2.1)
    (fun n => (hscalars n).2.2) hPzero hQzero hQ'zero hstep
  have hcompare := smoothMLPEnvelopeSequence_le_scaled_paper
    a H K K' O m c Omlp ha hsmall hH hK hK' hO hm hc hOmlp
  dsimp only [a, H, K, K', O, m, c, Omlp]
  intro depth
  obtain ⟨hP, hQ, hQ'⟩ := hresult depth
  obtain ⟨hcP, hcQ, hcQ'⟩ := hcompare depth
  refine ⟨?_, ?_, ?_⟩
  · exact le_trans hP hcP
  · exact le_trans hQ hcQ
  · exact le_trans hQ' hcQ'

/-- Uniform margin correctness for a two-hop pointer-chasing task under a
causal decoder whose layers include the smooth positional MLP block. -/
def SmoothMLPPCMarginCorrect
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) : Prop :=
  0 < gamma ∧
  ∀ (π : Fin n → Fin n) (s c : Fin n), c ≠ π (π s) →
    gamma ≤ readout (π (π s))
        (causalSmoothMLPNetworkState layers (pcInputState embed π s) L (Fin.last n)) -
      readout c (causalSmoothMLPNetworkState layers (pcInputState embed π s) L (Fin.last n))

/-- The four standard pointer-chasing inputs yield signed margin inequalities
for a smooth-MLP decoder, exactly as for the attention-only decoder. -/
theorem pcSmoothMLP_fourCorner_margin_witness
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect layers embed readout L gamma)
    (π : Fin n → Fin n) (s t₁ t₂ : Fin n)
    (hst₁ : s ≠ t₁) (hst₂ : s ≠ t₂) (ht₁t₂ : t₁ ≠ t₂) :
    ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w (causalSmoothMLPNetworkState layers
        (pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s) L (Fin.last n)) ∧
      w (causalSmoothMLPNetworkState layers
        (pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s) L (Fin.last n)) ≤ -gamma ∧
      w (causalSmoothMLPNetworkState layers
        (pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s) L (Fin.last n)) ≤ -gamma ∧
      gamma ≤ w (causalSmoothMLPNetworkState layers
        (pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s) L (Fin.last n)) := by
  have hAnswer := pcAnswer_fourCorners π s t₁ t₂ t₁ t₂ hst₁ hst₂ ht₁t₂
  apply pcReadout_fourCornerMargins readout t₁ t₂
    (causalSmoothMLPNetworkState layers
      (pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s) L (Fin.last n))
    (causalSmoothMLPNetworkState layers
      (pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s) L (Fin.last n))
    (causalSmoothMLPNetworkState layers
      (pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s) L (Fin.last n))
    (causalSmoothMLPNetworkState layers
      (pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s) L (Fin.last n))
    gamma hReadout
  · have h := hSolve.2 (pcBase π s t₁ t₂ t₁ t₂) s t₂ (by
      simpa [hAnswer.1] using ht₁t₂.symm)
    simpa [hAnswer.1] using h
  · have h := hSolve.2 (pcSwitchS π s t₁ t₂ t₁ t₂) s t₁ (by
      simpa [hAnswer.2.2.1] using ht₁t₂)
    simpa [hAnswer.2.2.1] using h
  · have h := hSolve.2 (pcSwitchT π s t₁ t₂ t₁ t₂) s t₁ (by
      simpa [hAnswer.2.1] using ht₁t₂)
    simpa [hAnswer.2.1] using h
  · have h := hSolve.2 (pcSwitchST π s t₁ t₂ t₁ t₂) s t₂ (by
      simpa [hAnswer.2.2.2] using ht₁t₂.symm)
    simpa [hAnswer.2.2.2] using h


/-- The paper's `theta` coordinate bounds the mixed difference at every
answer position outside the two edited groups. -/
theorem causalSmoothMLPNetwork_mixedDiff_norm_le_of_Q_bound
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (L : ℕ) (a theta : ℝ)
    (hQ : causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      a ^ 2 * theta)
    (j : Fin N) (hj : j ∉ S ∪ T) :
    ‖FourPoint.mixedDiff
      (fun x => causalSmoothMLPNetworkState layers x L j)
      x00 x10 x01 x11‖ ≤ a ^ 2 * theta := by
  have hpos := le_causalPositionEnvelope
    (fun k : Fin N => k ∉ S ∪ T)
    (fun k => FourPoint.fourPointR
      (causalSmoothMLPNetworkState layers x00 L)
      (causalSmoothMLPNetworkState layers x10 L)
      (causalSmoothMLPNetworkState layers x01 L)
      (causalSmoothMLPNetworkState layers x11 L) k)
    j hj
  have hqpoint : ‖FourPoint.fourPointR
      (causalSmoothMLPNetworkState layers x00 L)
      (causalSmoothMLPNetworkState layers x10 L)
      (causalSmoothMLPNetworkState layers x01 L)
      (causalSmoothMLPNetworkState layers x11 L) j‖ ≤
      causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L := by
    change ‖FourPoint.fourPointR
        (causalSmoothMLPNetworkState layers x00 L)
        (causalSmoothMLPNetworkState layers x10 L)
        (causalSmoothMLPNetworkState layers x01 L)
        (causalSmoothMLPNetworkState layers x11 L) j‖ ≤
      causalPositionEnvelope (fun k : Fin N => k ∉ S ∪ T) (fun k =>
        FourPoint.fourPointR
          (causalSmoothMLPNetworkState layers x00 L)
          (causalSmoothMLPNetworkState layers x10 L)
          (causalSmoothMLPNetworkState layers x01 L)
          (causalSmoothMLPNetworkState layers x11 L) k)
    exact le_causalPositionEnvelope _ _ j hj
  have hmixed : FourPoint.mixedDiff
      (fun x => causalSmoothMLPNetworkState layers x L j)
      x00 x10 x01 x11 = FourPoint.fourPointR
        (causalSmoothMLPNetworkState layers x00 L)
        (causalSmoothMLPNetworkState layers x10 L)
        (causalSmoothMLPNetworkState layers x01 L)
        (causalSmoothMLPNetworkState layers x11 L) j := by
    simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement,
      sub_eq_add_neg, add_assoc, add_comm, add_left_comm]
  calc
    _ = ‖FourPoint.fourPointR
        (causalSmoothMLPNetworkState layers x00 L)
        (causalSmoothMLPNetworkState layers x10 L)
        (causalSmoothMLPNetworkState layers x01 L)
        (causalSmoothMLPNetworkState layers x11 L) j‖ := by rw [hmixed]
    _ ≤ causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L := hqpoint
    _ ≤ a ^ 2 * theta := hQ

/-- Four-point cancellation for a smooth-MLP decoder square, expressed using
its paper `theta` bound at the answer position. -/
theorem causalSmoothMLPNetwork_margin_le_half_theta
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (L : ℕ) (j : Fin N) (a theta gamma : ℝ)
    (hj : j ∉ S ∪ T)
    (hQ : causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      a ^ 2 * theta)
    (w : E →L[ℝ] ℝ) (hw : ‖w‖ ≤ 2)
    (h00 : gamma ≤ w (causalSmoothMLPNetworkState layers x00 L j))
    (h10 : w (causalSmoothMLPNetworkState layers x10 L j) ≤ -gamma)
    (h01 : w (causalSmoothMLPNetworkState layers x01 L j) ≤ -gamma)
    (h11 : gamma ≤ w (causalSmoothMLPNetworkState layers x11 L j)) :
    gamma ≤ (1 / 2 : ℝ) * a ^ 2 * theta := by
  have hmargin := fourPoint_margin_le_half_mixedNorm
    (fun x => causalSmoothMLPNetworkState layers x L j)
    x00 x10 x01 x11 w gamma hw h00 h10 h01 h11
  have hbound := causalSmoothMLPNetwork_mixedDiff_norm_le_of_Q_bound
    layers S T x00 x10 x01 x11 L a theta hQ j hj
  have hhalf := mul_le_mul_of_nonneg_left hbound (by norm_num : (0 : ℝ) ≤ 1 / 2)
  exact le_trans hmargin (by simpa [mul_assoc] using hhalf)


/-- Recover the published `8 exp(2 Delta) / N^2` margin coefficient from the
four-point bound when the two edited groups each have size one and
`abar ≤ 2 exp(Delta) / N`. -/
theorem causalSmoothMLPNetwork_margin_le_explicit_bound
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (L : ℕ) (j : Fin N) (abar Delta theta gamma : ℝ)
    (hj : j ∉ S ∪ T)
    (hbar : 0 ≤ abar) (hTheta : 0 ≤ theta)
    (hAlpha : abar ≤ 2 * Real.exp Delta / (N : ℝ))
    (hQ : causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      (2 * abar) ^ 2 * theta)
    (w : E →L[ℝ] ℝ) (hw : ‖w‖ ≤ 2)
    (h00 : gamma ≤ w (causalSmoothMLPNetworkState layers x00 L j))
    (h10 : w (causalSmoothMLPNetworkState layers x10 L j) ≤ -gamma)
    (h01 : w (causalSmoothMLPNetworkState layers x01 L j) ≤ -gamma)
    (h11 : gamma ≤ w (causalSmoothMLPNetworkState layers x11 L j)) :
    gamma ≤ 8 * theta * Real.exp (2 * Delta) / (N : ℝ) ^ 2 := by
  have hmargin := causalSmoothMLPNetwork_margin_le_half_theta
    layers S T x00 x10 x01 x11 L j (2 * abar) theta gamma hj hQ
    w hw h00 h10 h01 h11
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast hN
  have hscale : 2 * abar ≤ 4 * Real.exp Delta / (N : ℝ) := by
    calc
      2 * abar ≤ 2 * (2 * Real.exp Delta / (N : ℝ)) :=
        mul_le_mul_of_nonneg_left hAlpha (by norm_num)
      _ = 4 * Real.exp Delta / (N : ℝ) := by ring
  have hsq : (2 * abar) ^ 2 ≤
      (4 * Real.exp Delta / (N : ℝ)) ^ 2 := by
    nlinarith [sq_nonneg (2 * abar), sq_nonneg (4 * Real.exp Delta / (N : ℝ))]
  have hscaled := mul_le_mul_of_nonneg_right hsq hTheta
  have hhalf := mul_le_mul_of_nonneg_left hscaled (by norm_num : (0 : ℝ) ≤ 1 / 2)
  calc
    gamma ≤ (1 / 2 : ℝ) * (2 * abar) ^ 2 * theta := hmargin
    _ ≤ (1 / 2 : ℝ) * (4 * Real.exp Delta / (N : ℝ)) ^ 2 * theta := by
      simpa only [mul_assoc] using hhalf
    _ = 8 * theta * Real.exp (2 * Delta) / (N : ℝ) ^ 2 := by
      rw [show 2 * Delta = Delta + Delta by ring, Real.exp_add]
      field_simp
      ring

/- Smooth-MLP analogue of the decoder two-hop margin upper bound. The
hypotheses are the layerwise smoothness, radius, norm, and readout assumptions
from the paper; the proof uses the canonical late PC square. -/
set_option maxHeartbeats 0 in
-- The PC adapter unfolds the recurrence and its nested network hypotheses.
set_option linter.style.haveILetI false in
theorem pcSmoothMLPDecoder_margin_bound
    [CompleteSpace E] {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).attention.heads →
      ‖(layers ℓ).attention.values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).attention.heads →
      ‖(layers ℓ).attention.logits h‖ ≤ β ℓ)
    (hMLPradius : ∀ ℓ, ρ ℓ +
      ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ) ≤
        (layers ℓ).mlp.radius)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (layers ℓ).mlp.lipschitz) *
        (ρ ℓ + ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect layers embed readout L gamma) :
    gamma ≤ 8 *
      (smoothMLPPaperRecurrence
        (fun ℓ => ((layers ℓ).attention.heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ)
        (fun ℓ => (layers ℓ).mlp.lipschitz)
        (fun ℓ => (layers ℓ).mlp.curvature)
        (fun ℓ => ρ ℓ + ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ))
        L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let abar : ℝ := 2 * Real.exp Delta / ((n + 1 : ℕ) : ℝ)
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, hsLate, ht₁Late, ht₂Late⟩
  let π : Fin n → Fin n := fun j => j
  let x00 := pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s
  let x10 := pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s
  let x01 := pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s
  let x11 := pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s
  let S := pcSGroup s
  let T := pcTGroup t₁ t₂
  let H : ℕ → ℝ := fun ℓ => ((layers ℓ).attention.heads.card : ℝ)
  let K : ℕ → ℝ := fun ℓ =>
    4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2)
  let Khalf : ℕ → ℝ := fun ℓ => R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2)
  let O : ℕ → ℝ := fun ℓ => 2 * ρ ℓ
  let m : ℕ → ℝ := fun ℓ => (layers ℓ).mlp.lipschitz
  let c : ℕ → ℝ := fun ℓ => (layers ℓ).mlp.curvature
  let Omlp : ℕ → ℝ := fun ℓ => ρ ℓ + H ℓ * (R ℓ * ρ ℓ)
  let theta : ℝ := (smoothMLPPaperRecurrence H K (fun ℓ => 2 * Khalf ℓ)
    O m c Omlp L).2.2
  have hN : 0 < n + 1 := by omega
  have hNpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by exact_mod_cast hN
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    dsimp [abar]
    have h := twoHop_alpha_small_of_length hN Delta hLength
    nlinarith
  have hAlpha : ∀ ℓ, 2 * Real.exp (2 * β ℓ * ρ ℓ ^ 2) /
      ((n + 1 : ℕ) : ℝ) ≤ abar := by
    intro ℓ
    have hexp : Real.exp (2 * β ℓ * ρ ℓ ^ 2) ≤ Real.exp Delta :=
      Real.exp_le_exp.mpr (hDelta ℓ)
    dsimp [abar]
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left hexp (by norm_num)) hNpos.le
  have hLocal := pcInputSquare_full_locality embed π s t₁ t₂ t₁ t₂
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hLate := pcGroups_late s t₁ t₂ hsLate ht₁Late ht₂Late
  have hQuery := pcQuery_notin_groups s t₁ t₂
  have hAnswer := pcAnswer_fourCorners π s t₁ t₂ t₁ t₂ hst₁ hst₂ ht₁t₂
  obtain ⟨w, hw, hw00, hw10, hw01, hw11⟩ :=
    pcSmoothMLP_fourCorner_margin_witness layers embed readout L gamma hReadout
      hSolve π s t₁ t₂ hst₁ hst₂ ht₁t₂
  have hMajor := causalSmoothMLPNetworkFourPoint_majorized_by_sequence
    hN layers S T x00 x10 x01 x11 2 abar R β ρ
    (by dsimp [abar]; positivity) hsmall hR hβ hρ hV hB hAlpha hMLPradius
    hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S])
    (by rw [pcTGroup_card t₁ t₂ ht₁t₂])
    (fun k hk => by simpa using hLate.1 k hk)
    (fun k hk => by simpa using hLate.2 k hk)
    (pcGroups_disjoint s t₁ t₂ hst₁ hst₂)
  have hQ : causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      (2 * abar) ^ 2 * theta := by
    have h := (hMajor L).2.1
    change causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      (2 * abar) ^ 2 *
        (smoothMLPPaperRecurrence H K (fun ℓ => 2 * Khalf ℓ)
          O m c Omlp L).2.2
    simpa only [Nat.cast_ofNat, H, K, Khalf, O, m, c, Omlp] using h
  have hThetaNonneg : 0 ≤ theta := by
    have hH : ∀ ℓ, 0 ≤ H ℓ := by intro ℓ; dsimp [H]; positivity
    have hK : ∀ ℓ, 0 ≤ K ℓ := by
      intro ℓ
      have := hR ℓ
      have := hβ ℓ
      have := hρ ℓ
      dsimp [K]
      positivity
    have hKhalf : ∀ ℓ, 0 ≤ Khalf ℓ := by
      intro ℓ
      have := hR ℓ
      have := hβ ℓ
      have := hρ ℓ
      dsimp [Khalf]
      positivity
    have hO : ∀ ℓ, 0 ≤ O ℓ := by intro ℓ; have := hρ ℓ; dsimp [O]; positivity
    have hm : ∀ ℓ, 0 ≤ m ℓ := by intro ℓ; dsimp [m]; exact (layers ℓ).mlp.lipschitz_nonneg
    have hc : ∀ ℓ, 0 ≤ c ℓ := by intro ℓ; dsimp [c]; exact (layers ℓ).mlp.curvature_nonneg
    have hOmlp : ∀ ℓ, 0 ≤ Omlp ℓ := by
      intro ℓ
      have := hR ℓ
      have := hρ ℓ
      dsimp [Omlp, H]
      positivity
    have hnonneg := smoothMLPPaperRecurrence_nonneg H K
      (fun ℓ => 2 * Khalf ℓ) O m c Omlp
      hH hK (fun ℓ => mul_nonneg (by norm_num) (hKhalf ℓ)) hO hm hc hOmlp
    exact (hnonneg L).2.2
  have hMargin := causalSmoothMLPNetwork_margin_le_explicit_bound
    hN layers S T x00 x10 x01 x11 L (Fin.last n) abar Delta theta gamma
    (by simpa [S, T] using And.intro hQuery.1 hQuery.2)
    (by positivity) hThetaNonneg (by exact le_rfl) hQ w hw
    (by simpa [x00] using hw00)
    (by simpa [x10] using hw10)
    (by simpa [x01] using hw01)
    (by simpa [x11] using hw11)
  simpa [theta, H, K, Khalf, O, m, c, Omlp, mul_assoc, mul_left_comm,
    mul_comm] using hMargin


end AttentionHead
