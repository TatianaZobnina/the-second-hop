/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.GradientHessian
public import Math.AttentionHead.HessianBounds
public import Math.AttentionHead.FourPoint
public import Math.AttentionHead.LayerBounds
public import Math.AttentionHead.MaskedSoftmax
public import Math.AttentionHead.RegroupMasked
public import Math.AttentionHead.RegroupLayer
public import Math.AttentionHead.PointerChasing
public import Math.AttentionHead.FiniteDepth
public import Math.AttentionHead.MLPResidual
public import Math.AttentionHead.RegroupRecurrence
public import Math.AttentionHead.RegroupDepth
public import Math.AttentionHead.MLPActivations
public import Math.AttentionHead.SwiGLU
public import Math.AttentionHead.MLPFiniteDepth
public import Math.AttentionHead.SwiGLUFiniteDepth
public import Math.AttentionHead.SwiGLUCoordinate
public import Math.AttentionHead.RegroupCoordinate
public import Math.AttentionHead.RegroupAttention
public import Math.AttentionHead.SwiGLULowerBlocks
public import Math.AttentionHead.SwiGLULowerAttention
public import Math.AttentionHead.SwiGLULowerResidual
public import Math.AttentionHead.SwiGLULowerMargin
public import Math.AttentionHead.SwiGLULowerFinite
public import Math.AttentionHead.SwiGLULowerLimit
public import Math.AttentionHead.ReLUOptimal
public import Math.AttentionHead.OneHeadUpper
public import Math.AttentionHead.OneHeadLipschitz
public import Math.AttentionHead.OneHeadReLUCircuit
public import Math.AttentionHead.OneHeadCubic
public import Math.AttentionHead.OneHeadSmooth
public import Math.AttentionHead.OneHeadSmoothMargin
public import Math.AttentionHead.OneHeadComparison
public import Math.AttentionHead.OneHeadFixedRow
public import Math.AttentionHead.OneHeadLabelBump
public import Math.AttentionHead.OneHeadLabelBalls
public import Math.AttentionHead.OneHeadLabelSum
public import Math.AttentionHead.OneHeadLabelMargin
public import Math.AttentionHead.OneHeadLabelTwoHop
public import Math.AttentionHead.RegroupExample
public import Math.AttentionHead.Encoder

/-!
# One softmax attention head

Umbrella module re-exporting the softmax, core, query, key, and full-head
gradient/Hessian developments.
-/
