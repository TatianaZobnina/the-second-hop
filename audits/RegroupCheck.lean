import Lean
import Math.AttentionHead.RegroupAttention
import Math.AttentionHead.RegroupExample

#print axioms AttentionHead.Regroup.hessian
#print axioms AttentionHead.Regroup.scale
#print axioms AttentionHead.Regroup.compare
#print axioms AttentionHead.Regroup.masked_scaled
#print axioms AttentionHead.Regroup.mixed_bound
#print axioms AttentionHead.Regroup.masked_raw
#print axioms AttentionHead.Regroup.mixed_raw
#print axioms AttentionHead.Regroup.layer_step

#print axioms AttentionHead.Regroup.covers_zero
#print axioms AttentionHead.Regroup.advance
#print axioms AttentionHead.Regroup.normalized_layer
#print axioms AttentionHead.Regroup.step_compare

#print axioms AttentionHead.Regroup.network_majorized
#print axioms AttentionHead.Regroup.recurrence_compare

#print axioms AttentionHead.Regroup.smooth_margin
#print axioms AttentionHead.Regroup.smooth_margin_finite
#print axioms AttentionHead.Regroup.swiglu_margin
#print axioms AttentionHead.Regroup.state_mono
#print axioms AttentionHead.Regroup.theta_le_paper
#print axioms AttentionHead.Regroup.theta_caps_le_paper
#print axioms AttentionHead.Regroup.swiglu_margin_caps
#print axioms AttentionHead.Regroup.swiglu_margin_finite

#print axioms AttentionHead.Regroup.Budgets.padded_targets
#print axioms AttentionHead.Regroup.Budgets.weight_cube
#print axioms AttentionHead.Regroup.Budgets.delta_max
#print axioms AttentionHead.Regroup.Budgets.delta_box
#print axioms AttentionHead.Regroup.Budgets.exp_box
#print axioms AttentionHead.Regroup.Budgets.length_ok
#print axioms AttentionHead.Regroup.Budgets.endpoints
#print axioms AttentionHead.Regroup.Budgets.theta_boxes
#print axioms AttentionHead.Regroup.Budgets.bounds
#print axioms AttentionHead.Regroup.Budgets.rounding
#print axioms AttentionHead.Regroup.Budgets.model_delta
#print axioms AttentionHead.Regroup.Budgets.model_caps
#print axioms AttentionHead.Regroup.Budgets.decoder_bounds
#print axioms AttentionHead.Regroup.Budgets.certified

open Lean

-- Compare all network inputs, including typeclass arguments.
private def checkInputs (before after : Name) (normalized : Bool)
    (swap : Option (Name × Name) := none) : MetaM Unit := do
  let old ← getConstInfo before
  let new ← getConstInfo after
  unless old.levelParams.length == new.levelParams.length do
    throwError "different universe counts"
  -- Align generated universe names before comparing dependent argument types.
  let mut lhs := old.type
  let mut rhs := new.type.instantiateLevelParams new.levelParams (old.levelParams.map Level.param)
  let mut count : Nat := 0
  while lhs.isForall && rhs.isForall do
    unless lhs.bindingInfo! == rhs.bindingInfo! do
      throwError "different binder at {lhs.bindingName!}"
    if lhs.bindingDomain! != rhs.bindingDomain! then
      -- Fin's zero index contains a separately generated proof of 0 < L + 1.
      -- Check the entire radius proposition under the same preceding binders.
      unless lhs.bindingName! == `hρ₀ do throwError "different input at {lhs.bindingName!}"
      let left := lhs.bindingDomain!
      let right := rhs.bindingDomain!
      let valid ← Meta.forallTelescope old.type fun xs _ => do
        let args := xs.extract 0 count
        Meta.isDefEq (left.instantiateRev args) (right.instantiateRev args)
      unless valid do throwError "different initial radius assumption"
    lhs := lhs.bindingBody!
    rhs := rhs.bindingBody!
    count := count + 1
  if let some (src, dst) := swap then
    -- Change only the named coefficient function in the original conclusion.
    let expected := lhs.replace fun e =>
      if e.isConstOf src then some (mkConst dst) else none
    unless count != 0 && expected != lhs && expected == rhs do
      throwError "{after}: unexpected change in the theorem statement"
    logInfo m!"{after}: identical inputs ({count} binders), only {src} changed"
    return
  unless count != 0 && lhs.isLet && rhs.isLet do
    throwError "different input counts or unexpected conclusion"
  while rhs.isLet do
    rhs := rhs.letBody!
  if normalized then
    -- Only the coefficient triple and its incoming invariant may follow.
    unless rhs.isForall && rhs.bindingBody!.isForall do
      throwError "expected coefficient state and invariant"
    let implication := rhs.bindingBody!
    unless implication.bindingDomain!.isAppOf ``AttentionHead.Regroup.Covers &&
        implication.bindingBody!.isAppOf ``AttentionHead.Regroup.Covers do
      throwError "expected Covers → Covers"
  else
    unless rhs.isAppOf ``And do throwError "expected layer bounds"
  logInfo m!"{after}: identical network inputs ({count} binders)"

open AttentionHead in
run_meta do
  let recSwap := some (``smoothMLPPaperRecurrence, ``Regroup.recurrence)
  let stateSwap := some (``PaperCoefficients.state, ``Regroup.state)
  checkInputs ``AttentionHead.causalMaskedLayer_fourPoint_envelope_step
    ``AttentionHead.Regroup.layer_step false
  checkInputs ``AttentionHead.causalSmoothMLPLayer_fourPoint_envelope_step
    ``AttentionHead.Regroup.normalized_layer true
  checkInputs ``AttentionHead.causalSmoothMLPNetworkFourPoint_majorized_by_sequence
    ``AttentionHead.Regroup.network_majorized false recSwap
  checkInputs ``pcSmoothMLPDecoder_margin_bound ``Regroup.smooth_margin false recSwap
  checkInputs ``FiniteCausalSmoothMLPData.pcSmoothMLPDecoder_margin_bound_finite
    ``Regroup.smooth_margin_finite false recSwap
  checkInputs ``pcSwiGLUDecoder_margin_bound ``Regroup.swiglu_margin false
    (some (``swigluTheta, ``Regroup.theta))
  checkInputs ``FiniteCausalSwiGLUData.pcSwiGLUDecoder_margin_coordinate_caps
    ``Regroup.swiglu_margin_caps false stateSwap
  checkInputs ``FiniteCausalSwiGLUData.pcSwiGLUDecoder_margin_finite_coordinate
    ``Regroup.swiglu_margin_finite false stateSwap
  checkInputs ``FiniteCausalDecoderData.pcDecoder_margin_bound_finite
    ``Regroup.attention_margin false (some (``layerRecurrenceSequence, ``Regroup.attentionRecurrence))
