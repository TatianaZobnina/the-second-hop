/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.Key
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.BigOperators.Field

/-!
# Gradient and Hessian actions

Directional gradient formulas, simultaneous derivatives, and the blockwise
full-head Hessian action.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Directional derivative of the complete head when the query is the state
at position `j`: the query contribution and all key/value contributions are
added. This is the gradient action used in estimate (G). -/
def head_gradient_action (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x e : ι → E) [DecidableEq ι] (j : ι) : E :=
  deriv (fun t : ℝ => output B V (x j + t • e j) x) 0 +
    ∑ k : ι, deriv (fun t : ℝ => output B V (x j)
      (Function.update x k (x k + t • e k))) 0

/-- Explicit softmax formula for the first-direction gradient action. -/
theorem head_gradient_action_formula (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x e : ι → E) [DecidableEq ι] (j : ι) :
    head_gradient_action B V x e j =
      (∑ k : ι, (weight B (x j) x k * (B (e j)) (x k)) •
        (V (x k) - output B V (x j) x)) +
      (∑ k : ι, weight B (x j) x k •
        (V (e k) + (B (x j)) (e k) •
          (V (x k) - output B V (x j) x))) := by
  rw [head_gradient_action, output_query_deriv]
  simp_rw [output_key_deriv]

/-- Query-variable contribution to the first-direction gradient. -/
def head_query_gradient_part (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a : ι → E) (j : ι) : E :=
  ∑ k : ι, (weight B (x j) x k * (B (a j)) (x k)) •
    (V (x k) - output B V (x j) x)

/-- Key/value-variable contribution to the first-direction gradient. -/
def head_key_gradient_part (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a : ι → E) (j : ι) : E :=
  ∑ k : ι, weight B (x j) x k •
    (V (a k) + (B (x j)) (a k) •
      (V (x k) - output B V (x j) x))

/-- The gradient action splits into the query and key/value contributions. -/
theorem head_gradient_action_eq_parts (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a : ι → E) [DecidableEq ι] (j : ι) :
    head_gradient_action B V x a j =
      head_query_gradient_part B V x a j + head_key_gradient_part B V x a j := by
  rw [head_gradient_action_formula, head_query_gradient_part, head_key_gradient_part]

omit [Fintype ι] [Nonempty ι] in
-- The derivative statement needs only the function data; finite enumeration
-- is reconstructed locally for the proof's finite-sum derivative lemma.
set_option linter.style.haveILetI false in
/-- A single bilinear logit derivative when both its query and key state
change along affine paths. -/
theorem logit_simultaneous_hasDerivAt (B : BilinearLogit (E := E))
    [Finite ι] (q v : E) (x w : ι → E) (k : ι) :
    HasDerivAt (fun t : ℝ => (B (q + t • v)) (x k + t • w k))
      ((B v) (x k) + (B q) (w k)) 0 := by
  classical
  letI : Fintype ι := Fintype.ofFinite ι
  have hquery : HasDerivAt
      (fun t : ℝ => (B (q + t • v)) (x k)) ((B v) (x k)) 0 := by
    simpa using logit_query_hasDerivAt B q v (fun _ : ι => x k) k
  have hextra : HasDerivAt
      (fun t : ℝ => (B (q + t • v)) (w k)) ((B v) (w k)) 0 := by
    simpa using logit_query_hasDerivAt B q v (fun _ : ι => w k) k
  have hid : HasDerivAt (fun t : ℝ => t) 1 0 := hasDerivAt_id (x := (0 : ℝ))
  have hsum := hquery.add (hid.mul hextra)
  have hfun : (fun t : ℝ => (B (q + t • v)) (x k + t • w k)) =
      fun t => (B (q + t • v)) (x k) +
        t * (B (q + t • v)) (w k) := by
    funext t
    simp [map_add, map_smul, smul_eq_mul]
  rw [hfun]
  convert hsum using 1; simp

/-- Softmax-weight derivative when query and all key states move together.
The logit direction combines the query and key contributions. -/
theorem weight_simultaneous_hasDerivAt (B : BilinearLogit (E := E))
    (q v : E) (x w : ι → E) (k : ι) :
    HasDerivAt (fun t : ℝ => weight B (q + t • v)
      (fun m => x m + t • w m) k)
      (weight B q x k *
        ((B v) (x k) + (B q) (w k) -
          ∑ m : ι, weight B q x m *
            ((B v) (x m) + (B q) (w m)))) 0 := by
  have hds : ∀ m, HasDerivAt
      (fun t : ℝ => (B (q + t • v)) (x m + t • w m))
      ((B v) (x m) + (B q) (w m)) 0 := fun m =>
        logit_simultaneous_hasDerivAt B q v x w m
  have h := softmaxWeight_deriv
    (fun m t => (B (q + t • v)) (x m + t • w m))
    (fun m => (B v) (x m) + (B q) (w m)) hds k
  simpa [weight, partition, softmaxWeight] using h

/-- Derivative formula for the actual simultaneous perturbation of the query
and every key/value state. The logit direction is the sum of its query and
key contributions. -/
theorem output_simultaneous_hasDerivAt (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x e : ι → E) (j : ι) :
    HasDerivAt (fun t : ℝ => output B V (x j + t • e j)
      (fun k => x k + t • e k))
      (∑ k : ι,
        ((weight B (x j) x k *
          ((B (e j)) (x k) + (B (x j)) (e k) -
            ∑ m : ι, weight B (x j) x m *
              ((B (e j)) (x m) + (B (x j)) (e m)))) • V (x k) +
          weight B (x j) x k • V (e k))) 0 := by
  let xPath : ℝ → ι → E := fun t k => x k + t • e k
  have hlogit (k : ι) : HasDerivAt
      (fun t : ℝ => (B (x j + t • e j)) (xPath t k))
      ((B (e j)) (x k) + (B (x j)) (e k)) 0 := by
    simpa [xPath] using logit_simultaneous_hasDerivAt B (x j) (e j) x e k
  have hweight (k : ι) : HasDerivAt
      (fun t : ℝ => weight B (x j + t • e j) (xPath t) k)
      (weight B (x j) x k *
        ((B (e j)) (x k) + (B (x j)) (e k) -
          ∑ m : ι, weight B (x j) x m *
            ((B (e j)) (x m) + (B (x j)) (e m)))) 0 := by
    simpa [xPath] using weight_simultaneous_hasDerivAt B (x j) (e j) x e k
  have hvalue (k : ι) : HasDerivAt
      (fun t : ℝ => V (xPath t k)) (V (e k)) 0 := by
    have hid : HasDerivAt (fun t : ℝ => t • V (e k)) (V (e k)) 0 := by
      simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const (V (e k))
    have h := hid.const_add (V (x k))
    convert h using 1; simp [xPath, map_add, map_smul]
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ k : ι, weight B (x j + t • e j) (xPath t) k • V (xPath t k))
      (∑ k : ι,
        ((weight B (x j) x k *
          ((B (e j)) (x k) + (B (x j)) (e k) -
            ∑ m : ι, weight B (x j) x m *
              ((B (e j)) (x m) + (B (x j)) (e m)))) • V (x k) +
          weight B (x j) x k • V (e k))) 0 := by
    have hterms := HasDerivAt.fun_sum (u := Finset.univ)
      (fun k hk => (hweight k).smul (hvalue k))
    convert hterms using 1; simp [xPath, add_comm]
  simpa [output, xPath] using hsum

/-- Directional change of the logits when the query and all states move. -/
def head_logit_motion (B : BilinearLogit (E := E))
    (x b : ι → E) (j k : ι) : ℝ :=
  (B (b j)) (x k) + (B (x j)) (b k)

/-- Directional change of a softmax weight along the full state path. -/
def head_weight_motion (B : BilinearLogit (E := E))
    (x b : ι → E) (j k : ι) : ℝ :=
  weight B (x j) x k *
    (head_logit_motion B x b j k -
      ∑ m : ι, weight B (x j) x m * head_logit_motion B x b j m)

omit [Nonempty ι] in
/-- The centered logit motion splits into its query and key contributions.
This is the scalar expansion used when collecting the D3 and D4 terms. -/
theorem head_weight_motion_eq_query_add_key
    (B : BilinearLogit (E := E)) (x b : ι → E) (j k : ι) :
    head_weight_motion B x b j k =
      weight B (x j) x k *
        (((B (b j)) (x k) -
            ∑ m : ι, weight B (x j) x m * (B (b j)) (x m)) +
          ((B (x j)) (b k) -
            ∑ m : ι, weight B (x j) x m * (B (x j)) (b m))) := by
  unfold head_weight_motion head_logit_motion
  have hsplit :
      (∑ m : ι, weight B (x j) x m *
        ((B (b j)) (x m) + (B (x j)) (b m))) =
      (∑ m : ι, weight B (x j) x m * (B (b j)) (x m)) +
        (∑ m : ι, weight B (x j) x m * (B (x j)) (b m)) := by
    calc
      _ = ∑ m : ι, (weight B (x j) x m * (B (b j)) (x m) +
          weight B (x j) x m * (B (x j)) (b m)) := by
        apply Finset.sum_congr rfl
        intro m hm
        ring
      _ = _ := by rw [Finset.sum_add_distrib]
  rw [hsplit]
  ring

/-- Actual output derivative along the full state path. -/
def head_output_motion (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x b : ι → E) (j : ι) : E :=
  deriv (fun u : ℝ => output B V (x j + u • b j)
    (fun k => x k + u • b k)) 0

/-- Derivative formula for the query-gradient contribution as the base state
moves along `b`. The softmax part uses the simultaneous weight derivative. -/
def head_query_gradient_part_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    ((head_weight_motion B x b j k * (B (a j)) (x k) +
      weight B (x j) x k * (B (a j)) (b k)) •
        (V (x k) - output B V (x j) x) +
      (weight B (x j) x k * (B (a j)) (x k)) •
        (V (b k) - head_output_motion B V x b j))

omit [Nonempty ι] in
/-- Split the derivative of the query-gradient contribution into the query
logit/value part and the key-logit part. The resulting two sums are the
pieces to be centered into D3 and D4. -/
theorem head_query_gradient_part_deriv_eq_query_add_key
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_query_gradient_part_deriv B V x a b j =
      (∑ k : ι,
        (((weight B (x j) x k *
          ((B (b j)) (x k) -
            ∑ m : ι, weight B (x j) x m * (B (b j)) (x m)) *
          (B (a j)) (x k) +
          weight B (x j) x k * (B (a j)) (b k)) •
            (V (x k) - output B V (x j) x) +
          (weight B (x j) x k * (B (a j)) (x k)) •
            (V (b k) - head_output_motion B V x b j))) +
      (∑ k : ι,
        (weight B (x j) x k *
          ((B (x j)) (b k) -
            ∑ m : ι, weight B (x j) x m * (B (x j)) (b m)) *
          (B (a j)) (x k)) •
          (V (x k) - output B V (x j) x))) := by
  unfold head_query_gradient_part_deriv
  simp only [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  rw [head_weight_motion_eq_query_add_key]
  module

theorem head_query_gradient_part_hasDerivAt
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    HasDerivAt (fun u : ℝ => head_query_gradient_part B V
      (fun k => x k + u • b k) a j)
      (head_query_gradient_part_deriv B V x a b j) 0 := by
  let xPath : ℝ → ι → E := fun u k => x k + u • b k
  have hweight (k : ι) : HasDerivAt
      (fun u : ℝ => weight B (x j + u • b j) (xPath u) k)
      (head_weight_motion B x b j k) 0 := by
    simpa [xPath, head_weight_motion, head_logit_motion] using
      weight_simultaneous_hasDerivAt B (x j) (b j) x b k
  have hlogit (k : ι) : HasDerivAt
      (fun u : ℝ => (B (a j)) (xPath u k))
      ((B (a j)) (b k)) 0 := by
    have hid : HasDerivAt (fun u : ℝ => u) 1 0 := hasDerivAt_id (x := (0 : ℝ))
    have h := hid.const_mul ((B (a j)) (b k))
    have h' := h.const_add ((B (a j)) (x k))
    convert h' using 1 <;>
      simp [xPath, map_add, map_smul, smul_eq_mul, mul_comm]
  have hout := output_simultaneous_hasDerivAt B V x b j
  have hvalue (k : ι) : HasDerivAt
      (fun u : ℝ => V (xPath u k)) (V (b k)) 0 := by
    have hid : HasDerivAt (fun u : ℝ => u • V (b k)) (V (b k)) 0 := by
      simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const (V (b k))
    have h := hid.const_add (V (x k))
    have hfun : (fun u : ℝ => V (xPath u k)) =
        fun u => V (x k) + u • V (b k) := by
      funext u
      simp [xPath, map_add, map_smul]
    rw [hfun]
    exact h
  have hcenter (k : ι) : HasDerivAt
      (fun u : ℝ => (V (x k) + u • V (b k)) -
        output B V (x j + u • b j) (xPath u))
      (V (b k) - head_output_motion B V x b j) 0 := by
    have hsub := (hvalue k).sub hout
    unfold head_output_motion
    rw [(output_simultaneous_hasDerivAt B V x b j).deriv]
    convert hsub using 1; ext u; simp [xPath, map_add, map_smul]
  have hcoef (k : ι) : HasDerivAt
      (fun u : ℝ => weight B (x j + u • b j) (xPath u) k *
        (B (a j)) (xPath u k))
      (head_weight_motion B x b j k * (B (a j)) (x k) +
        weight B (x j) x k * (B (a j)) (b k)) 0 := by
    convert (hweight k).mul (hlogit k) using 1
    simp [xPath, head_weight_motion, head_logit_motion]
  have hsum : HasDerivAt
      (fun u : ℝ => ∑ k : ι,
        (weight B (x j + u • b j) (xPath u) k *
          (B (a j)) (xPath u k)) •
          (V (xPath u k) - output B V (x j + u • b j) (xPath u)))
      (head_query_gradient_part_deriv B V x a b j) 0 := by
    have hterms := HasDerivAt.fun_sum (u := Finset.univ)
      (fun k hk => (hcoef k).smul (hcenter k))
    simpa [head_query_gradient_part_deriv, head_weight_motion,
      head_logit_motion, xPath, map_add, map_smul, add_comm, add_left_comm, add_assoc] using hterms
  convert hsum using 1; simp [head_query_gradient_part, xPath]

/-- Derivative formula for the key/value contribution as the base state moves.
It accounts for the changing softmax weight, query/key logit, values, and
centered output. -/
def head_key_gradient_part_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    (head_weight_motion B x b j k •
      (V (a k) + (B (x j)) (a k) • (V (x k) - output B V (x j) x)) +
    weight B (x j) x k •
      ((B (b j)) (a k) • (V (x k) - output B V (x j) x) +
        (B (x j)) (a k) • (V (b k) - head_output_motion B V x b j)))

/-- Query-logit-weight part of the derivative of the key/value gradient. -/
def head_key_gradient_query_weight_part (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    ((weight B (x j) x k *
      ((B (b j)) (x k) -
        ∑ m : ι, weight B (x j) x m * (B (b j)) (x m))) •
      (V (a k) + (B (x j)) (a k) • (V (x k) - output B V (x j) x)) +
    weight B (x j) x k •
      ((B (b j)) (a k) • (V (x k) - output B V (x j) x) +
        (B (x j)) (a k) • (V (b k) - head_output_motion B V x b j)))

/-- Key-logit-weight part of the derivative of the key/value gradient. -/
def head_key_gradient_key_weight_part (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    (weight B (x j) x k *
      ((B (x j)) (b k) -
        ∑ m : ι, weight B (x j) x m * (B (x j)) (b m))) •
      (V (a k) + (B (x j)) (a k) • (V (x k) - output B V (x j) x))

omit [Nonempty ι] in
/-- Split the derivative of the key/value-gradient contribution into the
query-logit and key-logit parts of the changing softmax weights. -/
theorem head_key_gradient_part_deriv_eq_query_add_key
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_part_deriv B V x a b j =
      head_key_gradient_query_weight_part B V x a b j +
        head_key_gradient_key_weight_part B V x a b j := by
  unfold head_key_gradient_part_deriv head_key_gradient_query_weight_part
    head_key_gradient_key_weight_part
  simp only [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  rw [head_weight_motion_eq_query_add_key]
  module

set_option maxHeartbeats 800000 in
-- The nested product and finite-sum derivative expansion exceeds Lean's
-- default heartbeat budget during normalization of the collected terms.
theorem head_key_gradient_part_hasDerivAt
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    HasDerivAt (fun u : ℝ => head_key_gradient_part B V
      (fun k => x k + u • b k) a j)
      (head_key_gradient_part_deriv B V x a b j) 0 := by
  let xPath : ℝ → ι → E := fun u k => x k + u • b k
  have hweight (k : ι) : HasDerivAt
      (fun u : ℝ => weight B (x j + u • b j) (xPath u) k)
      (head_weight_motion B x b j k) 0 := by
    simpa [xPath, head_weight_motion, head_logit_motion] using
      weight_simultaneous_hasDerivAt B (x j) (b j) x b k
  have hlogit (k : ι) : HasDerivAt
      (fun u : ℝ => (B (x j + u • b j)) (a k))
      ((B (b j)) (a k)) 0 := by
    simpa using logit_query_hasDerivAt B (x j) (b j) a k
  have hout := output_simultaneous_hasDerivAt B V x b j
  have hvalue (k : ι) : HasDerivAt
      (fun u : ℝ => V (xPath u k)) (V (b k)) 0 := by
    have hid : HasDerivAt (fun u : ℝ => u • V (b k)) (V (b k)) 0 := by
      simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const (V (b k))
    have h := hid.const_add (V (x k))
    have hfun : (fun u : ℝ => V (xPath u k)) =
        fun u => V (x k) + u • V (b k) := by
      funext u
      simp [xPath, map_add, map_smul]
    rw [hfun]
    exact h
  have hcenter (k : ι) : HasDerivAt
      (fun u : ℝ => (V (x k) + u • V (b k)) -
        output B V (x j + u • b j) (xPath u))
      (V (b k) - head_output_motion B V x b j) 0 := by
    have hsub := (hvalue k).sub hout
    unfold head_output_motion
    rw [(output_simultaneous_hasDerivAt B V x b j).deriv]
    convert hsub using 1; ext u; simp [xPath, map_add, map_smul]
  have hinner (k : ι) : HasDerivAt
      (fun u : ℝ => V (a k) +
        (B (x j + u • b j)) (a k) •
          (V (xPath u k) - output B V (x j + u • b j) (xPath u)))
      ((B (b j)) (a k) • (V (x k) - output B V (x j) x) +
        (B (x j)) (a k) • (V (b k) - head_output_motion B V x b j)) 0 := by
    have hcenter' : HasDerivAt
        (fun u : ℝ => V (xPath u k) - output B V (x j + u • b j) (xPath u))
        (V (b k) - head_output_motion B V x b j) 0 := by
      convert hcenter k using 1; ext u; simp [xPath, map_add, map_smul]
    have hprod := (hlogit k).smul hcenter'
    have hsum := hprod.const_add (V (a k))
    convert hsum using 1
    simp [xPath, head_output_motion]
    module
  have hterm (k : ι) : HasDerivAt
      (fun u : ℝ => weight B (x j + u • b j) (xPath u) k •
        (V (a k) + (B (x j + u • b j)) (a k) •
          (V (xPath u k) - output B V (x j + u • b j) (xPath u))))
      (head_weight_motion B x b j k •
        (V (a k) + (B (x j)) (a k) • (V (x k) - output B V (x j) x)) +
        weight B (x j) x k •
          ((B (b j)) (a k) • (V (x k) - output B V (x j) x) +
            (B (x j)) (a k) • (V (b k) - head_output_motion B V x b j))) 0 := by
    convert (hweight k).smul (hinner k) using 1
    simp [xPath, zero_smul, add_zero]
    module
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun k hk => hterm k)
  simpa [head_key_gradient_part_deriv, head_key_gradient_part,
    xPath, zero_smul, add_zero] using hsum

/-- The derivative of the complete gradient action is the sum of its query
and key/value derivatives. -/
theorem head_gradient_action_hasDerivAt
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    HasDerivAt (fun u : ℝ => head_gradient_action B V
      (fun k => x k + u • b k) a j)
      (head_query_gradient_part_deriv B V x a b j +
        head_key_gradient_part_deriv B V x a b j) 0 := by
  have hq := head_query_gradient_part_hasDerivAt B V x a b j
  have hk := head_key_gradient_part_hasDerivAt B V x a b j
  have hsum := hq.add hk
  have hfun : (fun u : ℝ => head_gradient_action B V
      (fun k => x k + u • b k) a j) =
      fun u => head_query_gradient_part B V (fun k => x k + u • b k) a j +
        head_key_gradient_part B V (fun k => x k + u • b k) a j := by
    funext u
    exact head_gradient_action_eq_parts B V (fun k => x k + u • b k) a j
  rw [hfun]
  exact hsum

/-- The simultaneous directional derivative decomposes into the query
derivative and the sum of the key/value derivatives. -/
theorem head_gradient_action_eq_simultaneous_deriv
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x e : ι → E) [DecidableEq ι] (j : ι) :
    head_gradient_action B V x e j =
      deriv (fun t : ℝ => output B V (x j + t • e j)
        (fun k => x k + t • e k)) 0 := by
  rw [head_gradient_action, output_query_deriv]
  simp_rw [output_key_deriv]
  rw [(output_simultaneous_hasDerivAt B V x e j).deriv]
  let α : ι → ℝ := fun k => weight B (x j) x k
  let g : ι → ℝ := fun k => (B (e j)) (x k)
  let h : ι → ℝ := fun k => (B (x j)) (e k)
  have hcov := centered_weighted_sum_eq_covariance α
    (fun k => g k + h k) (fun k => V (x k))
  have hcov' :
      (∑ k : ι, (α k * (g k + h k -
        ∑ m : ι, α m * (g m + h m))) • V (x k)) =
        ∑ k : ι, (α k * (g k + h k)) •
          (V (x k) - output B V (x j) x) := by
    simpa [α, g, h, output] using hcov
  dsimp [α, g, h] at hcov'
  rw [Finset.sum_add_distrib]
  rw [hcov']
  simp only [Finset.sum_add_distrib, add_smul, mul_add, mul_smul,
    smul_add, output]
  module

/-- The output-motion abbreviation is the gradient action in the same
direction. This lets the block formulas be rewritten using the explicit
first-order gradient formula. -/
theorem head_output_motion_eq_gradient_action
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x b : ι → E) [DecidableEq ι] (j : ι) :
    head_output_motion B V x b j = head_gradient_action B V x b j := by
  exact (head_gradient_action_eq_simultaneous_deriv B V x b j).symm

/-- Explicit split of the full output motion into its query and key/value
contributions. -/
theorem head_output_motion_eq_parts
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x b : ι → E) (j : ι) :
    head_output_motion B V x b j =
      head_query_gradient_part B V x b j + head_key_gradient_part B V x b j := by
  classical
  rw [head_output_motion_eq_gradient_action, head_gradient_action_eq_parts]

/-- The softmax-weighted centered values have zero mean. Here the centered
vectors used in the derivative algebra satisfy the hypothesis of
`weighted_mean_times_centered_coeff_sum` by the definition of `output`. -/
theorem head_output_centered_values_sum_eq_zero
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x : ι → E) (j : ι) :
    ∑ k : ι, weight B (x j) x k •
      (V (x k) - output B V (x j) x) = 0 := by
  calc
    ∑ k : ι, weight B (x j) x k •
        (V (x k) - output B V (x j) x) =
      (∑ k : ι, weight B (x j) x k • V (x k)) -
        (∑ k : ι, weight B (x j) x k) • output B V (x j) x := by
          simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul]
    _ = 0 := by
      rw [sum_weight_eq_one]
      simp [output]

/-- In the query-gradient expansion, the key-logit mean multiplies a
centered query-direction value sum. The centering condition follows exactly
from the softmax definition of the head output. -/
theorem head_key_mean_query_centering
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    (∑ k : ι, (weight B (x j) x k * (B (x j)) (b k)) •
      (∑ m : ι, (weight B (x j) x m *
        ((B (a j)) (x m) -
          ∑ n : ι, weight B (x j) x n * (B (a j)) (x n))) •
            (V (x m) - output B V (x j) x))) =
      (∑ k : ι, weight B (x j) x k * (B (x j)) (b k)) •
        (∑ m : ι, (weight B (x j) x m * (B (a j)) (x m)) •
          (V (x m) - output B V (x j) x)) := by
  apply weighted_mean_times_centered_coeff_sum
  exact head_output_centered_values_sum_eq_zero B V x j

/-- Expand the full output motion into query-logit, key-logit, and value
motion sums, using centered output deviations. -/
theorem head_output_motion_eq_logit_value_parts
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x b : ι → E) (j : ι) :
    head_output_motion B V x b j =
      (∑ k : ι,
        (weight B (x j) x k * (B (b j)) (x k)) •
          (V (x k) - output B V (x j) x)) +
      (∑ k : ι, weight B (x j) x k • V (b k)) +
      (∑ k : ι,
        (weight B (x j) x k * (B (x j)) (b k)) •
          (V (x k) - output B V (x j) x)) := by
  classical
  rw [head_output_motion_eq_parts]
  simp only [head_query_gradient_part, head_key_gradient_part,
    Finset.sum_add_distrib, smul_add]
  simp only [mul_smul]
  module

/-- Estimate (G), including the fact that the state at `j` changes both the
query and its own key/value state. -/
theorem head_gradient_action_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x e : ι → E) [DecidableEq ι] (j : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖head_gradient_action B V x e j‖ ≤
      2 * R * β * ρ ^ 2 * ‖e j‖ +
        R * (1 + 2 * β * ρ ^ 2) *
          ∑ k : ι, weight B (x j) x k * ‖e k‖ := by
  let q := x j
  let c := 1 + 2 * β * ρ ^ 2
  have hquery : ‖deriv (fun t : ℝ => output B V (q + t • e j) x) 0‖ ≤
      2 * R * β * ρ ^ 2 * ‖e j‖ := by
    rw [output_query_deriv]
    have hcenter (k : ι) : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
      have hvx : ‖V (x k)‖ ≤ R * ρ := by
        calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
          _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
      have hout := output_norm_le B V q x R ρ hR hρ hV hx
      calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
        _ ≤ R * ρ + R * ρ := add_le_add hvx hout
        _ = 2 * R * ρ := by ring
    have hlogit (k : ι) : |(B (e j)) (x k)| ≤ β * ‖e j‖ * ρ := by
      calc |(B (e j)) (x k)| = ‖(B (e j)) (x k)‖ := (Real.norm_eq_abs _).symm
        _ ≤ β * ‖e j‖ * ρ := by
          simpa [mul_assoc] using (logit_norm_le B (e j) (x k) β ‖e j‖ ρ
            hβ (norm_nonneg _) hρ hB (by rfl) (hx k))
    have hweight (k : ι) : 0 ≤ weight B q x k := le_of_lt (weight_pos B q x k)
    calc
      ‖∑ k : ι, (weight B q x k * (B (e j)) (x k)) •
          (V (x k) - output B V q x)‖ ≤
        ∑ k : ι, ‖(weight B q x k * (B (e j)) (x k)) •
          (V (x k) - output B V q x)‖ := norm_sum_le _ _
      _ ≤ ∑ k : ι, weight B q x k * (β * ‖e j‖ * ρ) * (2 * R * ρ) := by
        apply Finset.sum_le_sum
        intro k hk
        rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hweight k)]
        calc
          weight B q x k * |(B (e j)) (x k)| * ‖V (x k) - output B V q x‖ ≤
            weight B q x k * (β * ‖e j‖ * ρ) * ‖V (x k) - output B V q x‖ := by
              exact mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left (hlogit k) (hweight k)) (norm_nonneg _)
          _ ≤ weight B q x k * (β * ‖e j‖ * ρ) * (2 * R * ρ) := by
              apply mul_le_mul_of_nonneg_left (hcenter k)
              exact mul_nonneg (hweight k)
                (mul_nonneg (mul_nonneg hβ (norm_nonneg _)) hρ)
      _ = 2 * R * β * ρ ^ 2 * ‖e j‖ := by
        calc
          _ = (∑ k : ι, weight B q x k) *
              ((β * ‖e j‖ * ρ) * (2 * R * ρ)) := by
            rw [Finset.sum_mul]
            apply Finset.sum_congr rfl
            intro k hk
            ring
          _ = 2 * R * β * ρ ^ 2 * ‖e j‖ := by
            rw [sum_weight_eq_one]
            ring
  have hkey (k : ι) :
      ‖deriv (fun t : ℝ => output B V q
        (Function.update x k (x k + t • e k))) 0‖ ≤
        R * c * weight B q x k * ‖e k‖ := by
    rw [output_key_deriv]
    have hVek : ‖V (e k)‖ ≤ R * ‖e k‖ := by
      calc ‖V (e k)‖ ≤ ‖V‖ * ‖e k‖ := V.le_opNorm _
        _ ≤ R * ‖e k‖ := mul_le_mul hV (le_rfl) (norm_nonneg _) hR
    have hcenter : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
      have hvx : ‖V (x k)‖ ≤ R * ρ := by
        calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
          _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
      have hout := output_norm_le B V q x R ρ hR hρ hV hx
      calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
        _ ≤ R * ρ + R * ρ := add_le_add hvx hout
        _ = 2 * R * ρ := by ring
    have hlam : |(B q) (e k)| ≤ β * ρ * ‖e k‖ := by
      calc |(B q) (e k)| = ‖(B q) (e k)‖ := (Real.norm_eq_abs _).symm
        _ ≤ β * ρ * ‖e k‖ := by
          simpa [mul_assoc] using (logit_norm_le B q (e k) β ρ ‖e k‖
            hβ hρ (norm_nonneg _) hB (hx j) (by rfl))
    have hα : 0 ≤ weight B q x k := le_of_lt (weight_pos B q x k)
    calc
      ‖weight B q x k • (V (e k) + ((B q) (e k)) •
          (V (x k) - output B V q x))‖ ≤
        weight B q x k * (‖V (e k)‖ + |(B q) (e k)| *
          ‖V (x k) - output B V q x‖) := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα]
            apply mul_le_mul_of_nonneg_left _ hα
            calc
              ‖V (e k) + ((B q) (e k)) • (V (x k) - output B V q x)‖ ≤
                ‖V (e k)‖ + ‖((B q) (e k)) • (V (x k) - output B V q x)‖ := norm_add_le _ _
              _ = ‖V (e k)‖ + |(B q) (e k)| * ‖V (x k) - output B V q x‖ := by
                rw [norm_smul, Real.norm_eq_abs]
      _ ≤ weight B q x k * (R * ‖e k‖ +
          (β * ρ * ‖e k‖) * (2 * R * ρ)) := by
        apply mul_le_mul_of_nonneg_left _ hα
        exact add_le_add hVek (mul_le_mul hlam hcenter (norm_nonneg _) (by positivity))
      _ = R * c * weight B q x k * ‖e k‖ := by
        dsimp [c]
        ring
  have hsumKey :
      (∑ k : ι, R * c * weight B (x j) x k * ‖e k‖) =
        R * c * ∑ k : ι, weight B (x j) x k * ‖e k‖ := by
    calc
      _ = ∑ k : ι, (R * c) * (weight B (x j) x k * ‖e k‖) := by
        apply Finset.sum_congr rfl
        intro k hk
        ring
      _ = _ := by rw [Finset.mul_sum]
  rw [head_gradient_action]
  calc
    ‖deriv (fun t : ℝ => output B V (x j + t • e j) x) 0 +
        ∑ k : ι, deriv (fun t : ℝ => output B V (x j)
          (Function.update x k (x k + t • e k))) 0‖ ≤
      ‖deriv (fun t : ℝ => output B V (x j + t • e j) x) 0‖ +
        ‖∑ k : ι, deriv (fun t : ℝ => output B V (x j)
          (Function.update x k (x k + t • e k))) 0‖ := norm_add_le _ _
    _ ≤ 2 * R * β * ρ ^ 2 * ‖e j‖ +
        ∑ k : ι, R * c * weight B (x j) x k * ‖e k‖ := by
      apply add_le_add hquery
      calc
        ‖∑ k : ι, deriv (fun t : ℝ => output B V (x j)
            (Function.update x k (x k + t • e k))) 0‖ ≤
          ∑ k : ι, ‖deriv (fun t : ℝ => output B V (x j)
            (Function.update x k (x k + t • e k))) 0‖ := norm_sum_le _ _
        _ ≤ ∑ k : ι, R * c * weight B (x j) x k * ‖e k‖ :=
          Finset.sum_le_sum (fun k hk => hkey k)
    _ = 2 * R * β * ρ ^ 2 * ‖e j‖ +
        R * c * ∑ k : ι, weight B (x j) x k * ‖e k‖ := by
      rw [← hsumKey]

/-- Estimate (G) for the actual full directional derivative at position `j`.
The state at `j` contributes through both the query and its key/value role. -/
theorem output_simultaneous_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x e : ι → E) (j : ι)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => output B V (x j + t • e j)
      (fun k => x k + t • e k)) 0‖ ≤
      2 * R * β * ρ ^ 2 * ‖e j‖ +
        R * (1 + 2 * β * ρ ^ 2) *
          ∑ k : ι, weight B (x j) x k * ‖e k‖ := by
  classical
  rw [← head_gradient_action_eq_simultaneous_deriv B V x e j]
  exact head_gradient_action_norm_le B V x e j R β ρ hR hβ hρ hV hB hx

/-- Softmax-weighted norm of a direction away from the query position. -/
@[expose]
def head_sigma (B : BilinearLogit (E := E)) (q : E) (x a : ι → E)
    [DecidableEq ι] (j : ι) : ℝ :=
  ∑ k : ι, if k = j then 0 else weight B q x k * ‖a k‖

/-- The scalar right-hand side in the paper's Hessian estimate (H). -/
def head_hessian_bound (B : BilinearLogit (E := E)) (q : E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) (K σa σb : ℝ) : ℝ :=
  K * (4 * ‖a j‖ * ‖b j‖ + 2 * ‖a j‖ * σb +
    2 * ‖b j‖ * σa +
    (∑ k : ι, if k = j then 0 else
      weight B q x k * ‖a k‖ * ‖b k‖) + σa * σb)

/-- Bilinear block expansion of the full-head Hessian at position `j`.
The query uses the state at `j`, so the expansion includes its query blocks,
all query/key blocks, all diagonal key blocks, and ordered distinct-key blocks. -/
def head_hessian_action (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) : E :=
  deriv (fun u : ℝ => deriv (fun t : ℝ =>
    output B V (x j + t • a j + u • b j) x) 0) 0 +
  (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ =>
    output B V (x j + t • a j)
      (Function.update x k (x k + s • b k))) 0) 0) +
  (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ =>
    output B V (x j + t • b j)
      (Function.update x k (x k + s • a k))) 0) 0) +
  (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
    (Function.update x k (x k + t • b k + s • a k))) 0) 0) +
  (∑ k : ι, ∑ m : ι, if k ≠ m then
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
      (Function.update (Function.update x m (x m + t • b m)) k
        (x k + s • a k))) 0) 0 else 0)

/-- Explicit value of the query-query Hessian block (D3). -/
@[expose]
def head_hessian_query_query_formula (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    ((weight B (x j) x k *
      ((B (a j)) (x k) - ∑ m : ι, weight B (x j) x m * (B (a j)) (x m)) *
      ((B (b j)) (x k) - ∑ m : ι, weight B (x j) x m * (B (b j)) (x m))) -
      weight B (x j) x k *
        (∑ m : ι, weight B (x j) x m *
          ((B (b j)) (x m) - ∑ n : ι, weight B (x j) x n * (B (b j)) (x n)) *
          (B (a j)) (x m))) • V (x k)

/-- Explicit value of a query-key Hessian block (D4). -/
@[expose]
def head_hessian_query_key_formula (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j k : ι) : E :=
  (weight B (x j) x k *
    ((B (a j)) (x k) -
      ∑ m : ι, weight B (x j) x m * (B (a j)) (x m))) •
      (V (b k) + (B (x j)) (b k) • (V (x k) - output B V (x j) x)) -
  (weight B (x j) x k * (B (x j)) (b k)) •
    deriv (fun t : ℝ => output B V (x j + t • a j) x) 0 +
  (weight B (x j) x k * (B (a j)) (b k)) •
    (V (x k) - output B V (x j) x)

/-- Rewrite the query-key block (D4) so its query derivative is expressed
by the already defined query-gradient contribution. -/
theorem head_hessian_query_key_formula_eq_query_part
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j k : ι) :
    head_hessian_query_key_formula B V x a b j k =
      (weight B (x j) x k *
        ((B (a j)) (x k) -
          ∑ m : ι, weight B (x j) x m * (B (a j)) (x m))) •
        (V (b k) + (B (x j)) (b k) • (V (x k) - output B V (x j) x)) -
      (weight B (x j) x k * (B (x j)) (b k)) •
        head_query_gradient_part B V x a j +
      (weight B (x j) x k * (B (a j)) (b k)) •
        (V (x k) - output B V (x j) x) := by
  simp [head_hessian_query_key_formula, head_query_gradient_part,
    output_query_deriv]

/-- Sum the query-key block (D4) over key positions, factoring out the
query-gradient contribution from the key-logit mean term. -/
theorem head_hessian_query_key_sum_eq_centered
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    (∑ k : ι, head_hessian_query_key_formula B V x a b j k) =
      (∑ k : ι,
        (weight B (x j) x k *
          ((B (a j)) (x k) -
            ∑ m : ι, weight B (x j) x m * (B (a j)) (x m))) •
          (V (b k) + (B (x j)) (b k) •
            (V (x k) - output B V (x j) x))) -
      (∑ k : ι, weight B (x j) x k * (B (x j)) (b k)) •
        head_query_gradient_part B V x a j +
      (∑ k : ι,
        (weight B (x j) x k * (B (a j)) (b k)) •
          (V (x k) - output B V (x j) x)) := by
  simp only [head_hessian_query_key_formula_eq_query_part,
    Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_smul]

/-- Remainder left after extracting the reverse-order query-key block D4
from the query-logit-weight part. It contains value motion and the full
output motion; the query-gradient terms cancel with D4 positionwise. -/
noncomputable def head_key_gradient_query_weight_remainder
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) : E :=
  ∑ k : ι,
    ((weight B (x j) x k * (B (x j)) (a k)) • V (b k) -
      (weight B (x j) x k * (B (x j)) (a k)) • head_output_motion B V x b j +
      (weight B (x j) x k * (B (x j)) (a k)) •
        head_query_gradient_part B V x b j)

/-- Cancel the query-logit component from output motion in the retained
remainder, leaving the value and key-logit motion means. -/
theorem head_key_gradient_query_weight_remainder_eq_value_key_motion
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_query_weight_remainder B V x a b j =
      (∑ k : ι, (weight B (x j) x k * (B (x j)) (a k)) • V (b k)) -
      (∑ k : ι, weight B (x j) x k * (B (x j)) (a k)) •
        ((∑ k : ι, weight B (x j) x k • V (b k)) +
          (∑ k : ι, (weight B (x j) x k * (B (x j)) (b k)) •
            (V (x k) - output B V (x j) x))) := by
  classical
  let q : ι → ℝ := fun k => weight B (x j) x k * (B (x j)) (a k)
  let Q : E := head_query_gradient_part B V x b j
  let U : E := ∑ k : ι, weight B (x j) x k • V (b k)
  let H : E := ∑ k : ι,
    (weight B (x j) x k * (B (x j)) (b k)) •
      (V (x k) - output B V (x j) x)
  have hQ : head_query_gradient_part B V x b j = Q := rfl
  have hmotion : head_output_motion B V x b j = Q + U + H := by
    simpa [Q, U, H, head_query_gradient_part] using
      head_output_motion_eq_logit_value_parts B V x b j
  have hfactor : (∑ k : ι, q k) • Q = ∑ k : ι, q k • Q := by
    rw [Finset.sum_smul]
  have hU : (∑ k : ι, q k) • U = ∑ k : ι, q k • U := by
    rw [Finset.sum_smul]
  have hH : (∑ k : ι, q k) • H = ∑ k : ι, q k • H := by
    rw [Finset.sum_smul]
  unfold head_key_gradient_query_weight_remainder
  rw [hmotion, hQ]
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, smul_add]
  rw [← hfactor]
  rw [← hU, ← hH]
  abel

/-- The query-logit-weight part of the key/value derivative is the reverse
D4 sum plus the explicitly retained value/output-motion remainder. -/
theorem head_key_gradient_query_weight_part_eq_reverse_D4_add_remainder
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_query_weight_part B V x a b j =
      (∑ k : ι, head_hessian_query_key_formula B V x b a j k) +
        head_key_gradient_query_weight_remainder B V x a b j := by
  classical
  dsimp [head_key_gradient_query_weight_part,
    head_key_gradient_query_weight_remainder]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  rw [head_hessian_query_key_formula_eq_query_part]
  module

/-- Collect the key/value-gradient derivative into the reverse D4 sum and
the remaining key-key contribution. -/
theorem head_key_gradient_part_deriv_eq_reverse_D4_add_remainder
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_part_deriv B V x a b j =
      (∑ k : ι, head_hessian_query_key_formula B V x b a j k) +
        (head_key_gradient_query_weight_remainder B V x a b j +
          head_key_gradient_key_weight_part B V x a b j) := by
  rw [head_key_gradient_part_deriv_eq_query_add_key,
    head_key_gradient_query_weight_part_eq_reverse_D4_add_remainder]
  abel

omit [Nonempty ι] in
/-- Rewrite the centered key-logit part as a covariance against the
per-position key-gradient contribution. This is useful for collecting its
diagonal and off-diagonal key blocks. -/
theorem head_key_gradient_key_weight_part_eq_centered
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_key_weight_part B V x a b j =
      (∑ k : ι, (weight B (x j) x k * (B (x j)) (b k)) •
        (V (a k) + (B (x j)) (a k) •
          (V (x k) - output B V (x j) x))) -
      (∑ k : ι, weight B (x j) x k * (B (x j)) (b k)) •
        (∑ k : ι, weight B (x j) x k •
          (V (a k) + (B (x j)) (a k) •
            (V (x k) - output B V (x j) x))) := by
  let α : ι → ℝ := fun k => weight B (x j) x k
  let h : ι → ℝ := fun k => (B (x j)) (b k)
  let u : ι → E := fun k =>
    V (a k) + (B (x j)) (a k) • (V (x k) - output B V (x j) x)
  have hcov := centered_weighted_sum_eq_covariance α h u
  simpa [head_key_gradient_key_weight_part, α, h, u,
    Finset.sum_sub_distrib, Finset.sum_smul, smul_sub,
    Finset.sum_add_distrib, smul_add] using hcov

omit [Nonempty ι] in
/-- Split the centered key-weight covariance into its value-motion and
centered-output components. These match two of the factored D6 terms. -/
theorem head_key_gradient_key_weight_part_eq_value_output_covariances
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_key_weight_part B V x a b j =
      ((∑ k : ι, (weight B (x j) x k * (B (x j)) (b k)) • V (a k)) -
        (∑ k : ι, weight B (x j) x k * (B (x j)) (b k)) •
          (∑ k : ι, weight B (x j) x k • V (a k))) +
      ((∑ k : ι, (weight B (x j) x k * (B (x j)) (b k) *
          (B (x j)) (a k)) • (V (x k) - output B V (x j) x)) -
        (∑ k : ι, weight B (x j) x k * (B (x j)) (b k)) •
          (∑ k : ι, (weight B (x j) x k * (B (x j)) (a k)) •
            (V (x k) - output B V (x j) x))) := by
  rw [head_key_gradient_key_weight_part_eq_centered]
  simp only [Finset.sum_add_distrib, smul_add, smul_smul]
  module

omit [NormedSpace ℝ E] [Nonempty ι] in
/-- Explicit value of a diagonal key-key Hessian block (D5). -/
theorem sum_off_diagonal_eq_sum_sub_diagonal
    (f : ι → ι → E) [DecidableEq ι] :
    (∑ k : ι, ∑ m : ι, if k ≠ m then f k m else 0) =
      (∑ k : ι, ∑ m : ι, f k m) - ∑ k : ι, f k k := by
  classical
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  have hfilter : Finset.univ.filter (fun m : ι => k ≠ m) = Finset.univ.erase k := by
    ext m
    simp [eq_comm]
  rw [← Finset.sum_filter]
  simp only [hfilter]
  have he := Finset.sum_erase_add (s := Finset.univ) (f := f k)
    (Finset.mem_univ k)
  exact (eq_sub_iff_add_eq).2 he

omit [Nonempty ι] in
/-- Factor a separable vector-valued double sum into the product of its two
weighted sums. This is the basic regrouping step for the full D6 sum. -/
theorem weighted_double_sum_factor_left (α h : ι → ℝ) (u : ι → E) :
    (∑ k : ι, ∑ m : ι, (α k * α m) • (h m • u k)) =
      (∑ m : ι, α m * h m) • (∑ k : ι, α k • u k) := by
  classical
  calc
    _ = ∑ m : ι, ∑ k : ι, (α m * h m) • (α k • u k) := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro m hm
      apply Finset.sum_congr rfl
      intro k hk
      module
    _ = ∑ m : ι, (α m * h m) • (∑ k : ι, α k • u k) := by
      simp_rw [← Finset.smul_sum]
    _ = _ := by rw [Finset.sum_smul]

omit [Nonempty ι] in
/-- Factor the complete ordered-pair expression that occurs when D6 is
extended to all index pairs. -/
theorem weighted_double_key_expression_factor
    (α p h : ι → ℝ) (va vb c : ι → E) :
    (∑ k : ι, ∑ m : ι, (α k * α m) •
      (h m • va k + p k • vb m + (p k * h m) • (c k + c m))) =
      (∑ m : ι, α m * h m) • (∑ k : ι, α k • va k) +
      (∑ k : ι, α k * p k) • (∑ m : ι, α m • vb m) +
      (∑ k : ι, α k * p k) • (∑ m : ι, (α m * h m) • c m) +
      (∑ m : ι, α m * h m) • (∑ k : ι, (α k * p k) • c k) := by
  classical
  have h1 := weighted_double_sum_factor_left α h va
  have h2 : (∑ k : ι, ∑ m : ι, (α k * α m) • (p k • vb m)) =
      (∑ k, α k * p k) • (∑ m, α m • vb m) := by
    rw [Finset.sum_comm]
    simpa [mul_assoc, mul_comm, mul_left_comm] using
      weighted_double_sum_factor_left α p vb
  have h3 : (∑ k : ι, ∑ m : ι, (α k * α m) • ((p k * h m) • c k)) =
      (∑ m, α m * h m) • (∑ k, (α k * p k) • c k) := by
    simpa [smul_smul, mul_assoc, mul_comm, mul_left_comm] using
      weighted_double_sum_factor_left α h (fun k => p k • c k)
  have h4 : (∑ k : ι, ∑ m : ι, (α k * α m) • ((p k * h m) • c m)) =
      (∑ k, α k * p k) • (∑ m, (α m * h m) • c m) := by
    rw [Finset.sum_comm]
    simpa [smul_smul, mul_assoc, mul_comm, mul_left_comm] using
      weighted_double_sum_factor_left α p (fun m => h m • c m)
  calc
    _ = (∑ k, ∑ m, (α k * α m) • (h m • va k)) +
        (∑ k, ∑ m, (α k * α m) • (p k • vb m)) +
        (∑ k, ∑ m, (α k * α m) • ((p k * h m) • c k)) +
        (∑ k, ∑ m, (α k * α m) • ((p k * h m) • c m)) := by
      simp_rw [smul_add, Finset.sum_add_distrib]
      module
    _ = _ := by rw [h1, h2, h3, h4]; abel

/-- Collect the value-motion remainder and the centered key-weight
covariance against the four products in the factored D6 sum. -/
theorem weighted_key_residual_cross_collection_identity
    (μq μh : ℝ) (U H A C rawV rawQ rawC : E) :
    rawQ - μq • (U + H) + ((rawV - μh • A) + (rawC - μh • C)) =
      -(μh • A + μq • U + μq • H + μh • C) +
        (rawV + rawQ + rawC) := by
  simp only [smul_add]
  abel

/-- Explicit value of a diagonal key-key Hessian block (D5). -/
@[expose]
def head_hessian_key_diagonal_formula (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j k : ι) : E :=
  (weight B (x j) x k * (1 - weight B (x j) x k)) •
    ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k)) +
  (weight B (x j) x k * (1 - 2 * weight B (x j) x k) *
    (B (x j)) (a k) * (B (x j)) (b k)) •
    (V (x k) - output B V (x j) x)

/-- Explicit value of a distinct-key Hessian block (D6). -/
@[expose]
def head_hessian_key_cross_formula (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j k m : ι) : E :=
  -((weight B (x j) x k * weight B (x j) x m)) •
    ((B (x j)) (b m) • V (a k) + (B (x j)) (a k) • V (b m) +
      ((B (x j)) (a k) * (B (x j)) (b m)) •
        (V (x k) + V (x m) - (2 : ℝ) • output B V (x j) x))

omit [Nonempty ι] in
/-- Factor the complete double sum of D6 into products of weighted means
for this attention head. -/
theorem head_hessian_key_cross_full_sum_factor
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    (∑ k : ι, ∑ m : ι,
      head_hessian_key_cross_formula B V x a b j k m) =
      -(((∑ m : ι, weight B (x j) x m * (B (x j)) (b m)) •
          (∑ k : ι, weight B (x j) x k • V (a k))) +
      (∑ k : ι, weight B (x j) x k * (B (x j)) (a k)) •
          (∑ m : ι, weight B (x j) x m • V (b m)) +
      (∑ k : ι, weight B (x j) x k * (B (x j)) (a k)) •
          (∑ m : ι, (weight B (x j) x m * (B (x j)) (b m)) •
            (V (x m) - output B V (x j) x)) +
      (∑ m : ι, weight B (x j) x m * (B (x j)) (b m)) •
          (∑ k : ι, (weight B (x j) x k * (B (x j)) (a k)) •
            (V (x k) - output B V (x j) x))) := by
  let α : ι → ℝ := fun k => weight B (x j) x k
  let p : ι → ℝ := fun k => (B (x j)) (a k)
  let h : ι → ℝ := fun k => (B (x j)) (b k)
  let va : ι → E := fun k => V (a k)
  let vb : ι → E := fun k => V (b k)
  let c : ι → E := fun k => V (x k) - output B V (x j) x
  have hfactor := weighted_double_key_expression_factor α p h va vb c
  have hpoint (k m : ι) :
      head_hessian_key_cross_formula B V x a b j k m =
        -((α k * α m) •
          (h m • va k + p k • vb m + (p k * h m) • (c k + c m))) := by
    simp [head_hessian_key_cross_formula, α, p, h, va, vb, c]
    module
  calc
    _ = ∑ k : ι, ∑ m : ι, -((α k * α m) •
        (h m • va k + p k • vb m + (p k * h m) • (c k + c m))) := by
      apply Finset.sum_congr rfl
      intro k hk
      apply Finset.sum_congr rfl
      intro m hm
      exact hpoint k m
    _ = - (∑ k : ι, ∑ m : ι, (α k * α m) •
        (h m • va k + p k • vb m + (p k * h m) • (c k + c m))) := by
      simp only [Finset.sum_neg_distrib]
    _ = _ := by rw [hfactor]

omit [Nonempty ι] in
/-- Subtracting the artificial diagonal value of the D6 formula from D5
leaves the raw diagonal key/value contribution. -/
theorem head_hessian_key_diagonal_sub_cross_diagonal
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j k : ι) :
    head_hessian_key_diagonal_formula B V x a b j k -
      head_hessian_key_cross_formula B V x a b j k k =
    weight B (x j) x k •
      ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k) +
        (((B (x j)) (a k) * (B (x j)) (b k)) •
          (V (x k) - output B V (x j) x))) := by
  classical
  simp [head_hessian_key_diagonal_formula, head_hessian_key_cross_formula]
  module

omit [Nonempty ι] in
/-- Apply the off-diagonal sum decomposition to the explicit D6 blocks.
This isolates the diagonal correction that must be combined with D5. -/
theorem head_hessian_key_cross_sum_eq_full_sub_diagonal
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    (∑ k : ι, ∑ m : ι, if k ≠ m then
      head_hessian_key_cross_formula B V x a b j k m else 0) =
      (∑ k : ι, ∑ m : ι,
        head_hessian_key_cross_formula B V x a b j k m) -
      ∑ k : ι, head_hessian_key_cross_formula B V x a b j k k := by
  exact sum_off_diagonal_eq_sum_sub_diagonal
    (fun k m => head_hessian_key_cross_formula B V x a b j k m)

omit [Nonempty ι] in
/-- Collect D5 and the off-diagonal D6 blocks. The diagonal correction from
extending D6 to all pairs combines with D5 into the raw diagonal term. -/
theorem head_hessian_key_blocks_eq_full_cross_add_raw_diagonal
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    (∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k) +
      (∑ k : ι, ∑ m : ι, if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else 0) =
      (∑ k : ι, ∑ m : ι,
        head_hessian_key_cross_formula B V x a b j k m) +
      (∑ k : ι, weight B (x j) x k •
        ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k) +
          (((B (x j)) (a k) * (B (x j)) (b k)) •
            (V (x k) - output B V (x j) x)))) := by
  rw [head_hessian_key_cross_sum_eq_full_sub_diagonal]
  have hdiag :
      (∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k) -
        ∑ k : ι, head_hessian_key_cross_formula B V x a b j k k =
      ∑ k : ι, weight B (x j) x k •
        ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k) +
          (((B (x j)) (a k) * (B (x j)) (b k)) •
            (V (x k) - output B V (x j) x))) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro k hk
    exact head_hessian_key_diagonal_sub_cross_diagonal B V x a b j k
  rw [← hdiag]
  abel

/-- The two key/value residual pieces equal the complete factored D6 sum
plus the raw diagonal contribution. -/
theorem head_key_gradient_remainder_add_key_weight_eq_cross_add_raw_diagonal
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_key_gradient_query_weight_remainder B V x a b j +
      head_key_gradient_key_weight_part B V x a b j =
      (∑ k : ι, ∑ m : ι,
        head_hessian_key_cross_formula B V x a b j k m) +
      (∑ k : ι, weight B (x j) x k •
        ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k) +
          (((B (x j)) (a k) * (B (x j)) (b k)) •
            (V (x k) - output B V (x j) x)))) := by
  classical
  rw [head_key_gradient_query_weight_remainder_eq_value_key_motion,
    head_key_gradient_key_weight_part_eq_value_output_covariances,
    head_hessian_key_cross_full_sum_factor]
  let α : ι → ℝ := fun k => weight B (x j) x k
  let q : ι → ℝ := fun k => (B (x j)) (a k)
  let h : ι → ℝ := fun k => (B (x j)) (b k)
  let va : ι → E := fun k => V (a k)
  let vb : ι → E := fun k => V (b k)
  let c : ι → E := fun k => V (x k) - output B V (x j) x
  let U : E := ∑ k, α k • vb k
  let H : E := ∑ k, (α k * h k) • c k
  let A : E := ∑ k, α k • va k
  let C : E := ∑ k, (α k * q k) • c k
  let rawV : E := ∑ k, (α k * h k) • va k
  let rawQ : E := ∑ k, (α k * q k) • vb k
  let rawC : E := ∑ k, (α k * h k * q k) • c k
  let μq : ℝ := ∑ k, α k * q k
  let μh : ℝ := ∑ k, α k * h k
  convert weighted_key_residual_cross_collection_identity μq μh U H A C rawV rawQ rawC using 1
  simp [α, q, h, va, vb, c, U, H, A, C, rawV, rawQ, rawC, μq, μh,
    mul_comm, mul_left_comm, smul_add, smul_sub, smul_smul]
  simp only [Finset.sum_add_distrib]
  simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]

/-- Collect the key/value-gradient residual exactly into the diagonal D5
block and the off-diagonal D6 blocks. -/
theorem head_key_gradient_remainder_add_key_weight_eq_D5_D6
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    head_key_gradient_query_weight_remainder B V x a b j +
      head_key_gradient_key_weight_part B V x a b j =
      (∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k) +
      (∑ k : ι, ∑ m : ι, if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else 0) := by
  calc
    _ = (∑ k : ι, ∑ m : ι,
          head_hessian_key_cross_formula B V x a b j k m) +
        (∑ k : ι, weight B (x j) x k •
          ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k) +
            (((B (x j)) (a k) * (B (x j)) (b k)) •
              (V (x k) - output B V (x j) x)))) :=
      head_key_gradient_remainder_add_key_weight_eq_cross_add_raw_diagonal
        B V x a b j
    _ = _ :=
      (head_hessian_key_blocks_eq_full_cross_add_raw_diagonal B V x a b j).symm

/-- The derivative of the key/value-gradient contribution is reverse D4
plus the explicit D5 and D6 blocks. -/
theorem head_key_gradient_part_deriv_eq_reverse_D4_add_D5_D6
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    head_key_gradient_part_deriv B V x a b j =
      (∑ k : ι, head_hessian_query_key_formula B V x b a j k) +
        (∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k) +
        (∑ k : ι, ∑ m : ι, if k ≠ m then
          head_hessian_key_cross_formula B V x a b j k m else 0) := by
  rw [head_key_gradient_part_deriv_eq_reverse_D4_add_remainder,
    head_key_gradient_remainder_add_key_weight_eq_D5_D6]
  abel

/-- The query-query block in the full-head Hessian is exactly the mixed
query derivative (D3). -/
theorem head_hessian_query_query_block_eq (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) (j : ι) :
    deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (x j + t • a j + u • b j) x) 0) 0 =
      ∑ k : ι,
        ((weight B (x j) x k *
          ((B (a j)) (x k) - ∑ m : ι, weight B (x j) x m * (B (a j)) (x m)) *
          ((B (b j)) (x k) - ∑ m : ι, weight B (x j) x m * (B (b j)) (x m))) -
          weight B (x j) x k *
            (∑ m : ι, weight B (x j) x m *
              ((B (b j)) (x m) - ∑ n : ι, weight B (x j) x n * (B (b j)) (x n)) *
              (B (a j)) (x m))) • V (x k) := by
  exact output_query_mixed_deriv B V (x j) (a j) (b j) x

/-- The explicit D3 block can be written as a centered sum against the
output deviations. This is the form used when matching it to the query
part of the differentiated gradient. -/
theorem head_hessian_query_query_formula_eq_centered
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_hessian_query_query_formula B V x a b j =
      ∑ k : ι,
        (weight B (x j) x k *
          ((B (a j)) (x k) -
            ∑ m : ι, weight B (x j) x m * (B (a j)) (x m)) *
          ((B (b j)) (x k) -
            ∑ m : ι, weight B (x j) x m * (B (b j)) (x m))) •
          (V (x k) - output B V (x j) x) := by
  calc
    _ = deriv (fun u : ℝ => deriv (fun t : ℝ =>
        output B V (x j + t • a j + u • b j) x) 0) 0 :=
      (head_hessian_query_query_block_eq B V x a b j).symm
    _ = _ := output_query_mixed_deriv_centered B V (x j) (a j) (b j) x

/-- The derivative of the query-gradient contribution is the D3 block
plus the sum of query-key blocks D4. -/
theorem head_query_gradient_part_deriv_eq_hessian_blocks
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) (j : ι) :
    head_query_gradient_part_deriv B V x a b j =
      head_hessian_query_query_formula B V x a b j +
        ∑ k : ι, head_hessian_query_key_formula B V x a b j k := by
  classical
  let α : ι → ℝ := fun k => weight B (x j) x k
  let p : ι → ℝ := fun k => (B (a j)) (x k)
  let g : ι → ℝ := fun k => (B (b j)) (x k)
  let h : ι → ℝ := fun k => (B (x j)) (b k)
  let r : ι → ℝ := fun k => (B (a j)) (b k)
  let c : ι → E := fun k => V (x k) - output B V (x j) x
  let v : ι → E := fun k => V (b k)
  let L : E := ∑ k, ((α k * ((g k + h k) - ∑ m, α m * (g m + h m)) * p k + α k * r k) • c k +
      (α k * p k) • (v k - ((∑ m, (α m * g m) • c m) + ∑ m, α m • v m + ∑ m, (α m * h m) • c m)))
  let R : E := (∑ k, (α k * (p k - ∑ m, α m * p m) * (g k - ∑ m, α m * g m)) • c k) +
      (∑ k, ((α k * (p k - ∑ m, α m * p m)) • (v k + h k • c k) -
        (α k * h k) • (∑ m, (α m * (p m - ∑ n, α n * p n)) • c m) + (α k * r k) • c k))
  have hsplit := weighted_query_hessian_split_identity α p g h r c v
    (by simpa [α, c] using head_output_centered_values_sum_eq_zero B V x j)
  have hmotion : head_output_motion B V x b j =
      (∑ k, (α k * g k) • c k) + (∑ k, α k • v k) + (∑ k, (α k * h k) • c k) := by
    simpa [α, g, h, v, c] using head_output_motion_eq_logit_value_parts B V x b j
  have hcross :
      (∑ k, (α k * h k) • (∑ m, (α m * (p m - ∑ n, α n * p n)) • c m)) =
        (∑ k, α k * h k) • head_query_gradient_part B V x a j := by
    simpa [α, p, h, c, head_query_gradient_part] using
      head_key_mean_query_centering B V x a b j
  dsimp [α, p, h, c, head_query_gradient_part] at hcross
  have hleft : head_query_gradient_part_deriv B V x a b j = L := by
    dsimp [L, head_query_gradient_part_deriv, head_weight_motion, head_logit_motion,
      α, p, g, h, r, c, v]
    rw [head_output_motion_eq_logit_value_parts]
  have hright : R = head_hessian_query_query_formula B V x a b j +
      ∑ k, head_hessian_query_key_formula B V x a b j k := by
    dsimp [R, α, p, g, h, r, c, v]
    rw [head_hessian_query_query_formula_eq_centered,
      head_hessian_query_key_sum_eq_centered]
    simp only [head_query_gradient_part]
    rw [← hcross]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  calc
    head_query_gradient_part_deriv B V x a b j = L := hleft
    _ = R := hsplit
    _ = _ := hright

/-- A query-key block in the full-head Hessian is the mixed query/key
derivative (D4). -/
theorem head_hessian_query_key_block_eq (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) [DecidableEq ι] (j k : ι) :
    deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j + t • a j)
        (Function.update x k (x k + s • b k))) 0) 0 =
      (weight B (x j) x k *
        ((B (a j)) (x k) -
          ∑ m : ι, weight B (x j) x m * (B (a j)) (x m))) •
          (V (b k) + (B (x j)) (b k) •
            (V (x k) - output B V (x j) x)) -
        (weight B (x j) x k * (B (x j)) (b k)) •
          deriv (fun t : ℝ => output B V (x j + t • a j) x) 0 +
        (weight B (x j) x k * (B (a j)) (b k)) •
          (V (x k) - output B V (x j) x) := by
  exact output_query_key_mixed_deriv B V (x j) (a j) x k (b k)

/-- A diagonal key-key block in the full-head Hessian is exactly the second
key derivative (D5). -/
theorem head_hessian_key_diagonal_block_eq (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) [DecidableEq ι] (j k : ι) :
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
      (Function.update x k (x k + t • b k + s • a k))) 0) 0 =
      (weight B (x j) x k * (1 - weight B (x j) x k)) •
        ((B (x j)) (b k) • V (a k) + (B (x j)) (a k) • V (b k)) +
      (weight B (x j) x k * (1 - 2 * weight B (x j) x k) *
        (B (x j)) (a k) * (B (x j)) (b k)) •
        (V (x k) - output B V (x j) x) := by
  exact output_key_second_deriv B V (x j) x k (a k) (b k)

/-- A distinct-key block in the full-head Hessian is exactly the cross-key
second derivative (D6). -/
theorem head_hessian_key_cross_block_eq (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (x a b : ι → E) [DecidableEq ι]
    (j k m : ι) (hkm : k ≠ m) :
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
      (Function.update (Function.update x m (x m + t • b m)) k
        (x k + s • a k))) 0) 0 =
      -((weight B (x j) x k * weight B (x j) x m)) •
        ((B (x j)) (b m) • V (a k) + (B (x j)) (a k) • V (b m) +
          ((B (x j)) (a k) * (B (x j)) (b m)) •
            (V (x k) + V (x m) - (2 : ℝ) • output B V (x j) x)) := by
  exact output_key_cross_second_deriv B V (x j) x k m hkm (a k) (b m)

/-- The full-head Hessian action is the sum of its explicitly evaluated
query-query, query-key, diagonal key-key, and distinct-key blocks. -/
theorem head_hessian_action_eq_explicit_blocks
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    head_hessian_action B V x a b j =
      head_hessian_query_query_formula B V x a b j +
      (∑ k : ι, head_hessian_query_key_formula B V x a b j k) +
      (∑ k : ι, head_hessian_query_key_formula B V x b a j k) +
      (∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k) +
      (∑ k : ι, ∑ m : ι, if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else 0) := by
  have hqq := head_hessian_query_query_block_eq B V x a b j
  have hqqFormula :
      deriv (fun u : ℝ => deriv (fun t : ℝ =>
        output B V (x j + t • a j + u • b j) x) 0) 0 =
        head_hessian_query_query_formula B V x a b j := by
    simpa [head_hessian_query_query_formula] using hqq
  have hqka : ∀ k, deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j + t • a j)
        (Function.update x k (x k + s • b k))) 0) 0 =
      head_hessian_query_key_formula B V x a b j k := by
    intro k
    simpa [head_hessian_query_key_formula] using
      head_hessian_query_key_block_eq B V x a b j k
  have hqkb : ∀ k, deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j + t • b j)
        (Function.update x k (x k + s • a k))) 0) 0 =
      head_hessian_query_key_formula B V x b a j k := by
    intro k
    simpa [head_hessian_query_key_formula] using
      head_hessian_query_key_block_eq B V x b a j k
  have hdiag : ∀ k, deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j)
        (Function.update x k (x k + t • b k + s • a k))) 0) 0 =
      head_hessian_key_diagonal_formula B V x a b j k := by
    intro k
    simpa [head_hessian_key_diagonal_formula] using
      head_hessian_key_diagonal_block_eq B V x a b j k
  have hcross : ∀ k m, (if k ≠ m then
      deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
        (Function.update (Function.update x m (x m + t • b m)) k
          (x k + s • a k))) 0) 0 else 0) =
      (if k ≠ m then head_hessian_key_cross_formula B V x a b j k m else 0) := by
    intro k m
    by_cases hkm : k = m
    · simp [hkm]
    · simp [hkm, head_hessian_key_cross_block_eq B V x a b j k m hkm,
        head_hessian_key_cross_formula]
  unfold head_hessian_action
  rw [hqqFormula]
  rw [show (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j + t • a j) (Function.update x k (x k + s • b k))) 0) 0) =
      ∑ k : ι, head_hessian_query_key_formula B V x a b j k by
        apply Finset.sum_congr rfl
        intro k hk
        exact hqka k]
  rw [show (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ =>
      output B V (x j + t • b j) (Function.update x k (x k + s • a k))) 0) 0) =
      ∑ k : ι, head_hessian_query_key_formula B V x b a j k by
        apply Finset.sum_congr rfl
        intro k hk
        exact hqkb k]
  rw [show (∑ k : ι, deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
      (Function.update x k (x k + t • b k + s • a k))) 0) 0) =
      ∑ k : ι, head_hessian_key_diagonal_formula B V x a b j k by
        apply Finset.sum_congr rfl
        intro k hk
        exact hdiag k]
  rw [show (∑ k : ι, ∑ m : ι, if k ≠ m then
      deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (x j)
        (Function.update (Function.update x m (x m + t • b m)) k
          (x k + s • a k))) 0) 0 else 0) =
      ∑ k : ι, ∑ m : ι, if k ≠ m then
        head_hessian_key_cross_formula B V x a b j k m else 0 by
        apply Finset.sum_congr rfl
        intro k hk
        apply Finset.sum_congr rfl
        intro m hm
        exact hcross k m]

/-- Differentiating the complete gradient action in direction `b` gives
the full-head Hessian action, whose explicit blocks are D3 through D6. -/
theorem head_gradient_action_deriv_eq_hessian_action
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    deriv (fun u : ℝ => head_gradient_action B V
      (fun k => x k + u • b k) a j) 0 =
      head_hessian_action B V x a b j := by
  have h := head_gradient_action_hasDerivAt B V x a b j
  rw [head_query_gradient_part_deriv_eq_hessian_blocks,
    head_key_gradient_part_deriv_eq_reverse_D4_add_D5_D6] at h
  have hderiv := h.deriv
  rw [head_hessian_action_eq_explicit_blocks]
  simpa [add_assoc, add_comm, add_left_comm] using hderiv

theorem output_simultaneous_mixed_deriv_eq_gradient_action_deriv
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x a b : ι → E) [DecidableEq ι] (j : ι) :
    deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (x j + t • a j + u • b j)
        (fun k => x k + t • a k + u • b k)) 0) 0 =
      deriv (fun u : ℝ => head_gradient_action B V
        (fun k => x k + u • b k) a j) 0 := by
  have hfun : (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (x j + t • a j + u • b j)
        (fun k => x k + t • a k + u • b k)) 0) =
      fun u => head_gradient_action B V (fun k => x k + u • b k) a j := by
    funext u
    have h := head_gradient_action_eq_simultaneous_deriv B V
      (fun k => x k + u • b k) a j
    simpa [add_assoc, add_comm, add_left_comm] using h.symm
  exact congrArg (fun f : ℝ → E => deriv f 0) hfun

end AttentionHead

end
