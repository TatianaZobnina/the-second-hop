module

import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.SwiGLU
import all Math.AttentionHead.SwiGLULowerBlocks
import all Math.AttentionHead.SwiGLULowerAttention
public import Math.AttentionHead.SwiGLULowerAttention

/-! # Exact SwiGLU residuals and the two-hop answer in Appendix D -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

variable {n : ℕ}

/-- The gate preserves the support of a single coordinate. -/
theorem gate_basis (i : Fin n) (u : ℝ) :
    hadamard (siluVec (u • basis i)) (u • basis i) = (silu u * u) • basis i := by
  ext j
  by_cases h : j = i <;>
    simp [hadamard, siluVec, basis, EuclideanSpace.single, PiLp.single_apply, h]

/-- The other four blocks are arbitrary. All three weight maps use the same scale. -/
theorem swiglu_basis {dst : Fin 5} {x : State n} {i : Fin n} {z : ℝ}
    (hx : project dst x = z • basis i) (w : ℝ) :
    swiglu (w • project dst) (w • inject dst) (w • project dst) x =
      (w^3 * z^2 / (1 + Real.exp (-(w*z)))) • inject dst (basis i) := by
  simp only [swiglu, swigluGate, smul_apply, hx, smul_smul, gate_basis, map_smul]
  congr 1
  unfold silu
  ring

/-- Full residual update when attention has written into an initially empty block. -/
theorem residual_basis {dst : Fin 5} {x : State n} (hx : project dst x = 0)
    (i : Fin n) (w z : ℝ) :
    let y := x + z • inject dst (basis i)
    y + swiglu (w • project dst) (w • inject dst) (w • project dst) y =
      x + (z + w^3 * z^2 / (1 + Real.exp (-(w*z)))) • inject dst (basis i) := by
  intro y
  have hy : project dst y = z • basis i := by simp [y, hx, project_inject]
  rw [swiglu_basis hy, add_smul, ← add_assoc]

/-- At scale 1/5 the full layer implements exactly the scalar recurrence. -/
theorem layer_last {π : Fin n → Fin n} {x : Fin (n + 1) → State n}
    {src dst : Fin 5} {i : Fin n} {a : ℝ} (t : Table π x)
    (hs : project src (x (Fin.last n)) = a • basis i)
    (hd : project dst (x (Fin.last n)) = 0) (r : ℝ) (hr : 0 ≤ r) :
    causalSmoothMLPLayerMap (layer dst (score src) (compensation n a) r hr) x (Fin.last n) =
      x (Fin.last n) + amplitude n a • inject dst (basis (π i)) := by
  simp only [causalSmoothMLPLayerMap, mlpResidualState_apply, layer, swigluSmoothResidualMLP,
    attention_last t hs]
  rw [residual_basis hd]
  unfold amplitude
  rw [show (1/5 : ℝ) * signal n a = signal n a / 5 by ring]
  congr 2
  ring

/-- The state after the first complete attention and SwiGLU layer. -/
def firstState (π : Fin n → Fin n) (s : Fin n) : Fin (n + 1) → State n :=
  causalSmoothMLPLayerMap
    (layer pointer (score query) (compensation n 1) (3/2) (by norm_num))
    (pcInputState embed π s)

theorem first_last (π : Fin n → Fin n) (s : Fin n) :
    firstState π s (Fin.last n) = pcInputState embed π s (Fin.last n) +
      amplitude n 1 • inject pointer (basis (π s)) := by
  unfold firstState
  apply layer_last (input_table π s)
  · simpa using (input_blocks π s).2 query
  · exact ((input_blocks π s).2 pointer).trans (ite_eq_right (by decide))

/-- The source required by the second attention lookup is produced internally. -/
theorem first_pointer (π : Fin n → Fin n) (s : Fin n) :
    project pointer (firstState π s (Fin.last n)) = amplitude n 1 • basis (π s) := by
  rw [first_last, map_add, (input_blocks π s).2 pointer]
  simp [project_inject, pointer, query]

/-- Exact answer block for every pointer table, including repeated values and loops. -/
theorem run_answer (π : Fin n → Fin n) (s : Fin n) :
    project answer (run (compensation n 1) (compensation n (amplitude n 1))
      (pcInputState embed π s) (Fin.last n)) =
      amplitude n (amplitude n 1) • basis (π (π s)) := by
  have t : Table π (firstState π s) :=
    (input_table π s).after_layer (dst := pointer) (by decide) (by decide)
      (score query) (compensation n 1) (3/2) (by norm_num)
  have hd : project answer (firstState π s (Fin.last n)) = 0 := by
    rw [first_last, map_add, (input_blocks π s).2 answer]
    simp [project_inject, answer, pointer, query]
  change project answer (causalSmoothMLPLayerMap
    (layer answer (score pointer) (compensation n (amplitude n 1))
      (3/2 * 1.5378) (by norm_num)) (firstState π s) (Fin.last n)) = _
  rw [layer_last t (first_pointer π s) hd, map_add, hd]
  simp [project_inject]

end AttentionHead.SwiGLULower
