import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# Gradient Ascent Descent Lemma for L-Smooth Functions

This file formalizes the key lemma that bridges classical EM likelihood monotonicity
with practical gradient-ascent M-steps in the MR-HMM setting.

**Theorem (Gradient Ascent Increase for L-Smooth Q)**:
Let Q : E → ℝ be L-smooth on a Hilbert space E, i.e.,
  Q(y) ≥ Q(x) + ⟨∇Q(x), y - x⟩ - (L/2)‖y - x‖²
For step size η ≤ 1/L and gradient ascent update x_new = x + η • ∇Q(x):
  Q(x_new) ≥ Q(x) + (η/2)‖∇Q(x)‖²

This fixes the vacuous Theorem 2 in the MR-HMM work by proving that gradient ascent
with η ≤ 1/L provably increases Q, and hence (by classical EM monotonicity) the
log-likelihood ℓ is monotonically non-decreasing.
-/

open scoped InnerProductSpace

variable {E : Type*} [SeminormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## Helper Lemmas -/

/-- The inner product of g with η • g equals η times the squared norm of g. -/
lemma inner_smul_self (g : E) (η : ℝ) :
    @inner ℝ E _ g (η • g) = η * ‖g‖ ^ 2 := by
  rw [real_inner_smul_right, real_inner_self_eq_norm_sq]

/-- The squared norm of a non-negative scalar multiple equals the square of the
    scalar times the squared norm of the vector. -/
lemma norm_smul_sq_nonneg (g : E) (η : ℝ) (hη : 0 ≤ η) :
    ‖η • g‖ ^ 2 = η ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_smul, Real.norm_of_nonneg hη]
  ring

/-- Key algebraic inequality: for η > 0 with L * η ≤ 1 and L > 0,
    we have η - L / 2 * η ^ 2 ≥ η / 2. -/
lemma step_size_bound (L η : ℝ) (hL : 0 < L) (hη_pos : 0 < η) (hη_step : L * η ≤ 1) :
    η - L / 2 * η ^ 2 ≥ η / 2 := by
  nlinarith [mul_pos hL hη_pos]

/-! ## Main Theorem -/

/-- **Gradient Ascent Increase Lemma for L-Smooth Functions**

Given:
- Q : E → ℝ is L-smooth (gradient Lipschitz), instantiated at y = x + η • g
- L > 0 (Lipschitz constant of the gradient)
- η > 0 (step size)
- L * η ≤ 1 (step size condition, equivalent to η ≤ 1/L)
- g = ∇Q(x) (gradient at x)

The L-smoothness descent lemma states:
  Q(x + η • g) ≥ Q(x) + ⟨g, η • g⟩ - (L/2) * ‖η • g‖²

Conclusion:
  Q(x + η • g) ≥ Q(x) + (η/2) * ‖g‖²

This proves that each gradient ascent step with step size η ≤ 1/L strictly
increases Q (unless g = 0, i.e., we are at a critical point).
-/
theorem gradient_ascent_increase_lsmooth
    (Q : E → ℝ) (x g : E) (L η : ℝ)
    (hL : 0 < L)
    (hη_pos : 0 < η)
    (hη_step : L * η ≤ 1)
    (hsmooth : Q (x + η • g) ≥ Q x + @inner ℝ E _ g (η • g) - L / 2 * ‖η • g‖ ^ 2) :
    Q (x + η • g) ≥ Q x + η / 2 * ‖g‖ ^ 2 := by
  have h1 : @inner ℝ E _ g (η • g) = η * ‖g‖ ^ 2 :=
    inner_smul_self g η
  have h2 : ‖η • g‖ ^ 2 = η ^ 2 * ‖g‖ ^ 2 :=
    norm_smul_sq_nonneg g η (le_of_lt hη_pos)
  nlinarith [sq_nonneg ‖g‖, mul_pos hL hη_pos, step_size_bound L η hL hη_pos hη_step]

/-! ## Corollary: EM + Gradient Ascent Likelihood Monotonicity -/

/-- **Corollary: EM Likelihood Monotonicity with Gradient Ascent M-step**

If Q is L-smooth and the M-step uses gradient ascent with η ≤ 1/L,
then the log-likelihood is non-decreasing.
-/
theorem em_gradient_ascent_likelihood_monotone
    (Q : E → ℝ) (x g : E) (L η : ℝ)
    (ell : E → ℝ)
    (hL : 0 < L)
    (hη_pos : 0 < η)
    (hη_step : L * η ≤ 1)
    (hsmooth : Q (x + η • g) ≥ Q x + @inner ℝ E _ g (η • g) - L / 2 * ‖η • g‖ ^ 2)
    (hem : ell (x + η • g) - ell x ≥ Q (x + η • g) - Q x) :
    ell (x + η • g) ≥ ell x := by
  have hQ : Q (x + η • g) ≥ Q x + η / 2 * ‖g‖ ^ 2 :=
    gradient_ascent_increase_lsmooth Q x g L η hL hη_pos hη_step hsmooth
  nlinarith [sq_nonneg ‖g‖, mul_pos hη_pos (by linarith : (0:ℝ) < 2)]
