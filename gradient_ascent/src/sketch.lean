import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

open scoped InnerProductSpace

variable {E : Type*} [SeminormedAddCommGroup E] [InnerProductSpace ℝ E]

-- Helper: ⟪g, η • g⟫_ℝ = η * ‖g‖²
lemma inner_smul_self (g : E) (η : ℝ) :
    @inner ℝ E _ g (η • g) = η * ‖g‖ ^ 2 := by
  sorry

-- Helper: ‖η • g‖ ^ 2 = η ^ 2 * ‖g‖ ^ 2
lemma norm_smul_sq (g : E) (η : ℝ) (hη : 0 ≤ η) :
    ‖η • g‖ ^ 2 = η ^ 2 * ‖g‖ ^ 2 := by
  sorry

-- Main theorem: Gradient ascent with step η ≤ 1/L increases Q
-- Avoid division: express η ≤ 1/L as L*η ≤ 1
theorem gradient_ascent_ascent_lemma
    (Q : E → ℝ) (x g : E) (L η : ℝ)
    (hL : 0 < L)
    (hη_pos : 0 < η)
    (hη_step : L * η ≤ 1)
    -- L-smoothness at y = x + η•g (instantiated)
    (hsmooth : Q (x + η • g) ≥ Q x + @inner ℝ E _ g (η • g) - L / 2 * ‖η • g‖ ^ 2) :
    Q (x + η • g) ≥ Q x + η / 2 * ‖g‖ ^ 2 := by
  have h1 : @inner ℝ E _ g (η • g) = η * ‖g‖ ^ 2 := inner_smul_self g η
  have h2 : ‖η • g‖ ^ 2 = η ^ 2 * ‖g‖ ^ 2 := norm_smul_sq g η (le_of_lt hη_pos)
  nlinarith [sq_nonneg ‖g‖, sq_nonneg η, mul_pos hL hη_pos]
