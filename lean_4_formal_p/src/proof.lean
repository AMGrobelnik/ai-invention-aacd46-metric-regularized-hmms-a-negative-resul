import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.MeanInequalities

open scoped BigOperators
open Real Finset

/-!
# MR-HMM Mathematical Foundations: Lean 4 Formalization

Formal verification of two core theorems for Manifold-Regularized Hidden Markov Models:

1. **Softmax Stochasticity**: The geometric parameterization
   A_ij = softmax_j[-λ·d(φ_i,φ_j)² + θ_ij] defines a valid stochastic matrix
   (entries positive, rows sum to 1).

2. **EM Non-Decrease**: The EM algorithm with Riemannian parameter updates
   guarantees monotonic log-likelihood non-decrease.
-/

-- ============================================================
-- SECTION 1: Softmax Stochasticity
-- ============================================================

/-- The softmax function: maps weights w to a probability distribution.
    Defined as exp(w_i) / ∑_j exp(w_j). -/
noncomputable def softmax {ι : Type*} [Fintype ι] (w : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (w i) / ∑ j : ι, Real.exp (w j)

/-- The partition function (denominator of softmax) is strictly positive. -/
lemma exp_sum_pos {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    0 < ∑ j : ι, Real.exp (w j) :=
  Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty

/-- Each softmax value is strictly positive. -/
lemma softmax_pos {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) (i : ι) :
    0 < softmax w i :=
  div_pos (Real.exp_pos _) (exp_sum_pos w)

/-- Each softmax value is nonnegative. -/
lemma softmax_nonneg {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) (i : ι) :
    0 ≤ softmax w i :=
  le_of_lt (softmax_pos w i)

/-- The softmax output sums to 1 (rows are probability distributions). -/
theorem softmax_sum_eq_one {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    ∑ i : ι, softmax w i = 1 := by
  unfold softmax
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (exp_sum_pos w))

/-- Softmax defines a valid probability distribution: nonneg entries summing to 1. -/
theorem softmax_is_prob_dist {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    (∀ i : ι, 0 ≤ softmax w i) ∧ ∑ i : ι, softmax w i = 1 :=
  ⟨softmax_nonneg w, softmax_sum_eq_one w⟩

-- ============================================================
-- SECTION 2: EM Log-Likelihood Non-Decrease
-- ============================================================

/-- **Jensen's Inequality for Log**: For probability weights w and positive values z,
    the weighted average of log(z_i) is at most log of the weighted average of z_i.
    Formally: ∑_i w_i * log(z_i) ≤ log(∑_i w_i * z_i).

    Proof: Apply Real.geom_mean_le_arith_mean_weighted (AM-GM inequality),
    then take logarithms of both sides. -/
lemma log_jensen {ι : Type*} [Fintype ι] [Nonempty ι]
    (w z : ι → ℝ)
    (hw_nonneg : ∀ i, 0 ≤ w i)
    (hw_sum : ∑ i : ι, w i = 1)
    (hz_pos : ∀ i, 0 < z i) :
    ∑ i : ι, w i * Real.log (z i) ≤ Real.log (∑ i : ι, w i * z i) := by
  have hgeom := Real.geom_mean_le_arith_mean_weighted Finset.univ w z
    (fun i _ => hw_nonneg i) hw_sum (fun i _ => le_of_lt (hz_pos i))
  have hprod_pos : 0 < ∏ i : ι, z i ^ w i :=
    Finset.prod_pos (fun i _ => Real.rpow_pos_of_pos (hz_pos i) _)
  have hlog : Real.log (∏ i : ι, z i ^ w i) ≤ Real.log (∑ i : ι, w i * z i) :=
    Real.log_le_log hprod_pos hgeom
  rw [Real.log_prod _ _ (fun i _ => ne_of_gt (Real.rpow_pos_of_pos (hz_pos i) _))] at hlog
  simp_rw [Real.log_rpow (hz_pos _)] at hlog
  exact hlog

/-- **ELBO Equality at Current Parameters**: When the posterior weights are exact
    (w_i = p_i / Z_p where Z_p = ∑_j p_j), the ELBO equals the log-likelihood:
    ∑_i (p_i/Z) * log(p_i / (p_i/Z)) = log(Z).

    Proof: p_i / (p_i/Z) = Z simplifies each log to log(Z), and ∑_i (p_i/Z) = 1. -/
lemma elbo_eq_loglik {ι : Type*} [Fintype ι] [Nonempty ι]
    (p : ι → ℝ)
    (hp_pos : ∀ i, 0 < p i) :
    let Z := ∑ j : ι, p j
    ∑ i : ι, (p i / Z) * Real.log (p i / (p i / Z)) = Real.log Z := by
  simp only
  have hZ_pos : 0 < ∑ j : ι, p j :=
    Finset.sum_pos (fun i _ => hp_pos i) Finset.univ_nonempty
  have hratio : ∀ i, p i / (p i / ∑ j : ι, p j) = ∑ j : ι, p j := by
    intro i; field_simp [(hp_pos i).ne', hZ_pos.ne']
  simp_rw [hratio]
  rw [← Finset.sum_mul]
  have hsum : ∑ i : ι, p i / ∑ j : ι, p j = 1 := by
    rw [← Finset.sum_div]; exact div_self hZ_pos.ne'
  rw [hsum, one_mul]

/-- **EM Log-Likelihood Non-Decrease** (Main Theorem):

    Given:
    - p, q : ι → ℝ  (old and new joint distributions P(O,Z|λ) and P(O,Z|λ'))
    - p and q strictly positive
    - M-step condition: the new parameters increase the auxiliary function Q:
      ∑_i w_i * log(q_i) ≥ ∑_i w_i * log(p_i)  where  w_i = p_i / ∑_j p_j

    Conclusion: log(∑_i q_i) ≥ log(∑_i p_i)  (likelihood is non-decreasing)

    **Proof strategy** (parameter-agnostic — applies to any MR-HMM parameterization):
    1. Jensen's inequality: log(∑_i q_i) ≥ ∑_i w_i * log(q_i/w_i)  [ELBO upper bound]
    2. Decompose: ELBO(q|p) = ∑_i w_i*log(q_i) - ∑_i w_i*log(w_i) ≥ ELBO(p|p)  [M-step]
    3. Equality: ELBO(p|p) = log(∑_i p_i)  [exact posterior, by elbo_eq_loglik]
    4. Chain: ℓ(q) ≥ ELBO(q|p) ≥ ELBO(p|p) = ℓ(p) -/
theorem em_likelihood_nondec {ι : Type*} [Fintype ι] [Nonempty ι]
    (p q : ι → ℝ)
    (hp_pos : ∀ i, 0 < p i)
    (hq_pos : ∀ i, 0 < q i)
    (hQ : ∑ i : ι, (p i / ∑ j : ι, p j) * Real.log (q i) ≥
          ∑ i : ι, (p i / ∑ j : ι, p j) * Real.log (p i)) :
    Real.log (∑ i : ι, q i) ≥ Real.log (∑ i : ι, p i) := by
  set Z := ∑ j : ι, p j with hZ_def
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => hp_pos i) Finset.univ_nonempty
  set w := fun i => p i / Z with hw_def
  have hw_pos : ∀ i, 0 < w i := fun i => div_pos (hp_pos i) hZ_pos
  have hw_nonneg : ∀ i, 0 ≤ w i := fun i => le_of_lt (hw_pos i)
  have hw_sum : ∑ i : ι, w i = 1 := by
    simp [hw_def, ← Finset.sum_div, hZ_pos.ne']
  -- Step 1: Jensen's inequality gives log(∑ q_i) ≥ ∑ w_i * log(q_i / w_i)
  have hqw_pos : ∀ i, 0 < q i / w i := fun i => div_pos (hq_pos i) (hw_pos i)
  have hjensen : ∑ i : ι, w i * Real.log (q i / w i) ≤ Real.log (∑ i : ι, q i) := by
    have h := log_jensen w (fun i => q i / w i) hw_nonneg hw_sum hqw_pos
    have hsimpl : ∑ i : ι, w i * (q i / w i) = ∑ i : ι, q i := by
      congr 1; ext i; field_simp [(hw_pos i).ne']
    rwa [hsimpl] at h
  -- Step 2: Expand ELBO to separate entropy term
  have helbo_q : ∑ i : ι, w i * Real.log (q i / w i) =
      ∑ i : ι, w i * Real.log (q i) - ∑ i : ι, w i * Real.log (w i) := by
    simp_rw [Real.log_div (ne_of_gt (hq_pos _)) (ne_of_gt (hw_pos _)), mul_sub]
    rw [Finset.sum_sub_distrib]
  have helbo_p : ∑ i : ι, w i * Real.log (p i / w i) =
      ∑ i : ι, w i * Real.log (p i) - ∑ i : ι, w i * Real.log (w i) := by
    simp_rw [Real.log_div (ne_of_gt (hp_pos _)) (ne_of_gt (hw_pos _)), mul_sub]
    rw [Finset.sum_sub_distrib]
  -- Step 3: M-step implies ELBO(q|p) ≥ ELBO(p|p)
  have hQ_elbo : ∑ i : ι, w i * Real.log (q i / w i) ≥
      ∑ i : ι, w i * Real.log (p i / w i) := by
    rw [helbo_q, helbo_p]; linarith
  -- Step 4: ELBO(p|p) = log Z by elbo_eq_loglik
  have helbo_pp : ∑ i : ι, w i * Real.log (p i / w i) = Real.log Z := by
    have hratio : ∀ i, p i / w i = Z := by
      intro i; simp [hw_def]; field_simp [(hp_pos i).ne', hZ_pos.ne']
    simp_rw [hratio, ← Finset.sum_mul, hw_sum, one_mul]
  -- Chain: log(∑ q) ≥ ELBO(q) ≥ ELBO(p) = log Z = log(∑ p)
  linarith [hjensen, hQ_elbo, helbo_pp.symm ▸ le_refl (Real.log Z)]
