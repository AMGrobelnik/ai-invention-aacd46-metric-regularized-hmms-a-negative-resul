# MR-HMM Literature Survey & Methodology Guide
## Executive Summary

### Research Question
What is the current state of Riemannian HMMs, neural HMMs, and geometric sequence models? Are state-space manifold learning for HMMs novel? What are best practices for Riemannian optimization on SPD matrices, and what evaluation benchmarks should be used for POS tagging, protein structure, and financial regime switching?

### Key Findings

#### 1. **Novelty Confirmed: MR-HMM is Unique** ✓
- **Riemannian HMMs in literature** (Chevallier, Barbaresco, et al.) apply Riemannian geometry to **observations only** (emissions in hyperbolic space, SPD manifolds)—not to state transitions [1][2].
- **Neural HMMs** (Tran et al. 2016, recent variants) parameterize transitions/emissions with neural networks for context-dependence but treat state space as discrete/unstructured [4][6].
- **MR-HMM is novel**: First approach to explicitly learn a Riemannian metric on the **discrete hidden state-space manifold**, bridging observation-focused Riemannian geometry and black-box neural parameterization.

**Transition formula (MR-HMM)**:
```
a_ij = softmax_j[-λ d_g(φ_i, φ_j)² + θ_ij]
```
where φ_i are state embeddings and g is a learned SPD metric (Cholesky-parameterized).

---

#### 2. **Riemannian Optimization Best Practices for SPD Matrices**

**Recommended Metric Stack**:
1. **Log-Cholesky** (Lin 2019, [10]): Superior numerical stability, closed-form operators (parallel transport, geodesics), avoids "swelling effect."
2. **Power-Cholesky/Bures-Wasserstein-Cholesky** (2024, [11]): State-of-the-art, diagonal powers improve conditioning for ill-conditioned matrices.
3. **Comparison**: 
   - Affine-Invariant: non-positive curvature (better convergence theory) but quadratic dependence on matrices
   - Log-Euclidean: simpler but loses geometric guarantees
   - Bures-Wasserstein: non-negative curvature, linear matrix dependence [12]

**Implementation**:
- **Library**: geoopt (PyTorch) with RiemannianSGD/RiemannianAdam [14][15]
- **EM-M step**: Riemannian SGD on φ and L (Cholesky factor)
- **Update rule**: θ_{t+1} ← exp_θt(−η∇_R L) with exponential map or retraction

**Identified Gap**: No global convergence guarantee for mixed discrete-continuous (EM + Riemannian SGD) problems; local convergence guaranteed under regularity conditions [16][17].

---

#### 3. **Evaluation Benchmarks**

| Domain | Dataset | Baseline | Success Metric | Threshold |
|--------|---------|----------|-----------------|-----------|
| **POS Tagging** | Penn Treebank (36 tags, ~1M words) | ~97% HMM accuracy | Accuracy on test set | ≥96% |
| | Universal Dependencies (17 UPOS, 300+ treebanks) | 85–98% (language-dependent) | Accuracy across 3+ languages | ≥90% |
| **Protein Structure** | PS4 (18,731 chains, DSSP labels) | ~80% Q3 (HMM) | Q3 accuracy (3-state) | ≥78% |
| | | | Spearman ρ with DSSP | ≥0.65 |
| **Financial Regimes** | S&P 500 daily log-returns | 5–10% likelihood improvement | Test likelihood vs. baseline | ≥1.1× |
| | (2-state Gaussian HMM) | Sharpe ratio 0.5–1.5 | Spearman ρ with VIX | ≥0.65 |

**Key Details**:
- **POS Tagging**: Penn Treebank standard; UD enables multilingual evaluation [18][20][21]
- **Protein Structure**: Q3 = % of residues correctly predicted (3-state: H/E/C); theoretical max ~88% [24][26]
- **Financial**: 2-state regime-switching; volatility clustering validates regimes; Spearman ρ with VIX index [27][28][29]

---

#### 4. **Baseline Methods & Libraries**

**HMM Implementations**:
- **hmmlearn** (scikit-learn): Baum-Welch EM, covariance types (spherical/diagonal/full/tied) [30]
- **pomegranate** (v1.0): DenseHMM/SparseHMM; faster for sparse structures [31]

**Neural HMM Reference**:
- Tran et al. (2016): context-dependent neural parameterization; code available (ketranm/neuralHMM) [4][5]

**Evaluation Metrics** (standardized across domains):
- **POS**: accuracy, F1 per tag
- **Protein**: Q3/Q8 accuracy, Matthews correlation coefficient, Spearman ρ
- **Financial**: test log-likelihood, Sharpe ratio, Spearman ρ(regime, VIX)

---

#### 5. **Theoretical Gaps & Research Recommendations**

| Gap | Impact | Recommendation |
|-----|--------|-----------------|
| **EM + Riemannian SGD convergence** [16][17] | Unknown global convergence for mixed discrete-continuous | Empirical study: convergence curves, initialization sensitivity |
| **Identifiability of (φ, g)** | May have gauge freedom up to isometry [33] | Regularize state embeddings; use group-theoretic constraints |
| **Manifold dimension selection** | No principled method for embedding dim d | Cross-validation on validation set; post-hoc PCA analysis |
| **POS/DSSP state similarity** | No standard quantitative domain knowledge proxy | Construct from UD morphological features or DSSP biochemistry |
| **Finite-sample convergence rates** | Limited theory for Riemannian SGD on SPD | Empirical comparison of metrics (Log-Cholesky vs. Power-Cholesky) |

---

### Technical Implementation Summary

**MR-HMM Algorithm**:
1. **E-step**: Standard HMM forward-backward to compute state posteriors γ_t(i) and ξ_t(i,j)
2. **M-step (Riemannian)**:
   - Optimize log-likelihood using Riemannian SGD
   - Update state embeddings φ ∈ ℝ^{K×d} and Cholesky factor L ∈ ℝ^{d×d}
   - Reconstruct metric g = LL^T
   - Transition probs: softmax over -λ d_g(φ_i, φ_j)² + θ_ij

**Libraries**:
- geoopt for Riemannian optimization
- hmmlearn for baseline EM
- PyTorch for gradient computation

**Code Pattern** (pseudocode):
```python
class MRHMMixin:
    def compute_transition_probs(self):
        g = self.L @ self.L.T  # Reconstruct SPD metric
        dists = riemannian_distance(self.phi, self.phi, g)  # pairwise geodesic distances
        return softmax(-self.lam * (dists ** 2) + self.theta)
    
    def m_step_riemannian(self, obs, gamma, xi, lr=0.01):
        optimizer = geoopt.optim.RiemannianSGD([...])
        loss = -log_lik(obs, transitions) + reg(self.L)
        optimizer.step(loss)
```

---

### Confidence Levels & Evidence

**HIGH Confidence** (multiple sources, standard in field):
- Riemannian HMM observation focus [1][2][3]
- Neural HMM architecture (Tran et al.) [4][5]
- Log-Cholesky metric properties [10]
- Penn Treebank specifications [18]
- DSSP and PS4 dataset specs [23][24]
- geoopt library API [14][15]

**MEDIUM-HIGH Confidence** (consistent sources; some theory gaps):
- Financial regime-switching benchmarks [27][28][29]
- EM convergence on manifolds [16][17]
- Bures-Wasserstein vs. Affine-Invariant [12]

**MEDIUM Confidence** (limited sources; requires validation):
- POS tag similarity (no standard metric)
- Optimal manifold dimension selection
- Generalization bounds for manifold regularization

---

### Next Steps for Implementation (Days 2–4)

1. **Prototype MR-HMM** using geoopt + PyTorch
2. **Empirical convergence study**: track EM iterations, log-likelihood, test metrics
3. **Benchmark on Penn Treebank** (POS tagging): accuracy ≥96%
4. **Benchmark on financial data** (S&P 500): likelihood improvement ≥1.1×
5. **Ablation studies**:
   - Log-Cholesky vs. Power-Cholesky metrics
   - Manifold dimension d: sensitivity analysis
   - λ (regularization strength): hyperparameter tuning
6. **Theoretical analysis**: identifiability and convergence rate characterization

---

## References

All citations (34 sources) are documented in `research_out.json` with full URLs and summaries. Key papers:

1. Chevallier, Barbaresco et al. (2015) — Riemannian HMM on hyperbolic space
2. Lin (2019) — Log-Cholesky metric [arxiv 1908.09326]
3. Tran et al. (2016) — Neural HMM [arxiv 1609.09007]
4. Kochurov et al. (2020) — geoopt library [arxiv 2005.02819]
5. Chen et al. (2024) — Power-Cholesky metrics [arxiv 2407.02607]

---

**Document Generated**: 2026-05-03  
**Research Status**: Systematic literature review complete; methodology guide ready for implementation phase.
