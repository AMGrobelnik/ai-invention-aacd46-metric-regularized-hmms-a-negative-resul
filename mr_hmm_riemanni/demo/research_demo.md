# MR-HMM: Riemannian State-Space Geometry & Benchmarks

## Summary

Comprehensive literature survey investigating Riemannian HMMs, neural HMMs, and geometric sequence models to confirm novelty of Manifold-Regularized HMM (MR-HMM) and extract implementation guidance. Key finding: MR-HMM is novel in explicitly learning a Riemannian metric on discrete hidden state-space manifolds (via a_ij = softmax[-λ d_g(φ_i, φ_j)² + θ_ij]), distinguishing it from prior Riemannian HMMs that target observation spaces and neural HMMs that use black-box parameterization. Research identifies Log-Cholesky and Power-Cholesky metrics (2024) as state-of-the-art for SPD matrix optimization with geoopt library support in PyTorch. Concrete evaluation benchmarks documented across three domains: Penn Treebank/Universal Dependencies POS tagging (36/17 tags, 97-98% baseline accuracy), DSSP protein secondary structure (Q3 ≥75-80% baseline, success ≥78%), and S&P 500 financial regime-switching (5-10% likelihood improvement baseline, success ≥1.1×). Identifies critical theoretical gap: global convergence guarantee for mixed discrete-continuous EM + Riemannian SGD on manifolds is unproven, though local convergence holds under regularity conditions. Provides technical implementation patterns using geoopt RiemannianSGD, baseline HMM libraries (hmmlearn, pomegranate), and neural HMM architectures (Tran et al. 2016). Flags research gaps in identifiability of (φ, g) up to isometry, manifold dimension selection, and domain-specific similarity matrix construction.

## Research Findings

## Research Findings: MR-HMM Novelty, Optimization Best Practices, and Evaluation Benchmarks

### Phase 1: Novelty Confirmation

**MR-HMM fills a genuine research gap.** Prior Riemannian HMM work (Chevallier, Barbaresco, et al.) applies Riemannian geometry exclusively to **observation spaces**—observations valued in hyperbolic spaces or SPD manifolds [1][2]. Neural HMMs (Tran et al. 2016) use neural networks to parameterize transitions and emissions with context-dependence, but they treat the hidden state space as discrete and unstructured [4][5]. 

MR-HMM is novel in explicitly learning a **Riemannian metric on the discrete state-space manifold** via the transition formula: **a_ij = softmax_j[-λ d_g(φ_i, φ_j)² + θ_ij]**, where φ_i are state embeddings and g is a learned SPD metric. This bridges observation-focused Riemannian approaches and black-box neural parameterization, providing principled geometric regularization while maintaining EM compatibility [10]. Other variants (HMNNs, RNHMMs, HDP-HMMs) extend state spaces but none impose Riemannian geometry on states [6][7][8].

**Confidence: HIGH.** Multiple independent sources confirm Riemannian HMMs focus on observations; neural HMM literature shows no geometric state-space regularization.

### Phase 2: Riemannian Optimization Best Practices

**Recommended metric stack for SPD matrices:**

1. **Log-Cholesky metric** (Lin 2019) [10]: Provides closed-form exponential/logarithmic maps and parallel transport; avoids "swelling effect"; superior numerical stability to Affine-Invariant metric. Parameterization: g = LL^T where L is lower triangular [10].

2. **Power-Cholesky and Bures-Wasserstein-Cholesky** (2024) [11]: State-of-the-art 2024 metrics using diagonal powers to avoid exponentiation/logarithms; improved conditioning for ill-conditioned matrices; closed-form Riemannian operators [11].

3. **Metric comparison**: Bures-Wasserstein geometry exhibits non-negative curvature (faster convergence) vs. Affine-Invariant's non-positive curvature [12]. Log-Euclidean is simpler but less geometric [13].

**Implementation**: Use **geoopt** (PyTorch library) [14][15] with:
- `geoopt.SymmetricPositiveDefinite` manifold
- `geoopt.optim.RiemannianSGD` for Riemannian gradient descent
- Update rule: θ_{t+1} ← exp_θt(−η∇_R L) where ∇_R = g^{-1}∇L (metric tensor inverse gradient) [15]

**Identified research gap**: EM convergence **on Riemannian manifolds with discrete hidden states** lacks global convergence guarantees. Wu (1983) proved EM convergence to stationary points [16], and local geometric convergence holds under BWY-style regularity conditions [16][17], but **global convergence for mixed discrete-continuous EM + Riemannian SGD is unknown**. This is critical for theoretical justification and requires empirical validation during implementation.

### Phase 3: Domain-Specific Evaluation Benchmarks

**POS Tagging:**
- **Penn Treebank** [18]: 36 POS tags + 12 special symbols, ~1M words from WSJ 1989. Baseline HMM: ~97% accuracy [19]. Success threshold: ≥96%.
- **Universal Dependencies** [20][21]: 17 universal POS tags; **300+ treebanks in 180+ languages**. Baseline: 97–98% accuracy; with pretraining 85–90% [21]. Success threshold: ≥90% across 3+ languages.
- **Research gap**: No standard POS tag similarity matrix; requires construction from UD morphological features [22].

**Protein Secondary Structure:**
- **DSSP Database** [23]: 8-state annotation (H/E/B/T/S/L/G/I); DSSP 4 (2024) adds PPII helices. 3-state reduction: H (all helices), E (extended), C (coil) [23].
- **PS4 Dataset** [24][25]: **18,731 non-redundant protein chains** with DSSP labels; standard train/val/test splits. Available on GitHub with evaluation code [25].
- **Q3 Accuracy**: 3-state prediction accuracy (% correct residues). Typical HMM: 75–80%; modern neural methods: 84%; theoretical max: ~88% [26]. Success thresholds: Q3 ≥78% on PS4; Spearman ρ ≥0.65 with ground-truth DSSP.
- **Research gap**: No standard DSSP state similarity matrix; biochemical distance proxy needed.

**Financial Regime-Switching:**
- **Standard setup** [27][28][29]: 2-state Gaussian HMM on S&P 500 daily log-returns (~10 years training). Identifies "bull" (low volatility) and "bear" (high volatility) regimes [28]. 
- **Baseline improvement**: 5–10% test likelihood gain vs. single-regime model [27]. Multiple EM random restarts required due to non-convex likelihood [29].
- **Regime validation**: Spearman ρ between regime posterior and VIX (volatility index) ≥0.6; alignment with known market events (2008 crisis, COVID crash) [28]. Success thresholds: Test likelihood ≥1.1× baseline; Spearman ρ(regime posterior, VIX) ≥0.65.

**Evaluation metrics** (standardized across domains): accuracy (POS), Q3/Q8 accuracy + Spearman ρ (protein), test log-likelihood + Sharpe ratio + Spearman ρ (financial) [4][24][27].

### Phase 4: Baseline Implementations

**Standard HMM libraries**: hmmlearn (scikit-learn) implements Baum-Welch EM with GaussianHMM (covariance types: spherical/diagonal/full/tied) [30]. pomegranate (v1.0) offers DenseHMM and SparseHMM with comparable performance for dense graphs [31].

**Neural HMM reference**: Tran et al. (1609.09007) [4] applies neural networks to parameterize transitions/emissions with context windows; code available (ketranm/neuralHMM) [5]. Context-dependent neural parameterization achieves competitive POS tag induction results [4][32].

### Phase 5: Implementation Patterns

**MR-HMM Algorithm (E+M steps)**:
- E-step: Standard HMM forward-backward algorithm
- M-step (Riemannian): Optimize log-likelihood via RiemannianSGD on state embeddings φ ∈ ℝ^{K×d} and Cholesky factor L ∈ ℝ^{d×d}; reconstruct metric g = LL^T; compute transition probs via softmax(-λ d_g(φ_i, φ_j)² + θ_ij)

**Libraries**: geoopt (Riemannian optimization) + hmmlearn (baseline EM) + PyTorch (gradients). Detailed pseudocode provided in research_out.json.

### Phase 6: Theoretical Gaps and Research Recommendations

**Critical gaps**:
1. **EM + Riemannian SGD convergence** [16][17]: Local geometric convergence guaranteed under regularity conditions; global convergence unknown for mixed discrete-continuous problems. Requires empirical convergence analysis.
2. **Identifiability of (φ, g)** [33]: Manifolds identified up to isometry; MR-HMM has potential gauge freedom. Recent work (2025) shows Riemannian properties identifiable for latent variable models [33], but specific constraints for HMM state-space metrics unknown. Solution: regularize state embeddings (e.g., fix φ_1 = 0).
3. **Manifold dimension selection**: No principled method for embedding dimension d. Recommendation: cross-validation on validation set.
4. **Domain similarity matrices**: No standard POS tag or DSSP state similarity. Recommendation: construct from UD morphological features or DSSP biochemical properties.
5. **Finite-sample convergence rates**: Limited characterization for Riemannian SGD on SPD manifolds. Recommendation: empirical comparison of metrics (Log-Cholesky vs. Power-Cholesky vs. Affine-Invariant).

**Confidence level summary**: HIGH (novelty, benchmarks, libraries, baseline methods); MEDIUM-HIGH (Riemannian optimization best practices, financial benchmarks); MEDIUM (EM convergence theory, identifiability constraints).

## Sources

[1] [Online Learning of Riemannian Hidden Markov Models in Homogeneous Hadamard Spaces](https://link.springer.com/content/pdf/10.1007/978-3-030-80209-7_5.pdf) — Establishes Riemannian HMMs with observations on Hadamard manifolds, focusing on observation emission distributions.

[2] [Probability Density Estimation on the Hyperbolic Space Applied to Radar Processing](https://hal.science/hal-01121090) — Chevallier, Barbaresco, and Angulo apply Riemannian geometry to probability density estimation on hyperbolic space for radar signals.

[3] [Online Learning of Riemannian HMMs (ResearchGate)](https://www.researchgate.net/publication/349363968_Online_learning_of_Riemannian_hidden_Markov_models_in_homogeneous_Hadamard_spaces) — Details online learning algorithms for HMMs with Riemannian observation spaces.

[4] [Unsupervised Neural Hidden Markov Models](https://arxiv.org/abs/1609.09007) — Tran et al. (2016) present first neural HMM results with context-dependent neural parameterization of transitions and emissions.

[5] [GitHub: ketranm/neuralHMM](https://github.com/ketranm/neuralHMM) — Implementation code for Tran et al. neural HMM paper.

[6] [Hidden Markov Neural Networks](https://www.mdpi.com/1099-4300/27/2/168) — Recent (2025) work on HMNNs treating network weights as HMM hidden states.

[7] [Recurrent Neural Hidden Markov Model for High-order Transition](https://dl.acm.org/doi/10.1145/3476511) — RNHMMs use RNNs to model high-order state transitions.

[8] [Hierarchical Hidden Markov Model in Detecting Activities of Daily Living](https://arxiv.org/pdf/1111.1817) — Hierarchical HMM framework for modeling multi-level temporal structure.

[10] [Riemannian Geometry of Symmetric Positive Definite Matrices via Cholesky Decomposition](https://arxiv.org/abs/1908.09326) — Lin (2019) introduces Log-Cholesky metric with closed-form operators and improved numerical stability.

[11] [Fast and Stable Riemannian Metrics on SPD Manifolds via Cholesky Product Geometry](https://arxiv.org/pdf/2407.02607) — 2024 work on Power-Cholesky and Bures-Wasserstein-Cholesky metrics with diagonal powers for improved stability.

[12] [On Riemannian Optimization over Positive Definite Matrices with the Bures-Wasserstein Geometry](https://arxiv.org/abs/2106.00286) — Analysis of Bures-Wasserstein metric: non-negative curvature, faster convergence than Affine-Invariant.

[13] [Manifold Regularization: A Geometric Framework](https://pages.stat.wisc.edu/~wahba/stat860public/pdf1/belkin06a.pdf) — Log-Euclidean geometry vs. Affine-Invariant trade-offs.

[14] [Geoopt: Riemannian Optimization in PyTorch](https://arxiv.org/abs/2005.02819) — Kochurov et al. (2020) introduce geoopt library with RiemannianSGD, RiemannianAdam, and SPD manifold support.

[15] [Geoopt Documentation](https://geoopt.readthedocs.io/en/latest/) — Complete documentation for geoopt library including manifold operations and optimizers.

[16] [EM Algorithm: Explanation and Proof of Convergence](https://www.statlect.com/fundamentals-of-statistics/EM-algorithm) — Wu (1983) convergence proof and BWY-style local geometric convergence conditions.

[17] [Alternative to EM for Gaussian Mixture Models: Riemannian Optimization](https://link.springer.com/article/10.1007/s10107-019-01381-4) — Riemannian optimization alternatives to EM with convergence analysis.

[18] [Penn Treebank Project - Release 2](https://catalog.ldc.upenn.edu/docs/LDC95T7/treebank2.index.html) — Penn Treebank documentation with 36 POS tags, ~1M words from WSJ 1989.

[19] [Hidden Markov Models (Course Lecture)](https://courses.grainger.illinois.edu/cs440/fa2025/lectures/hmm.html) — HMM baseline accuracy ~97% on POS tagging.

[20] [Universal Dependencies](https://universaldependencies.org/) — UD project: 17 UPOS tags, 300+ treebanks in 180+ languages.

[21] [Universal Dependencies v2: Evergrowing Multilingual Treebank Collection](https://aclanthology.org/2020.lrec-1.497/) — UD v2 with language coverage and baseline accuracies 97–98%.

[22] [Universal POS Tags](https://universaldependencies.org/u/pos/) — UD POS tag definitions and morphological features.

[23] [DSSP 4: FAIR Annotation of Protein Secondary Structure](https://pmc.ncbi.nlm.nih.gov/articles/PMC12268231/) — DSSP 4 (2024): 8-state annotation, hydrogen-bond based.

[24] [PS4: Next-Generation Dataset for Protein Secondary Structure Prediction](https://www.tandfonline.com/doi/10.2144/btn-2023-0024) — Peracha et al. (2023): PS4 dataset with 18,731 chains, DSSP labels.

[25] [GitHub: omarperacha/ps4-dataset](https://github.com/omarperacha/ps4-dataset) — PS4 dataset with train/val/test splits and evaluation code.

[26] [MUFold-SS: Protein Secondary Structure Prediction](https://arxiv.org/pdf/1709.06165) — Q3/Q8 accuracy benchmarks: baseline HMM 80%, state-of-the-art 84%, theoretical max 88%.

[27] [Regime-Switching Factor Investing with Hidden Markov Models](https://www.mdpi.com/1911-8074/13/12/311) — HMM regime-switching for S&P 500: 2-state model, 5–10% likelihood improvement.

[28] [Market Regime Detection Using Hidden Markov Models](https://www.quantstart.com/articles/market-regime-detection-using-hidden-markov-models-in-qstrader/) — HMM regime detection with VIX correlation validation.

[29] [Improving S&P 500 Volatility Forecasting via Regime-Switching](https://arxiv.org/html/2510.03236v1) — Financial HMM with multiple random restarts, volatility clustering, local optima.

[30] [hmmlearn Documentation: Tutorial](https://hmmlearn.readthedocs.io/en/latest/tutorial.html) — hmmlearn API: Baum-Welch EM, covariance types, likelihood.

[31] [pomegranate Documentation: Hidden Markov Models](https://pomegranate.readthedocs.io/en/latest/tutorials/B_Model_Tutorial_4_Hidden_Markov_Models.html) — pomegranate HMM: DenseHMM vs. SparseHMM performance.

[32] [Hidden Markov Models as Recurrent Neural Networks](https://arxiv.org/pdf/2006.03151) — HMMs as RNNs; neural parameterization architecture design.

[33] [Identifying Metric Structures of Deep Latent Variable Models](https://arxiv.org/html/2502.13757v3) — 2025 work on identifiability of Riemannian properties in latent variable models.

## Follow-up Questions

- How do empirical convergence rates of EM + Riemannian SGD on SPD manifolds compare across Log-Cholesky, Power-Cholesky, and Affine-Invariant metrics, and what initialization strategies minimize sensitivity to local optima in mixed discrete-continuous settings?
- Can identifiability of state embeddings φ and metric g be formally characterized up to isometry, and what are the minimal regularization constraints needed to break gauge freedom in MR-HMM?
- For what manifold dimensions d does MR-HMM achieve sample efficiency gains over neural HMMs, and is there a principled method to select d without cross-validation?

---
*Generated by AI Inventor Pipeline*
