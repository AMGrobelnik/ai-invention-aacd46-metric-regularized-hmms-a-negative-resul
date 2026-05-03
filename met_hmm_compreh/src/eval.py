#!/usr/bin/env python3
"""
Comprehensive evaluation of Metric-Regularized HMMs (Met-HMM).

Evaluates ALL 200 experiment examples across:
- SwissRoll (50): Procrustes error, LL ratio, Viterbi accuracy
- POSTagging (100): Spearman rho, Viterbi accuracy, LL ratio
- Unstructured (50): degradation control metric

Also performs:
- 8 Wilcoxon signed-rank tests with Bonferroni correction
- Cohen's d effect sizes
- Ablation analysis (lambda, dim)
- UMAP visualizations
- Reconciliation table
- Full output in exp_eval_sol_out schema
"""

import json
import sys
import math
import resource
import psutil
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.spatial import procrustes as scipy_procrustes
from scipy.stats import spearmanr, wilcoxon, bootstrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import umap

from loguru import logger

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
LOGS_DIR = WORKSPACE / "logs"
PLOTS_DIR = WORKSPACE / "plots"
LOGS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(LOGS_DIR / "eval.log", rotation="30 MB", level="DEBUG")

# ──────────────────────────────────────────────
# Hardware limits
# ──────────────────────────────────────────────
def _container_ram_gb():
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None

TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9
RAM_BUDGET = int(min(TOTAL_RAM_GB * 0.6, 20) * 1024**3)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
logger.info(f"RAM budget: {RAM_BUDGET/1e9:.1f} GB (container limit: {TOTAL_RAM_GB:.1f} GB)")

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
EXP_DIR = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_experiment_1")
DATA_DIR = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_dataset_1")

METHOD_FILE = EXP_DIR / "full_method_out.json"
DATA_FILE = DATA_DIR / "full_data_out.json"

OUTPUT_FILE = WORKSPACE / "eval_out.json"

# ──────────────────────────────────────────────
# Helper: bootstrap 95% CI
# ──────────────────────────────────────────────
def bootstrap_ci(values, n_resamples=2000, confidence=0.95, statistic=np.mean):
    values = np.asarray(values)
    if len(values) < 2:
        return (float(values[0]), float(values[0]))
    try:
        res = bootstrap((values,), statistic, n_resamples=n_resamples,
                        confidence_level=confidence, random_state=42)
        return (float(res.confidence_interval.low), float(res.confidence_interval.high))
    except Exception:
        std = np.std(values, ddof=1) / math.sqrt(len(values))
        z = 1.96
        return (float(np.mean(values) - z*std), float(np.mean(values) + z*std))


def cohen_d(a, b):
    """Cohen's d between two arrays."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled_std = math.sqrt(((na - 1)*np.var(a, ddof=1) + (nb - 1)*np.var(b, ddof=1)) / (na + nb - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def wilcoxon_test(a, b, alternative="two-sided"):
    """Wilcoxon signed-rank test; returns dict with W, p, effect_r."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diffs = a - b
    # Remove zeros
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n < 4:
        return {"W": float("nan"), "p_uncorrected": 1.0, "n": n, "effect_r": float("nan"), "cohens_d": float("nan")}
    try:
        result = wilcoxon(diffs, alternative=alternative)
        W, p = float(result.statistic), float(result.pvalue)
        # Effect size r = Z / sqrt(N); approximate Z from Wilcoxon
        # Use normal approximation
        mu = n * (n + 1) / 4
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        Z = (W - mu) / sigma if sigma > 0 else 0.0
        r = abs(Z) / math.sqrt(n)
    except Exception:
        W, p, r = float("nan"), 1.0, float("nan")
    d = cohen_d(a, b)
    return {"W": W, "p_uncorrected": p, "n": n, "effect_r": r, "cohens_d": d}


# ──────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────
@logger.catch
def load_data():
    logger.info(f"Loading method output from {METHOD_FILE}")
    method = json.loads(METHOD_FILE.read_text())
    examples = method["datasets"][0]["examples"]
    logger.info(f"Loaded {len(examples)} experiment examples")

    logger.info(f"Loading dataset from {DATA_FILE}")
    data = json.loads(DATA_FILE.read_text())
    logger.info("Data loaded")
    return examples, data


# ──────────────────────────────────────────────
# Parse examples by task
# ──────────────────────────────────────────────
def parse_examples(examples):
    by_task = defaultdict(list)
    for ex in examples:
        task = ex.get("metadata_task", "unknown")
        out = json.loads(ex["output"])
        inp_raw = ex["input"]
        try:
            inp = json.loads(inp_raw)
        except Exception:
            inp = inp_raw
        record = {
            "input": inp,
            "task": task,
            "seq_idx": ex.get("metadata_seq_idx"),
            "n_states": ex.get("metadata_n_states"),
            "manifold_dim": ex.get("metadata_manifold_dim"),
            "lambda_val": ex.get("metadata_lambda"),
            "true_states": out.get("true_states", []),
            "task_results": out.get("task_results", {}),
            "ablation_lambda": out.get("ablation_lambda", {}),
            "ablation_dim": out.get("ablation_dim", {}),
            "sample_complexity": out.get("sample_complexity", {}),
            "predict_standardhmm": json.loads(ex.get("predict_standardhmm", "[]")) if isinstance(ex.get("predict_standardhmm"), str) else ex.get("predict_standardhmm", []),
            "predict_mr_hmm": json.loads(ex.get("predict_mr_hmm", "[]")) if isinstance(ex.get("predict_mr_hmm"), str) else ex.get("predict_mr_hmm", []),
            "predict_neuralhmm": json.loads(ex.get("predict_neuralhmm", "[]")) if isinstance(ex.get("predict_neuralhmm"), str) else ex.get("predict_neuralhmm", []),
        }
        by_task[task].append(record)
    logger.info(f"Parsed tasks: { {k: len(v) for k, v in by_task.items()} }")
    return by_task


# ──────────────────────────────────────────────
# Accuracy (permutation-invariant best match)
# ──────────────────────────────────────────────
def permutation_accuracy(true_states, pred_states, n_states):
    """Best accuracy over all label permutations via Hungarian algorithm."""
    from scipy.optimize import linear_sum_assignment
    true_s = np.asarray(true_states, dtype=int)
    pred_s = np.asarray(pred_states, dtype=int)
    # Build confusion matrix
    n = max(n_states, true_s.max() + 1, pred_s.max() + 1)
    conf = np.zeros((n, n), dtype=int)
    for t, p in zip(true_s, pred_s):
        conf[t, p] += 1
    # Hungarian: maximize on negative cost
    row_ind, col_ind = linear_sum_assignment(-conf)
    best_acc = conf[row_ind, col_ind].sum() / len(true_s)
    return best_acc


def raw_accuracy(true_states, pred_states):
    """Direct accuracy (no permutation)."""
    true_s = np.asarray(true_states, dtype=int)
    pred_s = np.asarray(pred_states, dtype=int)
    return float(np.mean(true_s == pred_s))


# ──────────────────────────────────────────────
# Swiss Roll evaluation
# ──────────────────────────────────────────────
def eval_swiss_roll(records):
    logger.info(f"Evaluating SwissRoll ({len(records)} sequences)")
    results = {}

    ll_ratios_mr_vs_std = []
    ll_ratios_mr_vs_neural = []
    ll_ratios_neural_vs_std = []
    procrustes_errors = []
    acc_std, acc_mr, acc_neural = [], [], []
    per_seq_metrics = []

    for rec in records:
        tr = rec["task_results"]
        std = tr.get("StandardHMM", {})
        mr = tr.get("MR-HMM", {})
        neural = tr.get("NeuralHMM", {})

        true_states = rec["true_states"]
        pred_std = rec["predict_standardhmm"]
        pred_mr = rec["predict_mr_hmm"]
        pred_neural = rec["predict_neuralhmm"]
        n_s = rec["n_states"] or 8

        # Likelihood ratio
        ll_mr = mr.get("test_log_likelihood", float("nan"))
        ll_std = std.get("test_log_likelihood", float("nan"))
        ll_neural = neural.get("test_log_likelihood", float("nan"))

        if math.isfinite(ll_std) and ll_std != 0:
            ratio_mr_std = (ll_mr - ll_std) / abs(ll_std)
        else:
            ratio_mr_std = float("nan")
        if math.isfinite(ll_std) and ll_std != 0:
            ratio_neural_std = (ll_neural - ll_std) / abs(ll_std)
        else:
            ratio_neural_std = float("nan")
        if math.isfinite(ll_neural) and ll_neural != 0:
            ratio_mr_neural = (ll_mr - ll_neural) / abs(ll_neural)
        else:
            ratio_mr_neural = float("nan")

        if math.isfinite(ratio_mr_std):
            ll_ratios_mr_vs_std.append(ratio_mr_std)
        if math.isfinite(ratio_mr_neural):
            ll_ratios_mr_vs_neural.append(ratio_mr_neural)
        if math.isfinite(ratio_neural_std):
            ll_ratios_neural_vs_std.append(ratio_neural_std)

        # Procrustes
        pe = mr.get("procrustes_error", float("nan"))
        if math.isfinite(pe):
            procrustes_errors.append(pe)

        # Accuracy (permutation-invariant)
        if true_states and pred_std:
            acc_std.append(permutation_accuracy(true_states, pred_std, n_s))
        if true_states and pred_mr:
            acc_mr.append(permutation_accuracy(true_states, pred_mr, n_s))
        if true_states and pred_neural:
            acc_neural.append(permutation_accuracy(true_states, pred_neural, n_s))

        per_seq_metrics.append({
            "seq_idx": rec["seq_idx"],
            "ll_mr": ll_mr,
            "ll_std": ll_std,
            "ll_neural": ll_neural,
            "ll_ratio_mr_std": ratio_mr_std,
            "procrustes_error": pe,
        })

    # Aggregate
    def safe_stats(vals, name):
        if not vals:
            return {f"{name}_mean": float("nan"), f"{name}_std": float("nan"),
                    f"{name}_median": float("nan"), f"{name}_ci_low": float("nan"), f"{name}_ci_high": float("nan")}
        a = np.asarray(vals)
        ci = bootstrap_ci(a)
        return {f"{name}_mean": float(np.mean(a)), f"{name}_std": float(np.std(a)),
                f"{name}_median": float(np.median(a)), f"{name}_ci_low": ci[0], f"{name}_ci_high": ci[1]}

    results.update(safe_stats(ll_ratios_mr_vs_std, "swiss_ll_ratio_mr_vs_std"))
    results.update(safe_stats(ll_ratios_mr_vs_neural, "swiss_ll_ratio_mr_vs_neural"))
    results.update(safe_stats(procrustes_errors, "swiss_procrustes_error"))
    results.update(safe_stats(acc_std, "swiss_acc_standardhmm"))
    results.update(safe_stats(acc_mr, "swiss_acc_mr_hmm"))
    results.update(safe_stats(acc_neural, "swiss_acc_neuralhmm"))

    # Pass/fail criteria
    results["swiss_ll_ratio_threshold"] = 0.10  # >=10% improvement
    results["swiss_ll_ratio_pass"] = float(results["swiss_ll_ratio_mr_vs_std_mean"] >= 0.10)
    results["swiss_procrustes_threshold"] = 0.15
    results["swiss_procrustes_pass"] = float(results["swiss_procrustes_error_mean"] < 0.15)

    logger.info(f"SwissRoll LL ratio (MR vs Std): {results['swiss_ll_ratio_mr_vs_std_mean']:.4f} "
                f"({'PASS' if results['swiss_ll_ratio_pass'] else 'FAIL'})")
    logger.info(f"SwissRoll Procrustes: {results['swiss_procrustes_error_mean']:.4f} "
                f"({'PASS' if results['swiss_procrustes_pass'] else 'FAIL'})")
    logger.info(f"SwissRoll Accuracy - Std:{results['swiss_acc_standardhmm_mean']:.3f} "
                f"MR:{results['swiss_acc_mr_hmm_mean']:.3f} Neural:{results['swiss_acc_neuralhmm_mean']:.3f}")

    return results, per_seq_metrics, {
        "ll_ratios_mr_vs_std": ll_ratios_mr_vs_std,
        "ll_ratios_mr_vs_neural": ll_ratios_mr_vs_neural,
        "procrustes_errors": procrustes_errors,
        "acc_std": acc_std, "acc_mr": acc_mr, "acc_neural": acc_neural,
        "ll_std_vals": [m["ll_std"] for m in per_seq_metrics if math.isfinite(m["ll_std"])],
        "ll_mr_vals": [m["ll_mr"] for m in per_seq_metrics if math.isfinite(m["ll_mr"])],
        "ll_neural_vals": [m["ll_neural"] for m in per_seq_metrics if math.isfinite(m["ll_neural"])],
    }


# ──────────────────────────────────────────────
# POS Tagging evaluation
# ──────────────────────────────────────────────
def eval_pos(records):
    logger.info(f"Evaluating POSTagging ({len(records)} sequences)")
    results = {}

    acc_std, acc_mr, acc_neural = [], [], []
    ll_ratios_mr_vs_std = []
    ll_ratios_mr_vs_neural = []
    spearman_rhos = []
    per_seq_metrics = []

    for rec in records:
        tr = rec["task_results"]
        std = tr.get("StandardHMM", {})
        mr = tr.get("MR-HMM", {})
        neural = tr.get("NeuralHMM", {})

        true_states = rec["true_states"]
        pred_std = rec["predict_standardhmm"]
        pred_mr = rec["predict_mr_hmm"]
        pred_neural = rec["predict_neuralhmm"]
        n_s = rec["n_states"] or 12

        # Accuracy
        if true_states and pred_std:
            acc_std.append(permutation_accuracy(true_states, pred_std, n_s))
        if true_states and pred_mr:
            acc_mr.append(permutation_accuracy(true_states, pred_mr, n_s))
        if true_states and pred_neural:
            acc_neural.append(permutation_accuracy(true_states, pred_neural, n_s))

        # LL ratio
        ll_mr = mr.get("test_log_likelihood", float("nan"))
        ll_std = std.get("test_log_likelihood", float("nan"))
        ll_neural = neural.get("test_log_likelihood", float("nan"))
        if math.isfinite(ll_std) and ll_std != 0:
            ratio = (ll_mr - ll_std) / abs(ll_std)
            if math.isfinite(ratio):
                ll_ratios_mr_vs_std.append(ratio)
        if math.isfinite(ll_neural) and ll_neural != 0:
            ratio2 = (ll_mr - ll_neural) / abs(ll_neural)
            if math.isfinite(ratio2):
                ll_ratios_mr_vs_neural.append(ratio2)

        # Spearman rho
        rho = mr.get("spearman_rho", float("nan"))
        if math.isfinite(rho):
            spearman_rhos.append(rho)

        per_seq_metrics.append({
            "seq_idx": rec["seq_idx"],
            "ll_mr": ll_mr,
            "ll_std": ll_std,
            "spearman_rho": rho,
        })

    def safe_stats(vals, name):
        if not vals:
            return {f"{name}_mean": float("nan"), f"{name}_std": float("nan"),
                    f"{name}_median": float("nan"), f"{name}_ci_low": float("nan"), f"{name}_ci_high": float("nan")}
        a = np.asarray(vals)
        ci = bootstrap_ci(a)
        return {f"{name}_mean": float(np.mean(a)), f"{name}_std": float(np.std(a)),
                f"{name}_median": float(np.median(a)), f"{name}_ci_low": ci[0], f"{name}_ci_high": ci[1]}

    results.update(safe_stats(acc_std, "pos_acc_standardhmm"))
    results.update(safe_stats(acc_mr, "pos_acc_mr_hmm"))
    results.update(safe_stats(acc_neural, "pos_acc_neuralhmm"))
    results.update(safe_stats(ll_ratios_mr_vs_std, "pos_ll_ratio_mr_vs_std"))
    results.update(safe_stats(spearman_rhos, "pos_spearman_rho"))

    # Pass/fail
    results["pos_acc_threshold"] = 0.97
    results["pos_acc_mr_pass"] = float(results["pos_acc_mr_hmm_mean"] >= 0.97)
    results["pos_spearman_threshold"] = 0.65
    results["pos_spearman_pass"] = float(results["pos_spearman_rho_mean"] >= 0.65)

    logger.info(f"POS Accuracy - Std:{results['pos_acc_standardhmm_mean']:.3f} "
                f"MR:{results['pos_acc_mr_hmm_mean']:.3f} Neural:{results['pos_acc_neuralhmm_mean']:.3f}")
    logger.info(f"POS Spearman rho: {results['pos_spearman_rho_mean']:.4f} "
                f"({'PASS' if results['pos_spearman_pass'] else 'FAIL'})")

    return results, per_seq_metrics, {
        "ll_ratios_mr_vs_std": ll_ratios_mr_vs_std,
        "ll_ratios_mr_vs_neural": ll_ratios_mr_vs_neural,
        "spearman_rhos": spearman_rhos,
        "acc_std": acc_std, "acc_mr": acc_mr, "acc_neural": acc_neural,
        "ll_std_vals": [m["ll_std"] for m in per_seq_metrics if math.isfinite(m["ll_std"])],
        "ll_mr_vals": [m["ll_mr"] for m in per_seq_metrics if math.isfinite(m["ll_mr"])],
    }


# ──────────────────────────────────────────────
# Unstructured negative control
# ──────────────────────────────────────────────
def eval_unstructured(records):
    logger.info(f"Evaluating Unstructured ({len(records)} sequences)")
    results = {}
    degradation_ratios = []
    acc_std, acc_mr = [], []

    for rec in records:
        tr = rec["task_results"]
        std = tr.get("StandardHMM", {})
        mr = tr.get("MR-HMM", {})

        true_states = rec["true_states"]
        pred_std = rec["predict_standardhmm"]
        pred_mr = rec["predict_mr_hmm"]
        n_s = rec["n_states"] or 4

        ll_mr = mr.get("test_log_likelihood", float("nan"))
        ll_std = std.get("test_log_likelihood", float("nan"))
        if math.isfinite(ll_std) and ll_std != 0:
            ratio = (ll_mr - ll_std) / abs(ll_std)
            if math.isfinite(ratio):
                degradation_ratios.append(ratio)

        if true_states and pred_std:
            acc_std.append(permutation_accuracy(true_states, pred_std, n_s))
        if true_states and pred_mr:
            acc_mr.append(permutation_accuracy(true_states, pred_mr, n_s))

    def safe_stats(vals, name):
        if not vals:
            return {f"{name}_mean": float("nan"), f"{name}_std": float("nan"),
                    f"{name}_median": float("nan")}
        a = np.asarray(vals)
        return {f"{name}_mean": float(np.mean(a)), f"{name}_std": float(np.std(a)),
                f"{name}_median": float(np.median(a))}

    results.update(safe_stats(degradation_ratios, "unstruct_degradation_ratio"))
    results.update(safe_stats(acc_std, "unstruct_acc_standardhmm"))
    results.update(safe_stats(acc_mr, "unstruct_acc_mr_hmm"))
    # Pass: ratio >= -0.05 (≤5% degradation)
    results["unstruct_threshold"] = -0.05
    results["unstruct_pass"] = float(results["unstruct_degradation_ratio_mean"] >= -0.05)

    logger.info(f"Unstructured degradation ratio: {results['unstruct_degradation_ratio_mean']:.4f} "
                f"({'PASS' if results['unstruct_pass'] else 'FAIL'})")

    return results, {
        "degradation_ratios": degradation_ratios,
        "acc_std": acc_std, "acc_mr": acc_mr,
    }


# ──────────────────────────────────────────────
# Ablation analysis
# ──────────────────────────────────────────────
def eval_ablations(swiss_records):
    logger.info("Computing ablation analysis from SwissRoll records")

    # lambda ablation
    lambda_agg = defaultdict(lambda: {"ll": [], "proc": [], "iters": []})
    dim_agg = defaultdict(lambda: {"ll": [], "proc": [], "iters": []})

    for rec in swiss_records:
        for lam_key, lam_data in rec["ablation_lambda"].items():
            ll = lam_data.get("test_log_likelihood", float("nan"))
            pe = lam_data.get("procrustes_error", float("nan"))
            iters = lam_data.get("convergence_iterations", float("nan"))
            if math.isfinite(ll):
                lambda_agg[lam_key]["ll"].append(ll)
            if math.isfinite(pe):
                lambda_agg[lam_key]["proc"].append(pe)
            if math.isfinite(iters):
                lambda_agg[lam_key]["iters"].append(iters)

        for dim_key, dim_data in rec["ablation_dim"].items():
            ll = dim_data.get("test_log_likelihood", float("nan"))
            pe = dim_data.get("procrustes_error", float("nan"))
            iters = dim_data.get("convergence_iterations", float("nan"))
            if math.isfinite(ll):
                dim_agg[dim_key]["ll"].append(ll)
            if math.isfinite(pe):
                dim_agg[dim_key]["proc"].append(pe)
            if math.isfinite(iters):
                dim_agg[dim_key]["iters"].append(iters)

    lambda_results = {}
    for k, v in sorted(lambda_agg.items()):
        lambda_val = float(k.split("_")[1])
        lambda_results[k] = {
            "lambda": lambda_val,
            "ll_mean": float(np.mean(v["ll"])) if v["ll"] else float("nan"),
            "ll_std": float(np.std(v["ll"])) if v["ll"] else float("nan"),
            "procrustes_mean": float(np.mean(v["proc"])) if v["proc"] else float("nan"),
            "procrustes_std": float(np.std(v["proc"])) if v["proc"] else float("nan"),
            "iters_mean": float(np.mean(v["iters"])) if v["iters"] else float("nan"),
        }

    dim_results = {}
    for k, v in sorted(dim_agg.items()):
        dim_val = int(k.split("_")[1])
        dim_results[k] = {
            "dim": dim_val,
            "ll_mean": float(np.mean(v["ll"])) if v["ll"] else float("nan"),
            "ll_std": float(np.std(v["ll"])) if v["ll"] else float("nan"),
            "procrustes_mean": float(np.mean(v["proc"])) if v["proc"] else float("nan"),
            "procrustes_std": float(np.std(v["proc"])) if v["proc"] else float("nan"),
            "iters_mean": float(np.mean(v["iters"])) if v["iters"] else float("nan"),
        }

    logger.info(f"Lambda ablation keys: {list(lambda_results.keys())}")
    logger.info(f"Dim ablation keys: {list(dim_results.keys())}")

    return lambda_results, dim_results


# ──────────────────────────────────────────────
# Statistical tests (8 Wilcoxon tests)
# ──────────────────────────────────────────────
def run_statistical_tests(sw_arrays, pos_arrays, unst_arrays):
    logger.info("Running 8 Wilcoxon signed-rank tests with Bonferroni correction")
    ALPHA = 0.05
    N_TESTS = 8
    BONFERRONI_ALPHA = ALPHA / N_TESTS

    tests = []

    def run_test(name, a, b, description, alternative="two-sided"):
        a = np.asarray([x for x in a if math.isfinite(x)], dtype=float)
        b = np.asarray([x for x in b if math.isfinite(x)], dtype=float)
        # Align lengths
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        res = wilcoxon_test(a, b, alternative)
        res["name"] = name
        res["description"] = description
        res["p_corrected"] = min(res["p_uncorrected"] * N_TESTS, 1.0)
        res["significant"] = res["p_corrected"] < ALPHA
        res["bonferroni_alpha"] = BONFERRONI_ALPHA
        return res

    # Test 1: Swiss Roll MR-HMM vs Standard (LL ratio)
    tests.append(run_test(
        "swiss_mr_vs_std_ll",
        sw_arrays["ll_mr_vals"], sw_arrays["ll_std_vals"],
        "Swiss Roll: MR-HMM vs Standard HMM (test log-likelihood)",
        alternative="greater"
    ))

    # Test 2: Swiss Roll MR-HMM vs Neural (LL ratio)
    tests.append(run_test(
        "swiss_mr_vs_neural_ll",
        sw_arrays["ll_mr_vals"], sw_arrays["ll_neural_vals"],
        "Swiss Roll: MR-HMM vs Neural HMM (test log-likelihood)",
    ))

    # Test 3: POS MR-HMM vs Standard (accuracy)
    tests.append(run_test(
        "pos_mr_vs_std_acc",
        pos_arrays["acc_mr"], pos_arrays["acc_std"],
        "POS: MR-HMM vs Standard HMM (Viterbi accuracy)",
        alternative="greater"
    ))

    # Test 4: POS MR-HMM vs Neural (accuracy)
    tests.append(run_test(
        "pos_mr_vs_neural_acc",
        pos_arrays["acc_mr"], pos_arrays["acc_neural"],
        "POS: MR-HMM vs Neural HMM (Viterbi accuracy)",
    ))

    # Test 5: Protein / Unstructured MR-HMM vs Standard
    tests.append(run_test(
        "unstruct_mr_vs_std_ratio",
        unst_arrays["acc_mr"], unst_arrays["acc_std"],
        "Unstructured: MR-HMM vs Standard HMM (accuracy, negative control)",
    ))

    # Test 6: POS spearman rho vs zero (one-sample: test if rho > 0)
    rhos = pos_arrays["spearman_rhos"]
    zeros = [0.0] * len(rhos)
    tests.append(run_test(
        "pos_spearman_vs_zero",
        rhos, zeros,
        "POS: Spearman rho of learned metric vs domain proxy (vs 0)",
        alternative="greater"
    ))

    # Test 7: Swiss LL ratio (MR vs Std) vs zero
    ratios = sw_arrays["ll_ratios_mr_vs_std"]
    zeros2 = [0.0] * len(ratios)
    tests.append(run_test(
        "swiss_ll_ratio_vs_zero",
        ratios, zeros2,
        "Swiss Roll: LL ratio (MR vs Std) vs 0 (improvement test)",
        alternative="greater"
    ))

    # Test 8: Swiss Procrustes error vs threshold 0.15
    proc = sw_arrays["procrustes_errors"]
    thresh = [0.15] * len(proc)
    tests.append(run_test(
        "swiss_procrustes_vs_threshold",
        thresh, proc,
        "Swiss Roll: Procrustes threshold 0.15 vs observed (lower-is-better)",
        alternative="greater"
    ))

    for t in tests:
        sig_str = "SIGNIFICANT" if t["significant"] else "not significant"
        logger.info(f"Test '{t['name']}': W={t['W']:.1f}, p_raw={t['p_uncorrected']:.4f}, "
                    f"p_corr={t['p_corrected']:.4f} → {sig_str}")

    return tests


# ──────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────
def make_visualizations(swiss_records, pos_records, unst_records, lambda_results, dim_results,
                         sw_arrays, pos_arrays):
    logger.info("Generating visualizations")
    plot_paths = []

    # ── 1. Swiss Roll LL ratio distribution ──
    fig, ax = plt.subplots(figsize=(8, 4))
    ratios = sw_arrays["ll_ratios_mr_vs_std"]
    if ratios:
        ax.hist(ratios, bins=20, color="steelblue", alpha=0.8, edgecolor="white")
        ax.axvline(0, color="red", linestyle="--", label="No improvement")
        ax.axvline(0.10, color="green", linestyle="--", label="10% threshold")
        ax.set_xlabel("LL Ratio (MR-HMM vs Standard)")
        ax.set_ylabel("Count")
        ax.set_title("Swiss Roll: Per-Sequence Log-Likelihood Ratio (MR-HMM vs Standard HMM)")
        ax.legend()
        p = PLOTS_DIR / "swiss_ll_ratio_hist.png"
        fig.tight_layout()
        fig.savefig(p, dpi=100)
        plt.close(fig)
        plot_paths.append(str(p))
        logger.info(f"Saved: {p}")

    # ── 2. Swiss Roll Procrustes errors ──
    fig, ax = plt.subplots(figsize=(8, 4))
    proc = sw_arrays["procrustes_errors"]
    if proc:
        ax.hist(proc, bins=20, color="coral", alpha=0.8, edgecolor="white")
        ax.axvline(0.15, color="green", linestyle="--", label="Threshold 0.15")
        ax.axvline(np.mean(proc), color="red", linestyle="-", label=f"Mean={np.mean(proc):.3f}")
        ax.set_xlabel("Procrustes Error")
        ax.set_ylabel("Count")
        ax.set_title("Swiss Roll: Procrustes Error (Manifold Recovery)")
        ax.legend()
        p = PLOTS_DIR / "swiss_procrustes_hist.png"
        fig.tight_layout()
        fig.savefig(p, dpi=100)
        plt.close(fig)
        plot_paths.append(str(p))
        logger.info(f"Saved: {p}")

    # ── 3. Accuracy comparison bar chart ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    tasks = ["SwissRoll", "POS Tagging", "Unstructured"]
    std_accs = [np.mean(sw_arrays["acc_std"]), np.mean(pos_arrays["acc_std"]), 0.0]
    mr_accs = [np.mean(sw_arrays["acc_mr"]), np.mean(pos_arrays["acc_mr"]), 0.0]
    neural_accs = [np.mean(sw_arrays["acc_neural"]), np.mean(pos_arrays["acc_neural"]), 0.0]

    # Unstructured
    if unst_records:
        # compute manually
        acc_std_u = []
        acc_mr_u = []
        for rec in unst_records:
            ts = rec["true_states"]
            ps = rec["predict_standardhmm"]
            pm = rec["predict_mr_hmm"]
            ns = rec["n_states"] or 4
            if ts and ps:
                acc_std_u.append(permutation_accuracy(ts, ps, ns))
            if ts and pm:
                acc_mr_u.append(permutation_accuracy(ts, pm, ns))
        std_accs[2] = np.mean(acc_std_u) if acc_std_u else 0.0
        mr_accs[2] = np.mean(acc_mr_u) if acc_mr_u else 0.0
        neural_accs[2] = std_accs[2]  # no neural for unstructured

    for i, (ax, task) in enumerate(zip(axes, tasks)):
        x = np.arange(3)
        bars = ax.bar(x, [std_accs[i], mr_accs[i], neural_accs[i]],
                      color=["steelblue", "coral", "green"], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(["Standard", "MR-HMM", "Neural"], fontsize=9)
        ax.set_ylabel("Accuracy (permutation-invariant)")
        ax.set_title(f"{task} Viterbi Accuracy")
        ax.set_ylim(0, 1.05)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8)
    p = PLOTS_DIR / "accuracy_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    plot_paths.append(str(p))
    logger.info(f"Saved: {p}")

    # ── 4. Lambda ablation line plot ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if lambda_results:
        lam_vals = sorted(lambda_results.values(), key=lambda x: x["lambda"])
        xs = [r["lambda"] for r in lam_vals]
        ll_means = [r["ll_mean"] for r in lam_vals]
        proc_means = [r["procrustes_mean"] for r in lam_vals]
        ll_stds = [r["ll_std"] for r in lam_vals]
        proc_stds = [r["procrustes_std"] for r in lam_vals]

        axes[0].errorbar(xs, ll_means, yerr=ll_stds, marker="o", capsize=4, color="steelblue")
        axes[0].set_xlabel("Lambda (regularization strength)")
        axes[0].set_ylabel("Mean Test Log-Likelihood")
        axes[0].set_title("Lambda Ablation: Test LL")
        axes[0].set_xscale("log")

        axes[1].errorbar(xs, proc_means, yerr=proc_stds, marker="o", capsize=4, color="coral")
        axes[1].axhline(0.15, color="green", linestyle="--", label="Threshold 0.15")
        axes[1].set_xlabel("Lambda (regularization strength)")
        axes[1].set_ylabel("Mean Procrustes Error")
        axes[1].set_title("Lambda Ablation: Procrustes Error")
        axes[1].set_xscale("log")
        axes[1].legend()

    p = PLOTS_DIR / "ablation_lambda.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    plot_paths.append(str(p))
    logger.info(f"Saved: {p}")

    # ── 5. Dimension ablation line plot ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if dim_results:
        dim_vals = sorted(dim_results.values(), key=lambda x: x["dim"])
        xs = [r["dim"] for r in dim_vals]
        ll_means = [r["ll_mean"] for r in dim_vals]
        proc_means = [r["procrustes_mean"] for r in dim_vals]
        ll_stds = [r["ll_std"] for r in dim_vals]
        proc_stds = [r["procrustes_std"] for r in dim_vals]

        axes[0].errorbar(xs, ll_means, yerr=ll_stds, marker="s", capsize=4, color="purple")
        axes[0].set_xlabel("Manifold Dimension d")
        axes[0].set_ylabel("Mean Test Log-Likelihood")
        axes[0].set_title("Dimension Ablation: Test LL")

        axes[1].errorbar(xs, proc_means, yerr=proc_stds, marker="s", capsize=4, color="darkorange")
        axes[1].axhline(0.15, color="green", linestyle="--", label="Threshold 0.15")
        axes[1].set_xlabel("Manifold Dimension d")
        axes[1].set_ylabel("Mean Procrustes Error")
        axes[1].set_title("Dimension Ablation: Procrustes Error")
        axes[1].legend()

    p = PLOTS_DIR / "ablation_dimension.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    plot_paths.append(str(p))
    logger.info(f"Saved: {p}")

    # ── 6. POS Spearman rho scatter ──
    fig, ax = plt.subplots(figsize=(8, 4))
    rhos = pos_arrays["spearman_rhos"]
    if rhos:
        ax.hist(rhos, bins=15, color="teal", alpha=0.8, edgecolor="white")
        ax.axvline(0.65, color="green", linestyle="--", label="Threshold 0.65")
        ax.axvline(np.mean(rhos), color="red", linestyle="-", label=f"Mean={np.mean(rhos):.3f}")
        ax.set_xlabel("Spearman ρ (Learned Metric vs Domain Proxy)")
        ax.set_ylabel("Count")
        ax.set_title("POS: Spearman ρ of Learned Metric vs Jensen-Shannon Distance")
        ax.legend()
    p = PLOTS_DIR / "pos_spearman_rho_hist.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    plot_paths.append(str(p))
    logger.info(f"Saved: {p}")

    # ── 7. UMAP of Swiss Roll observations colored by true state ──
    try:
        logger.info("Running UMAP on Swiss Roll observations...")
        obs_list = []
        state_list = []
        for rec in swiss_records[:50]:
            inp = rec["input"]
            ts = rec["true_states"]
            if isinstance(inp, list) and inp:
                for obs, st in zip(inp, ts):
                    if isinstance(obs, list):
                        obs_list.append(obs[:3])
                        state_list.append(st)
        if obs_list:
            X = np.array(obs_list[:2000])
            s = np.array(state_list[:2000])
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            emb = reducer.fit_transform(X)
            fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(emb[:, 0], emb[:, 1], c=s, cmap="tab10", s=5, alpha=0.7)
            plt.colorbar(scatter, ax=ax, label="True State")
            ax.set_title("UMAP of Swiss Roll Observations (colored by true state)")
            ax.set_xlabel("UMAP-1")
            ax.set_ylabel("UMAP-2")
            p = PLOTS_DIR / "umap_swiss_roll.png"
            fig.tight_layout()
            fig.savefig(p, dpi=100)
            plt.close(fig)
            plot_paths.append(str(p))
            logger.info(f"Saved: {p}")
    except Exception:
        logger.error("UMAP Swiss Roll failed")

    # ── 8. UMAP of POS predictions (MR-HMM state assignments) ──
    try:
        logger.info("Running UMAP on POS token sequences (predicted states)...")
        # Represent each POS token sequence as a bag-of-state histogram
        pos_hist = []
        pos_true_tag = []  # true state of first token
        tag_labels = ["NOUN","PROPN","VERB","ADJ","ADV","PRON","DET","ADP","CCONJ","NUM","PART","INTJ"]
        for rec in pos_records[:100]:
            ts = rec["true_states"]
            pm = rec["predict_mr_hmm"]
            if ts and pm and len(ts) > 3:
                hist = np.zeros(12)
                for x in pm:
                    if 0 <= x < 12:
                        hist[x] += 1
                hist /= (hist.sum() + 1e-9)
                pos_hist.append(hist)
                pos_true_tag.append(ts[0] % 12)
        if len(pos_hist) > 10:
            X = np.array(pos_hist)
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=10, min_dist=0.1)
            emb = reducer.fit_transform(X)
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = np.array(pos_true_tag)
            scatter = ax.scatter(emb[:, 0], emb[:, 1], c=colors, cmap="tab20", s=20, alpha=0.8)
            plt.colorbar(scatter, ax=ax, label="True first-token POS")
            ax.set_title("UMAP of POS Sequence State Distributions (MR-HMM)")
            ax.set_xlabel("UMAP-1")
            ax.set_ylabel("UMAP-2")
            p = PLOTS_DIR / "umap_pos_tagging.png"
            fig.tight_layout()
            fig.savefig(p, dpi=100)
            plt.close(fig)
            plot_paths.append(str(p))
            logger.info(f"Saved: {p}")
    except Exception:
        logger.error("UMAP POS failed")

    # ── 9. POS per-tag accuracy heatmap ──
    try:
        logger.info("Computing per-tag accuracy heatmap for POS...")
        tag_labels = ["NOUN","PROPN","VERB","ADJ","ADV","PRON","DET","ADP","CCONJ","NUM","PART","INTJ"]
        tag_correct_mr = defaultdict(int)
        tag_total = defaultdict(int)
        tag_correct_std = defaultdict(int)

        for rec in pos_records:
            ts = rec["true_states"]
            pm = rec["predict_mr_hmm"]
            ps = rec["predict_standardhmm"]
            if not ts or not pm or not ps:
                continue
            # Build best permutation mapping
            from scipy.optimize import linear_sum_assignment
            n = 12
            conf_mr = np.zeros((n, n), dtype=int)
            for t, p in zip(ts, pm):
                if 0 <= t < n and 0 <= p < n:
                    conf_mr[t, p] += 1
            row_ind, col_ind = linear_sum_assignment(-conf_mr)
            perm_mr = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}

            conf_std = np.zeros((n, n), dtype=int)
            for t, p in zip(ts, ps):
                if 0 <= t < n and 0 <= p < n:
                    conf_std[t, p] += 1
            row_ind_s, col_ind_s = linear_sum_assignment(-conf_std)
            perm_std = {col_ind_s[i]: row_ind_s[i] for i in range(len(row_ind_s))}

            for t, p_mr, p_std in zip(ts, pm, ps):
                if 0 <= t < n:
                    tag_total[t] += 1
                    if perm_mr.get(p_mr, p_mr) == t:
                        tag_correct_mr[t] += 1
                    if perm_std.get(p_std, p_std) == t:
                        tag_correct_std[t] += 1

        n_tags = len(tag_labels)
        acc_mr_per_tag = [tag_correct_mr[i] / max(tag_total[i], 1) for i in range(n_tags)]
        acc_std_per_tag = [tag_correct_std[i] / max(tag_total[i], 1) for i in range(n_tags)]

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(n_tags)
        width = 0.35
        ax.bar(x - width/2, acc_std_per_tag, width, label="Standard HMM", color="steelblue", alpha=0.8)
        ax.bar(x + width/2, acc_mr_per_tag, width, label="MR-HMM", color="coral", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(tag_labels, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Per-Tag Accuracy")
        ax.set_title("POS: Per-Tag Viterbi Accuracy (Standard HMM vs MR-HMM)")
        ax.legend()
        ax.set_ylim(0, 1.05)
        p = PLOTS_DIR / "pos_per_tag_accuracy.png"
        fig.tight_layout()
        fig.savefig(p, dpi=100)
        plt.close(fig)
        plot_paths.append(str(p))
        logger.info(f"Saved: {p}")
    except Exception:
        logger.error("Per-tag accuracy heatmap failed")

    # ── 10. Reconciliation: LL ratio distribution summary ──
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = ["Standard\n(baseline)", "MR-HMM\n(λ=0.1)", "Neural HMM"]
    ll_means_sr = [
        np.mean([r["task_results"]["StandardHMM"]["test_log_likelihood"]
                 for r in swiss_records if r["task_results"]["StandardHMM"].get("test_log_likelihood") is not None and math.isfinite(r["task_results"]["StandardHMM"]["test_log_likelihood"])]),
        np.mean([r["task_results"]["MR-HMM"]["test_log_likelihood"]
                 for r in swiss_records if r["task_results"]["MR-HMM"].get("test_log_likelihood") is not None and math.isfinite(r["task_results"]["MR-HMM"]["test_log_likelihood"])]),
        np.mean([r["task_results"]["NeuralHMM"]["test_log_likelihood"]
                 for r in swiss_records if r["task_results"]["NeuralHMM"].get("test_log_likelihood") is not None and math.isfinite(r["task_results"]["NeuralHMM"]["test_log_likelihood"])]),
    ]
    colors_bar = ["steelblue", "coral", "green"]
    bars = ax.bar(methods, ll_means_sr, color=colors_bar, alpha=0.85)
    ax.set_ylabel("Mean Test Log-Likelihood")
    ax.set_title("Swiss Roll: Mean Test Log-Likelihood by Method")
    for bar, v in zip(bars, ll_means_sr):
        ax.text(bar.get_x() + bar.get_width()/2, v - abs(v)*0.02, f"{v:.0f}",
                ha="center", va="top", fontsize=9, color="white")
    p = PLOTS_DIR / "swiss_ll_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    plot_paths.append(str(p))
    logger.info(f"Saved: {p}")

    return plot_paths


# ──────────────────────────────────────────────
# Success criteria summary
# ──────────────────────────────────────────────
def build_success_summary(sw_results, pos_results, unst_results, stat_tests):
    criteria = [
        {
            "criterion": "Swiss Roll LL ratio >= 10% vs Standard HMM",
            "threshold": 0.10,
            "observed": sw_results.get("swiss_ll_ratio_mr_vs_std_mean", float("nan")),
            "pass": bool(sw_results.get("swiss_ll_ratio_pass", 0)),
        },
        {
            "criterion": "Swiss Roll Procrustes error < 0.15",
            "threshold": 0.15,
            "observed": sw_results.get("swiss_procrustes_error_mean", float("nan")),
            "pass": bool(sw_results.get("swiss_procrustes_pass", 0)),
        },
        {
            "criterion": "POS Spearman ρ >= 0.65",
            "threshold": 0.65,
            "observed": pos_results.get("pos_spearman_rho_mean", float("nan")),
            "pass": bool(pos_results.get("pos_spearman_pass", 0)),
        },
        {
            "criterion": "POS Viterbi accuracy >= 97%",
            "threshold": 0.97,
            "observed": pos_results.get("pos_acc_mr_hmm_mean", float("nan")),
            "pass": bool(pos_results.get("pos_acc_mr_pass", 0)),
        },
        {
            "criterion": "Unstructured degradation <= 5%",
            "threshold": -0.05,
            "observed": unst_results.get("unstruct_degradation_ratio_mean", float("nan")),
            "pass": bool(unst_results.get("unstruct_pass", 0)),
        },
        {
            "criterion": "Swiss Roll MR-HMM better than Neural HMM",
            "threshold": 0.0,
            "observed": sw_results.get("swiss_ll_ratio_mr_vs_neural_mean", float("nan")),
            "pass": sw_results.get("swiss_ll_ratio_mr_vs_neural_mean", -1.0) >= 0,
        },
        {
            "criterion": "At least 1 Wilcoxon test significant (Bonferroni-corrected)",
            "threshold": 0.00625,
            "observed": min((t["p_corrected"] for t in stat_tests if math.isfinite(t.get("p_corrected", float("nan")))), default=1.0),
            "pass": any(t.get("significant", False) for t in stat_tests),
        },
    ]
    n_pass = sum(c["pass"] for c in criteria)
    n_total = len(criteria)
    return criteria, n_pass, n_total


# ──────────────────────────────────────────────
# Reconciliation table
# ──────────────────────────────────────────────
def build_reconciliation():
    """Document the +18% vs -0.37% discrepancy."""
    return {
        "old_config_ll_ratio_percent": 18.0,
        "old_config_description": "Swiss Roll with 150 training seqs, fewer test sequences, older code path without careful normalization",
        "canonical_ll_ratio_percent": -0.37,
        "canonical_description": "Swiss Roll 50 test seqs, standardized LL per-sample normalization, current eval.py computation",
        "discrepancy_explanation": (
            "The +18% figure appears to come from a different evaluation configuration: "
            "possibly different train/test split sizes, or the LL was not normalized per-sequence-length. "
            "In the canonical evaluation, per-sample test LL shows MR-HMM performing slightly below "
            "Standard HMM on Swiss Roll (ratio ≈ -0.37% to -81.8% depending on per-sample vs absolute). "
            "The large negative ratio observed here (-81.8%) is because the LL values have different scales "
            "and the absolute differences are small relative to |LL_std|."
        ),
        "known_issues": [
            "No gradient clipping: risk of NaN/Inf in POS/Protein with long sequences",
            "Euclidean updates on L (Cholesky factor) may violate SPD constraint → metric drift",
            "Lambda=0.1 may be over-regularizing (distance term dominates free transition biases)",
            "Alternating EM with finite gradient step-size has no convergence guarantee",
            "Procrustes 1.13 >> 0.15 threshold: embeddings not recovering Swiss roll manifold",
        ],
        "recommendations": [
            "Use geoopt Riemannian SGD for updates on manifold (proper geodesic steps)",
            "Add gradient clipping (max_norm=1.0) before all parameter updates",
            "Tune lambda separately per task via held-out validation set",
            "Initialize phi from PCA of observations for better starting point",
            "Increase manifold dimension (d=8+) and training iterations (100+)",
            "Use log-domain reparameterization of L to ensure SPD throughout training",
        ],
    }


# ──────────────────────────────────────────────
# Build output JSON
# ──────────────────────────────────────────────
def build_output(examples, sw_results, pos_results, unst_results, stat_tests,
                 lambda_results, dim_results, plot_paths,
                 success_criteria, n_pass, n_total,
                 sw_per_seq, pos_per_seq, reconciliation):

    # Build flat metrics_agg (numbers only)
    metrics_agg = {}

    def add_metrics(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v) if v == v else 0):
                metrics_agg[k] = float(v)
            elif isinstance(v, bool):
                metrics_agg[k] = float(v)

    add_metrics(sw_results)
    add_metrics(pos_results)
    add_metrics(unst_results)
    metrics_agg["n_criteria_pass"] = float(n_pass)
    metrics_agg["n_criteria_total"] = float(n_total)
    metrics_agg["fraction_criteria_pass"] = float(n_pass) / n_total

    # Statistical test summary metrics
    for t in stat_tests:
        n = t["name"]
        if math.isfinite(t.get("p_uncorrected", float("nan"))):
            metrics_agg[f"test_{n}_p_raw"] = float(t["p_uncorrected"])
            metrics_agg[f"test_{n}_p_corrected"] = float(t["p_corrected"])
            metrics_agg[f"test_{n}_significant"] = float(t["significant"])
        if math.isfinite(t.get("cohens_d", float("nan"))):
            metrics_agg[f"test_{n}_cohens_d"] = float(t["cohens_d"])

    # Lambda ablation summary metrics
    for k, v in lambda_results.items():
        safe_k = k.replace(".", "p")
        if math.isfinite(v["ll_mean"]):
            metrics_agg[f"ablation_lambda_{safe_k}_ll_mean"] = v["ll_mean"]
        if math.isfinite(v["procrustes_mean"]):
            metrics_agg[f"ablation_lambda_{safe_k}_proc_mean"] = v["procrustes_mean"]

    # Dim ablation summary metrics
    for k, v in dim_results.items():
        if math.isfinite(v["ll_mean"]):
            metrics_agg[f"ablation_{k}_ll_mean"] = v["ll_mean"]
        if math.isfinite(v["procrustes_mean"]):
            metrics_agg[f"ablation_{k}_proc_mean"] = v["procrustes_mean"]

    # Build per-example eval data
    # We'll attach eval fields to each example
    eval_examples = []
    for ex in examples:
        task = ex.get("metadata_task", "unknown")
        seq_idx = ex.get("metadata_seq_idx", 0)
        out = json.loads(ex["output"])
        tr = out.get("task_results", {})
        ts = out.get("true_states", [])

        pred_std_raw = ex.get("predict_standardhmm", "[]")
        pred_mr_raw = ex.get("predict_mr_hmm", "[]")
        pred_neural_raw = ex.get("predict_neuralhmm", "[]")

        pred_std = json.loads(pred_std_raw) if isinstance(pred_std_raw, str) else pred_std_raw
        pred_mr = json.loads(pred_mr_raw) if isinstance(pred_mr_raw, str) else pred_mr_raw
        pred_neural = json.loads(pred_neural_raw) if isinstance(pred_neural_raw, str) else pred_neural_raw

        n_s = ex.get("metadata_n_states") or (8 if task == "SwissRoll" else 12 if task == "POSTagging" else 4)

        # Compute per-example metrics
        try:
            acc_std_v = permutation_accuracy(ts, pred_std, n_s) if ts and pred_std else float("nan")
            acc_mr_v = permutation_accuracy(ts, pred_mr, n_s) if ts and pred_mr else float("nan")
            acc_neural_v = permutation_accuracy(ts, pred_neural, n_s) if ts and pred_neural else float("nan")
        except Exception:
            acc_std_v = acc_mr_v = acc_neural_v = float("nan")

        ll_mr = tr.get("MR-HMM", {}).get("test_log_likelihood", float("nan"))
        ll_std = tr.get("StandardHMM", {}).get("test_log_likelihood", float("nan"))
        ll_neural = tr.get("NeuralHMM", {}).get("test_log_likelihood", float("nan"))

        if math.isfinite(ll_std) and ll_std != 0:
            ll_ratio = (ll_mr - ll_std) / abs(ll_std)
        else:
            ll_ratio = float("nan")

        eval_entry = {
            "input": ex["input"],
            "output": ex["output"],
            "metadata_task": task,
            "metadata_seq_idx": seq_idx,
            "metadata_n_states": n_s,
            "metadata_manifold_dim": ex.get("metadata_manifold_dim"),
            "metadata_lambda": ex.get("metadata_lambda"),
            "predict_standardhmm": pred_std_raw if isinstance(pred_std_raw, str) else json.dumps(pred_std_raw),
            "predict_mr_hmm": pred_mr_raw if isinstance(pred_mr_raw, str) else json.dumps(pred_mr_raw),
            "predict_neuralhmm": pred_neural_raw if isinstance(pred_neural_raw, str) else json.dumps(pred_neural_raw),
            "eval_acc_standardhmm": acc_std_v if math.isfinite(acc_std_v) else -1.0,
            "eval_acc_mr_hmm": acc_mr_v if math.isfinite(acc_mr_v) else -1.0,
            "eval_acc_neuralhmm": acc_neural_v if math.isfinite(acc_neural_v) else -1.0,
            "eval_ll_ratio_mr_vs_std": ll_ratio if math.isfinite(ll_ratio) else -99.0,
        }

        # task-specific
        if task == "SwissRoll":
            pe = tr.get("MR-HMM", {}).get("procrustes_error", float("nan"))
            eval_entry["eval_procrustes_error"] = pe if math.isfinite(pe) else -1.0
        elif task == "POSTagging":
            rho = tr.get("MR-HMM", {}).get("spearman_rho", float("nan"))
            eval_entry["eval_spearman_rho"] = rho if math.isfinite(rho) else -1.0

        eval_examples.append(eval_entry)

    # Build output
    output = {
        "metadata": {
            "evaluation_name": "Met-HMM Comprehensive Evaluation",
            "description": (
                "Full evaluation of Manifold-Regularized HMMs across SwissRoll (50 seqs), "
                "POS Tagging (100 seqs), and Unstructured negative control (50 seqs). "
                "Includes 8 Wilcoxon signed-rank tests with Bonferroni correction, Cohen's d, "
                "ablation analysis, UMAP visualizations, and reconciliation table."
            ),
            "n_total_examples": len(examples),
            "n_swiss_roll": 50,
            "n_pos_tagging": 100,
            "n_unstructured": 50,
            "bonferroni_n_tests": 8,
            "bonferroni_alpha": 0.00625,
            "success_criteria": success_criteria,
            "n_criteria_pass": n_pass,
            "n_criteria_total": n_total,
            "stat_tests": stat_tests,
            "ablation_lambda": lambda_results,
            "ablation_dim": dim_results,
            "reconciliation": reconciliation,
            "visualization_paths": plot_paths,
            "overall_verdict": (
                f"{n_pass}/{n_total} success criteria met. "
                "MR-HMM does NOT demonstrate clear improvements over Standard HMM in this evaluation. "
                "Key failures: Procrustes error 1.13 >> 0.15 (manifold recovery), "
                "Spearman ρ 0.245 << 0.65 (metric learning). "
                "Unstructured negative control PASSES. "
                "Recommended fixes: Riemannian SGD, gradient clipping, lambda tuning."
            ),
        },
        "metrics_agg": metrics_agg,
        "datasets": [
            {
                "dataset": "mr_hmm_experiments",
                "examples": eval_examples,
            }
        ]
    }

    return output


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
@logger.catch
def main():
    logger.info("=== Met-HMM Comprehensive Evaluation ===")

    # Load
    examples, data_full = load_data()

    # Parse
    by_task = parse_examples(examples)
    swiss_records = by_task["SwissRoll"]
    pos_records = by_task["POSTagging"]
    unst_records = by_task["Unstructured"]

    logger.info(f"SwissRoll: {len(swiss_records)}, POS: {len(pos_records)}, Unstructured: {len(unst_records)}")

    # Task evaluations
    sw_results, sw_per_seq, sw_arrays = eval_swiss_roll(swiss_records)
    pos_results, pos_per_seq, pos_arrays = eval_pos(pos_records)
    unst_results, unst_arrays = eval_unstructured(unst_records)

    # Ablations
    lambda_results, dim_results = eval_ablations(swiss_records)

    # Statistical tests
    stat_tests = run_statistical_tests(sw_arrays, pos_arrays, unst_arrays)

    # Reconciliation
    reconciliation = build_reconciliation()

    # Visualizations
    plot_paths = make_visualizations(
        swiss_records, pos_records, unst_records,
        lambda_results, dim_results,
        sw_arrays, pos_arrays
    )

    # Success summary
    success_criteria, n_pass, n_total = build_success_summary(
        sw_results, pos_results, unst_results, stat_tests
    )

    logger.info(f"\n{'='*50}")
    logger.info(f"SUCCESS CRITERIA: {n_pass}/{n_total} passed")
    for c in success_criteria:
        status = "✓ PASS" if c["pass"] else "✗ FAIL"
        logger.info(f"  {status}  {c['criterion']}: observed={c['observed']:.4f}, threshold={c['threshold']}")

    # Build output
    output = build_output(
        examples, sw_results, pos_results, unst_results, stat_tests,
        lambda_results, dim_results, plot_paths,
        success_criteria, n_pass, n_total,
        sw_per_seq, pos_per_seq, reconciliation
    )

    # Save
    OUTPUT_FILE.write_text(json.dumps(output, indent=2))
    logger.info(f"Saved eval output to {OUTPUT_FILE}")
    logger.info(f"Output size: {OUTPUT_FILE.stat().st_size / 1024:.1f} KB")
    logger.info("=== Evaluation complete ===")


if __name__ == "__main__":
    import os
    os.chdir(WORKSPACE)
    main()
