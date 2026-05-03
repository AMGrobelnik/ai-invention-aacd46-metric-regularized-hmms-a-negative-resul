#!/usr/bin/env python3
"""Prepare three datasets for MR-HMM experiments:
1. POS Tagging (Penn Treebank via CoNLL-2003)
2. Protein Secondary Structure (CB513 via proteinea)
3. Synthetic Swiss Roll
Output: data_out.json with standardized schema.
"""

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/prepare_datasets.log", rotation="30 MB", level="DEBUG")

WORKSPACE = Path(__file__).parent
DATASETS_DIR = WORKSPACE / "temp" / "datasets"

# ─── POS Tag Mapping ─────────────────────────────────────────────────────────
# Penn Treebank → 12 Universal POS tags
PTB_TO_UPOS = {
    # NOUN
    "NN": "NOUN", "NNS": "NOUN",
    # PROPN
    "NNP": "PROPN", "NNPS": "PROPN",
    # VERB
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
    "VBP": "VERB", "VBZ": "VERB", "MD": "VERB",
    # ADJ
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
    # ADV
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "WRB": "ADV",
    # PRON
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
    # DET
    "DT": "DET", "PDT": "DET", "WDT": "DET",
    # ADP (prepositions/subordinating conjunctions)
    "IN": "ADP",
    # CCONJ
    "CC": "CCONJ",
    # NUM
    "CD": "NUM",
    # PART (particles, infinitive marker, possessive)
    "TO": "PART", "RP": "PART", "POS": "PART", "EX": "PART",
    # INTJ
    "UH": "INTJ",
}
UPOS_LABELS = ["NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP", "CCONJ", "NUM", "PART", "INTJ"]
UPOS_TO_ID = {label: i for i, label in enumerate(UPOS_LABELS)}


def map_ptb_label(tag: str) -> str | None:
    """Map PTB tag to universal POS. Returns None for punctuation/other."""
    return PTB_TO_UPOS.get(tag, None)


def prepare_pos_tagging() -> dict:
    logger.info("=== Preparing POS Tagging Dataset ===")

    # Load train + test
    train_path = DATASETS_DIR / "full_batterydata_pos_tagging_train.json"
    test_path = DATASETS_DIR / "full_batterydata_pos_tagging_test.json"

    train_data = json.loads(train_path.read_text())
    test_data = json.loads(test_path.read_text())
    logger.info(f"Loaded {len(train_data)} train + {len(test_data)} test POS sequences")

    # Filter sequences: keep only those with mappable tags, length 10-100
    all_seqs = []
    for raw_list, split_hint in [(train_data, "train"), (test_data, "test")]:
        for item in raw_list:
            words = item.get("words", [])
            labels = item.get("labels", [])
            if len(words) < 10 or len(words) > 100:
                continue
            # Map tags
            mapped = [map_ptb_label(t) for t in labels]
            if any(m is None for m in mapped):
                # Filter out tokens with unmappable tags (punctuation etc.)
                filtered = [(w, m) for w, m in zip(words, mapped) if m is not None]
                if len(filtered) < 10:
                    continue
                words_f, mapped_f = zip(*filtered) if filtered else ([], [])
                words = list(words_f)
                mapped = list(mapped_f)
            if len(words) < 10:
                continue
            all_seqs.append({"words": words, "states": [UPOS_TO_ID[m] for m in mapped], "split_hint": split_hint})

    logger.info(f"After filtering: {len(all_seqs)} valid POS sequences")

    # Train/val/test split (use original test as test, split train 85/15 for train/val)
    train_seqs = [s for s in all_seqs if s["split_hint"] == "train"]
    test_seqs_orig = [s for s in all_seqs if s["split_hint"] == "test"]

    random.seed(42)
    random.shuffle(train_seqs)
    val_cut = int(0.15 * len(train_seqs))
    val_seqs = train_seqs[:val_cut]
    train_seqs = train_seqs[val_cut:]

    logger.info(f"Split: {len(train_seqs)} train / {len(val_seqs)} val / {len(test_seqs_orig)} test")

    # Compute co-occurrence matrix for linguistic distance proxy
    # Count how often tag_j follows tag_i across all sequences
    co_occ = np.zeros((12, 12), dtype=float)
    for seq in train_seqs:
        states = seq["states"]
        for a, b in zip(states[:-1], states[1:]):
            co_occ[a, b] += 1.0
    # Symmetric co-occurrence (both directions)
    co_occ_sym = co_occ + co_occ.T
    # Add small smoothing
    co_occ_sym += 1e-6

    # Row-normalize to get transition probabilities
    row_sums = co_occ_sym.sum(axis=1, keepdims=True)
    trans_prob = co_occ_sym / row_sums  # shape (12, 12)

    # Jensen-Shannon divergence between rows → linguistic distance
    def js_div(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        def kl(a, b):
            mask = a > 0
            return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)

    dist_mat = np.zeros((12, 12))
    for i in range(12):
        for j in range(12):
            if i != j:
                dist_mat[i, j] = js_div(trans_prob[i], trans_prob[j])

    # Normalize to [0, 1]
    max_d = dist_mat.max()
    if max_d > 0:
        dist_mat = dist_mat / max_d

    logger.info(f"Linguistic distance matrix computed (max={max_d:.4f})")

    # Build sequences list
    sequences = []
    seq_id = 0
    for split_name, split_list in [("train", train_seqs), ("val", val_seqs), ("test", test_seqs_orig)]:
        for s in split_list:
            sequences.append({
                "id": f"pos_{seq_id:05d}",
                "tokens": s["words"],
                "states": s["states"],
                "features": None,
                "split": split_name,
            })
            seq_id += 1

    lengths = [len(s["tokens"]) for s in sequences]
    logger.info(f"Total POS sequences: {len(sequences)}, length range: [{min(lengths)}, {max(lengths)}]")

    return {
        "task": "pos_tagging",
        "metadata": {
            "n_sequences": len(sequences),
            "n_states": 12,
            "state_labels": UPOS_LABELS,
            "sequence_length_range": [min(lengths), max(lengths)],
            "n_features": 0,
            "source": "batterydata/pos_tagging (HuggingFace) based on CoNLL-2003 + Penn Treebank",
            "domain_proxy_type": "linguistic_distance",
        },
        "sequences": sequences,
        "domain_proxy_matrix": dist_mat.tolist(),
        "state_info": {
            str(i): {"label": label, "properties": {"ptb_tags": [k for k, v in PTB_TO_UPOS.items() if v == label]}}
            for i, label in enumerate(UPOS_LABELS)
        },
    }


# ─── Protein Secondary Structure ─────────────────────────────────────────────

AA_CHARS = set("ACDEFGHIKLMNPQRSTVWY")
SS3_MAP = {"H": 0, "E": 1, "C": 2}
SS3_LABELS = ["H", "E", "C"]


def prepare_protein_structure() -> dict:
    logger.info("=== Preparing Protein Secondary Structure Dataset (CB513) ===")

    data_path = DATASETS_DIR / "full_proteinea_secondary_structure_prediction_train.json"
    data = json.loads(data_path.read_text())
    logger.info(f"Loaded {len(data)} protein records")

    # Filter: use cb513_mask if available, standard amino acids only, length 40-500
    sequences = []
    seq_id = 0
    skipped = 0
    for item in data:
        seq = item.get("input", "")
        ss3 = item.get("dssp3", "")
        cb513_mask = item.get("cb513_mask", None)

        # Truncate to CB513 mask length if present
        if cb513_mask is not None and isinstance(cb513_mask, (int, str)):
            mask_len = int(cb513_mask) if isinstance(cb513_mask, str) and cb513_mask.isdigit() else None
            if mask_len:
                seq = seq[:mask_len]
                ss3 = ss3[:mask_len]

        # Validate
        if not seq or not ss3 or len(seq) != len(ss3):
            skipped += 1
            continue
        if len(seq) < 40 or len(seq) > 500:
            skipped += 1
            continue
        # Check valid AA chars
        if not all(c in AA_CHARS for c in seq):
            skipped += 1
            continue
        # Check valid SS3
        if not all(c in SS3_MAP for c in ss3):
            skipped += 1
            continue

        states = [SS3_MAP[c] for c in ss3]
        sequences.append({
            "id": f"prot_{seq_id:05d}",
            "tokens": list(seq),
            "states": states,
            "features": None,
            "split": None,  # assigned later
            "raw_ss3": ss3,
        })
        seq_id += 1

    logger.info(f"Valid sequences: {len(sequences)}, skipped: {skipped}")

    # Train/val/test split: 80/10/10
    random.seed(42)
    random.shuffle(sequences)
    n = len(sequences)
    train_cut = int(0.8 * n)
    val_cut = int(0.9 * n)
    for i, s in enumerate(sequences):
        if i < train_cut:
            s["split"] = "train"
        elif i < val_cut:
            s["split"] = "val"
        else:
            s["split"] = "test"
        del s["raw_ss3"]

    # Compute DSSP similarity matrix (chemistry-based + empirical)
    # Count transitions empirically from training data
    trans_count = np.zeros((3, 3), dtype=float)
    for s in sequences:
        if s["split"] != "train":
            continue
        states = s["states"]
        for a, b in zip(states[:-1], states[1:]):
            trans_count[a, b] += 1
    trans_sym = trans_count + trans_count.T
    trans_sym += 1e-6
    row_sums = trans_sym.sum(axis=1, keepdims=True)
    sim_mat = trans_sym / row_sums

    # Normalize diagonal to 1.0, off-diagonal to [0,1]
    for i in range(3):
        for j in range(3):
            if i == j:
                sim_mat[i, j] = 1.0
    # Blend with chemistry-based prior
    chem_sim = np.array([
        [1.0, 0.3, 0.5],  # H-H, H-E, H-C
        [0.3, 1.0, 0.5],  # E-H, E-E, E-C
        [0.5, 0.5, 1.0],  # C-H, C-E, C-C
    ])
    final_sim = 0.5 * sim_mat + 0.5 * chem_sim

    lengths = [len(s["tokens"]) for s in sequences]
    logger.info(f"Protein sequences: {len(sequences)}, length range [{min(lengths)}, {max(lengths)}]")

    return {
        "task": "protein_structure",
        "metadata": {
            "n_sequences": len(sequences),
            "n_states": 3,
            "state_labels": SS3_LABELS,
            "sequence_length_range": [min(lengths), max(lengths)],
            "n_features": 0,
            "source": "proteinea/secondary_structure_prediction (HuggingFace) - CB513 benchmark with DSSP annotations",
            "domain_proxy_type": "dssp_similarity",
        },
        "sequences": sequences,
        "domain_proxy_matrix": final_sim.tolist(),
        "state_info": {
            "0": {"label": "H", "properties": {"description": "alpha-helix", "dssp_code": "H"}},
            "1": {"label": "E", "properties": {"description": "beta-sheet", "dssp_code": "E"}},
            "2": {"label": "C", "properties": {"description": "coil/loop", "dssp_code": "C"}},
        },
    }


# ─── Synthetic Swiss Roll ─────────────────────────────────────────────────────

def prepare_swiss_roll(
    n_states: int = 8,
    n_sequences: int = 1000,
    seq_len_min: int = 50,
    seq_len_max: int = 100,
    rng_seed: int = 42,
) -> dict:
    logger.info("=== Generating Synthetic Swiss Roll Dataset ===")
    rng = np.random.default_rng(rng_seed)

    # Place 8 states on Swiss roll: φ(s, h) = (s·cos(s), h, s·sin(s))
    # s ∈ [1.5π, 4.5π], h ∈ [0, 30]
    s_vals = np.linspace(1.5 * math.pi, 4.5 * math.pi, n_states)
    h_vals = np.linspace(5, 25, n_states)
    phi = np.column_stack([
        s_vals * np.cos(s_vals),
        h_vals,
        s_vals * np.sin(s_vals),
    ])  # shape (8, 3)

    # Compute pairwise geodesic approximation (arc-length along the roll)
    # Geodesic distance ≈ Euclidean in the unrolled 2D (s, h) space
    coords_2d = np.column_stack([s_vals, h_vals])
    geo_dist = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(n_states):
            geo_dist[i, j] = np.linalg.norm(coords_2d[i] - coords_2d[j])

    # Build transition matrix: A_ij ∝ exp(-0.5 * d²)
    sigma = geo_dist.mean() * 0.5
    log_A = -0.5 * (geo_dist / sigma) ** 2
    # Row-normalize via softmax
    A = np.exp(log_A - log_A.max(axis=1, keepdims=True))
    A = A / A.sum(axis=1, keepdims=True)

    # Emission: Gaussian N(φ_k, 0.5·I₃)
    emit_means = phi.copy()  # (8, 3)
    emit_std = 0.5

    # Generate sequences
    sequences = []
    seq_id = 0
    n_dims = 3

    for i_seq in range(n_sequences):
        # Random length
        seq_len = int(rng.integers(seq_len_min, seq_len_max + 1))
        # Start state: uniform
        state = int(rng.integers(0, n_states))
        states = []
        obs = []

        for t in range(seq_len):
            states.append(state)
            # Emit
            x = emit_means[state] + rng.normal(0, emit_std, size=n_dims)
            obs.append(x.tolist())
            # Transition
            state = int(rng.choice(n_states, p=A[state]))

        # Assign split
        if i_seq < int(0.8 * n_sequences):
            split = "train"
        elif i_seq < int(0.9 * n_sequences):
            split = "val"
        else:
            split = "test"

        sequences.append({
            "id": f"synth_{seq_id:05d}",
            "tokens": obs,  # list of [x, y, z] observations
            "states": states,
            "features": obs,
            "split": split,
        })
        seq_id += 1

    # Normalize geodesic distance matrix to [0, 1]
    geo_norm = geo_dist / geo_dist.max()

    logger.info(f"Generated {len(sequences)} synthetic Swiss roll sequences")
    logger.info(f"States on manifold φ shape: {phi.shape}")
    logger.info(f"Transition matrix A:\n{np.round(A, 3)}")

    return {
        "task": "synthetic_swiss_roll",
        "metadata": {
            "n_sequences": len(sequences),
            "n_states": n_states,
            "state_labels": [f"S{k}" for k in range(n_states)],
            "sequence_length_range": [seq_len_min, seq_len_max],
            "n_features": n_dims,
            "source": "Programmatically generated Swiss roll manifold in R^3",
            "domain_proxy_type": "geodesic_distance",
            "ground_truth": {
                "phi": phi.tolist(),
                "s_vals": s_vals.tolist(),
                "h_vals": h_vals.tolist(),
                "sigma": float(sigma),
                "emit_means": emit_means.tolist(),
                "emit_std": emit_std,
                "transition_matrix": A.tolist(),
            },
        },
        "sequences": sequences,
        "domain_proxy_matrix": geo_norm.tolist(),
        "state_info": {
            str(k): {
                "label": f"S{k}",
                "properties": {
                    "phi_3d": phi[k].tolist(),
                    "s_param": float(s_vals[k]),
                    "h_param": float(h_vals[k]),
                    "emit_mean": emit_means[k].tolist(),
                    "emit_std": emit_std,
                },
            }
            for k in range(n_states)
        },
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

from loguru import logger  # already imported but re-declare for clarity


@logger.catch
def main():
    import resource
    # Set RAM limit: ~30GB (we have 57GB)
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))

    random.seed(42)
    np.random.seed(42)

    logger.info("Starting MR-HMM dataset preparation")

    datasets = []

    # Dataset 1: POS Tagging
    try:
        pos_dataset = prepare_pos_tagging()
        datasets.append(pos_dataset)
        logger.info(f"[POS] Done: {pos_dataset['metadata']['n_sequences']} sequences")
    except Exception:
        logger.error("Failed to prepare POS tagging dataset")
        raise

    # Dataset 2: Protein Secondary Structure
    try:
        prot_dataset = prepare_protein_structure()
        datasets.append(prot_dataset)
        logger.info(f"[Protein] Done: {prot_dataset['metadata']['n_sequences']} sequences")
    except Exception:
        logger.error("Failed to prepare protein dataset")
        raise

    # Dataset 3: Synthetic Swiss Roll
    try:
        synth_dataset = prepare_swiss_roll()
        datasets.append(synth_dataset)
        logger.info(f"[Swiss Roll] Done: {synth_dataset['metadata']['n_sequences']} sequences")
    except Exception:
        logger.error("Failed to generate Swiss roll dataset")
        raise

    # Save output
    out_path = WORKSPACE / "data_out.json"
    out_path.write_text(json.dumps(datasets, indent=2))
    logger.info(f"Saved data_out.json: {out_path.stat().st_size / 1e6:.1f} MB")

    # Print summary
    for ds in datasets:
        t = ds["task"]
        n = ds["metadata"]["n_sequences"]
        ns = ds["metadata"]["n_states"]
        logger.info(f"  {t}: {n} sequences, {ns} states")


if __name__ == "__main__":
    main()
