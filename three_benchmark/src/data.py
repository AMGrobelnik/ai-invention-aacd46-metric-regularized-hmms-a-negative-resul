#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "loguru"]
# ///
"""
Convert MR-HMM datasets into exp_sel_data_out.json schema.

Each sequence = one example:
  input  : JSON string of tokens / observations for the sequence
  output : space-separated state labels (e.g. "NOUN VERB DET ...")
  metadata_* : flat per-example metadata

Datasets produced:
  1. pos_tagging             — Penn Treebank POS (12 universal tags, 13 008 seqs)
  2. protein_structure_cb513 — CB513 DSSP 3-class (H/E/C, ~9 841 seqs)
  3. synthetic_swiss_roll    — Swiss-roll manifold (8 states, 1 000 seqs)
  4. protein_structure_pdb   — PDB 8-class SS (H/B/E/G/I/T/S/~, up to 4 000 seqs)
"""

import json
import sys
from pathlib import Path

from loguru import logger

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/data.log", rotation="30 MB", level="DEBUG")

WORKSPACE = Path(__file__).parent
DATASETS_DIR = WORKSPACE / "temp" / "datasets"
LOGS_DIR = WORKSPACE / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# ─── helpers ────────────────────────────────────────────────────────────────

AA_VALID = set("ACDEFGHIKLMNPQRSTVWY")
SS8_VALID = set("HBEGITS~")   # lamm-mit uses these characters

PDB_SS8_LABELS = ["H", "B", "E", "G", "I", "T", "S", "~"]
PDB_SS8_TO_ID  = {c: i for i, c in enumerate(PDB_SS8_LABELS)}


def seq_to_input(tokens: list) -> str:
    """Serialise token list to compact JSON string used as `input`."""
    return json.dumps(tokens, separators=(",", ":"), ensure_ascii=False)


def states_to_output(states: list, labels: list[str]) -> str:
    """Convert integer state list → space-separated label string for `output`."""
    return " ".join(labels[s] for s in states)


# ─── Dataset 1–3: load from data_out.json ───────────────────────────────────

def load_from_data_out() -> list[dict]:
    """Load the three curated MR-HMM datasets already prepared in data_out.json."""
    path = WORKSPACE / "data_out.json"
    logger.info(f"Loading data_out.json ({path.stat().st_size / 1e6:.1f} MB)")
    raw = json.loads(path.read_text())

    results: list[dict] = []
    for ds in raw:
        task        = ds["task"]
        meta        = ds["metadata"]
        state_labels = meta["state_labels"]   # list[str]
        n_states     = meta["n_states"]
        proxy_type   = meta["domain_proxy_type"]
        source       = meta["source"]
        proxy_mat    = ds["domain_proxy_matrix"]  # n_states × n_states

        # compact proxy as a flat string for metadata
        proxy_str = json.dumps(proxy_mat, separators=(",", ":"))

        examples: list[dict] = []
        for seq in ds["sequences"]:
            tokens = seq["tokens"]   # list of str or list of [float,float,float]
            states = seq["states"]   # list[int]

            if not tokens or not states:
                continue

            example: dict = {
                "input":  seq_to_input(tokens),
                "output": states_to_output(states, state_labels),
                # flat metadata_* fields only
                "metadata_seq_id":        seq["id"],
                "metadata_split":         seq["split"] or "train",
                "metadata_seq_len":       len(tokens),
                "metadata_n_states":      n_states,
                "metadata_task_type":     "sequence_labeling",
                "metadata_domain_proxy":  proxy_type,
                "metadata_source":        source,
                "metadata_state_labels":  json.dumps(state_labels, separators=(",", ":")),
                "metadata_proxy_matrix":  proxy_str,
            }
            examples.append(example)

        logger.info(f"  {task}: {len(examples)} examples")
        results.append({"dataset": task, "examples": examples})

    return results


# ─── Dataset 4: lamm-mit PDB protein SS (8-class) ───────────────────────────

def load_pdb_protein(max_seqs: int = 4_000) -> dict:
    """Load lamm-mit/protein_secondary_structure_from_PDB → 8-class SS task."""
    path = DATASETS_DIR / "full_lamm-mit_protein_secondary_structure_from_PDB_train.json"
    logger.info(f"Loading PDB protein dataset ({path.stat().st_size / 1e6:.1f} MB)")
    raw = json.loads(path.read_text())
    logger.info(f"  Raw records: {len(raw)}")

    # Build a simple 8×8 co-occurrence similarity matrix from first 1 000 records
    from collections import defaultdict
    import math

    co_occ = [[0.0] * 8 for _ in range(8)]

    examples: list[dict] = []
    import random
    random.seed(42)
    sample = raw if len(raw) <= max_seqs else random.sample(raw, max_seqs)

    skipped = 0
    for item in sample:
        seq = item.get("Sequence", "")
        ss  = item.get("Secondary_structure", "")

        if not seq or not ss:
            skipped += 1
            continue
        # Align lengths
        min_len = min(len(seq), len(ss))
        seq = seq[:min_len]
        ss  = ss[:min_len]
        # Filter: valid AAs and SS chars, length 40–500
        if not all(c in AA_VALID for c in seq):
            skipped += 1
            continue
        if not all(c in SS8_VALID for c in ss):
            skipped += 1
            continue
        if min_len < 40 or min_len > 500:
            skipped += 1
            continue

        states = [PDB_SS8_TO_ID[c] for c in ss]

        # accumulate co-occurrence for proxy matrix
        for a, b in zip(states[:-1], states[1:]):
            co_occ[a][b] += 1.0

        pdb_id = item.get("PDB_ID", "")
        examples.append({
            "input":  seq_to_input(list(seq)),
            "output": " ".join(ss),         # space-separated 8-class labels
            "metadata_seq_id":       pdb_id,
            "metadata_split":        "train",   # all from train split
            "metadata_seq_len":      min_len,
            "metadata_n_states":     8,
            "metadata_task_type":    "sequence_labeling",
            "metadata_domain_proxy": "dssp8_similarity",
            "metadata_source":       "lamm-mit/protein_secondary_structure_from_PDB (HuggingFace)",
            "metadata_state_labels": json.dumps(PDB_SS8_LABELS, separators=(",", ":")),
        })

    logger.info(f"  PDB valid: {len(examples)}, skipped: {skipped}")

    # Build similarity matrix from co-occurrence
    import math as _math
    def _js_sim(p, q):
        m = [0.5*(pi+qi) for pi, qi in zip(p, q)]
        def _kl(a, b):
            return sum(ai * _math.log(ai/bi) for ai, bi in zip(a, b) if ai > 0)
        return max(0.0, 1.0 - 0.5*(_kl(p, m) + _kl(q, m)))

    # row-normalise co_occ
    trans = []
    for row in co_occ:
        s = sum(row) + 1e-9
        trans.append([v/s for v in row])

    proxy_mat = [[_js_sim(trans[i], trans[j]) for j in range(8)] for i in range(8)]
    proxy_str = json.dumps(proxy_mat, separators=(",", ":"))

    # add proxy_matrix to each example now that it's computed
    for ex in examples:
        ex["metadata_proxy_matrix"] = proxy_str

    # assign splits 80/10/10
    random.shuffle(examples)
    n = len(examples)
    for i, ex in enumerate(examples):
        if i < int(0.8 * n):
            ex["metadata_split"] = "train"
        elif i < int(0.9 * n):
            ex["metadata_split"] = "val"
        else:
            ex["metadata_split"] = "test"

    return {"dataset": "protein_structure_pdb", "examples": examples}


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))

    logger.info("Starting data.py — building exp_sel_data_out.json")

    datasets: list[dict] = []

    # 1–3: load curated MR-HMM datasets from data_out.json
    # Best 3 chosen: pos_tagging, protein_structure (CB513), synthetic_swiss_roll
    all_ds = load_from_data_out()
    KEEP = {"pos_tagging", "protein_structure", "synthetic_swiss_roll"}
    datasets.extend(ds for ds in all_ds if ds["dataset"] in KEEP)
    logger.info(f"Kept {len(datasets)} datasets: {[d['dataset'] for d in datasets]}")

    # protein_structure_pdb (lamm-mit) is available but excluded:
    # - same domain as CB513 (protein SS) — redundant
    # - 8-class labels with non-standard '~' char
    # - only 2398 seqs after filtering vs 9841 for CB513

    # Summary
    total_examples = sum(len(d["examples"]) for d in datasets)
    logger.info(f"Total datasets: {len(datasets)}, total examples: {total_examples}")
    for d in datasets:
        logger.info(f"  {d['dataset']}: {len(d['examples'])} examples")

    out = {"datasets": datasets}
    out_path = WORKSPACE / "full_data_out.json"
    out_path.write_text(json.dumps(out, indent=2))
    logger.info(f"Saved full_data_out.json: {out_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
