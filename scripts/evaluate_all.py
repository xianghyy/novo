"""Unified Nature-grade evaluation across all HCFM peptide811 models."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data1/xiahy/InstaNovo")
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet

TOKEN_RE = re.compile(r"\[[^\]]+\]-?|[A-Z](?:\[[^\]]+\])?")
PRIMENOVO_TOK_RE = re.compile(r"([+-]\d+\.\d+|[A-Z](?:[+-]\d+\.\d+)?)")

# Map PrimeNovo ProForma tokens -> InstaNovo UNIMOD tokens
PRIMENOVO_TO_UNIMOD = {
    "C+57.021": "C[UNIMOD:4]",
    "M+15.995": "M[UNIMOD:35]",
    "N+0.984": "N[UNIMOD:7]",
    "Q+0.984": "Q[UNIMOD:7]",
    "+42.011": "[UNIMOD:1]",
    "+43.006": "[UNIMOD:5]",
    "-17.027": "[UNIMOD:385]",
    "+43.006-17.027": "[UNIMOD:5][UNIMOD:385]",
}


def parse_unimod_tokens(seq: str) -> List[str]:
    if not isinstance(seq, str) or not seq:
        return []
    toks = TOKEN_RE.findall(seq)
    return [t[:-1] if t.endswith("-") else t for t in toks]


def parse_primenovo_tokens(seq: str) -> List[str]:
    if not isinstance(seq, str) or not seq or seq == "nan":
        return []
    # PrimeNovo CSV outputs space-free or comma-separated tokens; handle both
    raw = seq.replace(",", "").strip()
    # Split on residue+mod patterns
    toks = re.findall(r"\+43\.006-17\.027|\+42\.011|\+43\.006|-17\.027|[A-Z](?:\+\d+\.\d+)?", raw)
    return [PRIMENOVO_TO_UNIMOD.get(t, t) for t in toks]


def compute_auprc_and_recall5(correct: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    order = np.argsort(-scores)
    c_sorted = correct[order].astype(np.float64)
    tp = np.cumsum(c_sorted)
    n_pred = np.arange(1, len(c_sorted) + 1, dtype=np.float64)
    prec = tp / n_pred
    rec = tp / max(1.0, float(len(c_sorted)))

    # AUPRC via trapezoidal / step integration over recall
    auprc = float(np.trapz(prec, rec))

    # Recall at 5% error rate (precision >= 0.95)
    valid = np.where(prec >= 0.95)[0]
    recall_5fdr = float(rec[valid[-1]]) if len(valid) > 0 else 0.0
    return auprc, recall_5fdr


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def eval_predictions(
    targets: List[str],
    preds: List[List[str]],
    scores: np.ndarray,
    metrics_fn: Metrics,
    df_meta: pd.DataFrame,
) -> Dict[str, Any]:
    aa_prec, aa_rec, pep_rec, _ = metrics_fn.compute_precision_recall(targets, preds)
    pep_correct_list = []
    for t, p in zip(targets, preds):
        t_toks = metrics_fn._split_peptide(t)
        p_toks = metrics_fn._split_peptide(p)
        if len(p_toks) == 0 or p_toks[0] == "":
            pep_correct_list.append(0.0)
            continue
        n_match = metrics_fn._novor_match(t_toks, p_toks)
        pep_correct_list.append(1.0 if (len(p_toks) == len(t_toks) and len(t_toks) == n_match) else 0.0)
    pep_correct = np.array(pep_correct_list, dtype=np.float64)

    mean_p, ci_lo, ci_hi = bootstrap_ci(pep_correct, n_boot=1000, seed=42)
    auprc, rec_5err = compute_auprc_and_recall5(pep_correct, scores)

    # Stratifications
    strats: Dict[str, Any] = {}
    has_phospho = df_meta["sequence"].str.contains(r"\[UNIMOD:21\]", regex=True).to_numpy()
    has_ox = df_meta["sequence"].str.contains(r"M\[UNIMOD:35\]", regex=True).to_numpy()
    has_nterm = df_meta["sequence"].str.contains(r"^\[UNIMOD:", regex=True).to_numpy()
    unmod = ~(has_phospho | has_ox | has_nterm | df_meta["sequence"].str.contains(r"\[UNIMOD:", regex=True).to_numpy())
    for label, mask in [("unmodified", unmod), ("phospho", has_phospho), ("met_ox", has_ox), ("nterm_mod", has_nterm)]:
        if mask.sum() > 0:
            strats[label] = {"n": int(mask.sum()), "pep_recall": float(pep_correct[mask].mean())}

    charges = df_meta["precursor_charge"].to_numpy()
    for label, mask in [("z2", charges == 2), ("z3", charges == 3), ("z4plus", charges >= 4)]:
        if mask.sum() > 0:
            strats[label] = {"n": int(mask.sum()), "pep_recall": float(pep_correct[mask].mean())}

    return {
        "n": int(len(targets)),
        "pep_recall": float(pep_rec),
        "pep_recall_ci95": [ci_lo, ci_hi],
        "aa_recall": float(aa_rec),
        "aa_precision": float(aa_prec),
        "auprc": auprc,
        "recall_at_5pct_err": rec_5err,
        "stratified": strats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_parquet", default="/data1/xiahy/InstaNovo/hcfm_fm_study/data/hcfm_pept811_test_20k.parquet")
    ap.add_argument("--fm_ckpt", default="/data1/xiahy/InstaNovo/weight/fm/instanovo-fm-v0.1.0.ckpt")
    ap.add_argument("--out_json", default="/data1/xiahy/InstaNovo/hcfm_fm_study/results/unified_eval_summary.json")
    ap.add_argument("--preds", nargs="+", required=True, help="name=path pairs")
    args = ap.parse_args()

    fm_meta = torch.load(args.fm_ckpt, map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})
    metrics_fn = Metrics(rs, isotope_error_range=(0, 1))
    df_test = pd.read_parquet(args.test_parquet)
    targets_all = df_test["sequence"].tolist()

    results: Dict[str, Any] = {}
    for spec in args.preds:
        name, path_str = spec.split("=", 1)
        p = Path(path_str)
        if not p.exists():
            print(f"[SKIP] {name}: {p} not found")
            continue
        df_p = pd.read_csv(p)
        if "primenovo" in name.lower() and "zs" in name.lower():
            # PrimeNovo output format: prediction, score, title
            preds = [parse_primenovo_tokens(str(s)) for s in df_p["prediction"].tolist()]
            scores = pd.to_numeric(df_p.get("score", pd.Series(np.zeros(len(df_p)))), errors="coerce").fillna(-1e9).to_numpy()
            mask = df_test["in_primenovo_shared_vocab"].to_numpy()
            sub_targets = [t for t, m in zip(targets_all, mask) if m]
            sub_preds = [pr for pr, m in zip(preds, mask) if m]
            sub_scores = scores[mask]
            sub_meta = df_test[mask].reset_index(drop=True)
            results[name] = eval_predictions(sub_targets, sub_preds, sub_scores, metrics_fn, sub_meta)
        else:
            # InstaNovo / FM CSV format: predictions or predictions_tokenised, log_probs
            if "predictions_tokenised" in df_p.columns:
                preds = [
                    [t.strip() for t in str(s).split(",") if t.strip()] if "," in str(s) else parse_unimod_tokens(str(s))
                    for s in df_p["predictions_tokenised"].fillna("").tolist()
                ]
            else:
                preds = [parse_unimod_tokens(str(s)) for s in df_p["predictions"].fillna("").tolist()]
            scores = pd.to_numeric(df_p.get("log_probs", df_p.get("score", pd.Series(np.zeros(len(df_p))))), errors="coerce").fillna(-1e9).to_numpy()
            results[name] = eval_predictions(targets_all, preds, scores, metrics_fn, df_test)
        print(f"=== {name} ===")
        print(json.dumps(results[name], indent=2))

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"Saved summary to {args.out_json}")


if __name__ == "__main__":
    main()
