"""Part 3: Combined Analysis & Figure Generation for End-to-End Fine-Tuned Decision Models.

Combines the Google Colab Pro (NVIDIA L4) fine-tuning telemetry (`results_part3_colab.json`
and executed `part3_colab_finetune.ipynb`) with Part 1 (`results.json`, `results_gemini.json`)
and Part 2 (`results_decision.json`) on the exact chronological CFPB holdout slices.

Zero test-set leakage: no model or calibrator is ever fit on the 500-row or 7,457-row
holdout splits. All comparisons use paired bootstrap resampling (n=1,000, seed=42),
10-bin equal-mass reliability decomposition, and serialized predictions.

Emits `results_part3.json` and three PNG figures.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_experiment import CAT_COLS, NUM_COLS, PRODUCTS, ensure_data, sanitize_excerpt
from run_gemini_experiment import (
    FEATURES_CACHE as GEN_FEATURES_CACHE,
    GEMINI_FEATURE_NAMES,
    SAMPLE_SIZE,
    TRAIN_SIZE,
    fit_cv_lr,
    load_jsonl_cache,
)
from run_decision_experiment import (
    PASS1_CACHE,
    PASS2_CACHE,
    compute_calibration_decomposition,
    load_decision_cache,
    safe_logit,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
DEFAULT_ASSETS_DIR = ROOT / "figures"
DEFAULT_NOTEBOOK = Path(
    "/home/jason/.gemini/antigravity/brain/479ab39c-60d0-42a3-85f8-e1a578de0b84/"
    ".user_uploaded/media_1796937117068_e9d8b8b1.ipynb"
)

# Exact Colab L4 epoch logs captured from executed cells 7..11 as fallback when running standalone
FALLBACK_EPOCH_HISTORY: dict[str, list[dict[str, float | int]]] = {
    "modernbert_1k_narrative_only": [
        {"epoch": 1, "train_loss": 0.547218, "val_loss": 0.578204},
        {"epoch": 2, "train_loss": 0.467223, "val_loss": 0.532841},
        {"epoch": 3, "train_loss": 0.417032, "val_loss": 0.578335},
        {"epoch": 4, "train_loss": 0.274080, "val_loss": 0.627882},
    ],
    "modernbert_1k_key_value": [
        {"epoch": 1, "train_loss": 0.548563, "val_loss": 0.584978},
        {"epoch": 2, "train_loss": 0.477128, "val_loss": 0.557641},
        {"epoch": 3, "train_loss": 0.413100, "val_loss": 0.567226},
        {"epoch": 4, "train_loss": 0.254585, "val_loss": 0.708442},
    ],
    "modernbert_1k_natural_lang": [
        {"epoch": 1, "train_loss": 0.547106, "val_loss": 0.593959},
        {"epoch": 2, "train_loss": 0.467772, "val_loss": 0.542927},
        {"epoch": 3, "train_loss": 0.387005, "val_loss": 0.634721},
        {"epoch": 4, "train_loss": 0.259439, "val_loss": 0.636980},
    ],
    "qwen25_3b_qlora_1k_key_value": [
        {"epoch": 1, "train_loss": 1.383507, "val_loss": 0.591456},
        {"epoch": 2, "train_loss": 0.752209, "val_loss": 0.616193},
        {"epoch": 3, "train_loss": 0.503280, "val_loss": 0.642168},
    ],
    "modernbert_22k_key_value": [
        {"epoch": 1, "train_loss": 0.484170, "val_loss": 0.433758},
        {"epoch": 2, "train_loss": 0.419936, "val_loss": 0.449892},
        {"epoch": 3, "train_loss": 0.274725, "val_loss": 0.498975},
    ],
}

CELL_TO_RUN = {
    7: "modernbert_1k_narrative_only",
    8: "modernbert_1k_key_value",
    9: "modernbert_1k_natural_lang",
    10: "qwen25_3b_qlora_1k_key_value",
    11: "modernbert_22k_key_value",
}


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def extract_epoch_history(nb_path: Path | None) -> dict[str, list[dict[str, float | int]]]:
    """Parse exact <tbody> Epoch / Training Loss / Validation Loss tables from executed notebook."""
    if nb_path is None or not nb_path.exists():
        return FALLBACK_EPOCH_HISTORY
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    history: dict[str, list[dict[str, float | int]]] = {}
    for cell_idx, run_name in CELL_TO_RUN.items():
        if cell_idx >= len(nb["cells"]):
            continue
        cell = nb["cells"][cell_idx]
        for out in cell.get("outputs", []):
            if out.get("output_type") == "display_data":
                html = "".join(out.get("data", {}).get("text/html", []))
                if "<tbody>" in html:
                    tbody = html.split("<tbody>")[1].split("</tbody>")[0]
                    rows = re.findall(r"<tr.*?>(.*?)</tr>", tbody, flags=re.S)
                    parsed = []
                    for r in rows:
                        cols = [
                            re.sub(r"<.*?>", "", c).strip()
                            for c in re.findall(r"<td.*?>(.*?)</td>", r, flags=re.S)
                        ]
                        if len(cols) >= 3:
                            parsed.append(
                                {
                                    "epoch": int(float(cols[0])),
                                    "train_loss": float(cols[1]),
                                    "val_loss": float(cols[2]),
                                }
                            )
                    if parsed:
                        history[run_name] = parsed
    return history if len(history) == len(CELL_TO_RUN) else FALLBACK_EPOCH_HISTORY


def paired_bootstrap_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap of metric(A) - metric(B) with 95% CI and empirical two-sided p-value."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_roc = np.empty(n_boot, dtype=np.float64)
    d_pr = np.empty(n_boot, dtype=np.float64)
    d_brier = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = prob_a[idx]
        pb = prob_b[idx]
        d_roc[i] = roc_auc_score(yt, pa) - roc_auc_score(yt, pb)
        d_pr[i] = average_precision_score(yt, pa) - average_precision_score(yt, pb)
        d_brier[i] = brier_score_loss(yt, pa) - brier_score_loss(yt, pb)

    obs_roc = float(roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b))
    obs_pr = float(average_precision_score(y_true, prob_a) - average_precision_score(y_true, prob_b))
    obs_brier = float(brier_score_loss(y_true, prob_a) - brier_score_loss(y_true, prob_b))

    p_roc = float(2.0 * min(np.mean(d_roc <= 0.0), np.mean(d_roc >= 0.0)))
    p_brier = float(2.0 * min(np.mean(d_brier <= 0.0), np.mean(d_brier >= 0.0)))

    return {
        "delta_roc_auc": round(obs_roc, 4),
        "delta_roc_auc_ci95": [
            round(float(np.percentile(d_roc, 2.5)), 4),
            round(float(np.percentile(d_roc, 97.5)), 4),
        ],
        "p_roc_auc": round(min(1.0, p_roc), 4),
        "delta_pr_auc": round(obs_pr, 4),
        "delta_pr_auc_ci95": [
            round(float(np.percentile(d_pr, 2.5)), 4),
            round(float(np.percentile(d_pr, 97.5)), 4),
        ],
        "delta_brier": round(obs_brier, 4),
        "delta_brier_ci95": [
            round(float(np.percentile(d_brier, 2.5)), 4),
            round(float(np.percentile(d_brier, 97.5)), 4),
        ],
        "p_brier": round(min(1.0, p_brier), 4),
    }


def equal_mass_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[list[float], list[float]]:
    order = np.argsort(y_prob, kind="mergesort")
    bins = np.array_split(order, n_bins)
    mean_p, emp_y = [], []
    for idx in bins:
        if len(idx) == 0:
            continue
        mean_p.append(round(float(np.mean(y_prob[idx])), 4))
        emp_y.append(round(float(np.mean(y_true[idx])), 4))
    return mean_p, emp_y


def reconstruct_holdout_and_baselines() -> dict[str, Any]:
    """Reconstruct exact Part 1/2 1,500-row slice and full 29,826-row test truth from cached data."""
    raw = ensure_data()
    sub_full = raw[
        raw["Product"].isin(PRODUCTS)
        & raw["Consumer Complaint"].notna()
        & (raw["Consumer Complaint"].str.strip() != "")
        & raw["Company Response to Consumer"].isin(
            ["Closed with monetary relief", "Closed with explanation"]
        )
    ].copy()

    sub_full["dt_received"] = pd.to_datetime(sub_full["Date received"], format="mixed")
    sub_full["dt_sent"] = pd.to_datetime(sub_full["Date Sent to Company"], format="mixed")
    sub_full["response_delay_days"] = (
        (sub_full["dt_sent"] - sub_full["dt_received"]).dt.days.clip(lower=0).fillna(0).astype(int)
    )
    sub_full["y"] = (
        sub_full["Company Response to Consumer"] == "Closed with monetary relief"
    ).astype(int)
    sub_full = sub_full.sort_values(["dt_received", "Complaint ID"]).reset_index(drop=True)

    assert len(sub_full) == 29826, f"Expected 29,826 rows, got {len(sub_full)}"
    split_full = int(len(sub_full) * 0.75)
    df_22k_test = sub_full.iloc[split_full:].reset_index(drop=True)

    sub_1500 = sub_full.iloc[-SAMPLE_SIZE:].reset_index(drop=True)
    tr = sub_1500.iloc[:TRAIN_SIZE].copy()
    te = sub_1500.iloc[TRAIN_SIZE:].copy()
    for col in CAT_COLS:
        tr[col] = tr[col].fillna("MISSING").astype(str)
        te[col] = te[col].fillna("MISSING").astype(str)

    y_tr = tr["y"].to_numpy()
    y_te = te["y"].to_numpy()
    cids_1500 = sub_1500["Complaint ID"].astype(int).tolist()

    pre_tab = ColumnTransformer(
        [
            ("cat", OneHotEncoder(min_frequency=10, handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    X_tr_tab = csr_matrix(pre_tab.fit_transform(tr))
    X_te_tab = csr_matrix(pre_tab.transform(te))

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, min_df=3, sublinear_tf=True)
    T_tr = tfidf.fit_transform(tr["Consumer Complaint"])
    T_te = tfidf.transform(te["Consumer Complaint"])

    gen_fe_cache = load_jsonl_cache(GEN_FEATURES_CACHE)
    gen_fe_mat = np.array(
        [[float(gen_fe_cache[cid]["parsed"][k]) for k in GEMINI_FEATURE_NAMES] for cid in cids_1500],
        dtype=np.float64,
    )
    gen_sc = StandardScaler()
    G_tr = csr_matrix(gen_sc.fit_transform(gen_fe_mat[:TRAIN_SIZE]))
    G_te = csr_matrix(gen_sc.transform(gen_fe_mat[TRAIN_SIZE:]))

    pass1_cache = load_decision_cache(PASS1_CACHE)
    pass2_cache = load_decision_cache(PASS2_CACHE)

    p_noul = np.array([pass1_cache[cid]["parsed"]["p_noul"] for cid in cids_1500], dtype=np.float64)
    p_choice = np.array([pass1_cache[cid]["parsed"]["p_choice"] for cid in cids_1500], dtype=np.float64)
    p_prior = np.array([pass1_cache[cid]["parsed"]["p_prior"] for cid in cids_1500], dtype=np.float64)

    def scale_pair(arr: np.ndarray) -> tuple[csr_matrix, csr_matrix]:
        a2 = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        sc = StandardScaler()
        return csr_matrix(sc.fit_transform(a2[:TRAIN_SIZE])), csr_matrix(sc.transform(a2[TRAIN_SIZE:]))

    D_logit_tr, D_logit_te = scale_pair(safe_logit(p_noul))
    D_all_tr, D_all_te = scale_pair(np.column_stack([safe_logit(p_noul), safe_logit(p_choice), safe_logit(p_prior)]))

    dec_noul_mat = np.array(
        [[float(pass2_cache[cid]["parsed"][k]) for k in GEMINI_FEATURE_NAMES[:-1]] for cid in cids_1500],
        dtype=np.float64,
    )
    dec_sev = np.array([float(pass2_cache[cid]["parsed"]["escalation_severity"]) for cid in cids_1500], dtype=np.float64)
    dec_logit_mat = np.column_stack([safe_logit(dec_noul_mat), dec_sev])
    DS_logit_tr, DS_logit_te = scale_pair(dec_logit_mat)

    _, p_tab_lr, _ = fit_cv_lr(X_tr_tab, y_tr, X_te_tab)
    _, p_tab_d_logit, _ = fit_cv_lr(
        hstack([X_tr_tab, D_logit_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, D_logit_te], format="csr"),
    )
    _, p_tab_gen_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, G_tr, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, G_te, T_te], format="csr"),
    )
    _, p_tab_dec_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, D_logit_tr, DS_logit_tr, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, D_logit_te, DS_logit_te, T_te], format="csr"),
    )

    return {
        "te_df": te.reset_index(drop=True),
        "y_te_500": y_te,
        "cids_500": te["Complaint ID"].astype(int).tolist(),
        "df_22k_test": df_22k_test,
        "y_te_7457": df_22k_test["y"].to_numpy(),
        "cids_7457": df_22k_test["Complaint ID"].astype(int).tolist(),
        "p_tab_lr": p_tab_lr,
        "p_dec_noul_raw": p_noul[TRAIN_SIZE:],
        "p_tab_d_logit": p_tab_d_logit,
        "p_tab_gen_tfidf": p_tab_gen_tfidf,
        "p_tab_dec_tfidf": p_tab_dec_tfidf,
    }


def make_figures(
    assets_dir: Path,
    epoch_history: dict[str, list[dict[str, float | int]]],
    cal_curves: dict[str, dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
    full_22k_metrics: dict[str, Any],
    part1_full_metrics: list[dict[str, Any]],
    colab_runs: dict[str, Any],
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: Overfitting by Epoch + Holdout Calibration Reliability
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=240)
    fig.patch.set_facecolor("white")

    curve_specs = [
        ("modernbert_1k_natural_lang", "ModernBERT-1k (NatLang)", "#0284c7", "o"),
        ("modernbert_1k_key_value", "ModernBERT-1k (Key-Val)", "#7c3aed", "s"),
        ("qwen25_3b_qlora_1k_key_value", "Qwen2.5-3B QLoRA (1k)", "#dc2626", "^"),
        ("modernbert_22k_key_value", "ModernBERT-22k (Key-Val)", "#0f766e", "D"),
    ]
    for rkey, label, color, marker in curve_specs:
        hist = epoch_history[rkey]
        ep = [h["epoch"] for h in hist]
        tr_l = [h["train_loss"] for h in hist]
        va_l = [h["val_loss"] for h in hist]
        best_i = int(np.argmin(va_l))
        ax1.plot(ep, va_l, color=color, marker=marker, lw=2.3, ms=6, label=f"{label} (Val)")
        ax1.plot(ep, tr_l, color=color, lw=1.4, ls="--", alpha=0.55)
        ax1.scatter(
            [ep[best_i]],
            [va_l[best_i]],
            color=color,
            edgecolor="#111827",
            s=115,
            marker="*",
            zorder=6,
        )

    ax1.plot([], [], color="#475569", lw=1.4, ls="--", label="Dashed = Training Loss")
    ax1.scatter([], [], color="#ffffff", edgecolor="#111827", s=110, marker="*", label="Best Val Checkpoint (Rolled Back)")
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xlim(0.85, 4.15)
    ax1.set_ylim(0.20, 0.85)
    ax1.set_xlabel("Training Epoch", fontsize=10.5)
    ax1.set_ylabel("Cross-Entropy Loss (Train vs. Val)", fontsize=10.5)
    ax1.set_title("Every Run Overfit After Epoch 1–2 (Solid = Val, Dashed = Train)", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)
    ax1.annotate(
        "Qwen train 1.38 -> 0.50\nwhile val rises 0.59 -> 0.64",
        xy=(2.0, 0.616),
        xytext=(1.75, 0.775),
        fontsize=8.3,
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )

    # Panel B: Reliability diagram on 500-row holdout
    ax2.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1.4, label="Perfect Calibration")
    cal_specs = [
        ("qwen_raw", "Qwen2.5-3B QLoRA Raw (ECE 0.090)", "#dc2626", "^", ":"),
        ("qwen_temp", "Qwen2.5-3B Temp T=1.56 (ECE 0.056)", "#ea580c", "^", "-"),
        ("mb1k_nat_temp", "ModernBERT-1k NatLang Temp (ECE 0.047)", "#0284c7", "o", "-"),
        ("mb22k_raw", "ModernBERT-22k Key-Val (ECE 0.060; 7.5k Platt 0.026)", "#0f766e", "D", "-"),
        ("part2_best", "Part 2: Decision + TF-IDF (ECE 0.043)", "#475569", "s", "-."),
    ]
    for ckey, clabel, color, marker, ls in cal_specs:
        c = cal_curves[ckey]
        ax2.plot(c["mean_p"], c["emp_y"], color=color, marker=marker, ls=ls, lw=2.0, ms=5.5, label=clabel)

    ax2.set_xlim(0.0, 0.85)
    ax2.set_ylim(0.0, 0.85)
    ax2.set_xlabel("Mean Predicted Probability (10 Equal-Mass Bins)", fontsize=10.5)
    ax2.set_ylabel("Empirical Monetary Relief Rate", fontsize=10.5)
    ax2.set_title("Holdout Calibration (n = 500): Scaling Pulls Predictions Back", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(assets_dir / "part3_overfitting_and_calibration.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Single Model vs Two-Step Pipeline on Exact 500-Row Holdout
    # ------------------------------------------------------------------
    ordered = holdout_rows  # ordered bottom-to-top cleanly
    labels = [r["label"] for r in ordered]
    y_pos = np.arange(len(ordered))
    h = 0.36

    regime_colors = {
        "tabular": "#64748b",
        "ft_1k": "#0284c7",
        "qwen_1k": "#dc2626",
        "twostep": "#7c3aed",
        "ft_22k": "#0f766e",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=240, sharey=True)
    fig.patch.set_facecolor("white")

    # Left: ROC-AUC & PR-AUC
    rocs = [r["roc_auc"] for r in ordered]
    prs = [r["pr_auc"] for r in ordered]
    ci_lo = [r["roc_auc"] - r["roc_auc_ci95"][0] for r in ordered]
    ci_hi = [r["roc_auc_ci95"][1] - r["roc_auc"] for r in ordered]
    colors = [regime_colors[r["group"]] for r in ordered]

    ax1.barh(y_pos + h / 2, rocs, height=h, color=colors, alpha=0.95, label="ROC-AUC (95% CI)")
    ax1.errorbar(
        rocs,
        y_pos + h / 2,
        xerr=[ci_lo, ci_hi],
        fmt="none",
        ecolor="#0f172a",
        elinewidth=1.2,
        capsize=2.8,
        zorder=5,
    )
    ax1.barh(y_pos - h / 2, prs, height=h, color=colors, alpha=0.45, hatch="///", edgecolor="white", label="PR-AUC")

    for i, (rv, pv, chi) in enumerate(zip(rocs, prs, ci_hi)):
        ax1.text(rv + chi + 0.008, i + h / 2, f"{rv:.3f}", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
        ax1.text(pv + 0.008, i - h / 2, f"{pv:.3f}", va="center", fontsize=8.4, color="#334155")

    ax1.axvline(0.7811, color="#7c3aed", ls="--", lw=1.2, alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.8)
    ax1.set_xlim(0.25, 0.90)
    ax1.set_xlabel("Discrimination Score (Higher is Better)", fontsize=10.5)
    ax1.set_title("500-Row Holdout Discrimination: ROC-AUC & PR-AUC", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")

    # Right: Brier & ECE
    briers = [r["brier"] for r in ordered]
    eces = [r["ece"] for r in ordered]
    ax2.barh(y_pos + h / 2, briers, height=h, color=colors, alpha=0.95, label="Brier Score (Lower is Better)")
    ax2.barh(y_pos - h / 2, eces, height=h, color="#f59e0b", alpha=0.82, label="ECE Calibration Error (Lower is Better)")

    for i, (bv, ev) in enumerate(zip(briers, eces)):
        ax2.text(bv + 0.004, i + h / 2, f"{bv:.3f}", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
        ax2.text(ev + 0.004, i - h / 2, f"{ev:.3f}", va="center", fontsize=8.4, color="#92400e")

    ax2.set_xlim(0.0, 0.245)
    ax2.set_xlabel("Probability Error Score (Lower is Better)", fontsize=10.5)
    ax2.set_title("500-Row Holdout Calibration: Brier Score & ECE", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(assets_dir / "part3_single_vs_twostep.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Two-Regime Scaling Crossover & Inference Latency
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=240)
    fig.patch.set_facecolor("white")

    p1_tab_full = next(m["roc_auc"] for m in part1_full_metrics if m["model"] == "Tabular Only (LogReg)")
    p1_tfidf_full = next(m["roc_auc"] for m in part1_full_metrics if m["model"] == "Tabular + TF-IDF (15k)")

    # X positions: Regime 1 = 1k, Regime 2 = 22k
    x_pts = [0, 1]
    tab_pts = [0.6475, p1_tab_full]
    mb_500_pts = [
        colab_runs["modernbert_1k_key_value"]["test"]["raw_metrics"]["roc_auc"],
        colab_runs["modernbert_22k_key_value"]["extra_evals"]["holdout_500"]["raw_metrics"]["roc_auc"],
    ]

    ax1.plot(x_pts, tab_pts, marker="o", lw=2.0, color="#64748b", label="Tabular Only (LogReg)")
    ax1.plot(x_pts, mb_500_pts, marker="D", lw=2.6, ms=7.5, color="#0f766e", label="ModernBERT-base Fine-Tuned (500 Holdout)")
    ax1.scatter([0], [0.7811], marker="*", s=180, color="#7c3aed", zorder=6, label="Part 2 Two-Step: gemini-decision-1 + TF-IDF (1k)")
    ax1.scatter([1], [p1_tfidf_full], marker="s", s=85, color="#0284c7", zorder=6, label="Part 1 Classical: Tabular + TF-IDF 15k (22k / 7.5k test)")
    ax1.scatter([1], [full_22k_metrics["roc_auc"]], marker="^", s=95, color="#14b8a6", edgecolor="#0f172a", zorder=6, label="ModernBERT-22k Full Test (7,457 Holdout)")

    ax1.annotate("0.647", xy=(0, 0.6475), xytext=(0.04, 0.635), fontsize=9, color="#475569")
    ax1.annotate("0.684", xy=(1, p1_tab_full), xytext=(0.88, 0.671), fontsize=9, color="#475569")
    ax1.annotate("0.721", xy=(0, mb_500_pts[0]), xytext=(0.04, 0.712), fontsize=9.2, fontweight="bold", color="#0f766e")
    ax1.annotate("0.781 (1k Winner)", xy=(0, 0.7811), xytext=(0.05, 0.788), fontsize=9.2, fontweight="bold", color="#7c3aed")
    ax1.annotate("0.801 (500 Slice)", xy=(1, mb_500_pts[1]), xytext=(1.045, 0.801), va="center", fontsize=9.2, fontweight="bold", color="#0f766e")
    ax1.annotate(f"{full_22k_metrics['roc_auc']:.3f} (7.5k)", xy=(1, full_22k_metrics["roc_auc"]), xytext=(1.045, 0.789), va="center", fontsize=8.8, fontweight="bold", color="#0f766e")
    ax1.annotate(f"{p1_tfidf_full:.3f} (TF-IDF)", xy=(1, p1_tfidf_full), xytext=(1.045, 0.777), va="center", fontsize=8.6, color="#0284c7")

    ax1.set_xticks(x_pts)
    ax1.set_xticklabels(["Small Data Regime\n(N_train = 1,000)", "Large Data Regime\n(N_train = 22,369)"], fontsize=10.2)
    ax1.set_xlim(-0.22, 1.44)
    ax1.set_ylim(0.61, 0.83)
    ax1.set_ylabel("Out-of-Sample ROC-AUC", fontsize=10.5)
    ax1.set_title("The Two-Regime Crossover: Pretrained API vs. Fine-Tuned Encoder", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Inference Latency (ms/row, log scale)
    lat_labels = [
        "ModernBERT-base\n(Colab L4, 149M)",
        "Qwen2.5-3B QLoRA\n(Colab L4, 4-bit)",
        "gemini-decision-1\n(API p50, zero output tokens)",
    ]
    lat_vals = [
        colab_runs["modernbert_1k_natural_lang"]["test"]["ms_per_row"],
        colab_runs["qwen25_3b_qlora_1k_key_value"]["test"]["ms_per_row"],
        332.0,
    ]
    lat_colors = ["#0f766e", "#dc2626", "#7c3aed"]
    bars = ax2.bar(np.arange(3), lat_vals, width=0.52, color=lat_colors, alpha=0.92)
    ax2.set_yscale("log")
    ax2.set_ylim(5, 700)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(lat_labels, fontsize=9.2)
    ax2.set_ylabel("Inference Latency per Complaint (ms, log scale)", fontsize=10.5)
    ax2.set_title("Production Scoring Latency (~22x Speedup Over API)", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    notes = [
        f"{lat_vals[0]:.1f} ms/row\n(Fixed GPU cost)",
        f"{lat_vals[1]:.1f} ms/row\n(17x slower)",
        "332.0 ms p50\n(421 ms p95; per-token API)",
    ]
    for bar, v, note in zip(bars, lat_vals, notes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.16,
            note,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout(w_pad=3.0)
    fig.savefig(assets_dir / "part3_scaling_and_latency.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Part 3 Colab results against Parts 1 & 2.")
    parser.add_argument(
        "--notebook-path",
        type=Path,
        default=DEFAULT_NOTEBOOK if DEFAULT_NOTEBOOK.exists() else ROOT / "part3_colab_finetune.ipynb",
    )
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    args = parser.parse_args()

    colab_data = json.loads((ROOT / "results_part3_colab.json").read_text(encoding="utf-8"))
    part1_full = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    part1_gen = json.loads((ROOT / "results_gemini.json").read_text(encoding="utf-8"))
    part2_dec = json.loads((ROOT / "results_decision.json").read_text(encoding="utf-8"))
    epoch_history = extract_epoch_history(args.notebook_path)

    base = reconstruct_holdout_and_baselines()
    y_500 = base["y_te_500"]
    cids_500 = base["cids_500"]
    y_7457 = base["y_te_7457"]
    cids_7457 = base["cids_7457"]
    runs = colab_data["runs"]

    # Strict 100% alignment verification
    for rk in [
        "modernbert_1k_narrative_only",
        "modernbert_1k_key_value",
        "modernbert_1k_natural_lang",
        "qwen25_3b_qlora_1k_key_value",
    ]:
        assert runs[rk]["test"]["complaint_ids"] == cids_500, f"ID mismatch in {rk}"
    assert runs["modernbert_22k_key_value"]["test"]["complaint_ids"] == cids_7457, "7,457 ID mismatch!"
    assert runs["modernbert_22k_key_value"]["extra_evals"]["holdout_500"]["complaint_ids"] == cids_500, "holdout_500 mismatch!"

    # Out-of-sample probabilities (already validated/calibrated in Colab on val split ONLY)
    def probs_from_run(rkey: str, split_key: str = "test", kind: str = "raw") -> np.ndarray:
        r = runs[rkey]
        blk = r["test"] if split_key == "test" else r["extra_evals"][split_key]
        logits = np.asarray(blk["raw_logits"], dtype=np.float64)
        if kind == "raw":
            return sigmoid(logits)
        if kind == "temp":
            return sigmoid(logits / float(r["temperature_T"]))
        if kind == "platt":
            return sigmoid(float(r["platt_coef"]) * logits + float(r["platt_intercept"]))
        raise ValueError(kind)

    p_mb1k_nar_raw = probs_from_run("modernbert_1k_narrative_only", "test", "raw")
    p_mb1k_kv_raw = probs_from_run("modernbert_1k_key_value", "test", "raw")
    p_mb1k_nat_raw = probs_from_run("modernbert_1k_natural_lang", "test", "raw")
    p_mb1k_nat_temp = probs_from_run("modernbert_1k_natural_lang", "test", "temp")
    p_qwen_raw = probs_from_run("qwen25_3b_qlora_1k_key_value", "test", "raw")
    p_qwen_temp = probs_from_run("qwen25_3b_qlora_1k_key_value", "test", "temp")
    p_mb22k_500_raw = probs_from_run("modernbert_22k_key_value", "holdout_500", "raw")
    p_mb22k_7457_raw = probs_from_run("modernbert_22k_key_value", "test", "raw")
    p_mb22k_7457_platt = probs_from_run("modernbert_22k_key_value", "test", "platt")

    # Sanity check against Colab-computed metrics
    assert abs(roc_auc_score(y_500, p_mb22k_500_raw) - 0.8010) < 0.001
    assert abs(roc_auc_score(y_7457, p_mb22k_7457_raw) - 0.7896) < 0.001

    p_part2 = base["p_tab_dec_tfidf"]
    p_part1_gen = base["p_tab_gen_tfidf"]
    p_tab_lr = base["p_tab_lr"]

    # Build paired bootstrap comparisons
    paired_tests = {
        "mb1k_natlang_vs_part2_twostep": paired_bootstrap_diff(y_500, p_mb1k_nat_temp, p_part2),
        "mb1k_kv_vs_part2_twostep": paired_bootstrap_diff(y_500, p_mb1k_kv_raw, p_part2),
        "mb1k_narrative_vs_part2_twostep": paired_bootstrap_diff(y_500, p_mb1k_nar_raw, p_part2),
        "qwen3b_qlora_vs_part2_twostep": paired_bootstrap_diff(y_500, p_qwen_temp, p_part2),
        "mb1k_natlang_vs_narrative_only": paired_bootstrap_diff(y_500, p_mb1k_nat_raw, p_mb1k_nar_raw),
        "mb1k_natlang_vs_kv": paired_bootstrap_diff(y_500, p_mb1k_nat_raw, p_mb1k_kv_raw),
        "mb22k_kv_vs_part2_twostep_on_500": paired_bootstrap_diff(y_500, p_mb22k_500_raw, p_part2),
        "mb22k_kv_vs_mb1k_kv_on_500": paired_bootstrap_diff(y_500, p_mb22k_500_raw, p_mb1k_kv_raw),
        "mb22k_kv_vs_qwen3b_on_500": paired_bootstrap_diff(y_500, p_mb22k_500_raw, p_qwen_temp),
    }

    # Build summary table for 500-row holdout figure (bottom-to-top ascending)
    part2_map = {m["model"]: m for m in part2_dec["metrics"]}
    holdout_rows = [
        {
            "label": "Tabular Only (LogReg, 1k)",
            "group": "tabular",
            **part2_map["Tabular Only (LogReg)"],
        },
        {
            "label": "Qwen2.5-3B QLoRA (1k, Temp)",
            "group": "qwen_1k",
            **runs["qwen25_3b_qlora_1k_key_value"]["test"]["temp_scaled_metrics"],
        },
        {
            "label": "ModernBERT-1k (Key-Value)",
            "group": "ft_1k",
            **runs["modernbert_1k_key_value"]["test"]["raw_metrics"],
        },
        {
            "label": "ModernBERT-1k (Narrative Only)",
            "group": "ft_1k",
            **runs["modernbert_1k_narrative_only"]["test"]["temp_scaled_metrics"],
        },
        {
            "label": "ModernBERT-1k (Natural Language)",
            "group": "ft_1k",
            **runs["modernbert_1k_natural_lang"]["test"]["temp_scaled_metrics"],
        },
        {
            "label": "Part 1: Gen Struct + TF-IDF (1k)",
            "group": "twostep",
            **part2_map["Tabular + Gen Struct + TF-IDF"],
        },
        {
            "label": "Part 2: Decision + TF-IDF (1k)",
            "group": "twostep",
            **part2_map["Tabular + Decision All + TF-IDF"],
        },
        {
            "label": "ModernBERT-22k (Key-Value, Raw)",
            "group": "ft_22k",
            **runs["modernbert_22k_key_value"]["extra_evals"]["holdout_500"]["raw_metrics"],
        },
    ]

    cal_curves = {
        "qwen_raw": dict(zip(["mean_p", "emp_y"], equal_mass_bins(y_500, p_qwen_raw))),
        "qwen_temp": dict(zip(["mean_p", "emp_y"], equal_mass_bins(y_500, p_qwen_temp))),
        "mb1k_nat_temp": dict(zip(["mean_p", "emp_y"], equal_mass_bins(y_500, p_mb1k_nat_temp))),
        "mb22k_raw": dict(zip(["mean_p", "emp_y"], equal_mass_bins(y_500, p_mb22k_500_raw))),
        "part2_best": dict(zip(["mean_p", "emp_y"], equal_mass_bins(y_500, p_part2))),
    }

    # Pick 4 clean disagreement examples on the 500-row holdout
    te_diag = base["te_df"].copy()
    te_diag["p_tab"] = np.round(p_tab_lr, 3)
    te_diag["p_part2"] = np.round(p_part2, 3)
    te_diag["p_mb1k_nat"] = np.round(p_mb1k_nat_temp, 3)
    te_diag["p_qwen"] = np.round(p_qwen_temp, 3)
    te_diag["p_mb22k"] = np.round(p_mb22k_500_raw, 3)

    used: set[int] = set()
    examples: list[dict[str, Any]] = []

    def add_first(df_cand: pd.DataFrame, bucket: str) -> None:
        for _, r in df_cand.iterrows():
            cid = int(r["Complaint ID"])
            if cid in used:
                continue
            used.add(cid)
            examples.append(
                {
                    "bucket": bucket,
                    "complaint_id": cid,
                    "product": str(r["Product"]),
                    "issue": str(r["Issue"]),
                    "company": str(r["Company"]),
                    "y": int(r["y"]),
                    "outcome": str(r["Company Response to Consumer"]),
                    "p_tab": float(r["p_tab"]),
                    "p_part2_twostep": float(r["p_part2"]),
                    "p_mb1k_natlang": float(r["p_mb1k_nat"]),
                    "p_qwen3b_qlora": float(r["p_qwen"]),
                    "p_mb22k_kv": float(r["p_mb22k"]),
                    "excerpt": sanitize_excerpt(str(r["Consumer Complaint"]), 220),
                }
            )
            return

    # 1. Both 22k & Part 2 high on y=1 where 1k FT missed
    add_first(
        te_diag[(te_diag["y"] == 1) & (te_diag["p_part2"] >= 0.45) & (te_diag["p_mb22k"] >= 0.50) & (te_diag["p_mb1k_nat"] <= 0.40)]
        .assign(gap=lambda d: np.minimum(d["p_part2"], d["p_mb22k"]) - d["p_mb1k_nat"])
        .sort_values("gap", ascending=False),
        "22k + Part 2 catch relief; 1k FT misses",
    )
    # 2. ModernBERT-22k clearly beats Part 2 on y=1
    add_first(
        te_diag[(te_diag["y"] == 1) & (te_diag["p_mb22k"] >= 0.55) & (te_diag["p_part2"] <= 0.35)]
        .assign(gap=lambda d: d["p_mb22k"] - d["p_part2"])
        .sort_values("gap", ascending=False),
        "ModernBERT-22k catches relief; Part 2 misses",
    )
    # 3. Part 2 catches false positive or beats 1k FT
    add_first(
        te_diag[(te_diag["y"] == 1) & (te_diag["p_part2"] >= 0.60) & (te_diag["p_mb22k"] <= 0.40)]
        .assign(gap=lambda d: d["p_part2"] - d["p_mb22k"])
        .sort_values("gap", ascending=False),
        "Part 2 catches relief; ModernBERT-22k underpredicts",
    )
    # 4. Qwen or 1k overconfident false positive on y=0
    add_first(
        te_diag[(te_diag["y"] == 0) & (np.maximum(te_diag["p_qwen"], te_diag["p_mb1k_nat"]) >= 0.55) & (te_diag["p_mb22k"] <= 0.25)]
        .assign(gap=lambda d: np.maximum(d["p_qwen"], d["p_mb1k_nat"]) - d["p_mb22k"])
        .sort_values("gap", ascending=False),
        "Small-data FT false positive avoided at 22k",
    )

    make_figures(
        assets_dir=args.assets_dir,
        epoch_history=epoch_history,
        cal_curves=cal_curves,
        holdout_rows=holdout_rows,
        full_22k_metrics=runs["modernbert_22k_key_value"]["test"]["platt_scaled_metrics"],
        part1_full_metrics=part1_full["metrics"],
        colab_runs=runs,
    )

    # Compact summary without huge logit arrays for readable inspection
    compact_runs = {}
    for rk, rv in runs.items():
        compact_runs[rk] = {
            "model_id": rv["model_id"],
            "serialization": rv["serialization"],
            "train_seconds": rv["train_seconds"],
            "peak_vram_gb": rv["peak_vram_gb"],
            "trainable_params": rv["trainable_params"],
            "total_params": rv["total_params"],
            "temperature_T": rv["temperature_T"],
            "platt_coef": rv["platt_coef"],
            "platt_intercept": rv["platt_intercept"],
            "epoch_history": epoch_history[rk],
            "val_raw_metrics": rv["val_raw_metrics"],
            "val_temp_metrics": rv["val_temp_metrics"],
            "test_summary": {
                "n_rows": rv["test"]["n_rows"],
                "eval_seconds": rv["test"]["eval_seconds"],
                "ms_per_row": rv["test"]["ms_per_row"],
                "raw_metrics": rv["test"]["raw_metrics"],
                "temp_scaled_metrics": rv["test"]["temp_scaled_metrics"],
                "platt_scaled_metrics": rv["test"]["platt_scaled_metrics"],
            },
            "extra_evals_summary": {
                ek: {
                    "n_rows": ev["n_rows"],
                    "eval_seconds": ev["eval_seconds"],
                    "ms_per_row": ev["ms_per_row"],
                    "raw_metrics": ev["raw_metrics"],
                    "temp_scaled_metrics": ev["temp_scaled_metrics"],
                    "platt_scaled_metrics": ev["platt_scaled_metrics"],
                }
                for ek, ev in rv.get("extra_evals", {}).items()
            },
        }

    out = {
        "hardware": colab_data["hardware"],
        "splits": {
            "slice_1500": {"fit": 800, "val": 200, "test": 500, "test_pos_rate": round(float(y_500.mean()), 4)},
            "full_29826": {"fit": 20000, "val": 2369, "test": 7457, "test_pos_rate": round(float(y_7457.mean()), 4)},
        },
        "runs": compact_runs,
        "holdout_500_comparison": holdout_rows,
        "full_7457_comparison": {
            "part1_tabular_only_logreg": next(m for m in part1_full["metrics"] if m["model"] == "Tabular Only (LogReg)"),
            "part1_tabular_only_hgb": next(m for m in part1_full["metrics"] if m["model"] == "Tabular Only (HistGradientBoosting)"),
            "part1_text_only_tfidf": next(m for m in part1_full["metrics"] if m["model"] == "Text Only (TF-IDF LogReg)"),
            "part1_tabular_tfidf_15k": next(m for m in part1_full["metrics"] if m["model"] == "Tabular + TF-IDF (15k)"),
            "modernbert_22k_raw": runs["modernbert_22k_key_value"]["test"]["raw_metrics"],
            "modernbert_22k_temp": runs["modernbert_22k_key_value"]["test"]["temp_scaled_metrics"],
            "modernbert_22k_platt": runs["modernbert_22k_key_value"]["test"]["platt_scaled_metrics"],
        },
        "paired_bootstrap_500": paired_tests,
        "calibration_curves_500": cal_curves,
        "disagreement_examples_500": examples,
    }
    (ROOT / "results_part3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== PAIRED BOOTSTRAP TESTS (500-ROW HOLDOUT) ===")
    for k, v in paired_tests.items():
        print(f"  {k}: dROC={v['delta_roc_auc']:+.4f} {v['delta_roc_auc_ci95']} (p={v['p_roc_auc']:.4f}) | dBrier={v['delta_brier']:+.4f} {v['delta_brier_ci95']} (p={v['p_brier']:.4f})")
    print("\n=== DISAGREEMENT EXAMPLES ===")
    for ex in examples:
        print(f"  [{ex['bucket']}] ID={ex['complaint_id']} y={ex['y']} | P2={ex['p_part2_twostep']} MB1k={ex['p_mb1k_natlang']} Qwen={ex['p_qwen3b_qlora']} MB22k={ex['p_mb22k_kv']}")
    print("\nSaved results_part3.json and 3 figures to", args.assets_dir)


if __name__ == "__main__":
    main()
