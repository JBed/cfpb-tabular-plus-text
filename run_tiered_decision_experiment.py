"""Part 4 (Standalone): Tiered Classification with Gemini Decision 2.

Benchmarks four architectural patterns (plus a confidence-gated Top-2 hybrid and an
unfactored accidental-tier control) on 500 chronological Post-April-2017 CFPB Debt
Collection complaints using live `gemini-decision-2` calls (`POST /v1beta/decisions`):

  - Pattern 0 Control (`naive_150_flat`): Unfactored 6 x 25 = 150-choice Cartesian flat.
  - Pattern 1A (`p1a_cascade_top1`): 2-call sequential cascade (Call 1: DebtType + Issue;
    Call 2: Sub-issue of Call-1 top-1 Issue).
  - Pattern 1B (`p1b_cascade_top2_gated`): Reuses Call 1; if Issue confidence < 0.75,
    dispatches top-1 and top-2 conditional sub-issue branches in parallel inside Call 2
    and decodes via Chain-Rule Joint MAP.
  - Pattern 2 (`p2_speculative_fanout`): 1-call speculative conditional fan-out (8 parallel
    questions: DebtType + Issue + all 6 conditional Sub-issue branches), evaluated under
    both Greedy and Chain-Rule Joint MAP decoding.
  - Pattern 3 (`p3_factored_flat25`): 1-call factored flat leaf (DebtType + 25-option flat
    Issue::Sub-issue choice) with parent marginalization.

Uses short opaque criterion keys (`dt_0`..`dt_5`, `iss_0`..`iss_5`, `leaf_00`..`leaf_24`,
`o_000`..`o_149`) to comply with Gemini Decision 2 key-length limits, adaptive TPM/RPM
pacing, and atomic per-row JSONL caching under `./data/`.

Emits `results_tiered_decision.json` and three 240-DPI PNG figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from scipy.stats import binomtest
from sklearn.metrics import f1_score, normalized_mutual_info_score

from run_experiment import ensure_data, sanitize_excerpt

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results_tiered_decision.json"

DECISION_MODEL = "gemini-decision-2"
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

SAMPLE_SIZE = 500
CHAR_CAP = 1800
TOP2_GATE_TAU = 0.75
PRICE_PER_M_INPUT_USD = 0.10

MAX_WORKERS = 5
INITIAL_MAX_TPM = 180_000
FALLBACK_MAX_TPM = 43_000
MAX_RPM = 180

CACHE_P1_C1 = DATA_DIR / "tiered_p1_call1_500.jsonl"
CACHE_P1A_C2 = DATA_DIR / "tiered_p1a_call2_500.jsonl"
CACHE_P1B_C2 = DATA_DIR / "tiered_p1b_call2_top2_500.jsonl"
CACHE_P2 = DATA_DIR / "tiered_p2_fanout_500.jsonl"
CACHE_P3 = DATA_DIR / "tiered_p3_flat25_500.jsonl"
CACHE_NAIVE150 = DATA_DIR / "tiered_naive150_500.jsonl"

DEBT_TYPE_MAP = {
    "Credit card debt": "Credit card debt",
    "Medical debt": "Medical debt",
    "Payday loan debt": "Payday loan debt",
    "Auto debt": "Auto debt",
    "Mortgage debt": "Mortgage debt",
    "Private student loan debt": "Student loan debt",
    "Federal student loan debt": "Student loan debt",
}

_thread_local = threading.local()


def get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _thread_local.session = sess
    return sess


class AdaptiveTokenPacer:
    """Sliding-window TPM + RPM pacer that steps down cleanly on 429 rate limits."""

    def __init__(self, max_tpm: int = INITIAL_MAX_TPM, max_rpm: int = MAX_RPM, window_s: float = 62.0):
        self.max_tpm = max_tpm
        self.max_rpm = max_rpm
        self.window_s = window_s
        self._lock = threading.Lock()
        self._history: deque[list[Any]] = deque()
        self._backoff_until = 0.0
        self._stepped_down = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def reserve(self, est_tokens: int) -> list[Any]:
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                if now < self._backoff_until:
                    sleep_for = self._backoff_until - now
                else:
                    self._prune(now)
                    cur_tokens = sum(item[1] for item in self._history)
                    cur_reqs = len(self._history)
                    if (cur_tokens + est_tokens <= self.max_tpm or cur_reqs == 0) and cur_reqs < self.max_rpm:
                        entry = [now, est_tokens]
                        self._history.append(entry)
                        return entry
                    if self._history:
                        oldest_ts = self._history[0][0]
                        sleep_for = max(0.25, (oldest_ts + self.window_s) - now + 0.1)
                    else:
                        sleep_for = 0.5
            time.sleep(min(sleep_for, 5.0))

    def update_actual(self, entry: list[Any], actual_tokens: int) -> None:
        if actual_tokens <= 0:
            return
        with self._lock:
            entry[1] = actual_tokens

    def backoff(self, delay_seconds: float, step_down_tpm: bool = False) -> None:
        with self._lock:
            target = time.monotonic() + delay_seconds
            if target > self._backoff_until:
                self._backoff_until = target
            if step_down_tpm and not self._stepped_down:
                self.max_tpm = min(self.max_tpm, FALLBACK_MAX_TPM)
                self.max_rpm = min(self.max_rpm, 135)
                self._stepped_down = True
                print(f"  [Pacer] Stepped down to {self.max_tpm} TPM / {self.max_rpm} RPM after 429.", flush=True)


def parse_retry_delay(text: str, default: float) -> float:
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        return min(65.0, float(m.group(1)) + 1.5)
    return default


def load_jsonl_cache(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[int(rec["complaint_id"])] = rec
            except json.JSONDecodeError:
                continue
    return out


def call_decision_api(
    api_key: str,
    pacer: AdaptiveTokenPacer,
    payload: dict[str, Any],
    max_retries: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    est_tokens = max(220, int(len(json.dumps(payload)) / 3.4))
    last_err: Exception | None = None
    for attempt in range(max_retries):
        entry = pacer.reserve(est_tokens)
        try:
            sess = get_session()
            t0 = time.perf_counter()
            resp = sess.post(DECISIONS_URL, json=payload, headers=headers, timeout=45)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code in (429, 500, 502, 503, 504):
                txt = resp.text[:400]
                if "PerDay" in txt or "per day" in txt.lower():
                    raise RuntimeError(f"Daily quota exhausted: {txt}")
                delay = parse_retry_delay(txt, min(55.0, 8.0 * (1.5 ** attempt)))
                pacer.backoff(delay, step_down_tpm=(resp.status_code == 429))
                raise RuntimeError(f"HTTP {resp.status_code}: {txt}")
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            in_tok = int(usage.get("total_input_tokens", est_tokens))
            out_tok = int(usage.get("total_output_tokens", 0))
            pacer.update_actual(entry, in_tok)
            meta = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": round(lat_ms, 2),
            }
            return data["answers"], meta
        except Exception as exc:
            if "Daily quota exhausted" in str(exc):
                raise
            last_err = exc
            time.sleep(min(20.0, 1.2 * (attempt + 1) + random.uniform(0.1, 0.5)))
    raise RuntimeError(f"Decision API failed after {max_retries} retries: {last_err}")


def run_cached_pass(
    label: str,
    rows: list[dict[str, Any]],
    cache_path: Path,
    api_key: str,
    pacer: AdaptiveTokenPacer,
    payload_fn,
) -> dict[int, dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_jsonl_cache(cache_path)
    todo = [r for r in rows if int(r["complaint_id"]) not in cached]
    print(f"[{label}] total={len(rows)} | cached={len(rows) - len(todo)} | todo={len(todo)}", flush=True)
    if not todo:
        return cached

    write_lock = threading.Lock()
    done = 0
    t_start = time.perf_counter()

    def worker(row: dict[str, Any]) -> dict[str, Any]:
        payload = payload_fn(row)
        answers, meta = call_decision_api(api_key, pacer, payload)
        return {
            "complaint_id": int(row["complaint_id"]),
            "answers": answers,
            "meta": meta,
        }

    with cache_path.open("a", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(worker, r) for r in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                with write_lock:
                    f_out.write(json.dumps(rec) + "\n")
                    f_out.flush()
                    cached[rec["complaint_id"]] = rec
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        elapsed = time.perf_counter() - t_start
                        print(f"  [{label}] {done}/{len(todo)} done ({elapsed:.1f}s)", flush=True)
    return cached


def load_debt_collection_corpus() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load Post-April-2017 CFPB Debt Collection corpus with concrete debt types."""
    ensure_data()
    df1 = pd.read_parquet(DATA_DIR / "cfpb.parquet")
    df2 = pd.read_parquet(DATA_DIR / "cfpb_train.parquet")
    raw = pd.concat([df1, df2], ignore_index=True)
    raw["dt_received"] = pd.to_datetime(raw["Date received"], format="mixed")

    dc = raw[
        (raw["dt_received"] >= "2017-04-24")
        & (raw["Product"] == "Debt collection")
        & raw["Consumer Complaint"].notna()
        & (raw["Consumer Complaint"].str.strip() != "")
        & raw["Sub-product"].notna()
        & raw["Issue"].notna()
        & raw["Sub-issue"].notna()
    ].copy()

    dc["debt_type"] = dc["Sub-product"].map(DEBT_TYPE_MAP)
    dc = dc.dropna(subset=["debt_type"]).copy()
    si_counts = dc.groupby(["Issue", "Sub-issue"]).size()
    valid_si = set(si_counts[si_counts >= 15].index)
    dc = dc[dc.apply(lambda r: (r["Issue"], r["Sub-issue"]) in valid_si, axis=1)].copy()
    dc = dc.sort_values(["dt_received", "Complaint ID"]).reset_index(drop=True)
    dc["word_count"] = dc["Consumer Complaint"].str.split().str.len().astype(int)

    # Corpus structure metrics (Pattern 0 proof)
    nmi_dt_iss = float(normalized_mutual_info_score(dc["debt_type"], dc["Issue"]))
    nmi_iss_si = float(normalized_mutual_info_score(dc["Issue"], dc["Sub-issue"]))
    max_parents_per_si = int(dc.groupby("Sub-issue")["Issue"].nunique().max())
    ct_dt_iss = pd.crosstab(dc["debt_type"], dc["Issue"])
    ct_iss_si = pd.crosstab(dc["Issue"], dc["Sub-issue"])
    non_empty_dt_iss = int((ct_dt_iss.to_numpy() > 0).sum())
    total_dt_iss_cells = int(ct_dt_iss.size)

    corpus_stats = {
        "n_corpus_rows": int(len(dc)),
        "date_start": str(dc["dt_received"].min().date()),
        "date_end": str(dc["dt_received"].max().date()),
        "n_debt_types": int(dc["debt_type"].nunique()),
        "n_issues": int(dc["Issue"].nunique()),
        "n_subissues": int(dc["Sub-issue"].nunique()),
        "n_naive_cartesian_leaves": int(dc["debt_type"].nunique() * dc["Sub-issue"].nunique()),
        "nmi_debt_type_vs_issue": round(nmi_dt_iss, 4),
        "nmi_issue_vs_subissue": round(nmi_iss_si, 4),
        "h_issue_given_subissue": 0.0 if max_parents_per_si == 1 else -1.0,
        "dt_x_issue_nonempty_cells": non_empty_dt_iss,
        "dt_x_issue_total_cells": total_dt_iss_cells,
        "ct_dt_iss_rows": list(ct_dt_iss.index),
        "ct_dt_iss_cols": list(ct_dt_iss.columns),
        "ct_dt_iss_matrix": ct_dt_iss.to_numpy().tolist(),
        "ct_iss_si_rows": list(ct_iss_si.index),
        "ct_iss_si_cols": list(ct_iss_si.columns),
        "ct_iss_si_matrix": ct_iss_si.to_numpy().tolist(),
    }

    holdout = dc.iloc[-SAMPLE_SIZE:].reset_index(drop=True)
    return dc, holdout, corpus_stats


def multiclass_brier(y_true_idx: np.ndarray, prob_mat: np.ndarray) -> float:
    n, k = prob_mat.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), y_true_idx] = 1.0
    return float(np.mean(np.sum((prob_mat - onehot) ** 2, axis=1)))


def multiclass_logloss(y_true_idx: np.ndarray, prob_mat: np.ndarray) -> float:
    p_true = np.clip(prob_mat[np.arange(len(y_true_idx)), y_true_idx], 1e-6, 1.0)
    return float(-np.mean(np.log(p_true)))


def top1_ece(correct: np.ndarray, conf: np.ndarray, n_bins: int = 10) -> float:
    order = np.argsort(conf, kind="mergesort")
    bins = np.array_split(order, n_bins)
    n = float(len(correct))
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(np.mean(correct[idx])) - float(np.mean(conf[idx])))
    return float(ece)


def bootstrap_ci_mean(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = float(np.mean(arr[idx]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def paired_accuracy_test(corr_a: np.ndarray, corr_b: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    diff = corr_a.astype(np.float64) - corr_b.astype(np.float64)
    obs = float(np.mean(diff))
    ci = bootstrap_ci_mean(diff, n_boot=n_boot, seed=seed)
    n10 = int(np.sum((corr_a == 1) & (corr_b == 0)))
    n01 = int(np.sum((corr_a == 0) & (corr_b == 1)))
    p_mcnemar = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "delta_acc": round(obs, 4),
        "delta_acc_ci95": ci,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "mcnemar_p": round(p_mcnemar, 4),
    }


def jsd_base2(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    p = p / np.sum(p)
    q = q / np.sum(q)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return 0.5 * (kl_pm + kl_qm)


def make_figures(
    assets_dir: Path,
    corpus_stats: dict[str, Any],
    arch_metrics: dict[str, dict[str, Any]],
    paired_naive_subset: dict[str, dict[str, Any]],
    crossover_data: dict[str, Any],
    cascade_diag: dict[str, Any],
    cf_diag: dict[str, Any],
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: Accidental Tier vs True Dependency + Unfactored Penalty
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.5, 4.9), dpi=240, gridspec_kw={"width_ratios": [1.05, 1.2, 1.05]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: Accidental Tier (Debt Type x Issue) row-normalized
    m_dt = np.asarray(corpus_stats["ct_dt_iss_matrix"], dtype=np.float64)
    m_dt_norm = m_dt / m_dt.sum(axis=1, keepdims=True)
    im1 = ax1.imshow(m_dt_norm, aspect="auto", cmap="Blues", vmin=0.0, vmax=0.65)
    short_dt = [s.replace(" debt", "") for s in corpus_stats["ct_dt_iss_rows"]]
    short_iss = ["Not owed", "Comm.", "False stmt", "Share info", "Legal act.", "Written not."]
    ax1.set_yticks(np.arange(len(short_dt)))
    ax1.set_yticklabels(short_dt, fontsize=8.8)
    ax1.set_xticks(np.arange(len(short_iss)))
    ax1.set_xticklabels(short_iss, rotation=32, ha="right", fontsize=8.4)
    ax1.set_title(f"Accidental Tier: Debt Type x Issue\nNMI = {corpus_stats['nmi_debt_type_vs_issue']:.3f} (36/36 cells)", pad=8)
    for i in range(m_dt_norm.shape[0]):
        for j in range(m_dt_norm.shape[1]):
            v = m_dt_norm[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color="white" if v > 0.36 else "#1e293b")

    # Panel B: True Dependency (Issue -> Sub-issue) block-diagonal
    m_si = np.asarray(corpus_stats["ct_iss_si_matrix"], dtype=np.float64)
    # Sort columns by parent issue so strict block-diagonal structure is unmistakable
    col_order = np.argsort(np.argmax(m_si, axis=0))
    m_si_ord = m_si[:, col_order]
    m_si_norm = m_si_ord / np.maximum(1.0, m_si_ord.sum(axis=0, keepdims=True))
    ax2.imshow(m_si_norm, aspect="auto", cmap="Teal" if "Teal" in plt.colormaps() else "BuGn", vmin=0.0, vmax=1.0)
    ax2.set_yticks(np.arange(len(short_iss)))
    ax2.set_yticklabels(short_iss, fontsize=8.8)
    ax2.set_xticks([0, 5, 10, 15, 20, 24])
    ax2.set_xticklabels(["1", "6", "11", "16", "21", "25"], fontsize=8.5)
    ax2.set_xlabel("25 Sub-issues (grouped by parent)", fontsize=9.5)
    ax2.set_title(f"True Dependency: Issue -> Sub-issue\nNMI = {corpus_stats['nmi_issue_vs_subissue']:.3f}, H(Parent|Child) = 0", pad=8)

    # Panel C: Measured Penalty of Failing to Factor (strictly paired on n_naive rows)
    cats = ["Debt Type\nAcc", "Exact Leaf\nAcc", "Full 3-Tuple\nAcc"]
    x = np.arange(len(cats))
    w = 0.25
    n_naive = paired_naive_subset["n_rows"]
    v_n150 = [arch_metrics["naive_150_flat"]["debt_type_acc"], arch_metrics["naive_150_flat"]["leaf_exact_acc"], arch_metrics["naive_150_flat"]["full_3tuple_acc"]]
    v_p2 = [paired_naive_subset["p2_speculative_joint"]["debt_type_acc"], paired_naive_subset["p2_speculative_joint"]["leaf_exact_acc"], paired_naive_subset["p2_speculative_joint"]["full_3tuple_acc"]]
    v_p3 = [paired_naive_subset["p3_factored_flat25"]["debt_type_acc"], paired_naive_subset["p3_factored_flat25"]["leaf_exact_acc"], paired_naive_subset["p3_factored_flat25"]["full_3tuple_acc"]]

    b1 = ax3.bar(x - w, v_n150, width=w, color="#dc2626", alpha=0.90, label=f"Naive 150-Flat ({arch_metrics['naive_150_flat']['tokens_mean']:.0f} tok)")
    b2 = ax3.bar(x, v_p2, width=w, color="#0284c7", alpha=0.92, label=f"P2 Fan-Out ({paired_naive_subset['p2_speculative_joint']['tokens_mean']:.0f} tok)")
    b3 = ax3.bar(x + w, v_p3, width=w, color="#0f766e", alpha=0.92, label=f"P3 Flat-25 ({paired_naive_subset['p3_factored_flat25']['tokens_mean']:.0f} tok)")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=9.0)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel(f"Paired Holdout Accuracy (n = {n_naive})", fontsize=9.5)
    ax3.set_title(f"Cost of Skipping Pattern 0 (Paired n = {n_naive})\n(~4x Tokens + Accuracy Drop)", pad=8)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(assets_dir / "accidental_vs_true_dependency.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Head-to-Head Accuracy Ladder + Latency/Token Pareto
    # ------------------------------------------------------------------
    order_keys = [
        ("naive_150_flat", f"Naive 150-Flat (n={paired_naive_subset['n_rows']})", "#dc2626"),
        ("p1a_cascade_top1", "P1A: 2-Call Top-1 Cascade", "#64748b"),
        ("p1b_cascade_top2_gated", "P1B: 2-Call Gated Top-2", "#475569"),
        ("p2_speculative_greedy", "P2: 1-Call Fan-Out (Greedy)", "#38bdf8"),
        ("p2_speculative_joint", "P2: 1-Call Fan-Out (Joint MAP)", "#0284c7"),
        ("p3_factored_flat25", "P3: 1-Call Factored Flat-25", "#0f766e"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=240, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(order_keys))
    h = 0.25
    for idx, (k, lbl, col) in enumerate(order_keys):
        m = arch_metrics[k]
        # Parent Issue, Exact Leaf, Full 3-Tuple
        p_acc, l_acc, f_acc = m["parent_issue_acc"], m["leaf_exact_acc"], m["full_3tuple_acc"]
        ax1.barh(idx + h, p_acc, height=h, color=col, alpha=0.42, edgecolor="white")
        ax1.barh(idx, l_acc, height=h, color=col, alpha=0.95)
        ax1.barh(idx - h, f_acc, height=h, color=col, alpha=0.68, hatch="///", edgecolor="white")
        l_ci = m["leaf_exact_acc_ci95"]
        ax1.errorbar(l_acc, idx, xerr=[[l_acc - l_ci[0]], [l_ci[1] - l_acc]], fmt="none", ecolor="#0f172a", elinewidth=1.1, capsize=2.5, zorder=5)
        ax1.text(p_acc + 0.008, idx + h, f"{p_acc:.3f}", va="center", fontsize=8.0, color="#334155")
        ax1.text(l_ci[1] + 0.008, idx, f"{l_acc:.3f}", va="center", fontsize=8.4, fontweight="bold", color="#0f172a")
        ax1.text(f_acc + 0.008, idx - h, f"{f_acc:.3f}", va="center", fontsize=8.0, color="#334155")

    ax1.barh([], [], color="#64748b", alpha=0.42, label="Parent Issue Acc (6 classes)")
    ax1.barh([], [], color="#64748b", alpha=0.95, label="Exact Sub-issue Leaf Acc (25 classes, 95% CI)")
    ax1.barh([], [], color="#64748b", alpha=0.68, hatch="///", edgecolor="white", label="Full 3-Tuple Exact Match")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[1] for x in order_keys], fontsize=9.2)
    ax1.set_xlim(0.20, 0.88)
    ax1.set_xlabel("Holdout Accuracy (n = 500; Naive-150 n = 201)", fontsize=10.2)
    ax1.set_title("Accuracy Across Tiered Architectures (gemini-decision-2)", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Pareto Frontier (p50 Latency vs Exact Leaf Accuracy, sized by Mean Tokens)
    pareto_keys = [
        ("naive_150_flat", "Naive-150", "#dc2626", (-72, -32)),
        ("p1a_cascade_top1", "P1A Top-1", "#64748b", (12, 10)),
        ("p1b_cascade_top2_gated", "P1B Top-2", "#475569", (12, -24)),
        ("p2_speculative_joint", "P2 Fan-Out", "#0284c7", (-12, -28)),
        ("p3_factored_flat25", "P3 Flat-25", "#0f766e", (12, 8)),
    ]
    lats = [arch_metrics[k]["latency_ms_p50"] for k, _, _, _ in pareto_keys]
    accs = [arch_metrics[k]["leaf_exact_acc"] for k, _, _, _ in pareto_keys]
    toks = [arch_metrics[k]["tokens_mean"] for k, _, _, _ in pareto_keys]

    for (k, short_lbl, col, offset), lx, ly, tk in zip(pareto_keys, lats, accs, toks):
        sz = max(70, min(650, tk / 7.5))
        ax2.scatter([lx], [ly], s=sz, color=col, alpha=0.88, edgecolor="#0f172a", linewidth=1.1, zorder=5)
        ax2.annotate(
            f"{short_lbl}\n{tk:.0f} tok (${arch_metrics[k]['usd_per_10k']:.2f}/10k)",
            xy=(lx, ly),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.set_xlim(min(lats) * 0.72, max(lats) * 1.18)
    ax2.set_ylim(min(accs) - 0.045, max(accs) + 0.045)
    ax2.set_xlabel("End-to-End p50 Latency (ms, lower is faster)", fontsize=10.2)
    ax2.set_ylabel("Exact Sub-issue Leaf Accuracy (higher is better)", fontsize=10.2)
    ax2.set_title("Latency vs. Accuracy Pareto (Marker Size = Input Tokens)", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.8)
    fig.savefig(assets_dir / "tiered_patterns_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Document-Length Token Crossover + Cascade Rescue & Counterfactual Fidelity
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=240)
    fig.patch.set_facecolor("white")

    # Panel A: Empirical + Analytical Token Crossover vs Document Input Tokens (T_in)
    t_grid = np.linspace(50, 1600, 100)
    for k, lbl, col, ls in [
        ("p1a_cascade_top1", "P1A: 2-Call Top-1 Cascade (2x T_in)", "#64748b", "--"),
        ("p1b_cascade_top2_gated", "P1B: 2-Call Gated Top-2 (2x T_in)", "#475569", ":"),
        ("p2_speculative_joint", "P2: 1-Call Speculative Fan-Out (1x T_in)", "#0284c7", "-"),
        ("p3_factored_flat25", "P3: 1-Call Factored Flat-25 (1x T_in)", "#0f766e", "-"),
    ]:
        fit = crossover_data["linear_fits"][k]
        ax1.plot(t_grid, fit["slope"] * t_grid + fit["intercept"], color=col, ls=ls, lw=2.3, label=lbl)

    # Scatter actual 500-row observations (subsampled lightly for clarity)
    t_est = np.asarray(crossover_data["sample_t_in_est"], dtype=np.float64)
    ax1.scatter(t_est, crossover_data["sample_tokens"]["p1a_cascade_top1"], s=10, alpha=0.22, color="#64748b")
    ax1.scatter(t_est, crossover_data["sample_tokens"]["p3_factored_flat25"], s=10, alpha=0.22, color="#0f766e")

    t_star = crossover_data["crossover_t_in_p3_vs_p1a"]
    y_star = crossover_data["linear_fits"]["p3_factored_flat25"]["slope"] * t_star + crossover_data["linear_fits"]["p3_factored_flat25"]["intercept"]
    ax1.axvline(t_star, color="#dc2626", ls=":", lw=1.4, alpha=0.85)
    ax1.scatter([t_star], [y_star], color="#dc2626", s=75, zorder=6)
    ax1.annotate(
        f"Crossover T_in* ≈ {t_star:.0f} tok\n(1-Call becomes BOTH\nfaster AND cheaper)",
        xy=(t_star, y_star),
        xytext=(t_star + 110, y_star - 650),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
    )
    ax1.set_xlim(0, 1600)
    ax1.set_ylim(0, 4000)
    ax1.set_xlabel("Estimated Input Document Length T_in (tokens)", fontsize=10.0)
    ax1.set_ylabel("Total Input Tokens Billed per Complaint", fontsize=10.0)
    ax1.set_title("Token-Cost Crossover: Short Docs vs. Long Docs", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Error-Cascade Rescue & Counterfactual Fidelity
    rescue_labels = [
        "P1A Top-1\n(Fatal Cascade)",
        "P1B Gated\nTop-2",
        "P2 Fan-Out\n(Joint MAP)",
        "P3 Factored\nFlat-25",
    ]
    rescue_vals = [
        0.0,
        cascade_diag["p1b_rescue_rate"] * 100.0,
        cascade_diag["p2_joint_rescue_rate"] * 100.0,
        cascade_diag["p3_flat25_rescue_rate"] * 100.0,
    ]
    rescue_counts = [
        0,
        cascade_diag["p1b_rescued"],
        cascade_diag["p2_joint_rescued"],
        cascade_diag["p3_flat25_rescued"],
    ]
    r_colors = ["#94a3b8", "#475569", "#0284c7", "#0f766e"]
    bars = ax2.bar(np.arange(4), rescue_vals, width=0.52, color=r_colors, alpha=0.92)
    for bar, pct, cnt in zip(bars, rescue_vals, rescue_counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 0.8,
            f"{pct:.1f}%\n({cnt}/{cascade_diag['n_call1_parent_errors']})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
        )
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(rescue_labels, fontsize=9.0)
    ax2.set_ylim(0, max(28.0, max(rescue_vals) + 12.0))
    ax2.set_ylabel("% of Call-1 Parent Errors Rescued at Leaf Level", fontsize=10.0)
    ax2.set_title(f"Recovering from Call-1 Parent Errors (n = {cascade_diag['n_call1_parent_errors']} misses)", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cf_box = (
        f"Counterfactual Fidelity (P1A Call 2 vs. P2 Parallel):\n"
        f"• Argmax agreement: {cf_diag['argmax_agreement']*100:.1f}%\n"
        f"• Mean JSD (bits): {cf_diag['mean_jsd_bits']:.4f}\n"
        f"• Cond. leaf acc (given Call-1 right): {cf_diag['p1a_cond_acc']*100:.1f}% vs {cf_diag['p2_cond_acc']*100:.1f}%"
    )
    ax2.text(
        0.04,
        0.95,
        cf_box,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.tight_layout(w_pad=2.8)
    fig.savefig(assets_dir / "crossover_and_counterfactual_drift.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 4 tiered decision model benchmark on gemini-decision-2.")
    parser.add_argument("--offline", action="store_true", help="Evaluate strictly from cached JSONL files without making API calls.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not args.offline:
        assert api_key, "GEMINI_API_KEY not found in .env"

    dc_corpus, holdout, corpus_stats = load_debt_collection_corpus()

    debt_types = sorted(dc_corpus["debt_type"].unique().tolist())
    issues = sorted(dc_corpus["Issue"].unique().tolist())
    tree: dict[str, list[str]] = {
        iss: sorted(g["Sub-issue"].unique().tolist())
        for iss, g in dc_corpus.groupby("Issue")
    }
    leaves: list[tuple[str, str]] = [(iss, sub) for iss in issues for sub in tree[iss]]
    assert len(debt_types) == 6 and len(issues) == 6 and len(leaves) == 25

    # Short opaque criterion keys to respect Gemini Decision 2 ID-length limits
    dt_id_to_lbl = {f"dt_{i}": lbl for i, lbl in enumerate(debt_types)}
    dt_lbl_to_id = {v: k for k, v in dt_id_to_lbl.items()}
    iss_id_to_lbl = {f"iss_{i}": lbl for i, lbl in enumerate(issues)}
    iss_lbl_to_id = {v: k for k, v in iss_id_to_lbl.items()}

    sub_id_maps: dict[str, dict[str, str]] = {}
    for iss in issues:
        sub_id_maps[iss] = {f"s_{j}": sub for j, sub in enumerate(tree[iss])}

    leaf_id_to_pair = {f"leaf_{i:02d}": pair for i, pair in enumerate(leaves)}
    leaf_pair_to_id = {v: k for k, v in leaf_id_to_pair.items()}

    naive_id_to_triple: dict[str, tuple[str, str, str]] = {}
    idx_n = 0
    for dt in debt_types:
        for iss, sub in leaves:
            naive_id_to_triple[f"o_{idx_n:03d}"] = (dt, iss, sub)
            idx_n += 1
    assert len(naive_id_to_triple) == 150

    dt_criteria = {cid: f"Underlying debt is {lbl.lower()}." for cid, lbl in dt_id_to_lbl.items()}
    iss_criteria = {cid: lbl for cid, lbl in iss_id_to_lbl.items()}
    leaf25_criteria = {cid: f"{iss} — {sub}" for cid, (iss, sub) in leaf_id_to_pair.items()}
    naive150_criteria = {
        cid: f"{dt} | {iss} — {sub}"
        for cid, (dt, iss, sub) in naive_id_to_triple.items()
    }

    rows: list[dict[str, Any]] = []
    for _, r in holdout.iterrows():
        raw_txt = str(r["Consumer Complaint"]).strip()
        rows.append(
            {
                "complaint_id": int(r["Complaint ID"]),
                "text": raw_txt[:CHAR_CAP],
                "word_count": int(r["word_count"]),
                "debt_type": str(r["debt_type"]),
                "issue": str(r["Issue"]),
                "sub_issue": str(r["Sub-issue"]),
                "company": str(r["Company"]),
                "raw_text": raw_txt,
            }
        )

    if args.offline:
        p1_c1 = load_jsonl_cache(CACHE_P1_C1)
        p1a_c2 = load_jsonl_cache(CACHE_P1A_C2)
        p1b_c2 = load_jsonl_cache(CACHE_P1B_C2)
        p2_cache = load_jsonl_cache(CACHE_P2)
        p3_cache = load_jsonl_cache(CACHE_P3)
        n150_cache = load_jsonl_cache(CACHE_NAIVE150)
        gated_rows = [
            r for r in rows
            if float(p1_c1[r["complaint_id"]]["answers"]["issue"]["confidence"]) < TOP2_GATE_TAU
        ]
        assert all(r["complaint_id"] in p1_c1 for r in rows), "Incomplete p1_c1 cache"
        assert all(r["complaint_id"] in p1a_c2 for r in rows), "Incomplete p1a_c2 cache"
        assert all(r["complaint_id"] in p1b_c2 for r in gated_rows), "Incomplete p1b_c2 cache"
        assert all(r["complaint_id"] in p2_cache for r in rows), "Incomplete p2_cache"
        assert all(r["complaint_id"] in p3_cache for r in rows), "Incomplete p3_cache"
        print(f"[Offline mode] Loaded 500/500 factored caches + {len(n150_cache)} Naive-150 cached rows.")
    else:
        pacer = AdaptiveTokenPacer(max_tpm=INITIAL_MAX_TPM, max_rpm=MAX_RPM)

        # 1. Pattern 1 Call 1 (shared by P1A and P1B)
        p1_c1 = run_cached_pass(
            "P1 Call 1 (DebtType + Issue)",
            rows,
            CACHE_P1_C1,
            api_key,
            pacer,
            lambda r: {
                "model": DECISION_MODEL,
                "input": r["text"],
                "questions": {
                    "debt_type": {
                        "type": "choice",
                        "instructions": "What type of underlying debt is being collected?",
                        "criteria": dt_criteria,
                    },
                    "issue": {
                        "type": "choice",
                        "instructions": "What is the primary CFPB debt collection issue?",
                        "criteria": iss_criteria,
                    },
                },
            },
        )

        # 2. Pattern 1A Call 2 (top-1 branch only)
        def build_p1a_c2(r: dict[str, Any]) -> dict[str, Any]:
            c1_ans = p1_c1[r["complaint_id"]]["answers"]["issue"]
            win_iss = iss_id_to_lbl[c1_ans["choice"]]
            return {
                "model": DECISION_MODEL,
                "input": r["text"],
                "questions": {
                    "sub_issue": {
                        "type": "choice",
                        "instructions": f"Given the primary debt collection issue is '{win_iss}', select the specific sub-issue.",
                        "criteria": sub_id_maps[win_iss],
                    }
                },
            }

        p1a_c2 = run_cached_pass("P1A Call 2 (Top-1 Branch)", rows, CACHE_P1A_C2, api_key, pacer, build_p1a_c2)

        # 3. Pattern 1B Call 2 (top-2 branches in parallel ONLY for rows with Call-1 issue confidence < 0.75)
        gated_rows = [
            r for r in rows
            if float(p1_c1[r["complaint_id"]]["answers"]["issue"]["confidence"]) < TOP2_GATE_TAU
        ]

        def build_p1b_c2(r: dict[str, Any]) -> dict[str, Any]:
            probs = p1_c1[r["complaint_id"]]["answers"]["issue"]["probabilities"]
            top2 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
            iss1, iss2 = iss_id_to_lbl[top2[0][0]], iss_id_to_lbl[top2[1][0]]
            return {
                "model": DECISION_MODEL,
                "input": r["text"],
                "questions": {
                    "branch_1": {
                        "type": "choice",
                        "instructions": f"Assuming the primary debt collection issue is '{iss1}', which specific sub-issue best describes this complaint?",
                        "criteria": sub_id_maps[iss1],
                    },
                    "branch_2": {
                        "type": "choice",
                        "instructions": f"Assuming the primary debt collection issue is '{iss2}', which specific sub-issue best describes this complaint?",
                        "criteria": sub_id_maps[iss2],
                    },
                },
            }

        p1b_c2 = run_cached_pass(
            f"P1B Call 2 (Gated Top-2, tau={TOP2_GATE_TAU})",
            gated_rows,
            CACHE_P1B_C2,
            api_key,
            pacer,
            build_p1b_c2,
        )

        # 4. Pattern 2: 1-Call Speculative Conditional Fan-Out (8 parallel questions)
        def build_p2(r: dict[str, Any]) -> dict[str, Any]:
            qs: dict[str, Any] = {
                "debt_type": {
                    "type": "choice",
                    "instructions": "What type of underlying debt is being collected?",
                    "criteria": dt_criteria,
                },
                "issue": {
                    "type": "choice",
                    "instructions": "What is the primary CFPB debt collection issue?",
                    "criteria": iss_criteria,
                },
            }
            for i_idx, iss in enumerate(issues):
                qs[f"sub_iss_{i_idx}"] = {
                    "type": "choice",
                    "instructions": f"Assuming the primary debt collection issue is '{iss}', which specific sub-issue best describes this complaint?",
                    "criteria": sub_id_maps[iss],
                }
            return {"model": DECISION_MODEL, "input": r["text"], "questions": qs}

        p2_cache = run_cached_pass("P2 Speculative Fan-Out (8 parallel Qs)", rows, CACHE_P2, api_key, pacer, build_p2)

        # 5. Pattern 3: 1-Call Factored Flat Leaf (DebtType + 25 flat Issue::Sub-issue)
        p3_cache = run_cached_pass(
            "P3 Factored Flat-25 (6 + 25 choices)",
            rows,
            CACHE_P3,
            api_key,
            pacer,
            lambda r: {
                "model": DECISION_MODEL,
                "input": r["text"],
                "questions": {
                    "debt_type": {
                        "type": "choice",
                        "instructions": "What type of underlying debt is being collected?",
                        "criteria": dt_criteria,
                    },
                    "issue_subissue": {
                        "type": "choice",
                        "instructions": "Select the exact CFPB debt collection Issue and Sub-issue.",
                        "criteria": leaf25_criteria,
                    },
                },
            },
        )

        # 6. Pattern 0 Control: Unfactored Naive Cartesian Flat (150 choices)
        n150_cache = run_cached_pass(
            "Naive-150 Unfactored Cartesian",
            rows,
            CACHE_NAIVE150,
            api_key,
            pacer,
            lambda r: {
                "model": DECISION_MODEL,
                "input": r["text"],
                "questions": {
                    "full_tuple": {
                        "type": "choice",
                        "instructions": "Select the exact Debt Type, Issue, and Sub-issue for this complaint.",
                        "criteria": naive150_criteria,
                    }
                },
            },
        )

    # ------------------------------------------------------------------
    # Evaluation & Diagnostics across all 500 complaints
    # ------------------------------------------------------------------
    n = len(rows)
    y_dt = np.array([debt_types.index(r["debt_type"]) for r in rows], dtype=int)
    y_iss = np.array([issues.index(r["issue"]) for r in rows], dtype=int)
    y_leaf = np.array([leaves.index((r["issue"], r["sub_issue"])) for r in rows], dtype=int)

    arch_preds: dict[str, dict[str, Any]] = {}

    def init_store() -> dict[str, Any]:
        return {
            "dt_pred": np.zeros(n, dtype=int),
            "iss_pred": np.zeros(n, dtype=int),
            "leaf_pred": np.zeros(n, dtype=int),
            "iss_probs": np.zeros((n, len(issues)), dtype=np.float64),
            "leaf_probs": np.zeros((n, len(leaves)), dtype=np.float64),
            "lat_ms": np.zeros(n, dtype=np.float64),
            "tokens": np.zeros(n, dtype=np.float64),
        }

    for k in [
        "naive_150_flat",
        "p1a_cascade_top1",
        "p1b_cascade_top2_gated",
        "p2_speculative_greedy",
        "p2_speculative_joint",
        "p3_factored_flat25",
    ]:
        arch_preds[k] = init_store()

    # Counterfactual fidelity tracking
    cf_agreements = []
    cf_jsds = []
    cf_l1s = []
    cf_p1a_cond_corr = []
    cf_p2_cond_corr = []
    p3_parent_marg_vs_leaf_parent_diff = 0

    for i, r in enumerate(rows):
        cid = r["complaint_id"]

        # --- Naive-150 (evaluated strictly on completed cached subset) ---
        if cid in n150_cache:
            rec_n = n150_cache[cid]
            probs_150 = rec_n["answers"]["full_tuple"]["probabilities"]
            dt_m = np.zeros(len(debt_types), dtype=np.float64)
            iss_m = np.zeros(len(issues), dtype=np.float64)
            leaf_m = np.zeros(len(leaves), dtype=np.float64)
            for oid, pval in probs_150.items():
                dt_lbl, iss_lbl, sub_lbl = naive_id_to_triple[oid]
                dt_m[debt_types.index(dt_lbl)] += float(pval)
                iss_m[issues.index(iss_lbl)] += float(pval)
                leaf_m[leaves.index((iss_lbl, sub_lbl))] += float(pval)
            win_oid = rec_n["answers"]["full_tuple"]["choice"]
            w_dt, w_iss, w_sub = naive_id_to_triple[win_oid]
            st = arch_preds["naive_150_flat"]
            st["dt_pred"][i] = int(np.argmax(dt_m))
            st["iss_pred"][i] = int(np.argmax(iss_m))
            st["leaf_pred"][i] = leaves.index((w_iss, w_sub))
            st["iss_probs"][i] = iss_m
            st["leaf_probs"][i] = leaf_m
            st["lat_ms"][i] = float(rec_n["meta"]["latency_ms"])
            st["tokens"][i] = float(rec_n["meta"]["input_tokens"])

        # --- P1A Top-1 Cascade ---
        rec_c1 = p1_c1[cid]
        rec_c2 = p1a_c2[cid]
        dt_c1_id = rec_c1["answers"]["debt_type"]["choice"]
        iss_c1_probs_raw = rec_c1["answers"]["issue"]["probabilities"]
        iss_c1_vec = np.array([float(iss_c1_probs_raw[iss_lbl_to_id[iss]]) for iss in issues], dtype=np.float64)
        win_iss_idx = int(np.argmax(iss_c1_vec))
        win_iss_lbl = issues[win_iss_idx]
        sub_c2_probs_raw = rec_c2["answers"]["sub_issue"]["probabilities"]
        leaf_vec_1a = np.zeros(len(leaves), dtype=np.float64)
        for sid, pval in sub_c2_probs_raw.items():
            sub_lbl = sub_id_maps[win_iss_lbl][sid]
            leaf_vec_1a[leaves.index((win_iss_lbl, sub_lbl))] = iss_c1_vec[win_iss_idx] * float(pval)
        win_sub_1a = sub_id_maps[win_iss_lbl][rec_c2["answers"]["sub_issue"]["choice"]]

        st = arch_preds["p1a_cascade_top1"]
        st["dt_pred"][i] = debt_types.index(dt_id_to_lbl[dt_c1_id])
        st["iss_pred"][i] = win_iss_idx
        st["leaf_pred"][i] = leaves.index((win_iss_lbl, win_sub_1a))
        st["iss_probs"][i] = iss_c1_vec
        st["leaf_probs"][i] = leaf_vec_1a
        st["lat_ms"][i] = float(rec_c1["meta"]["latency_ms"]) + float(rec_c2["meta"]["latency_ms"])
        st["tokens"][i] = float(rec_c1["meta"]["input_tokens"]) + float(rec_c2["meta"]["input_tokens"])

        # --- P1B Confidence-Gated Top-2 Cascade ---
        st_1b = arch_preds["p1b_cascade_top2_gated"]
        st_1b["dt_pred"][i] = st["dt_pred"][i]
        st_1b["iss_probs"][i] = iss_c1_vec
        if cid in p1b_c2:
            rec_1b = p1b_c2[cid]
            top2_idx = np.argsort(iss_c1_vec)[::-1][:2]
            leaf_vec_1b = np.zeros(len(leaves), dtype=np.float64)
            for b_slot, iss_idx_b in zip(["branch_1", "branch_2"], top2_idx):
                iss_b_lbl = issues[int(iss_idx_b)]
                b_probs = rec_1b["answers"][b_slot]["probabilities"]
                for sid, pval in b_probs.items():
                    sub_lbl = sub_id_maps[iss_b_lbl][sid]
                    leaf_vec_1b[leaves.index((iss_b_lbl, sub_lbl))] = iss_c1_vec[int(iss_idx_b)] * float(pval)
            win_leaf_1b = int(np.argmax(leaf_vec_1b))
            st_1b["leaf_pred"][i] = win_leaf_1b
            st_1b["iss_pred"][i] = issues.index(leaves[win_leaf_1b][0])
            st_1b["leaf_probs"][i] = leaf_vec_1b
            st_1b["lat_ms"][i] = float(rec_c1["meta"]["latency_ms"]) + float(rec_1b["meta"]["latency_ms"])
            st_1b["tokens"][i] = float(rec_c1["meta"]["input_tokens"]) + float(rec_1b["meta"]["input_tokens"])
        else:
            st_1b["iss_pred"][i] = st["iss_pred"][i]
            st_1b["leaf_pred"][i] = st["leaf_pred"][i]
            st_1b["leaf_probs"][i] = st["leaf_probs"][i]
            st_1b["lat_ms"][i] = st["lat_ms"][i]
            st_1b["tokens"][i] = st["tokens"][i]

        # --- P2 Speculative Conditional Fan-Out (Greedy & Chain-Rule Joint MAP) ---
        rec_p2 = p2_cache[cid]
        dt_p2_idx = debt_types.index(dt_id_to_lbl[rec_p2["answers"]["debt_type"]["choice"]])
        iss_p2_raw = rec_p2["answers"]["issue"]["probabilities"]
        iss_p2_vec = np.array([float(iss_p2_raw[iss_lbl_to_id[iss]]) for iss in issues], dtype=np.float64)
        leaf_vec_p2 = np.zeros(len(leaves), dtype=np.float64)
        for i_idx, iss_lbl in enumerate(issues):
            b_probs = rec_p2["answers"][f"sub_iss_{i_idx}"]["probabilities"]
            for sid, pval in b_probs.items():
                sub_lbl = sub_id_maps[iss_lbl][sid]
                leaf_vec_p2[leaves.index((iss_lbl, sub_lbl))] = iss_p2_vec[i_idx] * float(pval)

        # Greedy P2
        win_iss_p2 = int(np.argmax(iss_p2_vec))
        win_iss_p2_lbl = issues[win_iss_p2]
        win_sub_p2_g = sub_id_maps[win_iss_p2_lbl][rec_p2["answers"][f"sub_iss_{win_iss_p2}"]["choice"]]
        st_2g = arch_preds["p2_speculative_greedy"]
        st_2g["dt_pred"][i] = dt_p2_idx
        st_2g["iss_pred"][i] = win_iss_p2
        st_2g["leaf_pred"][i] = leaves.index((win_iss_p2_lbl, win_sub_p2_g))
        st_2g["iss_probs"][i] = iss_p2_vec
        st_2g["leaf_probs"][i] = leaf_vec_p2
        st_2g["lat_ms"][i] = float(rec_p2["meta"]["latency_ms"])
        st_2g["tokens"][i] = float(rec_p2["meta"]["input_tokens"])

        # Joint MAP P2
        win_leaf_2j = int(np.argmax(leaf_vec_p2))
        st_2j = arch_preds["p2_speculative_joint"]
        st_2j["dt_pred"][i] = dt_p2_idx
        st_2j["iss_pred"][i] = issues.index(leaves[win_leaf_2j][0])
        st_2j["leaf_pred"][i] = win_leaf_2j
        st_2j["iss_probs"][i] = iss_p2_vec
        st_2j["leaf_probs"][i] = leaf_vec_p2
        st_2j["lat_ms"][i] = float(rec_p2["meta"]["latency_ms"])
        st_2j["tokens"][i] = float(rec_p2["meta"]["input_tokens"])

        # Counterfactual fidelity on Call-1's winning branch (P1A isolated Call 2 vs P2 parallel branch)
        p_iso = np.array([float(sub_c2_probs_raw[f"s_{j}"]) for j in range(len(tree[win_iss_lbl]))], dtype=np.float64)
        p2_branch_raw = rec_p2["answers"][f"sub_iss_{win_iss_idx}"]["probabilities"]
        p_par = np.array([float(p2_branch_raw[f"s_{j}"]) for j in range(len(tree[win_iss_lbl]))], dtype=np.float64)
        cf_agreements.append(int(np.argmax(p_iso) == np.argmax(p_par)))
        cf_jsds.append(jsd_base2(p_iso, p_par))
        cf_l1s.append(float(0.5 * np.sum(np.abs(p_iso - p_par))))
        if win_iss_idx == y_iss[i]:
            true_sub_local = tree[win_iss_lbl].index(r["sub_issue"])
            cf_p1a_cond_corr.append(int(np.argmax(p_iso) == true_sub_local))
            cf_p2_cond_corr.append(int(np.argmax(p_par) == true_sub_local))

        # --- P3 Factored Flat-25 ---
        rec_p3 = p3_cache[cid]
        dt_p3_idx = debt_types.index(dt_id_to_lbl[rec_p3["answers"]["debt_type"]["choice"]])
        leaf_raw_p3 = rec_p3["answers"]["issue_subissue"]["probabilities"]
        leaf_vec_p3 = np.array([float(leaf_raw_p3[leaf_pair_to_id[pair]]) for pair in leaves], dtype=np.float64)
        iss_marg_p3 = np.zeros(len(issues), dtype=np.float64)
        for l_idx, (iss_lbl, _) in enumerate(leaves):
            iss_marg_p3[issues.index(iss_lbl)] += leaf_vec_p3[l_idx]
        win_leaf_p3 = int(np.argmax(leaf_vec_p3))
        win_iss_p3_marg = int(np.argmax(iss_marg_p3))
        if win_iss_p3_marg != issues.index(leaves[win_leaf_p3][0]):
            p3_parent_marg_vs_leaf_parent_diff += 1

        st_3 = arch_preds["p3_factored_flat25"]
        st_3["dt_pred"][i] = dt_p3_idx
        st_3["iss_pred"][i] = win_iss_p3_marg
        st_3["leaf_pred"][i] = win_leaf_p3
        st_3["iss_probs"][i] = iss_marg_p3
        st_3["leaf_probs"][i] = leaf_vec_p3
        st_3["lat_ms"][i] = float(rec_p3["meta"]["latency_ms"])
        st_3["tokens"][i] = float(rec_p3["meta"]["input_tokens"])

    # Compute full per-architecture metrics (strictly on valid subset for Naive-150, full 500 for all factored patterns)
    naive_idx = np.array([i for i, r in enumerate(rows) if r["complaint_id"] in n150_cache], dtype=int)
    full_idx = np.arange(n, dtype=int)

    def summarize_arch(st: dict[str, Any], idxs: np.ndarray) -> dict[str, Any]:
        dt_corr = (st["dt_pred"][idxs] == y_dt[idxs]).astype(int)
        iss_corr = (st["iss_pred"][idxs] == y_iss[idxs]).astype(int)
        leaf_corr = (st["leaf_pred"][idxs] == y_leaf[idxs]).astype(int)
        full_corr = ((st["dt_pred"][idxs] == y_dt[idxs]) & (st["leaf_pred"][idxs] == y_leaf[idxs])).astype(int)

        top2_leaves = np.argsort(st["leaf_probs"][idxs], axis=1)[:, -2:]
        top2_rec = np.array([int(y_leaf[idxs[j]] in top2_leaves[j]) for j in range(len(idxs))], dtype=int)

        iss_conf = np.max(st["iss_probs"][idxs], axis=1)
        leaf_conf = np.max(st["leaf_probs"][idxs], axis=1)

        tok_mean = float(np.mean(st["tokens"][idxs]))
        tok_total = int(np.sum(st["tokens"][idxs]))
        return {
            "n_eval": int(len(idxs)),
            "debt_type_acc": round(float(np.mean(dt_corr)), 4),
            "debt_type_acc_ci95": bootstrap_ci_mean(dt_corr),
            "parent_issue_acc": round(float(np.mean(iss_corr)), 4),
            "parent_issue_acc_ci95": bootstrap_ci_mean(iss_corr),
            "parent_issue_macro_f1": round(float(f1_score(y_iss[idxs], st["iss_pred"][idxs], average="macro")), 4),
            "leaf_exact_acc": round(float(np.mean(leaf_corr)), 4),
            "leaf_exact_acc_ci95": bootstrap_ci_mean(leaf_corr),
            "leaf_macro_f1": round(float(f1_score(y_leaf[idxs], st["leaf_pred"][idxs], average="macro")), 4),
            "full_3tuple_acc": round(float(np.mean(full_corr)), 4),
            "full_3tuple_acc_ci95": bootstrap_ci_mean(full_corr),
            "top2_leaf_recall": round(float(np.mean(top2_rec)), 4),
            "parent_brier_mc": round(multiclass_brier(y_iss[idxs], st["iss_probs"][idxs]), 4),
            "parent_log_loss": round(multiclass_logloss(y_iss[idxs], st["iss_probs"][idxs]), 4),
            "parent_top1_ece": round(top1_ece(iss_corr, iss_conf), 4),
            "leaf_brier_mc": round(multiclass_brier(y_leaf[idxs], st["leaf_probs"][idxs]), 4),
            "leaf_log_loss": round(multiclass_logloss(y_leaf[idxs], st["leaf_probs"][idxs]), 4),
            "leaf_top1_ece": round(top1_ece(leaf_corr, leaf_conf), 4),
            "latency_ms_p50": round(float(np.percentile(st["lat_ms"][idxs], 50)), 1),
            "latency_ms_p95": round(float(np.percentile(st["lat_ms"][idxs], 95)), 1),
            "latency_ms_mean": round(float(np.mean(st["lat_ms"][idxs])), 1),
            "tokens_mean": round(tok_mean, 1),
            "tokens_total": tok_total,
            "usd_per_10k": round(tok_mean * 10_000 / 1_000_000 * PRICE_PER_M_INPUT_USD, 2),
        }

    arch_metrics: dict[str, dict[str, Any]] = {}
    for k, st in arch_preds.items():
        idxs = naive_idx if k == "naive_150_flat" else full_idx
        arch_metrics[k] = summarize_arch(st, idxs)

    paired_naive_subset = {
        "n_rows": int(len(naive_idx)),
        "naive_150_flat": arch_metrics["naive_150_flat"],
        "p2_speculative_joint": summarize_arch(arch_preds["p2_speculative_joint"], naive_idx),
        "p3_factored_flat25": summarize_arch(arch_preds["p3_factored_flat25"], naive_idx),
    }

    # Paired significance tests
    def corr_vec(arch_k: str, level: str, idxs: np.ndarray) -> np.ndarray:
        st = arch_preds[arch_k]
        if level == "dt":
            return (st["dt_pred"][idxs] == y_dt[idxs]).astype(int)
        if level == "iss":
            return (st["iss_pred"][idxs] == y_iss[idxs]).astype(int)
        if level == "leaf":
            return (st["leaf_pred"][idxs] == y_leaf[idxs]).astype(int)
        return ((st["dt_pred"][idxs] == y_dt[idxs]) & (st["leaf_pred"][idxs] == y_leaf[idxs])).astype(int)

    paired_tests = {
        "p3_flat25_vs_p1a_cascade_leaf": paired_accuracy_test(corr_vec("p3_factored_flat25", "leaf", full_idx), corr_vec("p1a_cascade_top1", "leaf", full_idx)),
        "p3_flat25_vs_p1a_cascade_parent": paired_accuracy_test(corr_vec("p3_factored_flat25", "iss", full_idx), corr_vec("p1a_cascade_top1", "iss", full_idx)),
        "p2_joint_vs_p1a_cascade_leaf": paired_accuracy_test(corr_vec("p2_speculative_joint", "leaf", full_idx), corr_vec("p1a_cascade_top1", "leaf", full_idx)),
        "p3_flat25_vs_p2_joint_leaf": paired_accuracy_test(corr_vec("p3_factored_flat25", "leaf", full_idx), corr_vec("p2_speculative_joint", "leaf", full_idx)),
        "p1b_gated_vs_p1a_cascade_leaf": paired_accuracy_test(corr_vec("p1b_cascade_top2_gated", "leaf", full_idx), corr_vec("p1a_cascade_top1", "leaf", full_idx)),
        "p3_flat25_vs_naive150_debt_type_paired": paired_accuracy_test(corr_vec("p3_factored_flat25", "dt", naive_idx), corr_vec("naive_150_flat", "dt", naive_idx)),
        "p3_flat25_vs_naive150_leaf_paired": paired_accuracy_test(corr_vec("p3_factored_flat25", "leaf", naive_idx), corr_vec("naive_150_flat", "leaf", naive_idx)),
        "p3_flat25_vs_naive150_full3tuple_paired": paired_accuracy_test(corr_vec("p3_factored_flat25", "full", naive_idx), corr_vec("naive_150_flat", "full", naive_idx)),
    }

    # Error-cascade & rescue decomposition
    c1_miss_mask = arch_preds["p1a_cascade_top1"]["iss_pred"] != y_iss
    n_c1_err = int(np.sum(c1_miss_mask))
    p1b_rescued = int(np.sum(c1_miss_mask & (arch_preds["p1b_cascade_top2_gated"]["leaf_pred"] == y_leaf)))
    p2j_rescued = int(np.sum(c1_miss_mask & (arch_preds["p2_speculative_joint"]["leaf_pred"] == y_leaf)))
    p3_rescued = int(np.sum(c1_miss_mask & (arch_preds["p3_factored_flat25"]["leaf_pred"] == y_leaf)))

    cascade_diag = {
        "n_call1_parent_errors": n_c1_err,
        "p1b_gated_rows": len(gated_rows),
        "p1b_gated_fraction": round(len(gated_rows) / n, 4),
        "p1b_rescued": p1b_rescued,
        "p1b_rescue_rate": round(p1b_rescued / max(1, n_c1_err), 4),
        "p2_joint_rescued": p2j_rescued,
        "p2_joint_rescue_rate": round(p2j_rescued / max(1, n_c1_err), 4),
        "p3_flat25_rescued": p3_rescued,
        "p3_flat25_rescue_rate": round(p3_rescued / max(1, n_c1_err), 4),
        "p3_parent_marg_vs_leaf_parent_diff_count": p3_parent_marg_vs_leaf_parent_diff,
    }

    cf_diag = {
        "argmax_agreement": round(float(np.mean(cf_agreements)), 4),
        "mean_jsd_bits": round(float(np.mean(cf_jsds)), 4),
        "mean_total_variation": round(float(np.mean(cf_l1s)), 4),
        "n_call1_parent_correct": len(cf_p1a_cond_corr),
        "p1a_cond_acc": round(float(np.mean(cf_p1a_cond_corr)), 4),
        "p2_cond_acc": round(float(np.mean(cf_p2_cond_corr)), 4),
    }

    # Empirical document-length token crossover fit
    # Estimate per-row document tokens T_in from Call 1 tokens minus minimum Call-1 rubric overhead
    c1_toks = np.array([float(p1_c1[r["complaint_id"]]["meta"]["input_tokens"]) for r in rows], dtype=np.float64)
    words = np.array([float(r["word_count"]) for r in rows], dtype=np.float64)
    # Fit c1_toks ~ a * words + b_rubric -> T_in_est = c1_toks - b_rubric
    slope_w, b_c1_rubric = np.polyfit(words, c1_toks, 1)
    t_in_est = np.maximum(20.0, c1_toks - b_c1_rubric)

    linear_fits: dict[str, dict[str, float]] = {}
    for k in ["p1a_cascade_top1", "p1b_cascade_top2_gated", "p2_speculative_joint", "p3_factored_flat25", "naive_150_flat"]:
        idxs = naive_idx if k == "naive_150_flat" else full_idx
        sl, ic = np.polyfit(t_in_est[idxs], arch_preds[k]["tokens"][idxs], 1)
        linear_fits[k] = {"slope": round(float(sl), 4), "intercept": round(float(ic), 1)}

    def solve_cross(k_one: str, k_two: str) -> float:
        f1, f2 = linear_fits[k_one], linear_fits[k_two]
        return round((f1["intercept"] - f2["intercept"]) / max(0.05, f2["slope"] - f1["slope"]), 1)

    crossover_data = {
        "c1_rubric_tokens_est": round(float(b_c1_rubric), 1),
        "tokens_per_word_est": round(float(slope_w), 3),
        "linear_fits": linear_fits,
        "crossover_t_in_p2_vs_p1a": solve_cross("p2_speculative_joint", "p1a_cascade_top1"),
        "crossover_t_in_p3_vs_p1a": solve_cross("p3_factored_flat25", "p1a_cascade_top1"),
        "sample_t_in_est": np.round(t_in_est, 1).tolist(),
        "sample_tokens": {
            "p1a_cascade_top1": np.round(arch_preds["p1a_cascade_top1"]["tokens"], 1).tolist(),
            "p3_factored_flat25": np.round(arch_preds["p3_factored_flat25"]["tokens"], 1).tolist(),
        },
    }

    # Select 4 concrete, interesting disagreement examples
    used_cids: set[int] = set()
    examples: list[dict[str, Any]] = []

    def add_example(indices: list[int], bucket: str) -> None:
        for idx in indices:
            cid = rows[idx]["complaint_id"]
            if cid in used_cids:
                continue
            used_cids.add(cid)
            r = rows[idx]
            examples.append(
                {
                    "bucket": bucket,
                    "complaint_id": cid,
                    "word_count": r["word_count"],
                    "true_debt_type": r["debt_type"],
                    "true_issue": r["issue"],
                    "true_sub_issue": r["sub_issue"],
                    "naive150_pred": f"{debt_types[arch_preds['naive_150_flat']['dt_pred'][idx]]} | {leaves[arch_preds['naive_150_flat']['leaf_pred'][idx]][0]} — {leaves[arch_preds['naive_150_flat']['leaf_pred'][idx]][1]}",
                    "p1a_pred": f"{debt_types[arch_preds['p1a_cascade_top1']['dt_pred'][idx]]} | {leaves[arch_preds['p1a_cascade_top1']['leaf_pred'][idx]][0]} — {leaves[arch_preds['p1a_cascade_top1']['leaf_pred'][idx]][1]}",
                    "p2_joint_pred": f"{debt_types[arch_preds['p2_speculative_joint']['dt_pred'][idx]]} | {leaves[arch_preds['p2_speculative_joint']['leaf_pred'][idx]][0]} — {leaves[arch_preds['p2_speculative_joint']['leaf_pred'][idx]][1]}",
                    "p3_flat25_pred": f"{debt_types[arch_preds['p3_factored_flat25']['dt_pred'][idx]]} | {leaves[arch_preds['p3_factored_flat25']['leaf_pred'][idx]][0]} — {leaves[arch_preds['p3_factored_flat25']['leaf_pred'][idx]][1]}",
                    "p1a_tokens": int(arch_preds["p1a_cascade_top1"]["tokens"][idx]),
                    "p3_tokens": int(arch_preds["p3_factored_flat25"]["tokens"][idx]),
                    "naive150_tokens": int(arch_preds["naive_150_flat"]["tokens"][idx]),
                    "excerpt": sanitize_excerpt(r["raw_text"], 220),
                }
            )
            return

    # 1. Naive-150 fails Debt Type or full 3-tuple while P3 & P2 nail full 3-tuple
    naive_set = set(naive_idx.tolist())
    add_example(
        [i for i in naive_idx.tolist() if arch_preds["naive_150_flat"]["dt_pred"][i] != y_dt[i] and arch_preds["p3_factored_flat25"]["dt_pred"][i] == y_dt[i] and arch_preds["p3_factored_flat25"]["leaf_pred"][i] == y_leaf[i]],
        "Accidental-tier failure: Naive-150 misses Debt Type while factored patterns nail all 3",
    )
    # 2. Call-1 parent miss rescued by P3 Flat-25
    add_example(
        [i for i in range(n) if c1_miss_mask[i] and arch_preds["p3_factored_flat25"]["leaf_pred"][i] == y_leaf[i]],
        "Call-1 error cascade rescued by 1-call Flat-25",
    )
    # 3. P1A/P2 structured decomposition beats P3 Flat-25
    add_example(
        [i for i in range(n) if arch_preds["p1a_cascade_top1"]["leaf_pred"][i] == y_leaf[i] and arch_preds["p2_speculative_joint"]["leaf_pred"][i] == y_leaf[i] and arch_preds["p3_factored_flat25"]["leaf_pred"][i] != y_leaf[i]],
        "Structured decomposition beats Flat-25",
    )
    # 4. Long complaint where P3 Flat-25 / P2 Fan-Out approaches/beats P1A on tokens while getting exact match
    long_order = sorted(
        [i for i in range(n) if arch_preds["p3_factored_flat25"]["leaf_pred"][i] == y_leaf[i]],
        key=lambda i: rows[i]["word_count"],
        reverse=True,
    )
    add_example(long_order, "Long complaint: 1-call architecture wins on latency and narrows/beats token gap")

    make_figures(ASSETS_DIR, corpus_stats, arch_metrics, paired_naive_subset, crossover_data, cascade_diag, cf_diag)

    # Save JSON (without bulky sample scatter arrays in top-level readability, keep summary clean)
    crossover_json = {k: v for k, v in crossover_data.items() if not k.startswith("sample_")}
    out = {
        "model": DECISION_MODEL,
        "endpoint": DECISIONS_URL,
        "corpus": {k: v for k, v in corpus_stats.items() if not k.endswith("_matrix")},
        "holdout": {
            "n_rows": n,
            "n_naive_paired": int(len(naive_idx)),
            "date_start": str(holdout["dt_received"].min().date()),
            "date_end": str(holdout["dt_received"].max().date()),
            "mean_words": round(float(holdout["word_count"].mean()), 1),
            "p95_words": round(float(holdout["word_count"].quantile(0.95)), 1),
            "debt_type_counts": holdout["debt_type"].value_counts().to_dict(),
            "issue_counts": holdout["Issue"].value_counts().to_dict(),
            "distinct_subissues": int(holdout["Sub-issue"].nunique()),
        },
        "architectures": arch_metrics,
        "paired_naive_subset": paired_naive_subset,
        "paired_tests": paired_tests,
        "cascade_diagnostics": cascade_diag,
        "counterfactual_fidelity": cf_diag,
        "token_crossover": crossover_json,
        "disagreement_examples": examples,
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== TIERED DECISION 2 SUMMARY (n = 500) ===")
    for k, m in arch_metrics.items():
        print(
            f"  {k:24s} | DT={m['debt_type_acc']:.3f} | Par={m['parent_issue_acc']:.3f} "
            f"| Leaf={m['leaf_exact_acc']:.3f} | Full3={m['full_3tuple_acc']:.3f} "
            f"| p50={m['latency_ms_p50']:5.1f}ms | tok={m['tokens_mean']:6.1f} (${m['usd_per_10k']:.2f}/10k)"
        )
    print("\nCascade diagnostics:", cascade_diag)
    print("Counterfactual fidelity:", cf_diag)
    print("Token crossover T_in*:", crossover_json["crossover_t_in_p2_vs_p1a"], "(P2 vs P1A) |", crossover_json["crossover_t_in_p3_vs_p1a"], "(P3 vs P1A)")
    print("Saved results_tiered_decision.json and 3 PNGs to", ASSETS_DIR)


if __name__ == "__main__":
    main()
