"""Part 2: Live Gemini Decision Model (gemini-decision-1) + Tabular/Text Benchmark.

Loads GEMINI_API_KEY from .env, executes/caches two single-complaint live passes
against https://generativelanguage.googleapis.com/v1beta/decisions across the exact
same 1,500-row chronological CFPB slice (1,000 train / 500 test) from Part 1:
  Pass 1: Direct classification (noul, 2-way choice, base-rate-prompted noul)
          using full tabular metadata + narrative.
  Pass 2: Narrative-only structured feature extraction (9 noul probabilities +
          1 continuous 5-level score rubric) with zero metadata leakage.

Token-bucket paced cleanly under Free Tier limits (50k input TPM, 200 RPM,
10k RPD, 0 output tokens) with atomic JSONL caching. Evaluates direct decision
probabilities, framing shift, Brier decomposition & ECE, decision outputs as
tabular features (0/1 vs p vs logit(p)), and continuous vs binary feature
extraction against Part 1 generative baselines, emitting results_decision.json
and three PNG figures.
"""

from __future__ import annotations

import json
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
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_experiment import (
    CAT_COLS,
    NUM_COLS,
    PRODUCTS,
    ensure_data,
    sanitize_excerpt,
)
from run_gemini_experiment import (
    CHAR_CAP,
    FEATURES_CACHE as GEN_FEATURES_CACHE,
    GEMINI_FEATURE_LABELS,
    GEMINI_FEATURE_NAMES,
    SAMPLE_SIZE,
    TRAIN_SIZE,
    ZEROSHOT_CACHE as GEN_ZEROSHOT_CACHE,
    compute_wald_ses_cv,
    fit_cv_lr,
    load_jsonl_cache,
    truncate_narrative,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results_decision.json"

DECISION_MODEL = "gemini-decision-1"
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

MAX_WORKERS = 3
MAX_TPM = 43000
MAX_RPM = 135

PASS1_CACHE = DATA_DIR / "decision_pass1_1500.jsonl"
PASS1_TELEM = DATA_DIR / "decision_pass1_1500_telemetry.json"
PASS2_CACHE = DATA_DIR / "decision_pass2_1500.jsonl"
PASS2_TELEM = DATA_DIR / "decision_pass2_1500_telemetry.json"

PASS2_NOUL_QUESTIONS: dict[str, str] = {
    "disputes_specific_fee_or_interest": (
        "Does the consumer dispute a specific late, overdraft, NSF, annual, or interest charge?"
    ),
    "cites_specific_dollar_loss": (
        "Does the consumer cite a specific disputed dollar fee, overcharge, or financial loss "
        "amount (not merely a credit limit or total card balance)?"
    ),
    "requests_refund_or_waiver": (
        "Does the consumer explicitly ask for a refund, fee waiver, reimbursement, or account credit?"
    ),
    "alleges_institution_error": (
        "Does the consumer allege a bank processing mistake, misapplied payment, broken promise, "
        "or duplicate charge?"
    ),
    "alleges_unauthorized_or_fraud": (
        "Does the consumer allege unauthorized transactions, identity theft, scam, or fraud?"
    ),
    "describes_prior_failed_contact": (
        "Does the consumer describe contacting customer service previously without resolving the issue?"
    ),
    "cites_supporting_evidence": (
        "Does the consumer reference receipts, statements, confirmation numbers, letters, emails, "
        "or attached documentation?"
    ),
    "mentions_legal_or_regulatory_action": (
        "Does the consumer mention an attorney, lawsuit, legal action, CFPB, OCC, FTC, or state "
        "attorney general?"
    ),
    "admits_own_mistake_or_policy_terms": (
        "Does the consumer acknowledge missing a payment/deadline or previously agreeing to the "
        "disputed fee or contract terms?"
    ),
}

PASS2_SCORE_CRITERIA = [
    "Calm routine billing inquiry",
    "Moderate frustration over a single charge",
    "Repeated unresolved customer service friction",
    "Major financial hardship or account disruption",
    "Severe ongoing harm or explicit legal or regulatory threat",
]

_thread_local = threading.local()


def get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _thread_local.session = sess
    return sess


class TokenRatePacer:
    """Sliding-window token-per-minute + request-per-minute pacer."""

    def __init__(self, max_tpm: int = MAX_TPM, max_rpm: int = MAX_RPM, window_s: float = 62.0):
        self.max_tpm = max_tpm
        self.max_rpm = max_rpm
        self.window_s = window_s
        self._lock = threading.Lock()
        self._history: deque[list[Any]] = deque()  # [timestamp, tokens]
        self._backoff_until = 0.0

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
                    if cur_tokens + est_tokens <= self.max_tpm and cur_reqs < self.max_rpm:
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

    def backoff(self, delay_seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + delay_seconds
            if target > self._backoff_until:
                self._backoff_until = target


def parse_retry_delay(text: str, default: float) -> float:
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        return min(65.0, float(m.group(1)) + 1.5)
    return default


def build_pass1_payload(row: pd.Series) -> dict[str, Any]:
    nar, _ = truncate_narrative(str(row["Consumer Complaint"]))
    inp = (
        f"Product: {row['Product']} | Sub-product: {row['Sub-product']}\n"
        f"Issue: {row['Issue']} | Sub-issue: {row['Sub-issue']}\n"
        f"Company: {row['Company']} | State: {row['State']} | Submitted via: {row['Submitted via']}\n"
        f"Timely response?: {row['Timely response?']} | Response delay (days): {int(row['response_delay_days'])}\n"
        f"Narrative:\n{nar}"
    )
    return {
        "model": DECISION_MODEL,
        "input": inp,
        "questions": {
            "monetary_relief_noul": {
                "type": "noul",
                "instructions": (
                    "Will the financial institution resolve this CFPB complaint with Monetary Relief "
                    "(a refund, fee waiver, or account credit) rather than only an Explanation?"
                ),
            },
            "monetary_relief_choice": {
                "type": "choice",
                "instructions": "How will the financial institution close this CFPB complaint?",
                "criteria": {
                    "monetary_relief": "Closed with monetary relief (refund, fee waiver, or account credit).",
                    "explanation": "Closed with explanation only (no direct monetary payout).",
                },
            },
            "monetary_relief_prior_noul": {
                "type": "noul",
                "instructions": (
                    "Historically, only 24% of CFPB credit card and bank account complaints close "
                    "with Monetary Relief and 76% close with Explanation only. Given that 24% base "
                    "rate, will the financial institution resolve this complaint with Monetary Relief?"
                ),
            },
        },
    }


def build_pass2_payload(row: pd.Series) -> dict[str, Any]:
    nar, _ = truncate_narrative(str(row["Consumer Complaint"]))
    questions: dict[str, Any] = {
        k: {"type": "noul", "instructions": instr}
        for k, instr in PASS2_NOUL_QUESTIONS.items()
    }
    questions["escalation_severity"] = {
        "type": "score",
        "instructions": "Rate customer escalation severity from lowest to highest.",
        "criteria": PASS2_SCORE_CRITERIA,
    }
    return {
        "model": DECISION_MODEL,
        "input": nar,
        "questions": questions,
    }


def parse_pass1_response(data: dict[str, Any]) -> dict[str, Any]:
    ans = data["answers"]
    p_noul = float(ans["monetary_relief_noul"]["noul"])
    choice_ans = ans["monetary_relief_choice"]
    choice_label = str(choice_ans["choice"])
    p_choice = float(choice_ans["probabilities"]["monetary_relief"])
    p_prior = float(ans["monetary_relief_prior_noul"]["noul"])
    for val in (p_noul, p_choice, p_prior):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Out of range probability: {val}")
    return {
        "p_noul": p_noul,
        "choice_label": choice_label,
        "p_choice": p_choice,
        "p_prior": p_prior,
    }


def parse_pass2_response(data: dict[str, Any]) -> dict[str, Any]:
    ans = data["answers"]
    out: dict[str, Any] = {}
    for k in PASS2_NOUL_QUESTIONS:
        val = float(ans[k]["noul"])
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Out of range probability for {k}: {val}")
        out[k] = val
    sev = float(ans["escalation_severity"]["score"])
    if not (0.0 <= sev <= 4.0):
        raise ValueError(f"Out of range score: {sev}")
    out["escalation_severity"] = sev
    return out


def call_decision_api(
    api_key: str,
    pacer: TokenRatePacer,
    payload: dict[str, Any],
    parser_fn,
    max_retries: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    serialized_len = len(json.dumps(payload))
    est_tokens = max(220, int(serialized_len / 3.4))

    last_err: Exception | None = None
    for attempt in range(max_retries):
        entry = pacer.reserve(est_tokens)
        try:
            sess = get_session()
            t0 = time.perf_counter()
            resp = sess.post(DECISIONS_URL, json=payload, headers=headers, timeout=30)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code in (429, 500, 502, 503, 504):
                txt = resp.text[:400]
                if "PerDay" in txt or "per day" in txt.lower():
                    raise RuntimeError(f"Daily quota exhausted: {txt}")
                delay = parse_retry_delay(txt, min(55.0, 10.0 * (1.5 ** attempt)))
                pacer.backoff(delay)
                raise RuntimeError(f"HTTP {resp.status_code}: {txt}")
            resp.raise_for_status()
            data = resp.json()
            parsed = parser_fn(data)
            usage = data.get("usage", {})
            in_tok = int(usage.get("total_input_tokens", est_tokens))
            out_tok = int(usage.get("total_output_tokens", 0))
            pacer.update_actual(entry, in_tok)
            meta = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": round(latency_ms, 2),
            }
            return parsed, meta
        except Exception as exc:
            if "Daily quota exhausted" in str(exc):
                raise
            last_err = exc
            time.sleep(min(25.0, 1.5 * (attempt + 1) + random.uniform(0.1, 0.6)))
    raise RuntimeError(f"Decisions API call failed after {max_retries} retries: {last_err}")


def load_decision_cache(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = int(obj["complaint_id"])
                if obj.get("parsed") is not None:
                    records[cid] = obj
            except Exception:
                continue
    return records


def run_decision_pass(
    df: pd.DataFrame,
    cache_path: Path,
    telem_path: Path,
    api_key: str,
    pacer: TokenRatePacer,
    payload_fn,
    parser_fn,
    label: str,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    cached = load_decision_cache(cache_path)
    missing_rows = [row for _, row in df.iterrows() if int(row["Complaint ID"]) not in cached]
    print(f"[{label}] Cached: {len(cached)}/{len(df)}, remaining: {len(missing_rows)}", flush=True)

    wall_prev = 0.0
    if telem_path.exists():
        wall_prev = float(json.loads(telem_path.read_text()).get("wall_seconds", 0.0))

    t0 = time.perf_counter()
    if missing_rows:
        if not api_key:
            raise RuntimeError(f"GEMINI_API_KEY missing and {len(missing_rows)} rows uncached for {label}")
        write_lock = threading.Lock()
        done_count = 0

        def task(row: pd.Series):
            cid = int(row["Complaint ID"])
            payload = payload_fn(row)
            parsed, meta = call_decision_api(api_key, pacer, payload, parser_fn)
            return {"complaint_id": cid, "parsed": parsed, "meta": meta}

        with cache_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = [pool.submit(task, r) for r in missing_rows]
                for fut in as_completed(futures):
                    rec = fut.result()
                    cid = int(rec["complaint_id"])
                    with write_lock:
                        if cid not in cached:
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            cached[cid] = rec
                        done_count += 1
                        if done_count % 100 == 0 or done_count == len(missing_rows):
                            elapsed = time.perf_counter() - t0
                            toks_so_far = sum(int(r.get("meta", {}).get("input_tokens", 0)) for r in cached.values())
                            print(
                                f"[{label}] {len(cached)}/{len(df)} done | +{done_count} in {elapsed:.1f}s | {toks_so_far:,} in_toks",
                                flush=True,
                            )

    wall_total = round(wall_prev + (time.perf_counter() - t0), 2)
    cids = df["Complaint ID"].astype(int).tolist()
    lats = np.array([float(cached[cid]["meta"]["latency_ms"]) for cid in cids], dtype=np.float64)
    in_toks = sum(int(cached[cid]["meta"]["input_tokens"]) for cid in cids)
    out_toks = sum(int(cached[cid]["meta"]["output_tokens"]) for cid in cids)
    telem = {
        "model": DECISION_MODEL,
        "requests": len(cids),
        "total_input_tokens": int(in_toks),
        "total_output_tokens": int(out_toks),
        "mean_input_tokens": round(float(in_toks) / len(cids), 1),
        "latency_ms_p50": round(float(np.percentile(lats, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lats, 95)), 1),
        "latency_ms_mean": round(float(np.mean(lats)), 1),
        "wall_seconds": wall_total,
    }
    telem_path.write_text(json.dumps(telem, indent=2), encoding="utf-8")
    return cached, telem


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def compute_calibration_decomposition(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute ECE and Murphy Brier decomposition across n_bins equal-mass sorted slices."""
    order = np.argsort(y_prob, kind="mergesort")
    bins = np.array_split(order, n_bins)
    n = float(len(y_true))
    y_bar = float(np.mean(y_true))
    ece = 0.0
    rel = 0.0
    res = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        w = len(idx) / n
        o_k = float(np.mean(y_true[idx]))
        p_k = float(np.mean(y_prob[idx]))
        ece += w * abs(o_k - p_k)
        rel += w * ((p_k - o_k) ** 2)
        res += w * ((o_k - y_bar) ** 2)
    unc = y_bar * (1.0 - y_bar)
    return {
        "ece": round(ece, 4),
        "reliability": round(rel, 4),
        "resolution": round(res, 4),
        "uncertainty": round(unc, 4),
    }


def evaluate_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    yc = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, yc))
    decomp = compute_calibration_decomposition(y_true, y_prob, n_bins=10)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs = np.empty(n_boot, dtype=np.float64)
    briers = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        rocs[i] = roc_auc_score(yt, yp)
        briers[i] = brier_score_loss(yt, yp)

    return {
        "roc_auc": round(roc, 4),
        "roc_auc_ci95": [
            round(float(np.percentile(rocs, 2.5)), 4),
            round(float(np.percentile(rocs, 97.5)), 4),
        ],
        "pr_auc": round(pr, 4),
        "brier": round(brier, 4),
        "brier_ci95": [
            round(float(np.percentile(briers, 2.5)), 4),
            round(float(np.percentile(briers, 97.5)), 4),
        ],
        "log_loss": round(ll, 4),
        **decomp,
    }


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    raw = ensure_data()

    sub = raw[
        raw["Product"].isin(PRODUCTS)
        & raw["Consumer Complaint"].notna()
        & (raw["Consumer Complaint"].str.strip() != "")
        & raw["Company Response to Consumer"].isin(
            ["Closed with monetary relief", "Closed with explanation"]
        )
    ].copy()

    sub["dt_received"] = pd.to_datetime(sub["Date received"], format="mixed")
    sub["dt_sent"] = pd.to_datetime(sub["Date Sent to Company"], format="mixed")
    sub["response_delay_days"] = (
        (sub["dt_sent"] - sub["dt_received"]).dt.days.clip(lower=0).fillna(0)
    )
    sub["y"] = (
        sub["Company Response to Consumer"] == "Closed with monetary relief"
    ).astype(int)
    sub = sub.sort_values(["dt_received", "Complaint ID"]).reset_index(drop=True)
    sub = sub.iloc[-SAMPLE_SIZE:].reset_index(drop=True)

    pacer = TokenRatePacer(max_tpm=MAX_TPM, max_rpm=MAX_RPM)

    pass1_cache, pass1_telem = run_decision_pass(
        df=sub,
        cache_path=PASS1_CACHE,
        telem_path=PASS1_TELEM,
        api_key=api_key,
        pacer=pacer,
        payload_fn=build_pass1_payload,
        parser_fn=parse_pass1_response,
        label="Decision Pass 1",
    )

    pass2_cache, pass2_telem = run_decision_pass(
        df=sub,
        cache_path=PASS2_CACHE,
        telem_path=PASS2_TELEM,
        api_key=api_key,
        pacer=pacer,
        payload_fn=build_pass2_payload,
        parser_fn=parse_pass2_response,
        label="Decision Pass 2",
    )

    cids = sub["Complaint ID"].astype(int).tolist()
    assert all(cid in pass1_cache for cid in cids), "Missing rows in Pass 1"
    assert all(cid in pass2_cache for cid in cids), "Missing rows in Pass 2"

    # Load Part 1 generative caches for apples-to-apples anchors
    gen_zs_cache = load_jsonl_cache(GEN_ZEROSHOT_CACHE)
    gen_fe_cache = load_jsonl_cache(GEN_FEATURES_CACHE)
    assert all(cid in gen_zs_cache for cid in cids), "Missing Part 1 ZS rows"
    assert all(cid in gen_fe_cache for cid in cids), "Missing Part 1 feature rows"

    # Split 1,000 train / 500 test chronologically
    tr = sub.iloc[:TRAIN_SIZE].copy()
    te = sub.iloc[TRAIN_SIZE:].copy()
    for col in CAT_COLS:
        tr[col] = tr[col].fillna("MISSING").astype(str)
        te[col] = te[col].fillna("MISSING").astype(str)
    y_tr = tr["y"].to_numpy()
    y_te = te["y"].to_numpy()

    # Tabular preprocessing (identical to Part 1)
    pre_tab = ColumnTransformer(
        [
            ("cat", OneHotEncoder(min_frequency=10, handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    X_tr_tab = csr_matrix(pre_tab.fit_transform(tr))
    X_te_tab = csr_matrix(pre_tab.transform(te))

    # TF-IDF (identical to Part 1)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, min_df=3, sublinear_tf=True)
    T_tr = tfidf.fit_transform(tr["Consumer Complaint"])
    T_te = tfidf.transform(te["Consumer Complaint"])

    # Part 1 Generative arrays
    gen_zs_v = np.array([1.0 if gen_zs_cache[cid]["parsed"]["verdict"] == "Monetary Relief" else 0.0 for cid in cids])
    gen_zs_p = np.array([float(gen_zs_cache[cid]["parsed"]["estimated_probability"]) / 100.0 for cid in cids])
    gen_zs_3 = np.column_stack([gen_zs_v, gen_zs_p, gen_zs_v * gen_zs_p])
    gen_fe_mat = np.array(
        [[float(gen_fe_cache[cid]["parsed"][k]) for k in GEMINI_FEATURE_NAMES] for cid in cids],
        dtype=np.float64,
    )
    gen_scaler = StandardScaler()
    G_tr = csr_matrix(gen_scaler.fit_transform(gen_fe_mat[:TRAIN_SIZE]))
    G_te = csr_matrix(gen_scaler.transform(gen_fe_mat[TRAIN_SIZE:]))

    # Part 2 Decision Pass 1 arrays
    p_noul = np.array([pass1_cache[cid]["parsed"]["p_noul"] for cid in cids], dtype=np.float64)
    p_choice = np.array([pass1_cache[cid]["parsed"]["p_choice"] for cid in cids], dtype=np.float64)
    p_prior = np.array([pass1_cache[cid]["parsed"]["p_prior"] for cid in cids], dtype=np.float64)

    l_noul = safe_logit(p_noul)
    l_choice = safe_logit(p_choice)
    l_prior = safe_logit(p_prior)
    d_hard = (p_noul >= 0.5).astype(np.float64)

    def scale_pair(arr: np.ndarray) -> tuple[csr_matrix, csr_matrix]:
        a2 = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        sc = StandardScaler()
        return csr_matrix(sc.fit_transform(a2[:TRAIN_SIZE])), csr_matrix(sc.transform(a2[TRAIN_SIZE:]))

    D_hard_tr, D_hard_te = scale_pair(d_hard)
    D_prob_tr, D_prob_te = scale_pair(p_noul)
    D_logit_tr, D_logit_te = scale_pair(l_noul)
    D_all_tr, D_all_te = scale_pair(np.column_stack([l_noul, l_choice, l_prior]))

    # Part 2 Decision Pass 2 arrays (same 10 features in exact same order)
    dec_noul_mat = np.array(
        [[float(pass2_cache[cid]["parsed"][k]) for k in GEMINI_FEATURE_NAMES[:-1]] for cid in cids],
        dtype=np.float64,
    )
    dec_sev = np.array([float(pass2_cache[cid]["parsed"]["escalation_severity"]) for cid in cids], dtype=np.float64)

    dec_hard_mat = np.column_stack([(dec_noul_mat >= 0.5).astype(np.float64), np.round(dec_sev)])
    dec_cont_mat = np.column_stack([dec_noul_mat, dec_sev])
    dec_logit_mat = np.column_stack([safe_logit(dec_noul_mat), dec_sev])

    DS_hard_tr, DS_hard_te = scale_pair(dec_hard_mat)
    DS_cont_tr, DS_cont_te = scale_pair(dec_cont_mat)
    DS_logit_tr, DS_logit_te = scale_pair(dec_logit_mat)

    # Fit models on 1,000 train / 500 test
    _, p_tab_lr, _ = fit_cv_lr(X_tr_tab, y_tr, X_te_tab)
    _, p_gen_zs_cal, _ = fit_cv_lr(gen_zs_3[:TRAIN_SIZE], y_tr, gen_zs_3[TRAIN_SIZE:])
    _, p_dec_platt, _ = fit_cv_lr(l_noul[:TRAIN_SIZE].reshape(-1, 1), y_tr, l_noul[TRAIN_SIZE:].reshape(-1, 1))

    _, p_tab_d_hard, _ = fit_cv_lr(hstack([X_tr_tab, D_hard_tr], format="csr"), y_tr, hstack([X_te_tab, D_hard_te], format="csr"))
    _, p_tab_d_prob, _ = fit_cv_lr(hstack([X_tr_tab, D_prob_tr], format="csr"), y_tr, hstack([X_te_tab, D_prob_te], format="csr"))
    _, p_tab_d_logit, _ = fit_cv_lr(hstack([X_tr_tab, D_logit_tr], format="csr"), y_tr, hstack([X_te_tab, D_logit_te], format="csr"))
    _, p_tab_d_all, _ = fit_cv_lr(hstack([X_tr_tab, D_all_tr], format="csr"), y_tr, hstack([X_te_tab, D_all_te], format="csr"))

    _, p_tab_gen_struct, _ = fit_cv_lr(hstack([X_tr_tab, G_tr], format="csr"), y_tr, hstack([X_te_tab, G_te], format="csr"))
    _, p_ds_only, _ = fit_cv_lr(DS_logit_tr, y_tr, DS_logit_te)
    _, p_tab_ds_hard, _ = fit_cv_lr(hstack([X_tr_tab, DS_hard_tr], format="csr"), y_tr, hstack([X_te_tab, DS_hard_te], format="csr"))
    _, p_tab_ds_cont, _ = fit_cv_lr(hstack([X_tr_tab, DS_cont_tr], format="csr"), y_tr, hstack([X_te_tab, DS_cont_te], format="csr"))

    X_tr_tab_ds_logit = hstack([X_tr_tab, DS_logit_tr], format="csr")
    X_te_tab_ds_logit = hstack([X_te_tab, DS_logit_te], format="csr")
    m_tab_ds_logit, p_tab_ds_logit, _ = fit_cv_lr(X_tr_tab_ds_logit, y_tr, X_te_tab_ds_logit)

    _, p_tab_dec_combined, _ = fit_cv_lr(
        hstack([X_tr_tab, D_logit_tr, DS_logit_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, D_logit_te, DS_logit_te], format="csr"),
    )
    _, p_tab_dec_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, D_logit_tr, DS_logit_tr, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, D_logit_te, DS_logit_te, T_te], format="csr"),
    )
    _, p_tab_gen_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, G_tr, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, G_te, T_te], format="csr"),
    )

    model_specs = [
        ("Tabular Only (LogReg)", p_tab_lr, "Part 1 Anchor"),
        ("Gen Gemini Zero-Shot (Calibrated)", p_gen_zs_cal, "Part 1 Anchor"),
        ("Decision Zero-Shot (noul raw)", p_noul[TRAIN_SIZE:], "Decision Direct"),
        ("Decision Zero-Shot (choice raw)", p_choice[TRAIN_SIZE:], "Decision Direct"),
        ("Decision Zero-Shot (prior-prompted)", p_prior[TRAIN_SIZE:], "Decision Direct"),
        ("Decision Zero-Shot (Platt recalibrated)", p_dec_platt, "Decision Direct"),
        ("Tabular + Decision Hard (0/1)", p_tab_d_hard, "Decision as Feature"),
        ("Tabular + Decision Raw Prob (p)", p_tab_d_prob, "Decision as Feature"),
        ("Tabular + Decision Log-Odds (logit(p))", p_tab_d_logit, "Decision as Feature"),
        ("Tabular + Decision All Direct Logits", p_tab_d_all, "Decision as Feature"),
        ("Tabular + Gen Struct (10)", p_tab_gen_struct, "Part 1 Anchor"),
        ("Decision Struct Only (Log-Odds, 10)", p_ds_only, "Decision Extractor"),
        ("Tabular + Decision Struct (Hard 0/1)", p_tab_ds_hard, "Decision Extractor"),
        ("Tabular + Decision Struct (Cont p)", p_tab_ds_cont, "Decision Extractor"),
        ("Tabular + Decision Struct (Log-Odds)", p_tab_ds_logit, "Decision Extractor"),
        ("Tabular + Decision Direct + Struct", p_tab_dec_combined, "Decision Fused"),
        ("Tabular + Decision All + TF-IDF", p_tab_dec_tfidf, "Decision Fused"),
        ("Tabular + Gen Struct + TF-IDF", p_tab_gen_tfidf, "Part 1 Anchor"),
    ]

    metrics_list = []
    for name, probs, family in model_specs:
        m = evaluate_model(y_te, probs)
        m["model"] = name
        m["family"] = family
        metrics_list.append(m)

    # Framing invariance diagnostics across all 1,500 rows & 500 holdout rows
    diff_choice_noul = p_choice - p_noul
    diff_te = p_choice[TRAIN_SIZE:] - p_noul[TRAIN_SIZE:]
    flips_all = ((p_choice >= 0.5) != (p_noul >= 0.5)).mean()
    flips_te = ((p_choice[TRAIN_SIZE:] >= 0.5) != (p_noul[TRAIN_SIZE:] >= 0.5)).mean()
    framing_stats = {
        "all_1500": {
            "mean_p_noul": round(float(np.mean(p_noul)), 4),
            "mean_p_choice": round(float(np.mean(p_choice)), 4),
            "mean_p_prior": round(float(np.mean(p_prior)), 4),
            "mean_signed_shift_choice_minus_noul": round(float(np.mean(diff_choice_noul)), 4),
            "mean_abs_shift": round(float(np.mean(np.abs(diff_choice_noul))), 4),
            "median_abs_shift": round(float(np.median(np.abs(diff_choice_noul))), 4),
            "p95_abs_shift": round(float(np.percentile(np.abs(diff_choice_noul), 95)), 4),
            "corr_noul_choice": round(float(np.corrcoef(p_noul, p_choice)[0, 1]), 4),
            "threshold_050_flip_rate": round(float(flips_all), 4),
        },
        "test_500": {
            "true_pos_rate": round(float(y_te.mean()), 4),
            "mean_p_noul": round(float(np.mean(p_noul[TRAIN_SIZE:])), 4),
            "mean_p_choice": round(float(np.mean(p_choice[TRAIN_SIZE:])), 4),
            "mean_p_prior": round(float(np.mean(p_prior[TRAIN_SIZE:])), 4),
            "mean_signed_shift_choice_minus_noul": round(float(np.mean(diff_te)), 4),
            "mean_abs_shift": round(float(np.mean(np.abs(diff_te))), 4),
            "corr_noul_choice": round(float(np.corrcoef(p_noul[TRAIN_SIZE:], p_choice[TRAIN_SIZE:])[0, 1]), 4),
            "threshold_050_flip_rate": round(float(flips_te), 4),
        },
    }

    # Exact Wald SEs for the 10 Decision Struct (Log-Odds) features controlling for all 82 tabular cols
    ses = compute_wald_ses_cv(X_tr_tab_ds_logit, m_tab_ds_logit)
    n_tab_cols = X_tr_tab.shape[1]
    ds_coefs = m_tab_ds_logit.coef_[0][n_tab_cols:]
    ds_ses = ses[n_tab_cols:]

    coef_rows = []
    for idx, fname in enumerate(GEMINI_FEATURE_NAMES):
        c_val = float(ds_coefs[idx])
        se_val = float(ds_ses[idx])
        mean_raw = float(dec_cont_mat[:TRAIN_SIZE, idx].mean())
        coef_rows.append(
            {
                "feature": fname,
                "label": GEMINI_FEATURE_LABELS[fname],
                "coef": round(c_val, 4),
                "se": round(se_val, 4),
                "z_stat": round(float(c_val / se_val), 2),
                "train_mean_prob_or_score": round(mean_raw, 4),
            }
        )
    coef_rows.sort(key=lambda r: abs(r["coef"]), reverse=True)

    # Disagreement / Error analysis examples on the 500-row test set
    te_diag = te.copy().reset_index(drop=True)
    te_diag["p_tab"] = p_tab_lr
    te_diag["p_noul"] = p_noul[TRAIN_SIZE:]
    te_diag["p_choice"] = p_choice[TRAIN_SIZE:]
    te_diag["p_prior"] = p_prior[TRAIN_SIZE:]
    te_diag["p_tab_d_logit"] = p_tab_d_logit
    te_diag["p_tab_dec_combined"] = p_tab_dec_combined

    examples = []
    used_ids: set[int] = set()

    def pick_examples(df_cand: pd.DataFrame, bucket: str, limit: int):
        count = 0
        for _, row in df_cand.iterrows():
            cid = int(row["Complaint ID"])
            if cid in used_ids:
                continue
            used_ids.add(cid)
            examples.append(
                {
                    "complaint_id": cid,
                    "product": str(row["Product"]),
                    "issue": str(row["Issue"]),
                    "company": str(row["Company"]),
                    "outcome": "Monetary relief" if row["y"] == 1 else "Explanation",
                    "y": int(row["y"]),
                    "p_tab": round(float(row["p_tab"]), 3),
                    "p_noul": round(float(row["p_noul"]), 3),
                    "p_choice": round(float(row["p_choice"]), 3),
                    "p_prior": round(float(row["p_prior"]), 3),
                    "p_tab_d_logit": round(float(row["p_tab_d_logit"]), 3),
                    "p_tab_dec_combined": round(float(row["p_tab_dec_combined"]), 3),
                    "bucket": bucket,
                    "excerpt": sanitize_excerpt(str(row["Consumer Complaint"]), max_chars=165),
                }
            )
            count += 1
            if count >= limit:
                break

    # 2 Explanation rows where Decision model was confident (>0.65) and fused tabular model pulled down cleanly
    pick_examples(
        te_diag[(te_diag["y"] == 0) & (te_diag["p_noul"] >= 0.65)].sort_values(
            by=["p_tab_dec_combined", "p_noul"], ascending=[True, False]
        ),
        "Decision raw overconfident on Explanation; tabular fusion corrected",
        2,
    )
    # 2 Monetary relief rows where Tabular missed (<0.25) and Decision features lifted prediction
    pick_examples(
        te_diag[(te_diag["y"] == 1) & (te_diag["p_tab"] <= 0.25)].sort_values(
            by="p_tab_dec_combined", ascending=False
        ),
        "Tabular missed; continuous decision features lifted",
        2,
    )
    # 2 Rows with large framing gap |p_choice - p_noul|
    te_diag["framing_gap"] = np.abs(te_diag["p_choice"] - te_diag["p_noul"])
    pick_examples(
        te_diag.sort_values(by="framing_gap", ascending=False),
        "Large framing shift between noul and choice prompts",
        2,
    )

    # --- Plot 1: calibration_and_framing.png ---
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.0, label="Perfect calibration")
    m_map = {m["model"]: m for m in metrics_list}
    rel_specs = [
        (f"Decision Raw choice (ECE {m_map['Decision Zero-Shot (choice raw)']['ece']:.3f})", p_choice[TRAIN_SIZE:], "#dc2626", "^"),
        (f"Decision Raw noul (ECE {m_map['Decision Zero-Shot (noul raw)']['ece']:.3f})", p_noul[TRAIN_SIZE:], "#ea580c", "o"),
        (f"Prior-Prompted noul (ECE {m_map['Decision Zero-Shot (prior-prompted)']['ece']:.3f})", p_prior[TRAIN_SIZE:], "#d97706", "s"),
        (f"Platt-Recalibrated (ECE {m_map['Decision Zero-Shot (Platt recalibrated)']['ece']:.3f})", p_dec_platt, "#0284c7", "P"),
        (f"Tabular + Decision Logits (ECE {m_map['Tabular + Decision Log-Odds (logit(p))']['ece']:.3f})", p_tab_d_logit, "#0f766e", "D"),
    ]
    for lbl, probs, col, marker in rel_specs:
        fp, mp = calibration_curve(y_te, probs, n_bins=8, strategy="quantile")
        ax1.plot(mp, fp, marker=marker, markersize=5, linewidth=1.7, color=col, label=lbl)

    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 0.85)
    ax1.set_xlabel("Mean predicted probability", color="#334155", fontsize=9.5)
    ax1.set_ylabel("Observed monetary relief rate", color="#334155", fontsize=9.5)
    ax1.set_title("Reliability Curves: Raw Decision vs. Recalibrated (N=500)", color="#0f172a", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.2, label="Identical probability (y = x)")
    pos_mask = y_te == 1
    ax2.scatter(p_noul[TRAIN_SIZE:][~pos_mask], p_choice[TRAIN_SIZE:][~pos_mask], alpha=0.45, s=22, color="#64748b", label="Explanation (y=0)")
    ax2.scatter(p_noul[TRAIN_SIZE:][pos_mask], p_choice[TRAIN_SIZE:][pos_mask], alpha=0.60, s=24, color="#0f766e", label="Monetary relief (y=1)")
    shift_val = framing_stats["test_500"]["mean_signed_shift_choice_minus_noul"]
    corr_val = framing_stats["test_500"]["corr_noul_choice"]
    ax2.text(
        0.04,
        0.92,
        f"Mean shift (choice - noul): {shift_val:+.3f}\nr = {corr_val:.3f}",
        transform=ax2.transAxes,
        fontsize=8.3,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("P(Monetary Relief) under `noul` question", color="#334155", fontsize=9.5)
    ax2.set_ylabel("P(Monetary Relief) under 2-way `choice` question", color="#334155", fontsize=9.5)
    ax2.set_title("Framing Non-Invariance on Identical Complaints", color="#0f172a", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "calibration_and_framing.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # --- Plot 2: model_comparison_part2.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ladder_models = [
        "Decision Zero-Shot (choice raw)",
        "Decision Zero-Shot (noul raw)",
        "Tabular Only (LogReg)",
        "Decision Zero-Shot (Platt recalibrated)",
        "Tabular + Decision Hard (0/1)",
        "Tabular + Decision Log-Odds (logit(p))",
        "Tabular + Gen Struct (10)",
        "Tabular + Decision Struct (Log-Odds)",
        "Tabular + Decision Direct + Struct",
        "Tabular + Decision All + TF-IDF",
    ]
    ordered = [m_map[n] for n in ladder_models]
    y_idx = np.arange(len(ordered))
    bar_h = 0.36
    short_lbls = [
        m["model"]
        .replace("recalibrated", "recal.")
        .replace("Log-Odds (logit(p))", "Log-Odds")
        .replace("Decision Zero-Shot", "Decision ZS")
        .replace("Decision Struct", "Dec Struct")
        .replace("Decision Direct", "Dec Direct")
        .replace("Decision All", "Dec All")
        .replace("Decision Hard", "Dec Hard")
        for m in ordered
    ]

    b1 = ax1.barh(y_idx + bar_h / 2, [m["roc_auc"] for m in ordered], height=bar_h, color="#0f766e", label="ROC-AUC")
    b2 = ax1.barh(y_idx - bar_h / 2, [m["pr_auc"] for m in ordered], height=bar_h, color="#0284c7", label="PR-AUC")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(short_lbls, fontsize=8.3, color="#0f172a")
    ax1.set_xlim(0.30, 0.88)
    ax1.set_xlabel("Holdout test score (higher is better)", color="#334155", fontsize=9.5)
    ax1.set_title("Discrimination: Decision vs. Tabular Fusion", color="#0f172a", fontsize=10.5, fontweight="bold", loc="left", pad=24)
    ax1.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=2, fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.4, color="#1e293b")

    b3 = ax2.barh(y_idx + bar_h / 2, [m["brier"] for m in ordered], height=bar_h, color="#d97706", label="Brier Score")
    b4 = ax2.barh(y_idx - bar_h / 2, [m["ece"] for m in ordered], height=bar_h, color="#dc2626", label="ECE (10 bins)")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([""] * len(ordered))
    ax2.set_xlim(0.0, 0.25)
    ax2.set_xlabel("Calibration error (lower is better)", color="#334155", fontsize=9.5)
    ax2.set_title("Calibration Error & ECE Collapse vs. Repair", color="#0f172a", fontsize=10.5, fontweight="bold", loc="left", pad=24)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=2, fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
    for bars in (b3, b4):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.4, color="#1e293b")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "model_comparison_part2.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # --- Plot 3: decision_feature_coefficients.png ---
    plot_rows = list(reversed(coef_rows))
    y_pos = np.arange(len(plot_rows))
    coefs_arr = np.array([r["coef"] for r in plot_rows])
    ses_arr = np.array([r["se"] for r in plot_rows])
    labels_arr = [r["label"] for r in plot_rows]
    colors = ["#0f766e" if c >= 0 else "#b45309" for c in coefs_arr]

    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1", zorder=0)
    ax.errorbar(coefs_arr, y_pos, xerr=ses_arr, fmt="none", ecolor="#475569", elinewidth=1.6, capsize=3, zorder=2)
    ax.scatter(coefs_arr, y_pos, c=colors, s=55, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_arr, color="#0f172a", fontsize=9.5)
    ax.set_xlabel("Standardized log-odds coefficient (± 1 SE) controlling for all 82 tabular features", color="#334155", fontsize=9.5, labelpad=8)
    ax.set_title("Decision-Model Continuous Signals Controlling for Tabular Metadata", color="#0f172a", fontsize=11, fontweight="bold", loc="left", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "decision_feature_coefficients.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    summary = {
        "dataset": {
            "total_rows": int(len(sub)),
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "train_start": tr["dt_received"].min().strftime("%Y-%m-%d"),
            "train_end": tr["dt_received"].max().strftime("%Y-%m-%d"),
            "test_start": te["dt_received"].min().strftime("%Y-%m-%d"),
            "test_end": te["dt_received"].max().strftime("%Y-%m-%d"),
            "train_pos_rate": round(float(y_tr.mean()), 4),
            "test_pos_rate": round(float(y_te.mean()), 4),
            "n_tabular_features": int(X_tr_tab.shape[1]),
            "n_tfidf_features": int(T_tr.shape[1]),
            "selected_C_tab_dec_struct_logit": float(np.atleast_1d(m_tab_ds_logit.C_)[0]),
        },
        "decision_telemetry": {
            "pass1_direct": pass1_telem,
            "pass2_structured_features": pass2_telem,
        },
        "framing_diagnostics": framing_stats,
        "metrics": metrics_list,
        "decision_coefficients": coef_rows,
        "examples": examples,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results_decision.json and 3 Part 2 PNG charts cleanly.", flush=True)


if __name__ == "__main__":
    main()
