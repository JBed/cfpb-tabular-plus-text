"""Live Gemini + Classical Tabular/Text Benchmark on 1,500 CFPB Complaints.

Loads GEMINI_API_KEY from .env, executes/caches two batched live Gemini API passes
across a chronological 1,500-row Credit Card + Bank Account slice (1,000 train / 500 test):
  1. Zero-shot classification verdict + verbalized probability (gemini-3.1-flash-lite, 25/batch)
  2. Structured semantic feature extraction on narrative only (gemini-3.1-flash-lite, 25/batch)

Evaluates 12 tabular, zero-shot, regex, TF-IDF, Dense LSA (64-d), and fused
Gemini models on the identical 1,000 / 500 chronological split, outputting
results_gemini.json and two figures into ./figures/.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from run_experiment import (
    CAT_COLS,
    NUM_COLS,
    PRODUCTS,
    ensure_data,
    extract_structured_text_features,
    sanitize_excerpt,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results_gemini.json"

GEN_MODEL = "gemini-3.1-flash-lite"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

SAMPLE_SIZE = 1500
TRAIN_SIZE = 1000
CHAR_CAP = 2000
BATCH_SIZE_GEN = 25
MAX_WORKERS = 2
MIN_INTERVAL = 4.6

ZEROSHOT_CACHE = DATA_DIR / "gemini_zeroshot_1500.jsonl"
ZEROSHOT_TELEM = DATA_DIR / "gemini_zeroshot_1500_telemetry.json"
FEATURES_CACHE = DATA_DIR / "gemini_features_1500.jsonl"
FEATURES_TELEM = DATA_DIR / "gemini_features_1500_telemetry.json"

GEMINI_FEATURE_NAMES = [
    "disputes_specific_fee_or_interest",
    "cites_specific_dollar_loss",
    "requests_refund_or_waiver",
    "alleges_institution_error",
    "alleges_unauthorized_or_fraud",
    "describes_prior_failed_contact",
    "cites_supporting_evidence",
    "mentions_legal_or_regulatory_action",
    "admits_own_mistake_or_policy_terms",
    "escalation_severity",
]

GEMINI_FEATURE_LABELS = {
    "disputes_specific_fee_or_interest": "Disputes specific fee / interest",
    "cites_specific_dollar_loss": "Cites specific dollar loss",
    "requests_refund_or_waiver": "Requests refund / fee waiver",
    "alleges_institution_error": "Alleges institution error",
    "alleges_unauthorized_or_fraud": "Alleges unauthorized / fraud",
    "describes_prior_failed_contact": "Describes prior failed contact",
    "cites_supporting_evidence": "Cites supporting evidence",
    "mentions_legal_or_regulatory_action": "Mentions legal / regulatory action",
    "admits_own_mistake_or_policy_terms": "Admits own mistake / policy terms",
    "escalation_severity": "Escalation severity (1-5)",
}

ZEROSHOT_BATCH_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "complaint_id": {"type": "INTEGER"},
            "reasoning": {
                "type": "STRING",
                "description": "One concise sentence (<=25 words) explaining the main reason for the prediction.",
            },
            "verdict": {
                "type": "STRING",
                "enum": ["Monetary Relief", "Explanation"],
            },
            "estimated_probability": {
                "type": "INTEGER",
                "description": "Estimated percentage probability (0 to 100) that the bank closed with Monetary Relief.",
            },
        },
        "required": ["complaint_id", "reasoning", "verdict", "estimated_probability"],
    },
}

FEATURES_BATCH_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "complaint_id": {"type": "INTEGER"},
            "disputes_specific_fee_or_interest": {
                "type": "BOOLEAN",
                "description": "True if the consumer disputes a specific late fee, overdraft fee, NSF fee, annual fee, or interest charge.",
            },
            "cites_specific_dollar_loss": {
                "type": "BOOLEAN",
                "description": "True ONLY if the consumer cites a specific disputed dollar fee, overcharge, or financial loss amount (NOT merely a credit limit or total card balance).",
            },
            "requests_refund_or_waiver": {
                "type": "BOOLEAN",
                "description": "True if the consumer explicitly asks for a refund, fee waiver, reimbursement, or account credit.",
            },
            "alleges_institution_error": {
                "type": "BOOLEAN",
                "description": "True if the consumer alleges a concrete bank processing mistake, misapplied payment, broken promise, or duplicate charge.",
            },
            "alleges_unauthorized_or_fraud": {
                "type": "BOOLEAN",
                "description": "True if the consumer alleges unauthorized transactions, identity theft, scam, or fraud.",
            },
            "describes_prior_failed_contact": {
                "type": "BOOLEAN",
                "description": "True if the consumer describes contacting customer service previously without resolving the issue.",
            },
            "cites_supporting_evidence": {
                "type": "BOOLEAN",
                "description": "True if the consumer references receipts, statements, confirmation numbers, letters, emails, or attached documentation.",
            },
            "mentions_legal_or_regulatory_action": {
                "type": "BOOLEAN",
                "description": "True if the consumer mentions an attorney, lawsuit, legal action, CFPB, OCC, FTC, or state attorney general.",
            },
            "admits_own_mistake_or_policy_terms": {
                "type": "BOOLEAN",
                "description": "True if the consumer acknowledges missing a payment/deadline or previously agreeing to the disputed fee or contract terms.",
            },
            "escalation_severity": {
                "type": "INTEGER",
                "description": "Integer 1 to 5: 1 = calm routine billing question, 3 = repeated failed customer service escalation, 5 = severe ongoing financial harm or legal threat.",
            },
        },
        "required": ["complaint_id"] + GEMINI_FEATURE_NAMES,
    },
}


class RatePacer:
    """Thread-safe minimum-interval request pacer."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_slot(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.min_interval
                    return
                wait_for = self._next_allowed - now
            time.sleep(min(wait_for, 1.0))

    def backoff(self, delay_seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + delay_seconds
            if target > self._next_allowed:
                self._next_allowed = target


def truncate_narrative(text: str, cap: int = CHAR_CAP) -> tuple[str, bool]:
    clean = str(text).strip()
    if len(clean) <= cap:
        return clean, False
    return clean[:cap] + " ...[truncated]", True


def load_jsonl_cache(path: Path) -> dict[int, dict[str, Any]]:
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
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return records


def load_telemetry(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0, "api_calls": 0, "wall_seconds": 0.0}


def save_telemetry(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def validate_zeroshot_item(raw: dict[str, Any]) -> dict[str, Any]:
    verdict = str(raw["verdict"]).strip()
    if verdict not in ("Monetary Relief", "Explanation"):
        raise ValueError(f"Unexpected verdict: {verdict}")
    prob = int(round(float(raw["estimated_probability"])))
    prob = max(0, min(100, prob))
    reasoning = re.sub(r"\s+", " ", str(raw["reasoning"])).strip()
    if not reasoning:
        raise ValueError("Empty reasoning")
    return {
        "verdict": verdict,
        "estimated_probability": prob,
        "reasoning": reasoning,
    }


def validate_features_item(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in GEMINI_FEATURE_NAMES:
        if k not in raw:
            raise ValueError(f"Missing field {k}")
        if k == "escalation_severity":
            sev = int(round(float(raw[k])))
            out[k] = max(1, min(5, sev))
        else:
            val = raw[k]
            if not isinstance(val, bool):
                raise ValueError(f"Field {k} expected bool, got {type(val)}")
            out[k] = bool(val)
    return out


def build_zeroshot_batch_prompt(rows: list[pd.Series]) -> str:
    blocks = []
    for row in rows:
        nar, _ = truncate_narrative(str(row["Consumer Complaint"]))
        blocks.append(
            f"=== COMPLAINT_ID: {int(row['Complaint ID'])} ===\n"
            f"Product: {row['Product']} | Sub-product: {row['Sub-product']}\n"
            f"Issue: {row['Issue']} | Sub-issue: {row['Sub-issue']}\n"
            f"Company: {row['Company']} | State: {row['State']} | Submitted via: {row['Submitted via']}\n"
            f"Timely response?: {row['Timely response?']} | Response delay (days): {int(row['response_delay_days'])}\n"
            f"Narrative: {nar}"
        )
    return (
        f"You are predicting how financial institutions resolved {len(rows)} CFPB consumer complaints: "
        "either 'Monetary Relief' (refund, fee waiver, or account credit issued) or "
        "'Explanation' (written response without direct payout).\n"
        "For EACH complaint below, return one object in the JSON array with its exact complaint_id, "
        "a concise one-sentence reasoning (<=25 words), your verdict, and estimated_probability (0-100).\n\n"
        + "\n\n".join(blocks)
    )


def build_features_batch_prompt(rows: list[pd.Series]) -> str:
    blocks = []
    for row in rows:
        nar, _ = truncate_narrative(str(row["Consumer Complaint"]))
        blocks.append(f"=== COMPLAINT_ID: {int(row['Complaint ID'])} ===\n{nar}")
    return (
        f"Extract structured attributes for EACH of the {len(rows)} redacted consumer complaints below, "
        "based strictly on what the customer writes in the narrative. Return a JSON array with one object per complaint_id.\n\n"
        + "\n\n".join(blocks)
    )


def parse_retry_delay(text: str, default: float) -> float:
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        return min(60.0, float(m.group(1)) + 1.5)
    return default


def call_gemini_batch(
    api_key: str,
    pacer: RatePacer,
    rows: list[pd.Series],
    prompt_fn,
    schema: dict[str, Any],
    item_validator,
    max_retries: int = 8,
) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    url = f"{BASE_URL}/{GEN_MODEL}:generateContent"
    prompt = prompt_fn(rows)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "thinkingConfig": {"thinkingBudget": 0},
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    headers = {"Content-Type": "application/json", "X-goog-api-key": api_key}
    expected_ids = {int(r["Complaint ID"]) for r in rows}

    last_err: Exception | None = None
    for attempt in range(max_retries):
        pacer.wait_slot()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                txt = resp.text[:300]
                if "PerDay" in txt or "per day" in txt.lower():
                    raise RuntimeError(f"Daily quota exhausted: {txt}")
                delay = parse_retry_delay(txt, min(45.0, 8.0 * (1.5 ** attempt)))
                pacer.backoff(delay)
                raise RuntimeError(f"HTTP {resp.status_code}: {txt}")
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            arr = json.loads(text)
            if not isinstance(arr, list):
                raise ValueError(f"Expected JSON array, got {type(arr)}")

            valid_items: dict[int, dict[str, Any]] = {}
            for raw_item in arr:
                try:
                    cid = int(raw_item["complaint_id"])
                    if cid not in expected_ids:
                        continue
                    valid_items[cid] = item_validator(raw_item)
                except Exception:
                    continue

            usage = data.get("usageMetadata", {})
            tokens = {
                "prompt": int(usage.get("promptTokenCount", 0)),
                "candidates": int(usage.get("candidatesTokenCount", 0)),
                "total": int(usage.get("totalTokenCount", 0)),
            }
            if not valid_items and len(rows) > 0:
                raise ValueError("No valid items parsed from array response")
            return valid_items, tokens
        except Exception as exc:
            if "Daily quota exhausted" in str(exc):
                raise
            last_err = exc
            time.sleep(min(25.0, 2.0 * (attempt + 1) + random.uniform(0.2, 1.0)))
    raise RuntimeError(f"Batch call failed after {max_retries} retries: {last_err}")


def run_batched_pass(
    df: pd.DataFrame,
    cache_path: Path,
    telem_path: Path,
    api_key: str,
    pacer: RatePacer,
    prompt_fn,
    schema: dict[str, Any],
    item_validator,
    label: str,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    cached = load_jsonl_cache(cache_path)
    telem = load_telemetry(telem_path)
    all_rows_by_id = {int(r["Complaint ID"]): r for _, r in df.iterrows()}
    ordered_ids = [int(r["Complaint ID"]) for _, r in df.iterrows()]

    missing_ids = [cid for cid in ordered_ids if cid not in cached]
    print(f"[{label}] Cached: {len(cached)}/{len(ordered_ids)}, remaining: {len(missing_ids)}", flush=True)
    if not missing_ids:
        return cached, telem

    if not api_key:
        raise RuntimeError(f"GEMINI_API_KEY missing and {len(missing_ids)} rows uncached for {label}")

    write_lock = threading.Lock()
    t0 = time.perf_counter()

    def execute_round(target_ids: list[int], batch_size: int) -> None:
        batches = [
            [all_rows_by_id[cid] for cid in target_ids[i : i + batch_size]]
            for i in range(0, len(target_ids), batch_size)
        ]
        done_batches = 0
        with cache_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = [
                    pool.submit(
                        call_gemini_batch,
                        api_key,
                        pacer,
                        batch,
                        prompt_fn,
                        schema,
                        item_validator,
                    )
                    for batch in batches
                ]
                for fut in as_completed(futures):
                    valid_items, tokens = fut.result()
                    with write_lock:
                        telem["prompt_tokens"] += tokens["prompt"]
                        telem["output_tokens"] += tokens["candidates"]
                        telem["total_tokens"] += tokens["total"]
                        telem["api_calls"] += 1
                        for cid, parsed in valid_items.items():
                            if cid not in cached:
                                rec = {"complaint_id": cid, "parsed": parsed}
                                fout.write(json.dumps(rec) + "\n")
                                cached[cid] = rec
                        fout.flush()
                        done_batches += 1
                        if done_batches % 5 == 0 or done_batches == len(batches):
                            save_telemetry(telem_path, telem)
                            elapsed = time.perf_counter() - t0
                            print(
                                f"[{label}] round(bs={batch_size}) {done_batches}/{len(batches)} batches | "
                                f"{len(cached)}/{len(ordered_ids)} rows | {elapsed:.1f}s",
                                flush=True,
                            )

    for bs in (BATCH_SIZE_GEN, 5, 1):
        rem = [cid for cid in ordered_ids if cid not in cached]
        if not rem:
            break
        execute_round(rem, bs)

    telem["wall_seconds"] = round(float(telem.get("wall_seconds", 0.0)) + (time.perf_counter() - t0), 2)
    save_telemetry(telem_path, telem)
    return cached, telem


def compute_metrics_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    y_prob_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, y_prob_clipped))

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
    }


def compute_wald_ses_cv(
    X_sparse: csr_matrix,
    model: LogisticRegressionCV,
) -> np.ndarray:
    c_val = float(np.atleast_1d(model.C_)[0])
    probs = model.predict_proba(X_sparse)[:, 1]
    weights = probs * (1.0 - probs)
    X_dense = X_sparse.toarray()
    n_samples, n_features = X_dense.shape
    X_aug = np.column_stack([np.ones(n_samples, dtype=np.float64), X_dense])
    H = X_aug.T @ (weights[:, None] * X_aug)
    penalty = np.full(n_features + 1, 1.0 / c_val, dtype=np.float64)
    penalty[0] = 0.0
    H += np.diag(penalty)
    cov = np.linalg.inv(H)
    return np.sqrt(np.diag(cov)[1:])


def fit_cv_lr(X_tr, y_tr, X_te) -> tuple[LogisticRegressionCV, np.ndarray, float]:
    t0 = time.perf_counter()
    model = LogisticRegressionCV(
        Cs=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
        cv=5,
        scoring="neg_log_loss",
        max_iter=1500,
        l1_ratios=(0,),
        use_legacy_attributes=False,
    )
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)[:, 1]
    return model, probs, time.perf_counter() - t0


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
    n_truncated = int((sub["Consumer Complaint"].str.strip().str.len() > CHAR_CAP).sum())

    pacer = RatePacer(MIN_INTERVAL)

    # Pass 1: Zero-Shot Verdict + Probability (25/batch)
    zs_cache, zs_telem = run_batched_pass(
        df=sub,
        cache_path=ZEROSHOT_CACHE,
        telem_path=ZEROSHOT_TELEM,
        api_key=api_key,
        pacer=pacer,
        prompt_fn=build_zeroshot_batch_prompt,
        schema=ZEROSHOT_BATCH_SCHEMA,
        item_validator=validate_zeroshot_item,
        label="Pass 1 Zero-Shot",
    )

    # Pass 2: Structured Semantic Features (Narrative Only, 25/batch)
    fe_cache, fe_telem = run_batched_pass(
        df=sub,
        cache_path=FEATURES_CACHE,
        telem_path=FEATURES_TELEM,
        api_key=api_key,
        pacer=pacer,
        prompt_fn=build_features_batch_prompt,
        schema=FEATURES_BATCH_SCHEMA,
        item_validator=validate_features_item,
        label="Pass 2 Features",
    )

    cids = sub["Complaint ID"].astype(int).tolist()
    assert len(zs_cache) >= len(cids) and all(cid in zs_cache for cid in cids), "Incomplete Pass 1"
    assert len(fe_cache) >= len(cids) and all(cid in fe_cache for cid in cids), "Incomplete Pass 2"

    # Validate every cached item strictly
    for cid in cids:
        validate_zeroshot_item(zs_cache[cid]["parsed"])
        validate_features_item(fe_cache[cid]["parsed"])

    # Chronological 1,000 train / 500 test split
    tr = sub.iloc[:TRAIN_SIZE].copy()
    te = sub.iloc[TRAIN_SIZE:].copy()
    for col in CAT_COLS:
        tr[col] = tr[col].fillna("MISSING").astype(str)
        te[col] = te[col].fillna("MISSING").astype(str)

    y_tr = tr["y"].to_numpy()
    y_te = te["y"].to_numpy()

    # Tabular features
    pre_tab = ColumnTransformer(
        [
            ("cat", OneHotEncoder(min_frequency=10, handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    X_tr_tab = csr_matrix(pre_tab.fit_transform(tr))
    X_te_tab = csr_matrix(pre_tab.transform(te))

    # Zero-shot arrays
    zs_verdict_bin = np.array(
        [1.0 if zs_cache[cid]["parsed"]["verdict"] == "Monetary Relief" else 0.0 for cid in cids],
        dtype=np.float64,
    )
    zs_raw_prob = np.array(
        [float(zs_cache[cid]["parsed"]["estimated_probability"]) / 100.0 for cid in cids],
        dtype=np.float64,
    )
    zs_3col = np.column_stack([zs_verdict_bin, zs_raw_prob, zs_verdict_bin * zs_raw_prob])
    zs_scaler = StandardScaler()
    Z_tr_scaled = csr_matrix(zs_scaler.fit_transform(zs_3col[:TRAIN_SIZE]))
    Z_te_scaled = csr_matrix(zs_scaler.transform(zs_3col[TRAIN_SIZE:]))

    # Gemini structured 10 features
    gem_feat_rows = [
        [float(fe_cache[cid]["parsed"][k]) for k in GEMINI_FEATURE_NAMES] for cid in cids
    ]
    df_gem = pd.DataFrame(gem_feat_rows, columns=GEMINI_FEATURE_NAMES)
    gem_scaler = StandardScaler()
    G_tr = csr_matrix(gem_scaler.fit_transform(df_gem.iloc[:TRAIN_SIZE].to_numpy()))
    G_te = csr_matrix(gem_scaler.transform(df_gem.iloc[TRAIN_SIZE:].to_numpy()))

    # Regex structured 10 features
    df_regex_tr = extract_structured_text_features(tr["Consumer Complaint"])
    df_regex_te = extract_structured_text_features(te["Consumer Complaint"])
    regex_scaler = StandardScaler()
    R_tr = csr_matrix(regex_scaler.fit_transform(df_regex_tr.to_numpy()))
    R_te = csr_matrix(regex_scaler.transform(df_regex_te.to_numpy()))

    # TF-IDF features (8k)
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        min_df=3,
        sublinear_tf=True,
    )
    T_tr = tfidf.fit_transform(tr["Consumer Complaint"])
    T_te = tfidf.transform(te["Consumer Complaint"])

    # Dense LSA (64-d) strictly fit on training TF-IDF
    svd = TruncatedSVD(n_components=64, random_state=42)
    lsa_scaler = StandardScaler()
    L_tr = csr_matrix(lsa_scaler.fit_transform(svd.fit_transform(T_tr)))
    L_te = csr_matrix(lsa_scaler.transform(svd.transform(T_te)))

    # Fit all 12 models
    m_tab_lr, p_tab_lr, _ = fit_cv_lr(X_tr_tab, y_tr, X_te_tab)

    pre_hgb = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    min_frequency=10,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    X_tr_hgb = pre_hgb.fit_transform(tr)
    X_te_hgb = pre_hgb.transform(te)
    m_tab_hgb = HistGradientBoostingClassifier(
        categorical_features=list(range(len(CAT_COLS))),
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=25,
        min_samples_leaf=20,
        random_state=42,
    )
    m_tab_hgb.fit(X_tr_hgb, y_tr)
    p_tab_hgb = m_tab_hgb.predict_proba(X_te_hgb)[:, 1]

    p_zs_hard = zs_verdict_bin[TRAIN_SIZE:]
    p_zs_raw = zs_raw_prob[TRAIN_SIZE:]
    _, p_zs_cal, _ = fit_cv_lr(zs_3col[:TRAIN_SIZE], y_tr, zs_3col[TRAIN_SIZE:])

    _, p_gem_only, _ = fit_cv_lr(G_tr, y_tr, G_te)
    _, p_tab_regex, _ = fit_cv_lr(
        hstack([X_tr_tab, R_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, R_te], format="csr"),
    )
    _, p_tab_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, T_te], format="csr"),
    )

    X_tr_tab_gem = hstack([X_tr_tab, G_tr], format="csr")
    X_te_tab_gem = hstack([X_te_tab, G_te], format="csr")
    m_tab_gem, p_tab_gem, _ = fit_cv_lr(X_tr_tab_gem, y_tr, X_te_tab_gem)

    _, p_tab_lsa, _ = fit_cv_lr(
        hstack([X_tr_tab, L_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, L_te], format="csr"),
    )
    _, p_tab_gem_zs, _ = fit_cv_lr(
        hstack([X_tr_tab, G_tr, Z_tr_scaled], format="csr"),
        y_tr,
        hstack([X_te_tab, G_te, Z_te_scaled], format="csr"),
    )
    _, p_tab_gem_tfidf, _ = fit_cv_lr(
        hstack([X_tr_tab, G_tr, T_tr], format="csr"),
        y_tr,
        hstack([X_te_tab, G_te, T_te], format="csr"),
    )

    model_specs = [
        ("Tabular Only (LogReg)", p_tab_lr, "Classical"),
        ("Tabular Only (HistGradientBoosting)", p_tab_hgb, "Classical"),
        ("Zero-Shot Gemini (Hard Verdict)", p_zs_hard, "Zero-Shot LLM"),
        ("Zero-Shot Gemini (Raw Prob)", p_zs_raw, "Zero-Shot LLM"),
        ("Zero-Shot Gemini (Calibrated)", p_zs_cal, "Zero-Shot LLM"),
        ("Gemini Structured Only (10)", p_gem_only, "LLM Features"),
        ("Tabular + Regex Structured (10)", p_tab_regex, "Classical"),
        ("Tabular + TF-IDF (8k)", p_tab_tfidf, "Classical"),
        ("Tabular + Gemini Structured (10)", p_tab_gem, "Tabular + LLM"),
        ("Tabular + Dense LSA (64-d)", p_tab_lsa, "Classical"),
        ("Tabular + Gemini Struct + Zero-Shot", p_tab_gem_zs, "Tabular + LLM"),
        ("Tabular + Gemini Struct + TF-IDF", p_tab_gem_tfidf, "Tabular + All"),
    ]

    metrics_list = []
    for name, probs, family in model_specs:
        m = compute_metrics_with_ci(y_te, probs)
        m["model"] = name
        m["family"] = family
        metrics_list.append(m)

    # Exact Wald SEs for the 10 Gemini structured features controlling for tabular metadata
    ses = compute_wald_ses_cv(X_tr_tab_gem, m_tab_gem)
    n_tab_cols = X_tr_tab.shape[1]
    gem_coefs = m_tab_gem.coef_[0][n_tab_cols:]
    gem_ses = ses[n_tab_cols:]

    coef_rows = []
    df_gem_tr = df_gem.iloc[:TRAIN_SIZE]
    for idx, fname in enumerate(GEMINI_FEATURE_NAMES):
        c_val = float(gem_coefs[idx])
        se_val = float(gem_ses[idx])
        prev = float(df_gem_tr[fname].mean())
        coef_rows.append(
            {
                "feature": fname,
                "label": GEMINI_FEATURE_LABELS[fname],
                "coef": round(c_val, 4),
                "se": round(se_val, 4),
                "z_stat": round(float(c_val / se_val), 2),
                "train_prevalence_or_mean": round(prev, 4),
            }
        )
    coef_rows.sort(key=lambda r: abs(r["coef"]), reverse=True)

    # Zero-shot diagnostics (including the verbalized-probability semantics flip)
    exp_total_all = int((zs_verdict_bin == 0.0).sum())
    exp_over_50_all = int(((zs_verdict_bin == 0.0) & (zs_raw_prob > 0.50)).sum())
    zs_diag = {
        "train_base_rate": round(float(y_tr.mean()), 4),
        "test_base_rate": round(float(y_te.mean()), 4),
        "zeroshot_hard_positive_count_all": int(zs_verdict_bin.sum()),
        "zeroshot_hard_positive_rate_all": round(float(zs_verdict_bin.mean()), 4),
        "zeroshot_hard_positive_rate_test": round(float(p_zs_hard.mean()), 4),
        "zeroshot_raw_mean_prob_test": round(float(np.mean(p_zs_raw)), 4),
        "zeroshot_hard_accuracy_test": round(float(np.mean((p_zs_hard >= 0.5) == y_te)), 4),
        "explanation_total_all": exp_total_all,
        "explanation_with_prob_over_50_all": exp_over_50_all,
        "explanation_with_prob_over_50_rate_all": round(exp_over_50_all / max(1, exp_total_all), 4),
        "selected_C_tab_gemini": float(np.atleast_1d(m_tab_gem.C_)[0]),
    }

    # Disagreement / Error analysis examples on the 500-row test set
    te_diag = te.copy().reset_index(drop=True)
    te_cids = te_diag["Complaint ID"].astype(int).tolist()
    te_diag["p_tab"] = p_tab_lr
    te_diag["p_zs_raw"] = p_zs_raw
    te_diag["p_tab_gem"] = p_tab_gem
    te_diag["p_tab_gem_tfidf"] = p_tab_gem_tfidf
    te_diag["zs_reasoning"] = [zs_cache[cid]["parsed"]["reasoning"] for cid in te_cids]
    te_diag["zs_verdict"] = [zs_cache[cid]["parsed"]["verdict"] for cid in te_cids]

    examples = []
    used_ids: set[int] = set()

    def pick_from(df_cand: pd.DataFrame, bucket: str, limit: int):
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
                    "p_zs_raw": round(float(row["p_zs_raw"]), 3),
                    "p_tab_gem": round(float(row["p_tab_gem"]), 3),
                    "p_tab_gem_tfidf": round(float(row["p_tab_gem_tfidf"]), 3),
                    "zs_verdict": str(row["zs_verdict"]),
                    "zs_reasoning": str(row["zs_reasoning"]),
                    "bucket": bucket,
                    "excerpt": sanitize_excerpt(str(row["Consumer Complaint"]), max_chars=170),
                }
            )
            count += 1
            if count >= limit:
                break

    fp_zs = te_diag[
        (te_diag["y"] == 0)
        & (te_diag["zs_verdict"] == "Monetary Relief")
        & (te_diag["p_zs_raw"] >= 0.70)
    ].sort_values(by=["p_tab_gem", "p_zs_raw"], ascending=[True, False])
    pick_from(fp_zs, "Zero-Shot predicted relief; Tabular + Gemini tempered", 2)

    fn_tab = te_diag[
        (te_diag["y"] == 1) & (te_diag["p_tab"] <= 0.25)
    ].sort_values(by="p_tab_gem", ascending=False)
    pick_from(fn_tab, "Tabular missed; Gemini semantic flags rescued", 2)

    fn_zs = te_diag[
        (te_diag["y"] == 1) & (te_diag["zs_verdict"] == "Explanation")
    ].sort_values(by="p_tab_gem", ascending=False)
    pick_from(fn_zs, "Zero-Shot predicted Explanation; joint model caught relief", 2)

    # --- Plot 1: coefficients.png ---
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
        }
    )
    plot_rows = list(reversed(coef_rows))
    y_pos = np.arange(len(plot_rows))
    coefs_arr = np.array([r["coef"] for r in plot_rows])
    ses_arr = np.array([r["se"] for r in plot_rows])
    labels_arr = [r["label"] for r in plot_rows]
    colors = ["#0f766e" if c >= 0 else "#b45309" for c in coefs_arr]

    fig, ax = plt.subplots(figsize=(8.4, 4.9), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1", zorder=0)
    ax.errorbar(
        coefs_arr,
        y_pos,
        xerr=ses_arr,
        fmt="none",
        ecolor="#475569",
        elinewidth=1.6,
        capsize=3,
        zorder=2,
    )
    ax.scatter(coefs_arr, y_pos, c=colors, s=55, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_arr, color="#0f172a", fontsize=9.5)
    ax.set_xlabel(
        "Standardized log-odds coefficient (± 1 SE) controlling for all tabular metadata",
        color="#334155",
        fontsize=9.5,
        labelpad=8,
    )
    ax.set_title(
        "Gemini-Extracted Text Signals Controlling for Tabular Metadata",
        color="#0f172a",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "coefficients.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # --- Plot 2: calibration_and_metrics.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.0, label="Perfectly calibrated")
    cal_curves = [
        ("Zero-Shot Gemini (Raw Prob)", p_zs_raw, "#dc2626", "X"),
        ("Tabular Only (LogReg)", p_tab_lr, "#94a3b8", "s"),
        ("Tabular + Gemini Struct (10)", p_tab_gem, "#0284c7", "o"),
        ("Tabular + Gemini Struct + TF-IDF", p_tab_gem_tfidf, "#0f766e", "D"),
    ]
    for lbl, probs, col, marker in cal_curves:
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=8, strategy="quantile")
        ax1.plot(mean_pred, frac_pos, marker=marker, markersize=5, linewidth=1.8, color=col, label=lbl)

    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 0.85)
    ax1.set_xlabel("Mean predicted probability", color="#334155", fontsize=9.5)
    ax1.set_ylabel("Observed monetary relief rate", color="#334155", fontsize=9.5)
    ax1.set_title("Calibration (8 Quantile Bins, N=500)", color="#0f172a", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    bar_models = [
        "Zero-Shot Gemini (Raw Prob)",
        "Tabular Only (LogReg)",
        "Zero-Shot Gemini (Calibrated)",
        "Tabular + TF-IDF (8k)",
        "Tabular + Regex Structured (10)",
        "Tabular + Gemini Structured (10)",
        "Tabular + Dense LSA (64-d)",
        "Tabular + Gemini Struct + TF-IDF",
    ]
    metrics_by_name = {m["model"]: m for m in metrics_list}
    ordered = [metrics_by_name[n] for n in bar_models]
    y_idx = np.arange(len(ordered))
    bar_h = 0.36
    roc_vals = [m["roc_auc"] for m in ordered]
    pr_vals = [m["pr_auc"] for m in ordered]
    short_names = [
        m["model"]
        .replace("Structured", "Struct")
        for m in ordered
    ]

    b1 = ax2.barh(y_idx + bar_h / 2, roc_vals, height=bar_h, color="#0f766e", label="ROC-AUC")
    b2 = ax2.barh(y_idx - bar_h / 2, pr_vals, height=bar_h, color="#0284c7", label="PR-AUC")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(short_names, fontsize=8.3, color="#0f172a")
    ax2.set_xlim(0.25, 0.88)
    ax2.set_xlabel("Holdout test score (higher is better)", color="#334155", fontsize=9.5)
    ax2.set_title("Discrimination Across Tabular, LLM & Classical", color="#0f172a", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.6, color="#1e293b")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "calibration_and_metrics.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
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
            "n_companies_train": int(tr["Company"].nunique()),
            "n_issues_train": int(tr["Issue"].nunique()),
            "char_cap": CHAR_CAP,
            "n_truncated_narratives": n_truncated,
        },
        "gemini_telemetry": {
            "generation_model": GEN_MODEL,
            "batch_size_generation": BATCH_SIZE_GEN,
            "pass1_zeroshot": zs_telem,
            "pass2_structured_features": fe_telem,
            "zeroshot_diagnostics": zs_diag,
        },
        "metrics": metrics_list,
        "gemini_coefficients": coef_rows,
        "examples": examples,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results_gemini.json and updated plots cleanly.", flush=True)


if __name__ == "__main__":
    main()
