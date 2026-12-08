"""Reproducible CFPB Tabular + Text benchmark (zero external API calls).

Downloads the public-domain CFPB Consumer Complaints dataset (two Hugging Face
Parquet shards of milesbutler/consumer_complaints), filters to Credit Card and
Bank Account complaints resolved with either 'Closed with monetary relief' (1)
or 'Closed with explanation' (0), splits 75/25 chronologically, benchmarks six
tabular/text models, computes exact Wald SEs for the structured text features
controlling for all tabular metadata, and exports figures + results.json.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results.json"

PARQUET_URLS = {
    "cfpb.parquet": (
        "https://huggingface.co/datasets/milesbutler/consumer_complaints/"
        "resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    ),
    "cfpb_train.parquet": (
        "https://huggingface.co/datasets/milesbutler/consumer_complaints/"
        "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    ),
}

PRODUCTS = ["Credit card", "Bank account or service"]
CAT_COLS = [
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Company",
    "State",
    "Submitted via",
    "Tags",
    "Timely response?",
]
NUM_COLS = ["response_delay_days"]

STRUCT_PATTERNS: list[tuple[str, str, str]] = [
    (
        "mentions_dollar_amount",
        "Mentions dollar amount",
        r"\{\$|\$\d",
    ),
    (
        "mentions_fee_or_charge",
        "Mentions fee / interest charge",
        r"\b(late fee|overdraft|nsf|annual fee|maintenance fee|finance charge|interest charge|fee[s]?)\b",
    ),
    (
        "mentions_unauthorized_or_fraud",
        "Alleges unauthorized / fraud",
        r"\b(unauthorized|fraud\w*|scam\w*|stolen|identity theft|did not authorize)\b",
    ),
    (
        "mentions_refund_or_credit",
        "Requests refund / waiver / credit",
        r"\b(refund\w*|reimburs\w*|credit back|waive\w*|revers\w*|chargeback)\b",
    ),
    (
        "mentions_bank_error",
        "Alleges bank / billing error",
        r"\b(error|mistake|overcharg\w*|double charg\w*|duplicate charge|misapplied|billing error)\b",
    ),
    (
        "mentions_prior_contact",
        "Describes prior customer-service contact",
        r"\b(called|spoke with|representative|customer service|multiple times|supervisor|escalat\w*)\b",
    ),
    (
        "mentions_documentation",
        "Cites statements / proof / email",
        r"\b(receipt|statement|letter|email|proof|documentation|attached|screenshot)\b",
    ),
    (
        "mentions_account_closure",
        "Mentions account closure / cancel",
        r"\b(closed my account|close the account|closing my account|shut down|cancel\w*)\b",
    ),
    (
        "mentions_legal_or_regulator",
        "Mentions attorney / CFPB / regulator",
        r"\b(attorney|lawyer|lawsuit|legal action|cfpb|ftc|occ|attorney general)\b",
    ),
]


def ensure_data() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for fname, url in PARQUET_URLS.items():
        path = DATA_DIR / fname
        if not path.exists():
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(url, path)
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def extract_structured_text_features(texts: pd.Series) -> pd.DataFrame:
    cols: dict[str, np.ndarray] = {}
    text_list = texts.tolist()
    for key, _label, pattern in STRUCT_PATTERNS:
        rx = re.compile(pattern, re.IGNORECASE)
        cols[key] = np.fromiter(
            (1.0 if rx.search(t) else 0.0 for t in text_list),
            dtype=np.float64,
            count=len(text_list),
        )
    cols["narrative_log_words"] = np.fromiter(
        (np.log1p(len(t.split())) for t in text_list),
        dtype=np.float64,
        count=len(text_list),
    )
    return pd.DataFrame(cols)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def compute_wald_ses(
    X_sparse: csr_matrix,
    model: LogisticRegression,
    c_val: float,
) -> np.ndarray:
    """Return Wald SEs for all feature coefficients using the penalized Hessian."""
    probs = model.predict_proba(X_sparse)[:, 1]
    weights = probs * (1.0 - probs)
    X_dense = X_sparse.toarray()
    n_samples, n_features = X_dense.shape
    X_aug = np.column_stack([np.ones(n_samples, dtype=np.float64), X_dense])
    H = X_aug.T @ (weights[:, None] * X_aug)
    penalty = np.full(n_features + 1, 1.0 / c_val, dtype=np.float64)
    penalty[0] = 0.0  # unpenalized intercept
    H += np.diag(penalty)
    cov = np.linalg.inv(H)
    return np.sqrt(np.diag(cov)[1:])


def sanitize_excerpt(text: str, max_chars: int = 165) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) > max_chars:
        clean = clean[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return clean


def main() -> None:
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

    split_idx = int(len(sub) * 0.75)
    tr = sub.iloc[:split_idx].copy()
    te = sub.iloc[split_idx:].copy()

    for col in CAT_COLS:
        tr[col] = tr[col].fillna("MISSING").astype(str)
        te[col] = te[col].fillna("MISSING").astype(str)

    y_tr = tr["y"].to_numpy()
    y_te = te["y"].to_numpy()

    # Tabular preprocessing (LogReg)
    t0 = time.perf_counter()
    pre_tab = ColumnTransformer(
        [
            ("cat", OneHotEncoder(min_frequency=20, handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    X_tr_tab = csr_matrix(pre_tab.fit_transform(tr))
    X_te_tab = csr_matrix(pre_tab.transform(te))
    tab_fe_time = time.perf_counter() - t0

    # 1. Tabular Only (LogReg)
    t0 = time.perf_counter()
    m_tab_lr = LogisticRegression(C=1.0, max_iter=1000)
    m_tab_lr.fit(X_tr_tab, y_tr)
    p_tab_lr = m_tab_lr.predict_proba(X_te_tab)[:, 1]
    t_tab_lr = tab_fe_time + (time.perf_counter() - t0)

    # 2. Tabular Only (HistGradientBoosting)
    t0 = time.perf_counter()
    pre_hgb = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    min_frequency=20,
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
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        random_state=42,
    )
    m_tab_hgb.fit(X_tr_hgb, y_tr)
    p_tab_hgb = m_tab_hgb.predict_proba(X_te_hgb)[:, 1]
    t_tab_hgb = time.perf_counter() - t0

    # Structured domain text features (10 features)
    t0 = time.perf_counter()
    df_struct_tr = extract_structured_text_features(tr["Consumer Complaint"])
    df_struct_te = extract_structured_text_features(te["Consumer Complaint"])
    struct_names = list(df_struct_tr.columns)
    struct_scaler = StandardScaler()
    S_tr = csr_matrix(struct_scaler.fit_transform(df_struct_tr.to_numpy()))
    S_te = csr_matrix(struct_scaler.transform(df_struct_te.to_numpy()))
    struct_fe_time = time.perf_counter() - t0

    # 3. Text Only (TF-IDF LogReg)
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        min_df=5,
        sublinear_tf=True,
    )
    T_tr = tfidf.fit_transform(tr["Consumer Complaint"])
    T_te = tfidf.transform(te["Consumer Complaint"])
    tfidf_fe_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_txt_tfidf = LogisticRegression(C=1.0, max_iter=1000)
    m_txt_tfidf.fit(T_tr, y_tr)
    p_txt_tfidf = m_txt_tfidf.predict_proba(T_te)[:, 1]
    t_txt_tfidf = tfidf_fe_time + (time.perf_counter() - t0)

    # 4. Tabular + Structured Text (LogReg)
    t0 = time.perf_counter()
    X_tr_tab_struct = hstack([X_tr_tab, S_tr], format="csr")
    X_te_tab_struct = hstack([X_te_tab, S_te], format="csr")
    m_tab_struct = LogisticRegression(C=1.0, max_iter=1000)
    m_tab_struct.fit(X_tr_tab_struct, y_tr)
    p_tab_struct = m_tab_struct.predict_proba(X_te_tab_struct)[:, 1]
    t_tab_struct = tab_fe_time + struct_fe_time + (time.perf_counter() - t0)

    # 5. Tabular + Dense LSA Embeddings (64-d TruncatedSVD over TF-IDF)
    t0 = time.perf_counter()
    svd = TruncatedSVD(n_components=64, random_state=42)
    lsa_scaler = StandardScaler()
    L_tr = csr_matrix(lsa_scaler.fit_transform(svd.fit_transform(T_tr)))
    L_te = csr_matrix(lsa_scaler.transform(svd.transform(T_te)))
    X_tr_tab_lsa = hstack([X_tr_tab, L_tr], format="csr")
    X_te_tab_lsa = hstack([X_te_tab, L_te], format="csr")
    m_tab_lsa = LogisticRegression(C=1.0, max_iter=1000)
    m_tab_lsa.fit(X_tr_tab_lsa, y_tr)
    p_tab_lsa = m_tab_lsa.predict_proba(X_te_tab_lsa)[:, 1]
    t_tab_lsa = tab_fe_time + tfidf_fe_time + (time.perf_counter() - t0)

    # 6. Tabular + TF-IDF (LogReg)
    t0 = time.perf_counter()
    X_tr_tab_tfidf = hstack([X_tr_tab, T_tr], format="csr")
    X_te_tab_tfidf = hstack([X_te_tab, T_te], format="csr")
    m_tab_tfidf = LogisticRegression(C=1.0, max_iter=1000)
    m_tab_tfidf.fit(X_tr_tab_tfidf, y_tr)
    p_tab_tfidf = m_tab_tfidf.predict_proba(X_te_tab_tfidf)[:, 1]
    t_tab_tfidf = tab_fe_time + tfidf_fe_time + (time.perf_counter() - t0)

    models_summary = [
        ("Tabular Only (LogReg)", p_tab_lr, t_tab_lr),
        ("Tabular Only (HistGradientBoosting)", p_tab_hgb, t_tab_hgb),
        ("Text Only (TF-IDF LogReg)", p_txt_tfidf, t_txt_tfidf),
        ("Tabular + Structured Text (10)", p_tab_struct, t_tab_struct),
        ("Tabular + Dense LSA (64-d)", p_tab_lsa, t_tab_lsa),
        ("Tabular + TF-IDF (15k)", p_tab_tfidf, t_tab_tfidf),
    ]

    metrics_list = []
    for name, probs, elapsed in models_summary:
        m = compute_metrics(y_te, probs)
        m["model"] = name
        m["fit_seconds"] = round(elapsed, 2)
        metrics_list.append(m)

    # Exact Wald standard errors for the 10 structured text features controlling for tabular metadata
    ses = compute_wald_ses(X_tr_tab_struct, m_tab_struct, c_val=1.0)
    n_tab_cols = X_tr_tab.shape[1]
    struct_coefs = m_tab_struct.coef_[0][n_tab_cols:]
    struct_ses = ses[n_tab_cols:]

    label_map = {k: lbl for k, lbl, _ in STRUCT_PATTERNS}
    label_map["narrative_log_words"] = "Narrative length (log words)"

    coef_rows = []
    for idx, fname in enumerate(struct_names):
        coef_val = float(struct_coefs[idx])
        se_val = float(struct_ses[idx])
        prev_rate = (
            float(df_struct_tr[fname].mean())
            if fname != "narrative_log_words"
            else None
        )
        coef_rows.append(
            {
                "feature": fname,
                "label": label_map[fname],
                "coef": coef_val,
                "se": se_val,
                "z_stat": float(coef_val / se_val),
                "train_prevalence": prev_rate,
            }
        )
    coef_rows.sort(key=lambda r: abs(r["coef"]), reverse=True)

    # Error / disagreement analysis: select informative real test complaints
    te_diag = te.copy()
    te_diag["p_tab"] = p_tab_lr
    te_diag["p_txt"] = p_txt_tfidf
    te_diag["p_combined"] = p_tab_tfidf
    te_diag["disagreement"] = np.abs(te_diag["p_txt"] - te_diag["p_tab"])

    selected_examples = []
    # 2 positives where Text-Only saw relief cues that Tabular-Only missed
    pos_txt_wins = te_diag[
        (te_diag["y"] == 1) & (te_diag["p_txt"] > 0.50) & (te_diag["p_tab"] < 0.30)
    ].sort_values("disagreement", ascending=False)
    # 2 negatives where Text-Only overpredicted relief but Tabular priors/company/issue said Explanation
    neg_tab_wins = te_diag[
        (te_diag["y"] == 0) & (te_diag["p_txt"] > 0.50) & (te_diag["p_tab"] < 0.25)
    ].sort_values("disagreement", ascending=False)
    # 1 positive where Tabular-Only caught high relief rate despite neutral text
    pos_tab_wins = te_diag[
        (te_diag["y"] == 1) & (te_diag["p_tab"] > 0.45) & (te_diag["p_txt"] < 0.22)
    ].sort_values("disagreement", ascending=False)

    for subset, bucket in [
        (pos_txt_wins.head(2), "Text caught relief signal"),
        (neg_tab_wins.head(2), "Tabular tempered false positive"),
        (pos_tab_wins.head(1), "Tabular prior caught relief"),
    ]:
        for _, row in subset.iterrows():
            selected_examples.append(
                {
                    "complaint_id": int(row["Complaint ID"]),
                    "product": str(row["Product"]),
                    "issue": str(row["Issue"]),
                    "company": str(row["Company"]),
                    "outcome": "Monetary relief" if row["y"] == 1 else "Explanation",
                    "y": int(row["y"]),
                    "p_tab": round(float(row["p_tab"]), 3),
                    "p_txt": round(float(row["p_txt"]), 3),
                    "p_combined": round(float(row["p_combined"]), 3),
                    "bucket": bucket,
                    "excerpt": sanitize_excerpt(str(row["Consumer Complaint"])),
                }
            )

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

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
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
        "Structured Text Features Controlling for Tabular Metadata",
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Left panel: Reliability diagram
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.0, label="Perfectly calibrated")
    cal_curves = [
        ("Tabular Only (LogReg)", p_tab_lr, "#94a3b8", "s"),
        ("Text Only (TF-IDF)", p_txt_tfidf, "#d97706", "^"),
        ("Tabular + Struct (10)", p_tab_struct, "#0284c7", "o"),
        ("Tabular + TF-IDF (15k)", p_tab_tfidf, "#0f766e", "D"),
    ]
    for lbl, probs, col, marker in cal_curves:
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=10, strategy="quantile")
        ax1.plot(mean_pred, frac_pos, marker=marker, markersize=5, linewidth=1.8, color=col, label=lbl)

    ax1.set_xlim(0, 0.85)
    ax1.set_ylim(0, 0.85)
    ax1.set_xlabel("Mean predicted probability", color="#334155", fontsize=9.5)
    ax1.set_ylabel("Observed monetary relief rate", color="#334155", fontsize=9.5)
    ax1.set_title("Calibration (10 Quantile Bins)", color="#0f172a", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Right panel: ROC-AUC & PR-AUC bars
    ordered = list(reversed(metrics_list))
    y_idx = np.arange(len(ordered))
    bar_h = 0.36
    roc_vals = [m["roc_auc"] for m in ordered]
    pr_vals = [m["pr_auc"] for m in ordered]
    short_names = [m["model"] for m in ordered]

    b1 = ax2.barh(y_idx + bar_h / 2, roc_vals, height=bar_h, color="#0f766e", label="ROC-AUC")
    b2 = ax2.barh(y_idx - bar_h / 2, pr_vals, height=bar_h, color="#0284c7", label="PR-AUC")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(short_names, fontsize=8.5, color="#0f172a")
    ax2.set_xlim(0.35, 0.90)
    ax2.set_xlabel("Test-set score (higher is better)", color="#334155", fontsize=9.5)
    ax2.set_title("Discrimination Lift Across Representations", color="#0f172a", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.8, color="#1e293b")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "calibration_and_metrics.png", dpi=200)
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
        },
        "metrics": metrics_list,
        "structured_coefficients": coef_rows,
        "examples": selected_examples,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
