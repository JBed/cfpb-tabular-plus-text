# CFPB Tabular + Text Benchmark (Live Gemini vs. Classical NLP)

Reproducible code, model results, and figures for the blog post:
**[Don't Ask an LLM to Classify Your Table: Live Gemini vs. Tabular + Text on CFPB Complaints](https://www.jbed.net/blog/2026-12-08-tabular-plus-text/)**

---

## Headline Results (`1,500` CFPB Complaints, `1,000` Train / `500` Test)

Chronological holdout benchmark predicting whether a Credit Card or Bank Account complaint resolves with `Closed with monetary relief` (`26.40%` positive in test) vs. `Closed with explanation` using `gemini-3.1-flash-lite` (`temperature=0`, `thinkingBudget=0`, `25` rows/batch) and `scikit-learn`:

| Model | ROC-AUC (95% CI) | PR-AUC | Brier Score |
|---|---|---|---|
| **Zero-Shot Gemini (Raw Prob)** | `0.577` (`0.529–0.628`) | `0.293` | `0.327` |
| **Tabular Only (LogReg)** | `0.647` (`0.599–0.703`) | `0.386` | `0.185` |
| **Zero-Shot Gemini (Hard Verdict)** | `0.657` (`0.605–0.704`) | `0.357` | `0.354` |
| **Tabular Only (HistGradientBoosting)** | `0.662` (`0.612–0.717`) | `0.432` | `0.190` |
| **Zero-Shot Gemini (Calibrated)** | `0.671` (`0.616–0.720`) | `0.381` | `0.180` |
| **Tabular + TF-IDF (8k)** | `0.695` (`0.647–0.745`) | `0.438` | `0.178` |
| **Tabular + Regex Structured (10)** | `0.732` (`0.688–0.782`) | `0.496` | `0.170` |
| **Gemini Structured Only (10)** | `0.745` (`0.697–0.794`) | `0.467` | `0.169` |
| **Tabular + Gemini Structured (10)** | `0.753` (`0.707–0.800`) | `0.478` | `0.167` |
| **Tabular + Gemini Struct + Zero-Shot** | `0.754` (`0.707–0.797`) | `0.505` | **`0.165`** |
| **Tabular + Dense LSA (64-d)** | `0.755` (`0.714–0.800`) | **`0.506`** | `0.169` |
| **Tabular + Gemini Struct + TF-IDF** | **`0.758`** (`0.712–0.804`) | `0.496` | **`0.165`** |

![Calibration curves and model comparison](./figures/calibration_and_metrics.png)

![Gemini-extracted text signals controlling for tabular metadata](./figures/coefficients.png)

---

## Repository Contents

- [`run_gemini_experiment.py`](./run_gemini_experiment.py) — End-to-end live `gemini-3.1-flash-lite` + classical benchmark on the chronological `1,500`-row CFPB slice (`1,000` train / `500` test), with incremental JSONL caching, 5-fold CV logistic regression, bootstrap CIs, exact penalized-Hessian Wald SEs, and figure generation.
- [`run_experiment.py`](./run_experiment.py) — Zero-API full-window (`29,826`-row, `22,369` train / `7,457` test) classical benchmark (`Tabular`, `Regex Structured`, `Dense LSA`, `TF-IDF`).
- [`gemini_batch_blueprint.py`](./gemini_batch_blueprint.py) — Drop-in Pydantic `ComplaintSignals` schema and `google-genai` Batch API submission helper (`MODEL = "gemini-3.1-flash-lite"`).
- [`results_gemini.json`](./results_gemini.json) — Complete recorded metrics, API token/timing telemetry, standardized feature coefficients + Wald SEs, and real holdout disagreement examples from the live run.
- [`results.json`](./results.json) — Complete metrics and coefficients from the `29,826`-row zero-API classical benchmark.
- [`figures/`](./figures/) — Output PNG plots (`calibration_and_metrics.png` and `coefficients.png`).

---

## Reproducing Locally

Both experiment scripts automatically download the public-domain [`milesbutler/consumer_complaints`](https://huggingface.co/datasets/milesbutler/consumer_complaints) Parquet shards from Hugging Face into `./data/` (gitignored) on first run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Offline classical benchmark (29,826 rows, zero API calls)
python run_experiment.py

# 2. Live Gemini benchmark (1,500 rows, requires GEMINI_API_KEY)
cp .env.example .env
# add your GEMINI_API_KEY to .env
python run_gemini_experiment.py
```
