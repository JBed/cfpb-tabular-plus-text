# CFPB Tabular + Text Benchmark (Part 1 & Part 2)

Reproducible code, model results, and figures for the two-part empirical CFPB series:

- **Part 1:** [Don't Ask an LLM to Classify Your Table: Live Gemini vs. Tabular + Text on CFPB Complaints](https://www.jbed.net/blog/2026-12-08-tabular-plus-text/)
- **Part 2:** [Decision Models, Log-Odds Features, and the Myth of "Calibrated" LLM Probabilities](https://www.jbed.net/blog/2026-12-09-decision-model-probabilities/)

---

## Headline Results (`1,500` CFPB Complaints, `1,000` Train / `500` Test)

Chronological holdout benchmark predicting whether a Credit Card or Bank Account complaint resolves with `Closed with monetary relief` (`26.40%` positive in test) vs. `Closed with explanation`, comparing generative (`gemini-3.1-flash-lite`), specialized decision (`gemini-decision-1`), and classical tabular/NLP pipelines:

| Model | ROC-AUC (95% CI) | PR-AUC | Brier Score | ECE (10 bins) |
|---|---|---|---|---|
| **Tabular Only (LogReg)** *(Part 1)* | `0.647` (`0.599–0.703`) | `0.386` | `0.185` | `0.046` |
| **Gen Gemini Zero-Shot (Calibrated)** *(Part 1)* | `0.671` (`0.616–0.720`) | `0.381` | `0.180` | `0.065` |
| **Decision Zero-Shot (`noul` raw)** *(Part 2)* | `0.771` (`0.727–0.814`) | `0.463` | `0.177` | `0.095` |
| **Decision Zero-Shot (`choice` raw)** *(Part 2)* | `0.770` (`0.727–0.815`) | `0.456` | `0.167` | `0.053` |
| **Tabular + Decision Hard (`0/1`)** *(Part 2)* | `0.643` (`0.592–0.696`) | `0.384` | `0.187` | `0.052` |
| **Tabular + Decision Raw Prob ($p$)** *(Part 2)* | `0.753` (`0.704–0.801`) | `0.474` | `0.171` | `0.077` |
| **Tabular + Decision Log-Odds ($\operatorname{logit}(p)$)** *(Part 2)* | `0.769` (`0.721–0.815`) | `0.488` | `0.166` | `0.049` |
| **Tabular + Gen Struct (10)** *(Part 1)* | `0.753` (`0.707–0.800`) | `0.478` | `0.167` | `0.051` |
| **Tabular + Decision Struct (Cont $p$)** *(Part 2)* | `0.760` (`0.718–0.806`) | `0.524` | `0.162` | **`0.039`** |
| **Tabular + Decision Direct + Struct** *(Part 2)* | `0.780` (`0.736–0.822`) | `0.530` | `0.160` | `0.043` |
| **Tabular + Decision All + TF-IDF** *(Part 2)* | **`0.781`** (`0.737–0.823`) | **`0.532`** | **`0.159`** | `0.043` |
| **Tabular + Gen Struct + TF-IDF** *(Part 1)* | `0.758` (`0.712–0.804`) | `0.496` | `0.165` | `0.046` |

### Part 2 Figures

![Reliability curves and framing non-invariance](./figures/calibration_and_framing.png)

![Discrimination lift and calibration repair](./figures/model_comparison_part2.png)

![Decision-model continuous signals controlling for tabular metadata](./figures/decision_feature_coefficients.png)

---

## Repository Contents

- [`run_gemini_experiment.py`](./run_gemini_experiment.py) — Part 1 live `gemini-3.1-flash-lite` + classical benchmark (`1,500` rows, `1,000` train / `500` test).
- [`run_decision_experiment.py`](./run_decision_experiment.py) — Part 2 live `gemini-decision-1` benchmark (`POST /v1beta/decisions`, `noul` vs. `choice` vs. prior-prompted framing, continuous 10-feature extraction, Brier decomposition & ECE, log-odds fusion).
- [`part3_colab_finetune.ipynb`](./part3_colab_finetune.ipynb) — Part 3 Google Colab Pro (L4 GPU) fine-tuning notebook (`ModernBERT-base` across 3 serializations, `Qwen2.5-3B-Instruct` 4-bit QLoRA classification head, and full `22,369`-row scaling run).
- [`run_experiment.py`](./run_experiment.py) — Offline full-window (`29,826`-row, `22,369` train / `7,457` test) classical benchmark (`Tabular`, `Regex`, `Dense LSA`, `TF-IDF`).
- [`gemini_batch_blueprint.py`](./gemini_batch_blueprint.py) — Drop-in Pydantic `ComplaintSignals` schema and `google-genai` Batch API submission helper (`gemini-3.1-flash-lite`).
- [`results_gemini.json`](./results_gemini.json) / [`results_decision.json`](./results_decision.json) / [`results.json`](./results.json) — Complete recorded metrics, API telemetry, Wald SE coefficients, and holdout examples.
- [`figures/`](./figures/) — Output PNG plots for Part 1 & Part 2.

---

## Reproducing Locally

All scripts automatically download the public-domain [`milesbutler/consumer_complaints`](https://huggingface.co/datasets/milesbutler/consumer_complaints) Parquet shards from Hugging Face into `./data/` (gitignored) on first run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Offline classical benchmark (29,826 rows, zero API calls)
python run_experiment.py

# 2. Live Gemini benchmarks (1,500 rows, requires GEMINI_API_KEY)
cp .env.example .env
# add your GEMINI_API_KEY to .env
python run_gemini_experiment.py      # Part 1: gemini-3.1-flash-lite
python run_decision_experiment.py    # Part 2: gemini-decision-1
```

---

## Part 3: End-to-End Fine-Tuning on Google Colab (L4 GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JBed/cfpb-tabular-plus-text/blob/main/part3_colab_finetune.ipynb)

1. Open [`part3_colab_finetune.ipynb`](https://colab.research.google.com/github/JBed/cfpb-tabular-plus-text/blob/main/part3_colab_finetune.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → L4 GPU** (no Hugging Face token required).
3. Click **Runtime → Run all** to train all 5 runs (`ModernBERT-base` ablations, `Qwen2.5-3B-Instruct` 4-bit QLoRA, and the full `22,369`-train scaling run) and download `results_part3_colab.json`.
