# CFPB Tabular + Text Benchmark (Parts 1, 2 & 3)

Reproducible code, recorded results, Colab Pro (`NVIDIA L4`) notebook outputs, and figures for the three-part empirical CFPB series:

- **Part 1:** [Don't Ask an LLM to Classify Your Table: Live Gemini vs. Tabular + Text on CFPB Complaints](https://www.jbed.net/blog/2026-12-08-tabular-plus-text/)
- **Part 2:** [Decision Models, Log-Odds Features, and the Myth of "Calibrated" LLM Probabilities](https://www.jbed.net/blog/2026-12-09-decision-model-probabilities/)
- **Part 3:** [One Fine-Tuned Decision Model vs. the Two-Step Tabular Pipeline](https://www.jbed.net/blog/2026-12-10-finetuned-decision-model/)
- **Part 4 (Standalone):** [Tiered Classification with Decision Models: Four Patterns on Gemini Decision 2](https://www.jbed.net/blog/2026-12-16-tiered-decision-models/)

---

## Headline Results (`500`-Row Holdout Slice & `7,457`-Row Full Holdout)

Chronological holdout benchmark predicting whether a Credit Card or Bank Account complaint resolves with `Closed with monetary relief` (`26.40%` positive in `500`-row holdout; `26.03%` in `7,457`-row full holdout) vs. `Closed with explanation`:

| Model | Train Window | ROC-AUC (95% CI) | PR-AUC | Brier | ECE | Inference |
|---|---|---|---|---|---|---|
| **Tabular Only (LogReg)** *(Part 1)* | `1,000` | `0.647 (0.599–0.703)` | `0.386` | `0.185` | `0.046` | `<0.1 ms` |
| **Gen Gemini Zero-Shot (Calibrated)** *(Part 1)* | `1,000` | `0.671 (0.616–0.720)` | `0.381` | `0.180` | `0.065` | API |
| **Qwen2.5-3B QLoRA (KV, Temp)** *(Part 3)* | `800 / 200` | `0.653 (0.599–0.705)` | `0.374` | `0.188` | `0.056` | `247.5 ms` L4 |
| **ModernBERT-1k (Key-Value, Raw)** *(Part 3)* | `800 / 200` | `0.721 (0.674–0.766)` | `0.503` | `0.171` | `0.058` | `14.6 ms` L4 |
| **ModernBERT-1k (Narrative, Temp)** *(Part 3)* | `800 / 200` | `0.722 (0.675–0.768)` | `0.500` | `0.170` | `0.041` | `14.3 ms` L4 |
| **ModernBERT-1k (Natural Lang, Temp)** *(Part 3)* | `800 / 200` | `0.736 (0.690–0.781)` | `0.522` | `0.167` | `0.047` | `14.5 ms` L4 |
| **Tabular + Gen Struct + TF-IDF** *(Part 1)* | `1,000` | `0.758 (0.712–0.804)` | `0.496` | `0.165` | `0.046` | API |
| **Decision Zero-Shot (`noul` raw)** *(Part 2)* | `0` | `0.771 (0.727–0.814)` | `0.463` | `0.177` | `0.095` | `332 ms` API |
| **Tabular + Decision All + TF-IDF** *(Part 2)* | `1,000` | `0.781 (0.737–0.823)` | `0.532` | `0.159` | `0.043` | `332 ms` API |
| **ModernBERT-22k (Key-Value, Raw)** *(Part 3, 500 slice)* | `20,000 / 2,369` | **`0.801 (0.764–0.839)`** | **`0.546`** | **`0.155`** | `0.060` | **`14.9 ms` L4** |
| **Tabular + TF-IDF (15k)** *(Part 1, 7,457 test)* | `22,369` | `0.782` | `0.532` | `0.157` | `—` | `<1 ms` CPU |
| **ModernBERT-22k (Key-Value, Platt)** *(Part 3, 7,457 test)* | `20,000 / 2,369` | **`0.790 (0.779–0.800)`** | **`0.542`** | **`0.155`** | **`0.026`** | **`15.0 ms` L4** |

### Part 3 Figures

![Epoch-by-epoch overfitting and holdout calibration curves](./figures/part3_overfitting_and_calibration.png)

![Single fine-tuned model vs two-step pipeline on the 500-row holdout](./figures/part3_single_vs_twostep.png)

![Two-regime scaling crossover and inference latency comparison](./figures/part3_scaling_and_latency.png)

---

## Repository Contents

- [`run_experiment.py`](./run_experiment.py) — Part 1 offline full-window (`29,826`-row, `22,369` train / `7,457` test) classical benchmark (`Tabular`, `Regex`, `Dense LSA`, `TF-IDF`).
- [`run_gemini_experiment.py`](./run_gemini_experiment.py) — Part 1 live `gemini-3.1-flash-lite` + classical benchmark (`1,500` rows, `1,000` train / `500` test).
- [`run_decision_experiment.py`](./run_decision_experiment.py) — Part 2 live `gemini-decision-1` benchmark (`POST /v1beta/decisions`, `noul` vs. `choice` vs. prior-prompted framing, continuous 10-feature extraction, Brier decomposition & ECE, log-odds fusion).
- [`part3_colab_finetune.ipynb`](./part3_colab_finetune.ipynb) — Part 3 executed Google Colab Pro (L4 GPU) fine-tuning notebook (`ModernBERT-base` across 3 serializations, `Qwen2.5-3B-Instruct` 4-bit QLoRA classification head, and full `22,369`-row scaling run).
- [`run_part3_analysis.py`](./run_part3_analysis.py) — Part 3 comparative evaluation script combining `results_part3_colab.json` with Parts 1 and 2 (paired bootstrap 95% CIs, equal-mass calibration curves, disagreement rows, and Part 3 figures).
- [`run_tiered_decision_experiment.py`](./run_tiered_decision_experiment.py) — Part 4 live `gemini-decision-2` hierarchical classification benchmark (`500` CFPB Debt Collection complaints across Pattern 0 accidental-tier control, 2-call Cascade, 1-call Speculative Fan-Out, and 1-call Factored Flat-25).
- [`results_tiered_decision.json`](./results_tiered_decision.json) — Complete recorded Part 4 metrics, paired McNemar tests, counterfactual fidelity (`97.8%` agreement, `0.0017` bits JSD), error-cascade rescue (`29.6%` rescued by Flat-25), and document-length crossover (`T_in* ≈ 322` tokens).
- [`gemini_batch_blueprint.py`](./gemini_batch_blueprint.py) — Drop-in Pydantic `ComplaintSignals` schema and `google-genai` Batch API submission helper (`gemini-3.1-flash-lite`).
- [`results.json`](./results.json) / [`results_gemini.json`](./results_gemini.json) / [`results_decision.json`](./results_decision.json) / [`results_part3_colab.json`](./results_part3_colab.json) / [`results_part3.json`](./results_part3.json) — Complete recorded metrics, API/Colab telemetry, paired bootstrap CIs, coefficients, and holdout examples.
- [`figures/`](./figures/) — Output PNG plots for Parts 1, 2, and 3.

---

## Reproducing Locally & on Colab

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

# 3. Part 3 paired comparison & figures from recorded Colab L4 logits
python run_part3_analysis.py

# 4. Part 4 live gemini-decision-2 tiered classification benchmark (or --offline from caches)
python run_tiered_decision_experiment.py
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JBed/cfpb-tabular-plus-text/blob/main/part3_colab_finetune.ipynb)

1. Open [`part3_colab_finetune.ipynb`](https://colab.research.google.com/github/JBed/cfpb-tabular-plus-text/blob/main/part3_colab_finetune.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → L4 GPU** (no Hugging Face token required).
3. Click **Runtime → Run all** to train all 5 runs (`ModernBERT-base` ablations, `Qwen2.5-3B-Instruct` 4-bit QLoRA, and the full `22,369`-train scaling run) and download `results_part3_colab.json`.
