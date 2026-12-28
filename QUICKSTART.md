# SmartTriage — Quickstart

The full plan, findings and work breakdown live in
[`reports/PROJECT_PLAN.md`](reports/PROJECT_PLAN.md).
The measured numbers live in [`reports/RESULTS.md`](reports/RESULTS.md).

---

## 1. Environment

The C: drive on this machine has under 2 GB free, so the virtual environment
and the Hugging Face cache both live on D:.

```powershell
python -m venv D:\hf_cache\venvs\resolveiq
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME = "D:\hf_cache"
```

`src/data.py` sets `HF_HOME` itself, so the cache stays on D: even if the
environment variable is missing.

## 2. Run the evaluation

```powershell
$env:HF_HOME="D:\hf_cache"
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.run_experiments          # full, ~25 min
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.run_experiments --quick  # ~2 min
```

Writes `artifacts/results.json`, then build the report from it:

```powershell
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.make_report
```

## 3. Run the demo

```powershell
$env:HF_HOME="D:\hf_cache"
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m streamlit run app.py
```

Opens on http://localhost:8501. Three tabs: triage a single ticket, triage a
batch, and a short "how it works" panel.

There is also a terminal interface:

```powershell
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.cli demo
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.cli triage --subject "VPN down" --body "Nobody can connect"
```

## 4. Tests and error analysis

```powershell
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m pytest tests -q
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.error_analysis --all
```

`--all` analyses both tasks (priority, queue) for both languages, writes
`reports/error_analysis_<target>_<lang>.md` for each and the combined
`reports/error_analysis.md`. Use `--language de --target queue` for one task.

## 5. Language ablation

```powershell
D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.ablation
```

Trains one joint model over both languages and compares it with the separate
per-language models, then measures how often the joint model predicts a label
that is impossible for the language of the ticket. Writes
`reports/language_ablation.md`. This is also run as part of the full
experiment suite.

## 6. Layout

```
app.py                       Streamlit demo
src/data.py                  loading, de-duplication, leakage-safe splits
src/models.py                models + metrics (macro-F1, ECE, abstention, ordinal error)
src/calibration.py           shared abstention-threshold calibration
src/retrieval.py             TF-IDF / Sentence-Transformer retrieval, Recall@k, MRR
src/triage_service.py        the product layer: triage, suggest answer, abstain
src/run_experiments.py       the full evaluation suite
src/ablation.py              joint model vs one model per language
src/error_analysis.py        per-class reports, confusion and long-tail analysis
src/make_report.py           renders reports/RESULTS.md from artifacts/results.json
src/cli.py                   command-line interface
tests/test_pipeline.py       48 tests
artifacts/                   results.json and the per-experiment CSVs
reports/                     PROJECT_PLAN.md, RESULTS.md, error analysis, ablation
```

## 7. Datasets

| Dataset | Where it comes from | Licence |
|---|---|---|
| `Tobi-Bueck/customer-support-tickets` | downloaded from Hugging Face | CC BY-NC 4.0 — **non-commercial** |
| `shreyabatra6/it-ticket-triage` | downloaded from Hugging Face | Apache-2.0 |
| Zenodo record 7384758 | downloaded on first use into `D:\hf_cache\resolveiq_data\zenodo` | check the record page before publishing |

Cite all three in the write-up. Dataset A's licence forbids commercial use,
which is fine for coursework but not for anything beyond it.
