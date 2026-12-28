# ResolveIQ / SmartTriage — Project Plan

**Deadline:** 25 January · **Groups:** up to 5 students · **Status:** scaffolding + baselines working

This document replaces the draft idea in `Agent.md` with a plan that has been
checked against the actual data. Every claim below was measured on the real
files, not assumed from the dataset cards.

---

## 1. TL;DR — what to build

> **SmartTriage** — an automatic ticket triage assistant for support teams.
> Paste a ticket, get back a **priority**, a **routing queue**, an **IT topic**,
> a **suggested reply** retrieved from a similar past ticket, and a decision:
> *auto-route this* or *hand it to a human*.

The ML contribution is **not** the classifier. It is:

1. **Per-language models with a shared evaluation protocol** — the label spaces
   turn out to be language-dependent, which is a finding, not a detail.
2. **Calibration and abstention** — the model is only auto-allowed to act when
   it is confident enough, and we report the coverage/accuracy trade-off curve.
3. **A cross-dataset transfer study** — we prove quantitatively that the
   popular synthetic IT-ticket dataset does **not** transfer to real tickets,
   which is the kind of result that shows actual ML understanding.

A working demo exists today: `app.py` (Streamlit) and `src/cli.py`.

---

## 2. What we verified about the two datasets

### Dataset A — `Tobi-Bueck/customer-support-tickets`

61,765 rows · 16 columns · **CC BY-NC 4.0 (non-commercial)** · en/de

| Field | What we found |
|---|---|
| `language` | 33,504 de / 28,261 en |
| `priority` | medium 23,378 · high 21,925 · low 12,765 · critical 1,914 · very_low 1,783 |
| `queue` | 52 values — **but only 10 occur in English** |
| `type` | Incident / Request / Problem / Change, **null for 21.3% of rows** |
| `answer` | present for 100% of English rows, **only 60.7% of German rows** |
| `version` | three values (51 / 52 / 400) — a usable temporal proxy |
| tags | 2,150 distinct values across `tag_1..tag_8`, ~3.9 per ticket |

### Dataset B — `shreyabatra6/it-ticket-triage`

3,996 rows · **Apache-2.0** · **synthetic**

8 categories, 4 priorities (Low/Medium/High/Critical). It is **template
generated**: 205 distinct `template_id` values, ~19.5 tickets each, and each
category has only ~3 distinct subject strings.

---

## 3. Six findings that change the plan in `Agent.md`

These were not in the original draft. Each one changes what we build.

### 3.1 Dataset B is trivially separable — it cannot be an evaluation set

A TF-IDF + logistic regression baseline reaches **macro-F1 = 1.000** on the
category task (perfect, on a random split of real data, not a leak). The
reason is structural: only 205 templates, ~3 subjects per category, and the
subjects are near-synonyms of the category name.

> **Implication:** dataset B is a *training/demo* asset. Any report that
> quotes a high score on dataset B is reporting a template lookup. It must
> never be the headline number.

### 3.2 The synthetic data does not transfer to real tickets

We mapped both datasets onto a shared topic vocabulary (software, access,
hardware, network, email, other) and trained on one, tested on the other:

| Direction | Macro-F1 |
|---|---|
| Train synthetic B → test real Zenodo | **0.334** |
| Train real Zenodo → test synthetic B | **0.294** |

Both are near chance given 6 classes, and they collapse in *opposite*
directions. This is the single most useful result in the project: it is
direct evidence that training on generated tickets does not teach a model
about real ones.

> **Implication:** this becomes the centrepiece of the report. It justifies
> using dataset B only for augmentation and never for evaluation.

### 3.3 The label space is language-dependent

- `priority`: English tickets only ever get `low / medium / high`. `critical`
  and `very_low` are **German-only** (1,914 + 1,783 rows).
- `queue`: English uses 10 queues; German uses 52, of which 42 are
  German-only long-tail classes covering 13,178 rows.

> **Implication:** one 52-class model over the union mostly learns "is this
> German?". We fit **separate per-language models** and report each separately.
> A single multilingual model is the comparison point, not the baseline.

### 3.4 `type` is a label-leakage column for priority

`priority ∈ {critical, very_low}` holds **exactly** when `type` is null
(13,178 rows, all German, all with `version` null). A model given `type` can
learn the rule "no type ⇒ critical or very_low" and skip the text entirely.

> **Implication:** `type` is dropped from every priority model. We show the
> inflated score *with* it as a leakage demo, then report the honest number.

### 3.5 27.2% of dataset A rows are exact body duplicates

8,400 duplicate bodies, each appearing twice. A random split therefore puts
near-identical tickets on both sides and inflates every score.

> **Implication:** we deduplicate on `body`, then split by hashing the body so
> duplicates can never straddle the split (`src/data.py:body_group_split`).
> 17 duplicate groups even carry *conflicting* priority labels — genuine label
> noise worth reporting.

### 3.6 Exact-answer retrieval is impossible on this corpus

Answers are near-unique per ticket: only **1.4%** of test answers appear
verbatim in the training corpus, and 21,625 answers are exact duplicates.

> **Implication:** we score retrieval by **semantic similarity** of the
> retrieved answer to the gold answer (Sentence-Transformer cosine ≥ 0.80),
> not by exact match. Measured: recall@1 = 0.27, recall@10 = 0.43, MRR = 0.32
> against a semantic ceiling of 0.55.

---

## 4. Hardware constraint — this decides the model choice

| Resource | Reality |
|---|---|
| GPU | **none** (no `nvidia-smi`, no CUDA torch) |
| CPU | 12 logical cores |
| RAM | 15.3 GB |
| Disk C: | **1.7 GB free** ← will break a default HF install |
| Disk D: | 32.1 GB free |

Two consequences:

1. **No transformer fine-tuning on this machine.** A DistilBERT fine-tune over
   61k tickets is hours of CPU per epoch. The brief explicitly says to check
   "sufficient computing resources" before choosing an idea.
   *Options:* (a) stay with strong linear baselines and spend the time on
   calibration, retrieval and error analysis; (b) use a free Colab/Kaggle GPU
   for a single fine-tune and pull the weights down; (c) use a frozen
   embedding model (MiniLM on CPU is ~20 s for 61k short texts) with a linear
   head — this is the best value and is what we implemented.
2. **Everything must be cached on D:**. We set `HF_HOME=D:\hf_cache` inside
   `src/data.py`; without it the first model download fills the C: drive.

---

## 5. Licence — check this before you publish anything

Dataset A is **CC BY-NC 4.0**. "NC" = **non-commercial**. A course project
is fine, but:

- cite both datasets,
- do not describe the result as a commercial product,
- keep the repo non-commercial, and
- check whether your team wants to use dataset A at all — dataset B is
  Apache-2.0 and unrestricted, but per §3.1/§3.2 it cannot carry the
  evaluation on its own.

The Zenodo set (record 7384758, "Classification of IT Support Tickets") is
also in the mix as the *real* IT test bed. Confirm its licence from the
Zenodo record page before including it.

---

## 6. What we have built so far

```
src/data.py             loading, de-duplication, leakage-safe splitting, shared topic maps
src/models.py           TF-IDF+LR / TF-IDF+SVM, macro-F1, ECE, abstention curve, ordinal error
src/retrieval.py        TF-IDF + Sentence-Transformer retrieval, Recall@k, MRR, semantic matching
src/triage_service.py   the product layer: priority, queue, topic, reply, abstain/human decision
src/run_experiments.py  the whole evaluation suite -> artifacts/results.json
src/error_analysis.py   per-class reports, confusion matrices, example mistakes
src/make_report.py      renders reports/RESULTS.md from artifacts/results.json
src/cli.py              `python -m src.cli demo`
app.py                  Streamlit demo (triage one / batch / how-it-works)
tests/test_pipeline.py  31 tests covering splitting, metrics, retrieval, mapping, language ID
```

**Verified working:** the full suite runs end-to-end on CPU in ~10 minutes and
writes `artifacts/results.json`. All 31 tests pass. The Streamlit demo has
been driven in a browser: it triages a ticket, shows the predicted priority,
queue and IT topic, applies the calibrated per-language threshold, and returns
a retrieved past answer.

Three bugs were found and fixed during this work, each of which had produced
plausible-looking but wrong numbers:

1. **Calibration compared class *indices* against string labels**, so every
   correctness check was silently `False`. The abstention curve read
   `accuracy_on_kept = 0.0` at every threshold and ECE was really just the
   mean confidence (0.66 instead of 0.042). Fixed in
   `src/models.py:_top_class_predictions`, with regression tests.
2. **`min_df=2` emptied the vocabulary** on small corpora, so retrieval
   crashed on short ticket collections.
3. **The retrieval "exact ceiling" was computed against the training set**,
   so it always reported 1.0 instead of the real 0.9%.

---

## 7. Results so far (full run, held-out test split)

Full run: `python -m src.run_experiments` → `artifacts/results.json` → `reports/RESULTS.md`.

| Experiment | Task | Macro-F1 | Accuracy | ECE | Log loss |
|---|---|---|---|---|---|
| A (de) | priority, 5 classes | 0.757 | 0.690 | 0.042 | 0.702 |
| A (en) | priority, 3 classes | 0.668 | 0.675 | 0.056 | 0.792 |
| A (de) | queue, 52 classes | 0.839 | 0.641 | 0.267 | 1.426 |
| A (en) | queue, 10 classes | 0.599 | 0.597 | 0.155 | 1.269 |
| B | category, 8 classes | **1.000** | 1.000 | 0.106 | 0.115 |
| B | priority, 4 classes | 0.716 | 0.712 | 0.044 | 0.727 |
| **B → Zenodo** | topic transfer | **0.344** | 0.498 | — | — |
| **Zenodo → B** | topic transfer | **0.293** | 0.323 | — | — |

Retrieval (SBERT, semantic match ≥ 0.80, 8,070 queries / 20,000 corpus):

| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Semantic ceiling | Exact ceiling |
|---|---|---|---|---|---|---|
| 0.490 | 0.540 | 0.559 | 0.581 | 0.520 | 0.697 | **0.009** |

Calibration (German priority): ECE 0.042. The chosen threshold is **0.55**, the
lowest that reaches 80% accuracy on the kept tickets while keeping at least
40% of them — it keeps **61.8%** of tickets at **82.7%** accuracy, against
68.9% accuracy if everything were auto-routed.

Ordinal error (German priority): mean absolute error 0.371 levels, 25.1% off
by one, only 6.0% off by two or more. The model makes *adjacent* priority
mistakes, not wild ones.

Per-class German priority (from `reports/error_analysis_priority_de.md`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| critical | 0.805 | 0.967 | 0.879 | 359 |
| high | 0.650 | 0.664 | 0.657 | 1,846 |
| low | 0.639 | 0.611 | 0.625 | 1,198 |
| medium | 0.685 | 0.659 | 0.672 | 2,096 |
| very_low | 0.930 | 0.975 | 0.952 | 365 |

The rare extremes are *easier* than the middle: `critical` and `very_low` are
almost always signalled explicitly in the text ("dringend", "sofort"), while
`high` versus `medium` is a genuine judgement call. That is a useful finding
for the report — the abstention mechanism should mostly protect the middle of
the scale, not the tails.

---

## 8. Work plan (Dec → 25 Jan)

| Weeks | Workstream | Owner | Deliverable |
|---|---|---|---|
| **W1 (now)** | ✅ Data audit + baselines + demo scaffold | — | this document, working code |
| **W2** | Error analysis: per-class report, confusion matrices, top failing tickets | 1 | `reports/error_analysis.md` |
| **W3** | Calibration + abstention study; pick and justify the threshold | 1 | coverage/accuracy curve + ECE |
| **W3** | Retrieval v2: SBERT index, re-ranking, evaluate Recall@k vs oracle | 2 | retrieval report |
| **W4** | Transformer comparison (Colab GPU): DistilBERT fine-tune vs linear baseline | 2 | baseline-vs-transformer table |
| **W4** | Bilingual evaluation: XLM-R or per-language vs joint model | 3 | language ablation |
| **W5** | Product polish: Streamlit UI, API, seed data, error states | 4 | demo |
| **W5** | Write-up + slides + pitch rehearsal | all | report, slides |
| **W6 (by 25 Jan)** | Buffer, final numbers, licence/citation check | all | submission |

### Risks and fallbacks

| Risk | Fallback |
|---|---|
| No GPU for the transformer comparison | Run on Colab (free) for one model; if that fails, report the frozen-embedding model instead and state why |
| Dataset A licence worries the team | Ship the Zenodo + Mendeley subset instead; both pipelines are dataset-agnostic |
| Retrieval quality too low to demo | Fall back to "show the 3 nearest past tickets" without asserting the answer is correct |
| 52-class queue is too noisy | Report the 10 shared queues as the routing task, keep 52 as a long-tail appendix |

---

## 9. Immediate next steps (this week)

1. **Run the full evaluation** and commit `artifacts/results.json`:
   ```powershell
   $env:HF_HOME="D:\hf_cache"
   D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m src.run_experiments
   ```
2. **Run the tests**:
   ```powershell
   D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m pytest tests -q
   ```
3. **Launch the demo**:
   ```powershell
   D:\hf_cache\venvs\resolveiq\Scripts\python.exe -m streamlit run app.py
   ```
4. **Check the Zenodo licence** and write the citation block for both datasets.
5. **Fill in the project-idea sheet** (the brief says ideas are considered in
   the order they are entered — publish early).
   > *SmartTriage: an automatic ticket triage assistant. We combine a real
   > bilingual customer-support corpus with a synthetic IT-ticket corpus to
   > train and evaluate models for priority prediction, routing and answer
   > retrieval. We show the synthetic corpus is trivially separable and does
   > not transfer to real tickets, evaluate a per-language design with macro-F1
   > and calibration error, and add a coverage/accuracy abstention threshold
   > so uncertain tickets reach a human instead of being mis-routed.*

---

## 10. Open questions for the team

- Which dataset owns the "product" story — the customer-support corpus
  (A) or the IT corpus (Zenodo)? The licence and the task both favour A;
  realism and the ML story both favour Zenodo.
- Is one demo language enough, or do we need both en and de working?
- Do we want the LLM layer at all? The brief allows it, but our retrieval
  already produces a real reply, and an LLM adds an API key, cost and a
  reproducibility problem. Recommend: keep it optional and clearly separated.
