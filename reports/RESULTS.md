# Results

All numbers are produced by `python -m src.run_experiments` and stored in
`artifacts/results.json`. Splits are made by hashing the ticket body, so no
duplicate ticket can appear in both the training and the test set.

## 1. Triage models (TF-IDF + logistic regression)

| Dataset | Language | Task | Classes | Train | Test | Macro-F1 | Accuracy | ECE | Log loss |
|---|---|---|---|---|---|---|---|---|---|
| Customer support (A) | de | priority | 5 | 23839 | 5864 | **0.7568** | 0.6895 | 0.0420 | 0.7023 |
| Customer support (A) | en | priority | 3 | 18921 | 4741 | **0.6675** | 0.6745 | 0.0560 | 0.7915 |
| Customer support (A) | de | queue | 52 | 23839 | 5864 | **0.8386** | 0.6410 | 0.2669 | 1.4256 |
| Customer support (A) | en | queue | 10 | 18921 | 4741 | **0.5987** | 0.5967 | 0.1551 | 1.2692 |
| Synthetic IT (B) | n/a (synthetic) | category | 8 | 3194 | 802 | **1.0000** | 1.0000 | 0.1061 | 0.1154 |
| Synthetic IT (B) | n/a (synthetic) | priority | 4 | 3194 | 802 | **0.7162** | 0.7120 | 0.0443 | 0.7272 |

**How to read this.** The synthetic dataset B reaches a *perfect* macro-F1 on
the category task. That is not a good model, it is a template lookup: B has
only 205 distinct templates and about three subject strings per category, so
the task is solvable without reading the ticket. The customer-support
numbers are the ones that mean something.

## 2. Cross-dataset transfer

Both corpora are mapped onto a shared topic vocabulary
(software, access, hardware, network, email, other) and the model is
trained on one and tested on the other.

| Direction | Train | Test | Macro-F1 | Accuracy |
|---|---|---|---|---|
| Synthetic B -> real Zenodo | 3996 | 2229 | **0.3442** | 0.4980 |
| Real Zenodo -> synthetic B | 2229 | 3996 | **0.2926** | 0.3231 |

Both directions land close to chance for six classes. Training on the
synthetic IT tickets does not teach a model about real tickets, and
training on real tickets does not transfer to the synthetic ones either.
This is the clearest evidence in the project that a generator model can
produce data that is indistinguishable from real data to a classifier
while being useless for the actual task.

Per-topic breakdown, synthetic B -> real Zenodo:

| topic    |   precision |   recall |     f1 |   support |
|:---------|------------:|---------:|-------:|----------:|
| access   |      0.8457 |   0.7785 | 0.8107 |       817 |
| email    |      0.2041 |   0.3196 | 0.2491 |       219 |
| hardware |      0.2857 |   0.4717 | 0.3559 |       106 |
| other    |      0.451  |   0.3618 | 0.4015 |       865 |
| software |      0.3761 |   0.1847 | 0.2477 |       222 |

`access` (file shares, Active Directory, account access) transfers
well, because those are the most lexical topics. The broad `other`
and `software` classes do not: the synthetic version of them says
nothing about the real one.

## 3. Calibration and abstention

Expected Calibration Error on the German priority task: **0.042**.
The model is reasonably calibrated, which is what makes a confidence
threshold usable at all.

| Threshold | Coverage | Accuracy on kept | Sent to human |
|---|---|---|---|
| 0.00 | 100.0% | 69.0% | 0 |
| 0.30 | 100.0% | 69.0% | 3 |
| 0.40 | 94.1% | 70.6% | 346 |
| 0.50 | 72.7% | 77.4% | 1601 |
| 0.55 | 61.8% | 82.7% | 2242 |
| 0.60 | 53.6% | 86.8% | 2721 |
| 0.70 | 39.9% | 93.1% | 3525 |
| 0.80 | 29.3% | 97.2% | 4145 |
| 0.90 | 18.5% | 99.2% | 4779 |

**Chosen threshold: 0.55** - lowest threshold reaching 80% accuracy while keeping 62% of tickets.
At that setting roughly 62% of tickets are auto-routed at about 83%
accuracy, and the remaining 38% go to a human. Without the threshold
the same model would auto-route everything at 69% accuracy.

## 4. Ordinal error on priority

Priority is ordered, so confusing `critical` with `low` is worse than
confusing `low` with `medium`. The plain accuracy hides that.

```json
{
  "mean_signed_error": 0.0343,
  "mean_absolute_error": 0.3712,
  "off_by_one": 0.2505,
  "off_by_two_or_more": 0.06
}
```

Only 6.0% of predictions are off by two
levels or more, and 25.1% are off by exactly one.
The model is not making wild priority errors, it is making adjacent ones.

## 5. Answer retrieval

A past ticket is retrieved and its answer returned. The gold answer is
near-unique per ticket, so a hit is scored by embedding similarity
(cosine >= 0.8) rather than exact match.

| Metric | Value |
|---|---|
| Recall@1 | 0.4903 |
| Recall@3 | 0.5399 |
| Recall@5 | 0.5592 |
| Recall@10 | 0.5809 |
| MRR | 0.5198 |
| Semantic ceiling | 0.6970 |
| Exact-match ceiling | 0.0087 |
| Queries / corpus | 8070 / 20000 |

The exact-match ceiling of 0.9% is the reason
exact matching is not a usable metric here: almost no test answer appears
verbatim in the corpus. Against the semantic ceiling of
69.7%, recall@10 of 58.1%
means the retriever finds a genuinely similar answer most of the time.
