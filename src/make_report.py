"""Generate the results section of the report from artifacts/results.json.

Usage:
    python -m src.make_report
"""
from __future__ import annotations

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(ROOT, "artifacts")
REPORTS = os.path.join(ROOT, "reports")


def _fmt(value, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_markdown(results: dict) -> str:
    triage = pd.DataFrame(results["triage_results"])
    lines: list[str] = [
        "# Results",
        "",
        "All numbers are produced by `python -m src.run_experiments` and stored in",
        "`artifacts/results.json`. Splits are made by hashing the ticket body, so no",
        "duplicate ticket can appear in both the training and the test set.",
        "",
        "## 1. Triage models (TF-IDF + logistic regression)",
        "",
        "| Dataset | Language | Task | Classes | Train | Test | Macro-F1 | Accuracy | ECE | Log loss |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    label = {
        ("A_de", "priority"): "Customer support (A)",
        ("A_en", "priority"): "Customer support (A)",
        ("A_de", "queue"): "Customer support (A)",
        ("A_en", "queue"): "Customer support (A)",
        ("B", "category"): "Synthetic IT (B)",
        ("B", "priority"): "Synthetic IT (B)",
    }
    language = {"A_de": "de", "A_en": "en", "B": "n/a (synthetic)"}
    for _, row in triage.iterrows():
        lines.append(
            f"| {label.get((row['experiment'], row['target']), row['experiment'])} "
            f"| {language.get(row['experiment'], row['experiment'])} | {row['target']} "
            f"| {row['n_classes']} "
            f"| {row['n_train']} | {row['n_test']} | **{_fmt(row['f1_macro'])}** "
            f"| {_fmt(row['accuracy'])} | {_fmt(row.get('ece', float('nan')))} "
            f"| {_fmt(row.get('log_loss', float('nan')))} |"
        )

    lines += [
        "",
        "**How to read this.** The synthetic dataset B reaches a *perfect* macro-F1 on",
        "the category task. That is not a good model, it is a template lookup: B has",
        "only 205 distinct templates and about three subject strings per category, so",
        "the task is solvable without reading the ticket. The customer-support",
        "numbers are the ones that mean something.",
        "",
    ]

    # ------------------------------------------------------------------
    baselines = results.get("baseline_results")
    if baselines:
        headline = {
            (row["experiment"], row["target"]): row for row in triage.to_dict("records")
        }
        table = pd.DataFrame(baselines)
        lines += [
            "## 1b. Baseline comparison",
            "",
            "Every task is compared against the trivial baseline (always predict the",
            "most frequent class) and against an alternative model (TF-IDF + linear",
            "SVM) on the same split.",
            "",
            "| Dataset | Language | Task | Model | Macro-F1 | Accuracy |",
            "|---|---|---|---|---|---|",
        ]
        for _, row in table.iterrows():
            key = (row["experiment"], row["target"])
            row_language = language.get(row["experiment"], row["experiment"])
            row_label = label.get(key, row["experiment"])
            lines.append(
                f"| {row_label} | {row_language} | {row['target']} | {row['model']} "
                f"| {_fmt(row['f1_macro'])} | {_fmt(row['accuracy'])} |"
            )
            if key in headline:
                base = headline[key]
                lines.append(
                    f"| {row_label} | {row_language} | {row['target']} "
                    f"| *TF-IDF + logistic regression (headline)* "
                    f"| **{_fmt(base['f1_macro'])}** | {_fmt(base['accuracy'])} |"
                )
        lines += [
            "",
            "Logistic regression is the headline model because it produces the",
            "probabilities that the calibration and abstention work needs. The SVM",
            "is competitive on accuracy but cannot be calibrated, so it cannot",
            "drive the auto-routing decision.",
            "",
        ]

    # ------------------------------------------------------------------
    cross = results.get("cross_dataset")
    reverse = results.get("cross_dataset_reverse")
    if cross and "f1_macro" in cross:
        lines += [
            "## 2. Cross-dataset transfer",
            "",
            "Both corpora are mapped onto a shared topic vocabulary",
            "(software, access, hardware, network, email, other) and the model is",
            "trained on one and tested on the other.",
            "",
            "| Direction | Train | Test | Macro-F1 | Accuracy |",
            "|---|---|---|---|---|",
            f"| Synthetic B -> real Zenodo | {cross['n_train']} | {cross['n_test']} "
            f"| **{_fmt(cross['f1_macro'])}** | {_fmt(cross['accuracy'])} |",
        ]
        if reverse and "f1_macro" in reverse:
            lines.append(
                f"| Real Zenodo -> synthetic B | {reverse['n_train']} | {reverse['n_test']} "
                f"| **{_fmt(reverse['f1_macro'])}** | {_fmt(reverse['accuracy'])} |"
            )
        lines += [
            "",
            "Both directions land close to chance for six classes. Training on the",
            "synthetic IT tickets does not teach a model about real tickets, and",
            "training on real tickets does not transfer to the synthetic ones either.",
            "This is the clearest evidence in the project that a generator model can",
            "produce data that is indistinguishable from real data to a classifier",
            "while being useless for the actual task.",
            "",
        ]
        if "per_class" in cross:
            per_class = pd.DataFrame(cross["per_class"])
            lines += [
                "Per-topic breakdown, synthetic B -> real Zenodo:",
                "",
                per_class.to_markdown(index=False),
                "",
                "`access` (file shares, Active Directory, account access) transfers",
                "well, because those are the most lexical topics. The broad `other`",
                "and `software` classes do not: the synthetic version of them says",
                "nothing about the real one.",
                "",
            ]

    # ------------------------------------------------------------------
    ece = results.get("ece_A_de_priority")
    threshold = results.get("abstention_threshold_A_de_priority")
    curve = results.get("abstention_A_de_priority")
    joint_de = results.get("abstention_threshold_joint_A_de")
    joint_en = results.get("abstention_threshold_joint_A_en")

    if joint_de or joint_en:
        lines += [
            "## 3. Calibration and abstention",
            "",
            "A ticket is auto-routed only when the model is confident about the",
            "priority **and** the routing queue. The threshold is calibrated on that",
            "joint decision, so a ticket counts as correct only when both labels are",
            "right - which is the decision the product really makes.",
            "",
            "The confidence rule and the threshold are both chosen on a **calibration",
            "split** that the models were never fitted on. The accuracy below is then",
            "measured on the held-out **test** split, so it is not the maximum of a",
            "curve that was picked after seeing the labels.",
            "",
            "| Language | Rule | Threshold | Coverage | Accuracy on kept | Tickets to a human |",
            "|---|---|---|---|---|---|",
        ]
        for language, choice in (("de", joint_de), ("en", joint_en)):
            if not choice:
                continue
            evaluation = results.get(f"abstention_joint_A_{language}_table") or {}
            kept = evaluation.get("coverage", choice.get("coverage"))
            accuracy = evaluation.get("accuracy_on_kept", choice.get("accuracy_on_kept"))
            lines.append(
                f"| {language} | `{choice.get('rule')}` | **{choice.get('threshold'):.2f}** "
                f"| {kept:.1%} | {accuracy:.1%} | {(1 - kept):.1%} |"
            )
        lines += [
            "",
            "Both thresholds come from the same helper the demo app uses",
            "(`src/calibration.py`), so the numbers in this report are the numbers",
            "the product runs with.",
            "",
        ]

        alternatives = (joint_de or {}).get("alternatives") or {}
        if alternatives:
            lines += [
                "### Why this confidence rule",
                "",
                "Two models have to be right for the joint decision to be right, so",
                "their confidences have to be combined into one number. The rules",
                "below were all tried on the calibration split; the winner is the one",
                "used above.",
                "",
                "| Rule | Threshold | Coverage | Accuracy on kept |",
                "|---|---|---|---|",
            ]
            for rule, values in alternatives.items():
                lines.append(
                    f"| `{rule}` | {values['threshold']:.2f} | {values['coverage']:.1%} "
                    f"| {values['accuracy_on_kept']:.1%} |"
                )
            lines.append("")

        joint_curve = results.get("abstention_joint_A_de") or []
        if joint_curve:
            lines += [
                "German priority + queue, joint decision (test split):",
                "",
                "| Threshold | Coverage | Accuracy on kept | Sent to human |",
                "|---|---|---|---|",
            ]
            for row in joint_curve:
                if row["threshold"] in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                    accuracy = row["accuracy_on_kept"]
                    lines.append(
                        f"| {row['threshold']:.2f} | {row['coverage']:.1%} "
                        f"| {accuracy if accuracy is not None else float('nan'):.1%} "
                        f"| {row['n_handed_to_human']} |"
                    )
            lines.append("")

    if curve:
        lines += [
            "### Priority-only calibration (German)",
            "",
            f"Expected Calibration Error on the German priority task: **{ece}**.",
            "The model is reasonably calibrated, which is what makes a confidence",
            "threshold usable at all.",
            "",
            "This curve looks at the priority alone, so it is more optimistic than",
            "the joint decision above: getting the priority right is much easier",
            "than getting both the priority and the routing queue right. It is",
            "reported here as a diagnostic, not as the product's operating point.",
            "",
            "| Threshold | Coverage | Accuracy on kept | Sent to human |",
            "|---|---|---|---|",
        ]
        for row in curve:
            if row["threshold"] in (0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9):
                accuracy = row["accuracy_on_kept"]
                lines.append(
                    f"| {row['threshold']:.2f} | {row['coverage']:.1%} "
                    f"| {accuracy if accuracy is not None else float('nan'):.1%} "
                    f"| {row['n_handed_to_human']} |"
                )
        if threshold:
            lines += [
                "",
                f"**Priority-only threshold: {threshold['threshold']:.2f}** - {threshold['reason']}.",
            ]
        lines.append("")

    # ------------------------------------------------------------------
    ordinal = results.get("ordinal_error_A_de_priority")
    if ordinal:
        lines += [
            "## 4. Ordinal error on priority",
            "",
            "Priority is ordered, so confusing `critical` with `low` is worse than",
            "confusing `low` with `medium`. The plain accuracy hides that.",
            "",
            "```json",
            json.dumps(ordinal, indent=2),
            "```",
            "",
            f"Only {ordinal['off_by_two_or_more']:.1%} of predictions are off by two",
            f"levels or more, and {ordinal['off_by_one']:.1%} are off by exactly one.",
            "The model is not making wild priority errors, it is making adjacent ones.",
            "",
        ]

    # ------------------------------------------------------------------
    retrieval = results.get("retrieval_semantic")
    if retrieval:
        lines += [
            "## 5. Answer retrieval",
            "",
            "A past ticket is retrieved and its answer returned. The gold answer is",
            "near-unique per ticket, so a hit is scored by embedding similarity",
            f"(cosine >= {retrieval['match'].split('>=')[-1]}) rather than exact match.",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Recall@1 | {_fmt(retrieval['recall@1'])} |",
            f"| Recall@3 | {_fmt(retrieval['recall@3'])} |",
            f"| Recall@5 | {_fmt(retrieval['recall@5'])} |",
            f"| Recall@10 | {_fmt(retrieval['recall@10'])} |",
            f"| MRR | {_fmt(retrieval['mrr'])} |",
            f"| Semantic ceiling | {_fmt(retrieval['semantic_ceiling'])} |",
            f"| Exact-match ceiling | {_fmt(retrieval['exact_ceiling'])} |",
            f"| Queries / corpus | {retrieval['n_queries']} / {retrieval['n_corpus']} |",
            "",
            f"The exact-match ceiling of {retrieval['exact_ceiling']:.1%} is the reason",
            "exact matching is not a usable metric here: almost no test answer appears",
            "verbatim in the corpus. Against the semantic ceiling of",
            f"{retrieval['semantic_ceiling']:.1%}, recall@10 of {retrieval['recall@10']:.1%}",
            "means the retriever finds a genuinely similar answer most of the time.",
            "",
        ]

    # ------------------------------------------------------------------
    ablation = results.get("language_ablation")
    if ablation and "delta" in ablation:
        lines += [
            "## 6. Language ablation: one model per language vs one joint model",
            "",
            "The routing label space depends on the language, so the product fits a",
            "separate model per language. This measures what that decision is worth",
            "by training a single model over the union of both languages and scoring",
            "it on the same test rows.",
            "",
            "| Task | Language | Separate model | Joint model | Delta | Separate wins |",
            "|---|---|---|---|---|---|",
        ]
        for target, delta in ablation["delta"].items():
            for language in ("de", "en"):
                row = delta.get(language)
                if not row:
                    continue
                lines.append(
                    f"| {target} | {language} "
                    f"| {row['per_language_f1_macro']:.4f} "
                    f"| {row['joint_f1_macro']:.4f} "
                    f"| {row['delta_f1_macro']:+.4f} "
                    f"| {'**yes**' if row['per_language_wins'] else 'no'} |"
                )
        lines.append("")

        leakage = [r for r in ablation.get("leakage", []) if r.get("rate_impossible") is not None]
        if leakage:
            lines += [
                "### Language leakage",
                "",
                "How often the joint model predicts a label that cannot be correct for",
                "the language of the ticket. English tickets can never be `critical` or",
                "`very_low`, and can never land in any of the 42 German-only queues.",
                "A model that has learned the topic should not produce those; a model",
                "that has learned the language will.",
                "",
                "| Task | Language | Impossible labels | Test tickets | Rate |",
                "|---|---|---|---|---|",
            ]
            for row in leakage:
                lines.append(
                    f"| {row['target']} | {row['language']} "
                    f"| {row['n_impossible_labels']} | {row['n_test']} "
                    f"| {row['rate_impossible']:.1%} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    path = os.path.join(ARTIFACTS, "results.json")
    with open(path, encoding="utf-8") as fh:
        results = json.load(fh)

    os.makedirs(REPORTS, exist_ok=True)
    out_path = os.path.join(REPORTS, "RESULTS.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(build_markdown(results))

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
