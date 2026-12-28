"""Error analysis for the triage models.

Produces the per-class reports, confusion matrices and a sample of the
tickets the model gets wrong. This is the material for the error-analysis
section of the report, so every number here comes from the code.

Usage:
    python -m src.error_analysis --language de --target priority
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data as D
from src import models as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(ROOT, "artifacts")
REPORTS = os.path.join(ROOT, "reports")


def long_tail_analysis(
    y_true,
    y_pred,
    per_class: pd.DataFrame,
    *,
    head_support: int = 100,
) -> dict:
    """How much of the error comes from the rare classes?

    On a 52-class task the macro-F1 is dragged down by classes with a handful
    of examples each. This splits the classes into head, mid and tail by
    support and reports how much of the total error each group contributes,
    which is what decides whether long-tail handling is worth the effort.
    """
    support = per_class["support"]
    f1 = per_class["f1"]

    groups = {}
    for name, mask in (
        ("head", support >= head_support),
        ("mid", (support > 0) & (support < head_support)),
        ("tail", support == 0),
    ):
        subset = per_class[mask]
        if subset.empty:
            groups[name] = {"n_classes": 0, "support": 0, "share_of_test": 0.0, "mean_f1": None}
            continue
        groups[name] = {
            "n_classes": int(len(subset)),
            "support": int(subset["support"].sum()),
            "share_of_test": round(float(subset["support"].sum() / max(1, support.sum())), 4),
            "mean_f1": round(float(subset["f1"].mean()), 4),
            "min_f1": round(float(subset["f1"].min()), 4),
        }

    # Macro-F1 restricted to the classes that have enough examples to be
    # worth learning, and the share of the total error from the rest.
    head_classes = per_class[per_class["support"] >= head_support]["f1"].mean()
    all_classes = per_class["f1"].mean()

    y_true = pd.Series(list(y_true))
    y_pred = pd.Series(list(y_pred))
    wrong = y_true != y_pred
    total_errors = int(wrong.sum())
    tail_labels = set(
        per_class[per_class["support"] < head_support]["precision"].index
    )
    errors_from_tail = int(
        sum(
            1
            for t, p in zip(y_true[wrong], y_pred[wrong])
            if t in tail_labels
        )
    )

    return {
        "head_support_threshold": head_support,
        "groups": groups,
        "macro_f1_all_classes": round(float(all_classes), 4),
        "macro_f1_head_classes": round(float(head_classes), 4),
        "total_errors": total_errors,
        "errors_from_rare_classes": errors_from_tail,
        "share_of_errors_from_rare_classes": (
            round(errors_from_tail / total_errors, 4) if total_errors else 0.0
        ),
    }


def analyse(
    language: str,
    target: str,
    *,
    seed: int = 42,
    n_examples: int = 10,
) -> dict:
    """Fit on the training split and inspect the mistakes on the test split."""
    frame = D.load_dataset_a().frame
    frame = frame[frame["language"] == language].reset_index(drop=True)
    train, test = D.body_group_split(frame, seed=seed)

    model = M.tfidf_logreg()
    model.fit(train["text"], train[target])
    predictions = model.predict(test["text"])

    per_class = M.per_class_table(test[target], predictions)
    confusion = M.confusion_table(test[target], predictions)
    metrics = M.classification_metrics(test[target], predictions)

    # Ordinal analysis, only meaningful for the priority target.
    ordinal = None
    if target == "priority":
        errors = D.priority_ordinal_errors(test[target], predictions)
        ordinal = {
            "mean_absolute_error": round(float(errors["signed_error"].abs().mean()), 4),
            "off_by_one": round(float((errors["signed_error"].abs() == 1).mean()), 4),
            "off_by_two_or_more": round(float((errors["signed_error"].abs() >= 2).mean()), 4),
            "over_estimated": int((errors["signed_error"] > 0).sum()),
            "under_estimated": int((errors["signed_error"] < 0).sum()),
        }

    # The worst confusions, as a table of (true, predicted) pairs.
    pairs = (
        pd.DataFrame({"true": test[target].values, "pred": predictions})
        .value_counts()
        .rename("count")
        .reset_index()
    )
    pairs = pairs[pairs["true"] != pairs["pred"]].head(15)

    mistakes = test[predictions != test[target]].copy()
    mistakes["predicted"] = predictions[predictions != test[target].values]
    sample = mistakes.head(n_examples)[["text", target, "predicted"]].to_dict("records")

    tail = long_tail_analysis(test[target], predictions, per_class)

    return {
        "language": language,
        "target": target,
        "n_train": len(train),
        "n_test": len(test),
        "n_classes": int(train[target].nunique()),
        "metrics": metrics,
        "per_class": per_class.reset_index().rename(columns={"index": "label"}).to_dict("records"),
        "confusion": confusion.to_dict(),
        "ordinal": ordinal,
        "long_tail": tail,
        "worst_confusions": pairs.to_dict("records"),
        "example_mistakes": sample,
    }


def render_report(result: dict, *, target: str, language: str) -> str:
    """Render one per-task error analysis as markdown."""
    lines = [
        f"# Error analysis - {target} ({language})",
        "",
        f"- Train / test: {result['n_train']} / {result['n_test']}",
        f"- Classes: {result['n_classes']}",
        f"- Macro-F1: {result['metrics']['f1_macro']}  "
        f"Accuracy: {result['metrics']['accuracy']}",
        "",
        "## Per class",
        "",
        pd.DataFrame(result["per_class"]).to_markdown(index=False),
        "",
    ]

    tail = result.get("long_tail")
    if tail:
        groups = tail["groups"]
        lines += [
            "## Long tail",
            "",
            f"Classes with at least {tail['head_support_threshold']} test examples are",
            "treated as the head; everything below that is the long tail.",
            "",
            "| Group | Classes | Test tickets | Share of test | Mean F1 | Worst F1 |",
            "|---|---|---|---|---|---|",
        ]
        for name in ("head", "mid", "tail"):
            group = groups[name]
            mean_f1 = group["mean_f1"]
            lines.append(
                f"| {name} | {group['n_classes']} | {group['support']} "
                f"| {group['share_of_test']:.1%} "
                f"| {mean_f1 if mean_f1 is not None else float('nan'):.4f} "
                f"| {group.get('min_f1', float('nan')) if mean_f1 is not None else float('nan'):.4f} |"
            )
        lines += [
            "",
            f"Macro-F1 over all classes is **{tail['macro_f1_all_classes']}**; over the head "
            f"classes alone it is **{tail['macro_f1_head_classes']}**. "
            f"{tail['errors_from_rare_classes']} of {tail['total_errors']} mistakes "
            f"({tail['share_of_errors_from_rare_classes']:.1%}) involve a rare class.",
            "",
        ]

    if result["ordinal"]:
        lines += [
            "## Ordinal error (priority is ordered, so distance matters)",
            "",
            "```json",
            json.dumps(result["ordinal"], indent=2),
            "```",
            "",
        ]
    lines += [
        "## Worst confusions",
        "",
        pd.DataFrame(result["worst_confusions"]).to_markdown(index=False),
        "",
        "## Example mistakes",
        "",
    ]
    for item in result["example_mistakes"]:
        lines.append(f"- **true:** {item[target]} | **predicted:** {item['predicted']}")
        lines.append(f"  > {str(item['text'])[:220]}")
        lines.append("")

    return "\n".join(lines)


def render_combined(results: list) -> str:
    """Render the combined error-analysis report across every task."""
    lines = [
        "# Error analysis",
        "",
        "Per-class reports, confusion analysis and the long-tail breakdown for",
        "every triage task. Every number here is produced by",
        "`python -m src.error_analysis`.",
        "",
        "## Summary",
        "",
        "| Task | Language | Classes | Train / test | Macro-F1 | Accuracy | Head macro-F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        tail = result.get("long_tail") or {}
        head = tail.get("macro_f1_head_classes")
        lines.append(
            f"| {result['target']} | {result['language']} | {result['n_classes']} "
            f"| {result['n_train']} / {result['n_test']} "
            f"| **{result['metrics']['f1_macro']}** | {result['metrics']['accuracy']} "
            f"| {head if head is not None else float('nan')} |"
        )
    lines.append("")

    for result in results:
        tail = result.get("long_tail") or {}
        groups = tail.get("groups", {})
        lines += [
            f"## {result['target']} ({result['language']})",
            "",
            f"Macro-F1 {result['metrics']['f1_macro']} over {result['n_classes']} classes; "
            f"accuracy {result['metrics']['accuracy']}.",
            "",
        ]
        if groups:
            lines += [
                "| Group | Classes | Test tickets | Share of test | Mean F1 |",
                "|---|---|---|---|---|",
            ]
            for name in ("head", "mid", "tail"):
                group = groups.get(name, {})
                mean_f1 = group.get("mean_f1")
                lines.append(
                    f"| {name} | {group.get('n_classes', 0)} | {group.get('support', 0)} "
                    f"| {group.get('share_of_test', 0.0):.1%} "
                    f"| {mean_f1 if mean_f1 is not None else float('nan'):.4f} |"
                )
            lines += [
                "",
                f"Macro-F1 over the head classes alone: "
                f"**{tail.get('macro_f1_head_classes')}** vs "
                f"**{tail.get('macro_f1_all_classes')}** over all classes.",
                "",
            ]
        if result.get("ordinal"):
            ordinal = result["ordinal"]
            lines += [
                "Priority is ordered, so the distance matters: mean absolute error "
                f"{ordinal['mean_absolute_error']} levels, "
                f"{ordinal['off_by_one']:.1%} off by one, "
                f"{ordinal['off_by_two_or_more']:.1%} off by two or more.",
                "",
            ]
        lines += [
            "Worst confusions:",
            "",
            pd.DataFrame(result["worst_confusions"]).head(8).to_markdown(index=False),
            "",
            f"Full breakdown: [`error_analysis_{result['target']}_{result['language']}.md`]"
            f"(error_analysis_{result['target']}_{result['language']}.md)",
            "",
        ]

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="de", choices=["de", "en"])
    parser.add_argument("--target", default="priority", choices=["priority", "queue"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument(
        "--all",
        action="store_true",
        help="run every task for both languages and write the combined report",
    )
    args = parser.parse_args()

    os.makedirs(ARTIFACTS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)

    jobs = (
        [("priority", "de"), ("priority", "en"), ("queue", "de"), ("queue", "en")]
        if args.all
        else [(args.target, args.language)]
    )

    combined = []
    for target, language in jobs:
        print(f"analysing {target} ({language}) ...")
        result = analyse(target=target, language=language, seed=args.seed,
                         n_examples=args.examples)

        stem = f"error_analysis_{target}_{language}"
        with open(os.path.join(ARTIFACTS, f"{stem}.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, default=str)

        report_path = os.path.join(REPORTS, f"{stem}.md")
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(render_report(result, target=target, language=language))

        print(f"wrote {report_path}")
        print(pd.DataFrame(result["per_class"]).to_string(index=False))
        combined.append(result)

    if args.all:
        combined_path = os.path.join(REPORTS, "error_analysis.md")
        with open(combined_path, "w", encoding="utf-8") as fh:
            fh.write(render_combined(combined))
        print(f"wrote {combined_path}")


if __name__ == "__main__":
    main()
