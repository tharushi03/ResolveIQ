"""Language ablation: does one joint model beat one model per language?

PROJECT_PLAN section 3.3 claims that the label space is language-dependent
and that "one 52-class model over the union mostly learns 'is this German?'".
That claim was reasoned from the label distributions, but no experiment tested
it. This module runs the experiment so the claim either stands on measured
numbers or falls.

Two comparisons are run for every task:

1. **Joint vs per-language.** A single model trained on the union of both
   languages, compared against the two per-language models on their own test
   splits. Macro-F1 is reported per language so the two designs are compared
   like for like.
2. **Language leakage.** How often does the joint model predict a
   German-only label for an English ticket? If the joint model really is
   learning the language rather than the topic, English tickets will attract
   German-only queues at a high rate.

The queue task is the sharpest case: English uses 10 queues, German uses 52,
and the English 10 are a subset of the German 52. A joint model therefore
has 42 classes that can never be correct for an English ticket.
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

#: Priorities that only ever occur for German tickets.
DE_ONLY_PRIORITIES = set(D.DE_ONLY_PRIORITIES)


def language_leakage(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    *,
    language: str,
    model=None,
) -> dict:
    """How often does a joint model reach for a label the language cannot have?

    For an English ticket, ``critical`` / ``very_low`` priority and the 42
    German-only queues are impossible answers. A joint model that has learned
    the topic rather than the language will not produce them; one that has
    learned the language will.
    """
    if language == "en":
        if target == "priority":
            impossible = set(DE_ONLY_PRIORITIES)
        else:
            impossible = set(
                train.loc[train["language"] == "de", "queue"].dropna().unique()
            ) - set(train.loc[train["language"] == "en", "queue"].dropna().unique())
    else:
        impossible = set()

    if model is None:
        model = M.tfidf_logreg()
        model.fit(train["text"], train[target])
    predictions = model.predict(test["text"])

    if not impossible:
        return {
            "target": target,
            "language": language,
            "n_test": len(test),
            "impossible_labels": [],
            "rate_impossible": None,
        }

    rate = float(pd.Series(predictions).isin(impossible).mean())
    return {
        "target": target,
        "language": language,
        "n_test": len(test),
        "impossible_labels": sorted(impossible),
        "n_impossible_labels": len(impossible),
        "rate_impossible": round(rate, 4),
    }


def run_ablation(
    *,
    seed: int = 42,
    quick: bool = False,
    tasks=("priority", "queue"),
) -> dict:
    """Run the joint-vs-per-language comparison for every task."""
    frame = D.load_dataset_a().frame
    if quick:
        frame = frame.sample(min(12000, len(frame)), random_state=seed).reset_index(drop=True)

    de = frame[frame["language"] == "de"].reset_index(drop=True)
    en = frame[frame["language"] == "en"].reset_index(drop=True)
    de_train, de_test = D.body_group_split(de, seed=seed)
    en_train, en_test = D.body_group_split(en, seed=seed)

    results: dict = {
        "config": {"seed": seed, "quick": quick},
        "n_rows": len(frame),
        "per_language": {},
        "joint": {},
        "leakage": [],
        "delta": {},
    }

    for target in tasks:
        # --- per-language reference numbers ---
        per_language = {}
        for name, (train, test) in (("de", (de_train, de_test)), ("en", (en_train, en_test))):
            scored = M.fit_and_evaluate(train, test, target, seed=seed)
            scored["n_classes"] = int(train[target].nunique())
            per_language[name] = scored
        results["per_language"][target] = per_language

        # --- one joint model over the union ---
        joint_train, joint_test = D.body_group_split(frame, seed=seed)
        joint_model = M.tfidf_logreg()
        joint_model.fit(joint_train["text"], joint_train[target])

        joint_results = {}
        for name, test in (("de", joint_test[joint_test["language"] == "de"]),
                           ("en", joint_test[joint_test["language"] == "en"])):
            if test.empty:
                continue
            predictions = joint_model.predict(test["text"])
            scored = M.classification_metrics(test[target], predictions)
            scored["n_test"] = len(test)
            scored["n_classes_trained"] = int(joint_train[target].nunique())
            joint_results[name] = scored
        results["joint"][target] = joint_results

        # --- how the two designs differ, per language ---
        delta = {}
        for name in ("de", "en"):
            separate = per_language.get(name, {}).get("f1_macro")
            joint = joint_results.get(name, {}).get("f1_macro")
            if separate is not None and joint is not None:
                delta[name] = {
                    "per_language_f1_macro": separate,
                    "joint_f1_macro": joint,
                    "delta_f1_macro": round(joint - separate, 4),
                    "per_language_wins": joint < separate,
                }
        results["delta"][target] = delta

        # --- language leakage from the joint model ---
        for name in ("de", "en"):
            test = joint_test[joint_test["language"] == name]
            if test.empty:
                continue
            results["leakage"].append(
                language_leakage(
                    frame, joint_train, test, target, language=name, model=joint_model
                )
            )
    return results


def build_markdown(results: dict) -> str:
    lines = [
        "# Language ablation: joint model vs one model per language",
        "",
        f"Seed {results['config']['seed']}, {results['n_rows']} rows.",
        "",
        "Each design is scored on the same test rows for its language, so the",
        "macro-F1 numbers are directly comparable.",
        "",
    ]

    for target, per_language in results["per_language"].items():
        joint = results["joint"].get(target, {})
        delta = results["delta"].get(target, {})
        lines += [
            f"## Task: {target}",
            "",
            "| Language | Separate model (macro-F1) | Joint model (macro-F1) | Delta | Separate wins |",
            "|---|---|---|---|---|",
        ]
        for language in ("de", "en"):
            separate = per_language.get(language, {}).get("f1_macro")
            joint_f1 = joint.get(language, {}).get("f1_macro")
            if separate is None or joint_f1 is None:
                continue
            difference = delta.get(language, {})
            lines.append(
                f"| {language} | {separate:.4f} | {joint_f1:.4f} "
                f"| {difference.get('delta_f1_macro', float('nan')):+.4f} "
                f"| {'yes' if difference.get('per_language_wins') else 'no'} |"
            )
        lines.append("")

    leakage = [row for row in results["leakage"] if row.get("rate_impossible") is not None]
    if leakage:
        lines += [
            "## Language leakage",
            "",
            "How often the joint model predicts a label that cannot be correct",
            "for the language of the ticket.",
            "",
            "| Task | Language | Impossible labels | Test tickets | Rate |",
            "|---|---|---|---|---|",
        ]
        for row in leakage:
            lines.append(
                f"| {row['target']} | {row['language']} | {row['n_impossible_labels']} "
                f"| {row['n_test']} | {row['rate_impossible']:.1%} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)

    results = run_ablation(seed=args.seed, quick=args.quick)

    with open(os.path.join(ARTIFACTS, "language_ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)

    report_path = os.path.join(REPORTS, "language_ablation.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(build_markdown(results))

    print(f"wrote {report_path}")
    print(json.dumps(results["delta"], indent=2))
    for row in results["leakage"]:
        if row.get("rate_impossible") is not None:
            print(
                f"leakage {row['target']} {row['language']}: "
                f"{row['rate_impossible']:.1%} of {row['n_test']} tickets"
            )


if __name__ == "__main__":
    main()
