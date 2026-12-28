"""Run the baseline experiments and write the results to artifacts/.

Usage (from the venv):
    python -m src.run_experiments --quick
    python -m src.run_experiments
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import calibration as C
from src import data as D
from src import models as M
from src import retrieval as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(ROOT, "artifacts")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small sample for a fast smoke test")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(ARTIFACTS, exist_ok=True)
    results: dict = {"config": {"quick": args.quick, "seed": args.seed}}

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    log("loading dataset A ...")
    ds_a = D.load_dataset_a()
    a = ds_a.frame
    log(f"dataset A: {a.shape}, dropped {ds_a.dropped_rows}")

    log("loading dataset B ...")
    b = D.load_dataset_b()
    log(f"dataset B: {b.shape}")

    if args.quick:
        a = a.sample(min(6000, len(a)), random_state=args.seed).reset_index(drop=True)
        b = b.sample(min(2000, len(b)), random_state=args.seed).reset_index(drop=True)
        log(f"quick mode -> A {a.shape}, B {b.shape}")

    results["dataset_a_shape"] = list(a.shape)
    results["dataset_b_shape"] = list(b.shape)
    results["dropped"] = ds_a.dropped_rows

    # ------------------------------------------------------------------
    # Label distributions (the EDA numbers for the report)
    # ------------------------------------------------------------------
    log("label distributions ...")
    dists = {}
    dists["A_priority"] = D.label_report(a, "priority").reset_index().to_dict("records")
    dists["A_queue"] = D.label_report(a, "queue").reset_index().to_dict("records")
    dists["A_language"] = D.label_report(a, "language").reset_index().to_dict("records")
    dists["A_priority_by_language"] = (
        pd.crosstab(a["language"], a["priority"]).to_dict()
    )
    dists["B_category"] = D.label_report(b, "category").reset_index().to_dict("records")
    dists["B_priority"] = D.label_report(b, "priority").reset_index().to_dict("records")
    results["label_distributions"] = dists

    # ------------------------------------------------------------------
    # Triage experiments
    # ------------------------------------------------------------------
    trials = []
    baselines = []

    def run(name: str, train: pd.DataFrame, test: pd.DataFrame, target: str, model=None) -> dict:
        log(f"  {name} / {target} ...")
        res = M.fit_and_evaluate(train, test, target, model=model, seed=args.seed)
        res["experiment"] = name
        trials.append(res)
        log(f"    -> {res}")
        return res

    def run_baselines(name: str, train: pd.DataFrame, test: pd.DataFrame, target: str) -> list:
        """Score the trivial and the alternative-model baselines on one task.

        A model that cannot beat the majority-class baseline has not learned
        anything, and the brief asks for a baseline comparison, so both are
        measured on the same split as the headline model.
        """
        rows = []
        majority = M.majority_class_baseline(test[target])
        row = {
            "experiment": name,
            "target": target,
            "model": "majority class",
            **M.classification_metrics(test[target], majority),
        }
        rows.append(row)
        log(f"  {name} / {target} / majority-class baseline -> {row}")

        svm = M.tfidf_svm()
        svm.fit(train["text"], train[target])
        predictions = svm.predict(test["text"])
        row = {
            "experiment": name,
            "target": target,
            "model": "TF-IDF + LinearSVC",
            **M.classification_metrics(test[target], predictions),
        }
        rows.append(row)
        log(f"  {name} / {target} / LinearSVC baseline -> {row}")
        return rows

    log("dataset A: priority (German, 5 levels incl. critical/very_low) ...")
    de = a[a["language"] == "de"].reset_index(drop=True)
    de_train, de_calib, de_test = D.body_group_split3(de, seed=args.seed)
    run("A_de", de_train, de_test, "priority")
    baselines += run_baselines("A_de", de_train, de_test, "priority")

    log("dataset A: priority (English, 3 levels) ...")
    en = a[a["language"] == "en"].reset_index(drop=True)
    en_train, en_calib, en_test = D.body_group_split3(en, seed=args.seed)
    run("A_en", en_train, en_test, "priority")
    baselines += run_baselines("A_en", en_train, en_test, "priority")

    log("dataset A: queue (German, 52 classes, long tail) ...")
    run("A_de", de_train, de_test, "queue")
    baselines += run_baselines("A_de", de_train, de_test, "queue")

    log("dataset A: queue (English, 10 classes) ...")
    run("A_en", en_train, en_test, "queue")
    baselines += run_baselines("A_en", en_train, en_test, "queue")

    log("dataset B: category (synthetic, 8 classes) ...")
    b_train, b_test = D.body_group_split(b, seed=args.seed)
    run("B", b_train, b_test, "category")
    baselines += run_baselines("B", b_train, b_test, "category")

    log("dataset B: priority (synthetic, 4 levels) ...")
    run("B", b_train, b_test, "priority")
    baselines += run_baselines("B", b_train, b_test, "priority")

    results["triage_results"] = trials
    results["baseline_results"] = baselines

    # ------------------------------------------------------------------
    # Cross-dataset transfer: synthetic dataset B <-> real Zenodo tickets
    # ------------------------------------------------------------------
    log("cross-dataset: synthetic B <-> real Zenodo tickets ...")
    zen_shared = None
    b_shared = None
    try:
        zen = D.load_zenodo()
        b_shared = b.copy()
        b_shared["topic"] = D.shared_topic_map(b_shared, D.SHARED_TOPIC_B)
        b_shared = b_shared.dropna(subset=["topic"]).reset_index(drop=True)
        zen_shared = zen.copy()
        zen_shared["topic"] = D.shared_topic_map(zen_shared, D.SHARED_TOPIC_ZENODO)
        zen_shared = zen_shared.dropna(subset=["topic"]).reset_index(drop=True)

        model = M.tfidf_logreg()
        model.fit(b_shared["text"], b_shared["topic"])
        pred = model.predict(zen_shared["text"])
        transfer = {
            "experiment": "transfer_B_to_Zenodo",
            "description": "train on synthetic HF dataset B, test on real Zenodo tickets",
            "n_train": len(b_shared),
            "n_test": len(zen_shared),
            "train_topics": sorted(b_shared["topic"].unique()),
            "test_topics": sorted(zen_shared["topic"].unique()),
            **M.classification_metrics(zen_shared["topic"], pred),
        }
        transfer["per_class"] = (
            M.per_class_table(
                zen_shared["topic"], pred, labels=sorted(zen_shared["topic"].unique())
            )
            .reset_index()
            .rename(columns={"index": "topic"})
            .to_dict("records")
        )
        results["cross_dataset"] = transfer
        log(f"    B -> Zenodo: {transfer}")
    except Exception as exc:  # pragma: no cover - reported, not fatal
        results["cross_dataset"] = {"error": str(exc)}
        log(f"    transfer failed: {exc}")

    # The reverse direction: real Zenodo -> synthetic B
    if zen_shared is not None and b_shared is not None:
        log("cross-dataset: train on real Zenodo -> test on synthetic B ...")
        try:
            model = M.tfidf_logreg()
            model.fit(zen_shared["text"], zen_shared["topic"])
            pred_b = model.predict(b_shared["text"])
            results["cross_dataset_reverse"] = {
                "experiment": "transfer_Zenodo_to_B",
                "description": "train on real Zenodo tickets, test on synthetic HF dataset B",
                "n_train": len(zen_shared),
                "n_test": len(b_shared),
                **M.classification_metrics(b_shared["topic"], pred_b),
            }
            log(f"    Zenodo -> B: {results['cross_dataset_reverse']}")
        except Exception as exc:  # pragma: no cover
            results["cross_dataset_reverse"] = {"error": str(exc)}
            log(f"    reverse transfer failed: {exc}")

    # ------------------------------------------------------------------
    # Calibration and abstention
    # ------------------------------------------------------------------
    log("calibration + abstention (A_de priority) ...")
    model = M.tfidf_logreg()
    model.fit(de_train["text"], de_train["priority"])
    proba = model.predict_proba(de_test["text"])
    curve = M.abstention_curve(de_test["priority"], proba, classes=model.classes_)
    results["abstention_A_de_priority"] = curve.to_dict("records")
    results["abstention_A_de_priority_table"] = curve.to_string(index=False)
    results["ece_A_de_priority"] = round(
        M.expected_calibration_error(de_test["priority"], proba, classes=model.classes_), 4
    )
    log(results["abstention_A_de_priority_table"])
    threshold_choice = M.choose_abstention_threshold(curve, target_accuracy=0.80, min_coverage=0.40)
    results["abstention_threshold_A_de_priority"] = threshold_choice
    log(f"chosen threshold (priority only): {threshold_choice}")

    # ------------------------------------------------------------------
    # Joint calibration: the decision the product actually makes.
    #
    # A ticket is auto-routed only when the priority *and* the queue are both
    # confident, so this is the curve that the abstention threshold in the
    # app is taken from. It is computed here with the same helper the
    # service uses (src/calibration.py) so the report and the product can
    # never drift apart.
    #
    # The confidence rule and the threshold are chosen on the calibration
    # split; the numbers below are then measured on the test split, which
    # neither the models nor the threshold have seen.
    # ------------------------------------------------------------------
    log("joint calibration (priority AND queue) for both languages ...")
    for language, train_frame, calib_frame, test_frame in (
        ("de", de_train, de_calib, de_test),
        ("en", en_train, en_calib, en_test),
    ):
        priority_model = M.tfidf_logreg().fit(train_frame["text"], train_frame["priority"])
        queue_model = M.tfidf_logreg().fit(train_frame["text"], train_frame["queue"])

        calibration = C.calibrate_joint_threshold(
            priority_model, queue_model, calib_frame
        )
        results[f"abstention_threshold_joint_A_{language}"] = calibration.to_dict()
        results[f"abstention_joint_A_{language}_calibration"] = calibration.curve.to_dict("records")
        log(f"  {language} (calibration split): {calibration.to_dict()}")

        evaluation = C.evaluate_joint_decision(
            priority_model,
            queue_model,
            test_frame,
            calibration.threshold,
            rule=calibration.rule,
        )
        results[f"abstention_joint_A_{language}"] = evaluation["curve"]
        results[f"abstention_joint_A_{language}_table"] = evaluation
        log(f"  {language} (test split): {evaluation['coverage']:.1%} coverage, "
            f"{evaluation['accuracy_on_kept']:.1%} accuracy on kept")

    # ------------------------------------------------------------------
    # Ordinal priority errors
    # ------------------------------------------------------------------
    errors = D.priority_ordinal_errors(de_test["priority"], model.predict(de_test["text"]))
    if len(errors):
        results["ordinal_error_A_de_priority"] = {
            "mean_signed_error": round(float(errors["signed_error"].mean()), 4),
            "mean_absolute_error": round(float(errors["signed_error"].abs().mean()), 4),
            "off_by_one": round(float((errors["signed_error"].abs() == 1).mean()), 4),
            "off_by_two_or_more": round(float((errors["signed_error"].abs() >= 2).mean()), 4),
        }

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    if not args.skip_retrieval:
        log("retrieval (semantic, SBERT) on dataset A ...")
        retr_frame = en if args.quick else a
        r_train, r_test = D.body_group_split(retr_frame, seed=args.seed)
        try:
            results["retrieval_semantic"] = R.evaluate_retrieval_semantic(
                r_train, r_test, method="sbert", top_k=10,
                max_corpus=3000 if args.quick else 20000,
                threshold=0.80,
            )
            log(f"    -> {results['retrieval_semantic']}")
        except Exception as exc:  # pragma: no cover
            results["retrieval_semantic"] = {"error": str(exc)}
            log(f"    retrieval failed: {exc}")

    # ------------------------------------------------------------------
    # Language ablation: joint model vs one model per language
    # ------------------------------------------------------------------
    log("language ablation (joint vs per-language) ...")
    try:
        from src import ablation as ABL

        results["language_ablation"] = ABL.run_ablation(seed=args.seed, quick=args.quick)
        log(f"    delta: {results['language_ablation']['delta']}")
    except Exception as exc:  # pragma: no cover - reported, not fatal
        results["language_ablation"] = {"error": str(exc)}
        log(f"    ablation failed: {exc}")

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------
    out_path = os.path.join(ARTIFACTS, "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    log(f"wrote {out_path}")

    pd.DataFrame(trials).to_csv(os.path.join(ARTIFACTS, "triage_results.csv"), index=False)
    if baselines:
        pd.DataFrame(baselines).to_csv(
            os.path.join(ARTIFACTS, "baseline_results.csv"), index=False
        )
    log("done.")


if __name__ == "__main__":
    main()
