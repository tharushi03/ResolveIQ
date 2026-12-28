"""Calibration of the auto-routing threshold, shared by the product and the report.

The product abstains when it is not confident enough to route a ticket on its
own, and the report publishes the coverage/accuracy curve behind that
decision. Both have to use the *same* definition of "confident", otherwise the
threshold written in the report does not describe the behaviour of the shipped
code.

A ticket is auto-routed only when the priority *and* the routing queue are
confident, so the threshold is calibrated on that joint decision. Calibrating
each task separately would give two thresholds whose coverage multiplies,
which is confusing to explain and hard to tune.

Two things are chosen on a dedicated *calibration* split and then reported on
the held-out *test* split:

* which confidence rule to use (see :data:`src.models.JOINT_CONFIDENCE_RULES`),
* the threshold itself.

Picking either on the test set and then reporting test numbers would flatter
the result, because the published accuracy would be the best point on a curve
that was chosen after looking at the test labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import models as M

#: Threshold used when the curve cannot provide a usable value.
DEFAULT_ABSTAIN_THRESHOLD = 0.55

#: The coverage/accuracy targets the threshold is chosen against.
TARGET_ACCURACY = 0.80
MIN_COVERAGE = 0.40

#: Confidence rule used when calibration is switched off.
DEFAULT_RULE = "mean_norm"


@dataclass
class Calibration:
    """A calibrated threshold plus the curve it was picked from."""

    threshold: float
    coverage: float
    accuracy_on_kept: float
    reason: str
    rule: str = DEFAULT_RULE
    curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: The other rules that were considered, and how they scored.
    alternatives: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "coverage": self.coverage,
            "accuracy_on_kept": self.accuracy_on_kept,
            "reason": self.reason,
            "rule": self.rule,
            "alternatives": self.alternatives,
        }


def calibrate_joint_threshold(
    priority_model,
    queue_model,
    calib_df: pd.DataFrame,
    *,
    text_col: str = "text",
    target_accuracy: float = TARGET_ACCURACY,
    min_coverage: float = MIN_COVERAGE,
    fallback: float = DEFAULT_ABSTAIN_THRESHOLD,
    rules: tuple[str, ...] | None = None,
) -> Calibration:
    """Choose the confidence rule and the threshold on the calibration split.

    The rule and the threshold are both picked here, on data the models were
    not fitted on, so the numbers the report publishes on the test split are
    an honest estimate rather than the maximum of a curve.
    """
    proba_priority = priority_model.predict_proba(calib_df[text_col])
    proba_queue = queue_model.predict_proba(calib_df[text_col])

    candidates = {}
    for rule in (tuple(M.JOINT_CONFIDENCE_RULES) if rules is None else tuple(rules)):
        curve = M.joint_abstention_curve(
            calib_df["priority"],
            proba_priority,
            calib_df["queue"],
            proba_queue,
            classes_priority=priority_model.classes_,
            classes_queue=queue_model.classes_,
            rule=rule,
        )
        choice = M.choose_abstention_threshold(
            curve, target_accuracy=target_accuracy, min_coverage=min_coverage
        )
        if choice.get("threshold") is None:
            continue
        candidates[rule] = (choice, curve)

    if not candidates:
        return Calibration(
            threshold=float(fallback),
            coverage=float("nan"),
            accuracy_on_kept=float("nan"),
            reason="no usable threshold in the curve",
            curve=pd.DataFrame(),
        )

    # Prefer the rule with the best accuracy on the tickets it keeps; break
    # ties on how many tickets it keeps, so the more useful rule wins.
    def rank(item):
        rule, (choice, _) = item
        return (
            -float(choice.get("accuracy_on_kept", 0.0)),
            -float(choice.get("coverage", 0.0)),
            rule,
        )

    ranked = sorted(candidates.items(), key=rank)
    rule, (choice, curve) = ranked[0]

    calibration = Calibration(
        threshold=float(choice["threshold"]),
        coverage=float(choice.get("coverage", float("nan"))),
        accuracy_on_kept=float(choice.get("accuracy_on_kept", float("nan"))),
        reason=choice.get("reason", ""),
        rule=rule,
        curve=curve,
    )
    # Keep the runners-up so the report can show why this rule was chosen.
    calibration.alternatives = {
        other_rule: {
            "threshold": float(other_choice["threshold"]),
            "coverage": float(other_choice.get("coverage", float("nan"))),
            "accuracy_on_kept": float(other_choice.get("accuracy_on_kept", float("nan"))),
        }
        for other_rule, (other_choice, _) in ranked[1:]
    }
    return calibration


def evaluate_joint_decision(
    priority_model,
    queue_model,
    frame: pd.DataFrame,
    threshold: float,
    *,
    rule: str = DEFAULT_RULE,
    text_col: str = "text",
) -> dict:
    """Score a fixed threshold on held-out data.

    Reports the coverage and the accuracy on the tickets that were kept, plus
    the full curve, so the report can publish the trade-off rather than a
    single number.
    """
    proba_priority = priority_model.predict_proba(frame[text_col])
    proba_queue = queue_model.predict_proba(frame[text_col])

    curve = M.joint_abstention_curve(
        frame["priority"],
        proba_priority,
        frame["queue"],
        proba_queue,
        classes_priority=priority_model.classes_,
        classes_queue=queue_model.classes_,
        rule=rule,
    )

    confidence = M.joint_confidence(
        proba_priority,
        proba_queue,
        classes_priority=priority_model.classes_,
        classes_queue=queue_model.classes_,
        rule=rule,
    )
    keep = confidence >= threshold
    n_kept = int(keep.sum())

    pred_priority = M._top_class_predictions(
        proba_priority, frame["priority"].values, priority_model.classes_
    )
    pred_queue = M._top_class_predictions(
        proba_queue, frame["queue"].values, queue_model.classes_
    )
    both_correct = (pred_priority == frame["priority"].values) & (
        pred_queue == frame["queue"].values
    )

    return {
        "threshold": float(threshold),
        "rule": rule,
        "n_test": len(frame),
        "coverage": round(float(keep.mean()), 4),
        "accuracy_on_kept": (
            round(float(both_correct[keep].mean()), 4) if n_kept else float("nan")
        ),
        "accuracy_overall": round(float(both_correct.mean()), 4),
        "n_kept": n_kept,
        "n_handed_to_human": int((~keep).sum()),
        "curve": curve.to_dict("records"),
    }
