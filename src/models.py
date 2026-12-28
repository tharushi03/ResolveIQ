"""Baseline models and the evaluation metrics used across the project.

Every number reported in the write-up comes from these functions so the
report and the code can never disagree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def tfidf_svm(**kwargs) -> Pipeline:
    """TF-IDF (word 1-2 grams) into a linear SVM."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
        LinearSVC(class_weight="balanced", max_iter=5000, **kwargs),
    )


def tfidf_logreg(C: float = 4.0, **kwargs) -> Pipeline:
    """TF-IDF into logistic regression.

    Logistic regression is kept alongside the SVM because it yields
    probabilities, which the calibration and abstention work needs.
    """
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=3000, solver="lbfgs", **kwargs
        ),
    )


def majority_class_baseline(y_true) -> np.ndarray:
    """Predict the most frequent label for every ticket.

    The trivial reference point. Any real model has to beat this to be worth
    anything, and on an imbalanced task it is surprisingly hard to beat.
    """
    values = pd.Series(list(y_true))
    if values.empty:
        return np.array([], dtype=object)
    majority = values.value_counts().idxmax()
    return np.full(len(values), majority, dtype=object)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def choose_abstention_threshold(
    curve: pd.DataFrame,
    *,
    target_accuracy: float | None = None,
    min_coverage: float = 0.5,
) -> dict:
    """Pick an abstention threshold from a coverage/accuracy curve.

    With ``target_accuracy`` the lowest threshold that reaches the target
    accuracy is chosen, as long as it keeps at least ``min_coverage`` of the
    tickets. Without it, the threshold that maximises accuracy is used, but
    only if it keeps at least ``min_coverage``.

    Returns the chosen threshold plus the reasoning.
    """
    usable = curve[curve["n_kept"] > 0].copy() if "n_kept" in curve.columns else curve.copy()
    if usable.empty:
        return {"threshold": None, "reason": "no usable rows in the curve"}

    if target_accuracy is not None:
        reaching = usable[usable["accuracy_on_kept"] >= target_accuracy]
        candidates = reaching[reaching["coverage"] >= min_coverage]
        if not candidates.empty:
            chosen = candidates.sort_values(["threshold", "coverage"]).iloc[0]
            return {
                "threshold": float(chosen["threshold"]),
                "coverage": float(chosen["coverage"]),
                "accuracy_on_kept": float(chosen["accuracy_on_kept"]),
                "reason": (
                    f"lowest threshold reaching {target_accuracy:.0%} accuracy "
                    f"while keeping {chosen['coverage']:.0%} of tickets"
                ),
            }

    eligible = usable[usable["coverage"] >= min_coverage]
    if eligible.empty:
        eligible = usable
    best = eligible.loc[eligible["accuracy_on_kept"].idxmax()]
    return {
        "threshold": float(best["threshold"]),
        "coverage": float(best["coverage"]),
        "accuracy_on_kept": float(best["accuracy_on_kept"]),
        "reason": (
            f"highest accuracy ({best['accuracy_on_kept']:.0%}) among thresholds "
            f"that keep at least {min_coverage:.0%} of tickets"
        ),
    }


def excess_over_chance(p_max, n_classes: int) -> np.ndarray:
    """Rescale confidence so models with different label spaces are comparable.

    A 52-class model has to spread its probability mass over 52 classes, so
    its maximum probability is mechanically lower than that of a 5-class
    model, no matter how much better it actually is. Comparing the two raw
    numbers is therefore meaningless.

    The fix is to measure confidence as *excess over chance*. Random guessing
    on K classes scores 1/K, so the confidence of a prediction is rescaled to

        (p - 1/K) / (1 - 1/K)

    which is 0 for a guess and 1 for certainty. Two models can then be
    compared on the same scale.

    ``p_max`` is the maximum class probability, either as a scalar or as an
    array of one value per prediction.
    """
    p_max = np.asarray(p_max, dtype=float)
    if n_classes <= 1:
        return np.clip(p_max, 0.0, 1.0)
    chance = 1.0 / n_classes
    normalised = (p_max - chance) / (1.0 - chance)
    return np.clip(normalised, 0.0, 1.0)


def _rule_raw_min(p_priority, p_queue, *_):
    """The weakest of the two raw confidences."""
    return np.minimum(p_priority, p_queue)


def _rule_raw_mean(p_priority, p_queue, *_):
    """The average of the two raw confidences."""
    return (p_priority + p_queue) / 2.0


def _rule_norm_min(p_priority, p_queue, k_priority, k_queue):
    """The weakest of the two confidences, each rescaled to excess over chance."""
    return np.minimum(
        excess_over_chance(p_priority, k_priority),
        excess_over_chance(p_queue, k_queue),
    )


def _rule_mean_norm(p_priority, p_queue, k_priority, k_queue):
    """The average of the two confidences, each rescaled to excess over chance.

    This is the default. Averaging beats taking the weakest: the two errors
    are largely independent, so a ticket that is moderately confident about
    both is usually right about both, and demanding that *both* be near
    certain throws away most of the coverage for very little extra accuracy.
    """
    return (
        excess_over_chance(p_priority, k_priority)
        + excess_over_chance(p_queue, k_queue)
    ) / 2.0


def _rule_geom_norm(p_priority, p_queue, k_priority, k_queue):
    """The geometric mean of the two normalised confidences."""
    a = excess_over_chance(p_priority, k_priority)
    b = excess_over_chance(p_queue, k_queue)
    return np.sqrt(np.clip(a * b, 0.0, 1.0))


def _rule_harm_norm(p_priority, p_queue, k_priority, k_queue):
    """The harmonic mean of the two normalised confidences."""
    a = excess_over_chance(p_priority, k_priority)
    b = excess_over_chance(p_queue, k_queue)
    return 2.0 * a * b / np.clip(a + b, 1e-12, None)


#: The confidence rules the calibration is allowed to choose between.
#:
#: Which one is best is an empirical question, so the rule is selected on a
#: calibration split and the winner is reported alongside the numbers.
JOINT_CONFIDENCE_RULES = {
    "raw_min": _rule_raw_min,
    "raw_mean": _rule_raw_mean,
    "norm_min": _rule_norm_min,
    "mean_norm": _rule_mean_norm,
    "geom_norm": _rule_geom_norm,
    "harm_norm": _rule_harm_norm,
}


def combine_confidences(
    p_priority,
    p_queue,
    k_priority: int,
    k_queue: int,
    *,
    rule: str = "mean_norm",
) -> np.ndarray:
    """Combine two models' confidences under one rule.

    Works on the raw maximum probabilities plus the size of each label space,
    which is all the calibration and the runtime decision both have.
    """
    if rule not in JOINT_CONFIDENCE_RULES:
        raise ValueError(
            f"unknown confidence rule: {rule!r}; "
            f"expected one of {sorted(JOINT_CONFIDENCE_RULES)}"
        )
    p_priority = np.asarray(p_priority, dtype=float)
    p_queue = np.asarray(p_queue, dtype=float)
    return JOINT_CONFIDENCE_RULES[rule](p_priority, p_queue, k_priority, k_queue)


def joint_confidence(
    proba_priority: np.ndarray,
    proba_queue: np.ndarray,
    *,
    classes_priority=None,
    classes_queue=None,
    rule: str = "mean_norm",
) -> np.ndarray:
    """Confidence that a ticket can be auto-routed, on one comparable scale.

    Both models have to be right for the ticket to be routed correctly, so
    their confidences are combined under one rule. ``mean_norm`` (the
    default) averages the two confidences after each has been rescaled to
    excess over chance, which puts a 5-class model and a 52-class model on
    the same scale.
    """
    proba_priority = np.asarray(proba_priority, dtype=float)
    proba_queue = np.asarray(proba_queue, dtype=float)

    k_priority = (
        len(classes_priority) if classes_priority is not None else proba_priority.shape[1]
    )
    k_queue = len(classes_queue) if classes_queue is not None else proba_queue.shape[1]

    return combine_confidences(
        proba_priority.max(axis=1),
        proba_queue.max(axis=1),
        k_priority,
        k_queue,
        rule=rule,
    )


def joint_abstention_curve(
    y_true_priority,
    proba_priority,
    y_true_queue,
    proba_queue,
    *,
    classes_priority=None,
    classes_queue=None,
    thresholds: np.ndarray | None = None,
    rule: str = "mean_norm",
) -> pd.DataFrame:
    """Coverage/accuracy curve for the *joint* auto-routing decision.

    The product auto-routes a ticket only when it is confident about both the
    priority and the routing queue. This curve therefore measures the
    confidence of the two predictions together and counts a ticket as correct
    only when **both** predictions are right.

    Calibrating on the joint decision avoids the confusion of two separate
    thresholds, whose coverage multiplies rather than adds.
    """
    y_true_priority = np.asarray(y_true_priority)
    y_true_queue = np.asarray(y_true_queue)
    proba_priority = np.asarray(proba_priority)
    proba_queue = np.asarray(proba_queue)

    pred_priority = _top_class_predictions(proba_priority, y_true_priority, classes_priority)
    pred_queue = _top_class_predictions(proba_queue, y_true_queue, classes_queue)

    joint_correct = (pred_priority == y_true_priority) & (pred_queue == y_true_queue)

    confidence = joint_confidence(
        proba_priority,
        proba_queue,
        classes_priority=classes_priority,
        classes_queue=classes_queue,
        rule=rule,
    )

    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 21)

    rows = []
    for t in thresholds:
        keep = confidence >= t
        n_keep = int(keep.sum())
        rows.append(
            {
                "threshold": round(float(t), 3),
                "coverage": round(float(keep.mean()), 4),
                "accuracy_on_kept": (
                    round(float(joint_correct[keep].mean()), 4) if n_keep else np.nan
                ),
                "n_kept": n_keep,
                "n_handed_to_human": int((~keep).sum()),
            }
        )
    return pd.DataFrame(rows)


def classification_metrics(y_true, y_pred, *, average: str = "macro") -> dict:
    """Accuracy plus precision/recall/F1 for the requested average."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        f"precision_{average}": round(float(precision_score(y_true, y_pred, average=average, zero_division=0)), 4),
        f"recall_{average}": round(float(recall_score(y_true, y_pred, average=average, zero_division=0)), 4),
        f"f1_{average}": round(float(f1_score(y_true, y_pred, average=average, zero_division=0)), 4),
    }


def _top_class_predictions(proba: np.ndarray, y_true, classes=None) -> np.ndarray:
    """Map the arg-max of each probability row onto the label of that class.

    ``proba.argmax`` gives a column index, which is only the label itself
    when the classes happen to be 0..n-1. Without this mapping every
    comparison against a string label is silently False.
    """
    proba = np.asarray(proba)
    predictions = proba.argmax(axis=1)
    if classes is not None:
        classes = np.asarray(classes)
        return classes[predictions]
    y_true = np.asarray(y_true)
    if np.issubdtype(y_true.dtype, np.integer) and y_true.size and y_true.max() < proba.shape[1]:
        return predictions
    raise ValueError(
        "classes must be passed when the labels are not integer class indices"
    )


def expected_calibration_error(
    y_true, proba: np.ndarray, *, classes=None, n_bins: int = 10
) -> float:
    """Expected Calibration Error of the top-1 predicted probability.

    Compares the confidence of the predicted class against how often that
    class is actually correct, in equal-width probability bins.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.size == 0:
        return float("nan")

    confidence = proba.max(axis=1)
    predictions = _top_class_predictions(proba, y_true, classes)
    correct = (predictions == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def abstention_curve(
    y_true,
    proba: np.ndarray,
    *,
    classes=None,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Coverage / accuracy trade-off when low-confidence tickets are passed to a human.

    At threshold ``t`` only predictions with confidence >= ``t`` are kept.
    Coverage is the share of tickets kept; accuracy is measured on those.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    confidence = proba.max(axis=1)
    predictions = _top_class_predictions(proba, y_true, classes)

    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 21)

    rows = []
    for t in thresholds:
        keep = confidence >= t
        n_keep = int(keep.sum())
        rows.append(
            {
                "threshold": round(float(t), 3),
                "coverage": round(float(keep.mean()), 4),
                "accuracy_on_kept": (
                    round(float((predictions[keep] == y_true[keep]).mean()), 4) if n_keep else np.nan
                ),
                "n_kept": n_keep,
                "n_handed_to_human": int((~keep).sum()),
            }
        )
    return pd.DataFrame(rows)


def per_class_table(y_true, y_pred, *, labels=None) -> pd.DataFrame:
    """Per-class precision/recall/F1 with the support column."""
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    return pd.DataFrame(
        {
            "precision": precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
            "recall": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
            "f1": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
            "support": [int((np.asarray(y_true) == label).sum()) for label in labels],
        },
        index=labels,
    ).round(4)


def confusion_table(y_true, y_pred, *, labels=None) -> pd.DataFrame:
    """Confusion matrix with the true class down the rows."""
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    return pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[f"true:{label}" for label in labels],
        columns=[f"pred:{label}" for label in labels],
    )


def fit_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    *,
    text_col: str = "text",
    model: Pipeline | None = None,
    seed: int = 42,
) -> dict:
    """Fit a model on the training split and score it on the held-out split."""
    model = model or tfidf_logreg()
    model.fit(train_df[text_col], train_df[target])
    predictions = model.predict(test_df[text_col])

    result = classification_metrics(test_df[target], predictions)
    result.update(
        {
            "target": target,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_classes": int(train_df[target].nunique()),
        }
    )

    if hasattr(model[-1], "predict_proba"):
        proba = model.predict_proba(test_df[text_col])
        result["ece"] = round(
            expected_calibration_error(test_df[target], proba, classes=model.classes_), 4
        )
        result["log_loss"] = round(float(log_loss(test_df[target], proba, labels=model.classes_)), 4)

    return result


def cross_val_macro_f1(
    df: pd.DataFrame,
    target: str,
    *,
    text_col: str = "text",
    model: Pipeline | None = None,
    cv: int = 5,
    seed: int = 42,
) -> float:
    """Mean macro-F1 over a k-fold split, for quick model comparison."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    model = model or tfidf_logreg()
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = cross_val_score(
        model, df[text_col], df[target], cv=splitter, scoring="f1_macro", n_jobs=-1
    )
    return float(scores.mean())
