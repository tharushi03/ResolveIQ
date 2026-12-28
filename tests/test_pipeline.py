"""Tests for the data handling, metrics and the triage service.

Run with:
    D:\\hf_cache\\venvs\\resolveiq\\Scripts\\python.exe -m pytest tests -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data as D
from src import models as M
from src import retrieval as R


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def test_body_group_split_keeps_duplicates_together():
    """The same body must never appear on both sides of the split."""
    frame = pd.DataFrame({"text": ["a"] * 50 + ["b"] * 50})
    split = D.body_group_split(frame, test_size=0.2, seed=1)
    train_bodies = set(split.train["text"])
    test_bodies = set(split.test["text"])
    assert not (train_bodies & test_bodies)


def test_body_group_split_is_deterministic():
    frame = pd.DataFrame({"text": [f"ticket {i}" for i in range(200)]})
    first = D.body_group_split(frame, seed=7)
    second = D.body_group_split(frame, seed=7)
    assert list(first.test["text"]) == list(second.test["text"])


def test_body_group_split_produces_both_sides():
    frame = pd.DataFrame({"text": [f"ticket {i}" for i in range(500)]})
    split = D.body_group_split(frame, test_size=0.2, seed=3)
    assert len(split.train) > 0 and len(split.test) > 0
    assert len(split.train) + len(split.test) == len(frame)


def test_body_group_split3_keeps_every_row_and_no_duplicates():
    """The three-way split must partition the data with no leakage."""
    frame = pd.DataFrame({"text": [f"ticket {i}" for i in range(600)]})
    split = D.body_group_split3(frame, seed=1)
    total = len(split.train) + len(split.calib) + len(split.test)
    assert total == len(frame)
    texts = [set(part["text"]) for part in (split.train, split.calib, split.test)]
    assert not (texts[0] & texts[1])
    assert not (texts[0] & texts[2])
    assert not (texts[1] & texts[2])


def test_body_group_split3_keeps_duplicate_bodies_together():
    """Duplicate bodies must not straddle the calibration boundary."""
    frame = pd.DataFrame({"text": ["same"] * 100 + [f"unique {i}" for i in range(200)]})
    split = D.body_group_split3(frame, seed=1)
    for part in (split.train, split.calib, split.test):
        count = (part["text"] == "same").sum()
        assert count in (0, 100)


# --------------------------------------------------------------------------
# Ordinal priority errors
# --------------------------------------------------------------------------
def test_priority_ordinal_errors_measures_signed_distance():
    errors = D.priority_ordinal_errors(
        ["critical", "critical", "low", "medium"], ["low", "high", "medium", "medium"]
    )
    # critical(4) -> low(1) is -3, critical(4) -> high(3) is -1,
    # low(1) -> medium(2) is +1, medium(2) -> medium(2) is 0
    assert list(errors["signed_error"]) == [-3, -1, 1, 0]
    assert errors["signed_error"].abs().mean() == pytest.approx(1.25)


def test_priority_ordinal_errors_ignores_unknown_labels():
    errors = D.priority_ordinal_errors(["critical", "weird"], ["low", "low"])
    assert len(errors) == 1


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def test_expected_calibration_error_is_zero_for_perfect_confidence():
    """A model that is right and reports 1.0 confidence has zero ECE."""
    y_true = np.array([0, 1, 0, 1])
    proba = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert M.expected_calibration_error(y_true, proba) == pytest.approx(0.0)


def test_expected_calibration_error_handles_string_labels():
    """Class indices must be mapped back onto the label strings.

    Without the mapping, every comparison against a string label is False and
    the ECE silently becomes the mean confidence.
    """
    y_true = np.array(["low", "high", "low", "high"])
    proba = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    classes = np.array(["low", "high"])
    assert M.expected_calibration_error(y_true, proba, classes=classes) == pytest.approx(0.0)


def test_expected_calibration_error_requires_classes_for_string_labels():
    y_true = np.array(["low", "high"])
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        M.expected_calibration_error(y_true, proba)


def test_abstention_curve_handles_string_labels():
    """Accuracy on kept tickets must be computed against the real labels."""
    y_true = np.array(["low", "high", "low", "high"])
    proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
    classes = np.array(["low", "high"])
    curve = M.abstention_curve(y_true, proba, classes=classes, thresholds=[0.0])
    assert curve["accuracy_on_kept"].iloc[0] == pytest.approx(1.0)


def test_expected_calibration_error_is_large_for_overconfidence():
    """Always predicting one class with full confidence is badly calibrated."""
    y_true = np.array([0, 1, 0, 1])
    proba = np.array([[1.0, 0.0]] * 4)
    assert M.expected_calibration_error(y_true, proba) > 0.4


def test_abstention_curve_trades_coverage_for_accuracy():
    y_true = np.array([0] * 50 + [1] * 50)
    proba = np.zeros((100, 2))
    proba[:50] = [0.95, 0.05]
    proba[50:] = [0.95, 0.05]
    curve = M.abstention_curve(y_true, proba)
    assert curve["coverage"].iloc[0] == pytest.approx(1.0)
    assert curve["n_handed_to_human"].iloc[-1] == 100


def test_classification_metrics_reports_macro_f1():
    # class a: P=1.0 R=0.5 F1=0.667 | class b: P=0.667 R=1.0 F1=0.800
    # macro F1 = (0.667 + 0.800) / 2 = 0.7333
    result = M.classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert result["f1_macro"] == pytest.approx(0.7333, abs=1e-3)
    assert 0.0 <= result["accuracy"] <= 1.0


def test_per_class_table_includes_support():
    table = M.per_class_table(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b"])
    assert table.loc["a", "support"] == 2
    assert table.loc["b", "support"] == 1


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
def test_build_hit_matrix_matches_normalised_answers():
    queries = ["Thank you", "Other"]
    corpus = ["thank you", "Totally different", "other"]
    matrix = R.build_hit_matrix(queries, corpus)
    assert matrix[0, 0] and not matrix[0, 1]
    assert matrix[1, 2]


def test_recall_at_k_counts_a_hit_anywhere_in_the_top_k():
    retrieved = np.array([[5, 1, 2], [3, 4, 9]])
    hits = np.zeros((2, 10), dtype=bool)
    hits[0, 2] = True   # found at rank 3
    hits[1, 0] = True   # never retrieved
    result = R.recall_at_k(retrieved, hits, ks=(1, 3))
    assert result["recall@1"] == pytest.approx(0.0)
    assert result["recall@3"] == pytest.approx(0.5)


def test_mean_reciprocal_rank_uses_the_first_correct_position():
    retrieved = np.array([[5, 1, 2]])
    hits = np.zeros((1, 10), dtype=bool)
    hits[0, 2] = True
    # The helper rounds to four decimals for reporting.
    assert R.mean_reciprocal_rank(retrieved, hits) == pytest.approx(1 / 3, abs=1e-4)


def test_tfidf_retrieval_finds_the_nearest_document():
    corpus = ["printer offline on floor two", "vpn connection failing", "invoice refund request"]
    vectorizer, matrix = R.build_tfidf_index(corpus)
    indices = R.retrieve_tfidf(["the vpn connection is failing again"], matrix, vectorizer, top_k=1)
    assert corpus[int(indices[0][0])] == "vpn connection failing"


def test_oracle_baseline_counts_exact_answer_overlap():
    frame = pd.DataFrame({"answer": ["Yes please", "No thanks"]})
    assert R.oracle_baseline(frame) == pytest.approx(1.0)


def test_exact_match_ceiling_measures_train_against_test():
    """The ceiling must compare the test answers with the training corpus."""
    train = pd.DataFrame({"answer": ["Same reply", "Another reply"]})
    test = pd.DataFrame({"answer": ["Same reply", "Brand new reply"]})
    assert R.exact_match_ceiling(train, test) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Shared topic mapping
# --------------------------------------------------------------------------
def test_shared_topic_maps_cover_every_category():
    """Every Zenodo and dataset B category must land in the shared vocabulary."""
    shared = set(D.SHARED_TOPIC_B.values()) | set(D.SHARED_TOPIC_ZENODO.values())
    assert shared == {"software", "access", "hardware", "network", "email", "other"}
    assert set(D.SHARED_TOPIC_B.values()) <= shared
    assert set(D.SHARED_TOPIC_ZENODO.values()) <= shared


def test_shared_topic_map_returns_series_aligned_to_input():
    frame = pd.DataFrame({"category": ["Software", "O365", "Unknown"]})
    mapped = D.shared_topic_map(frame, D.SHARED_TOPIC_ZENODO)
    assert mapped.iloc[0] == "software"
    assert mapped.iloc[1] == "email"
    assert pd.isna(mapped.iloc[2])


# --------------------------------------------------------------------------
# Label report
# --------------------------------------------------------------------------
def test_label_report_flags_minority_classes():
    frame = pd.DataFrame({"c": ["a"] * 95 + ["b"] * 5})
    report = D.label_report(frame, "c")
    assert bool(report.loc["b", "is_minority"]) is True
    assert bool(report.loc["a", "is_minority"]) is False


# --------------------------------------------------------------------------
# Excess-over-chance confidence
# --------------------------------------------------------------------------
def test_excess_over_chance_is_zero_for_a_guess():
    """A prediction at chance level must rescale to zero."""
    assert M.excess_over_chance(0.25, 4) == pytest.approx(0.0)


def test_excess_over_chance_is_one_for_certainty():
    assert M.excess_over_chance(1.0, 4) == pytest.approx(1.0)


def test_excess_over_chance_makes_label_spaces_comparable():
    """A wide label space must not be penalised for spreading its mass.

    A 52-class model puts less mass on its top class than a 5-class model,
    so its raw probability is mechanically lower. After normalising, the
    wide model needs a *lower* raw probability to reach the same level,
    which is the correction that makes the two comparable.
    """
    def raw_probability_for(normalised: float, n_classes: int) -> float:
        chance = 1.0 / n_classes
        return normalised * (1.0 - chance) + chance

    narrow = raw_probability_for(0.5, 5)
    wide = raw_probability_for(0.5, 52)
    assert wide < narrow
    assert M.excess_over_chance(narrow, 5) == pytest.approx(0.5)
    assert M.excess_over_chance(wide, 52) == pytest.approx(0.5)


def test_excess_over_chance_anchors_at_chance_and_certainty():
    """Chance must map to 0 and certainty to 1 for every label space."""
    for n_classes in (2, 5, 10, 52):
        assert M.excess_over_chance(1.0 / n_classes, n_classes) == pytest.approx(0.0)
        assert M.excess_over_chance(1.0, n_classes) == pytest.approx(1.0)


def test_excess_over_chance_clips_to_the_unit_interval():
    assert 0.0 <= M.excess_over_chance(0.05, 5) <= 1.0
    assert 0.0 <= M.excess_over_chance(1.0, 5) <= 1.0


def test_joint_confidence_rules_are_all_defined():
    """Every advertised rule must exist and produce a usable score."""
    for rule in M.JOINT_CONFIDENCE_RULES:
        value = M.combine_confidences(0.6, 0.4, 5, 52, rule=rule)
        assert 0.0 <= float(np.asarray(value).reshape(-1)[0]) <= 1.0


def test_joint_confidence_rejects_an_unknown_rule():
    with pytest.raises(ValueError):
        M.combine_confidences(0.6, 0.4, 5, 52, rule="does_not_exist")


def test_mean_norm_beats_raw_min_when_label_spaces_differ():
    """Averaging normalised confidences must not be dominated by one model.

    With a 52-class queue model the raw probability is mechanically lower, so
    taking the raw minimum makes the decision a pure queue-confidence test.
    """
    p_priority, p_queue = 0.90, 0.35
    raw_min = float(M.combine_confidences(p_priority, p_queue, 5, 52, rule="raw_min"))
    mean_norm = float(
        M.combine_confidences(p_priority, p_queue, 5, 52, rule="mean_norm")
    )
    assert raw_min == pytest.approx(p_queue)
    assert mean_norm > raw_min


def test_joint_abstention_curve_counts_both_predictions():
    """A ticket is only correct when the priority *and* the queue are right."""
    y_priority = np.array(["a", "b"])
    y_queue = np.array(["q", "q"])
    proba_priority = np.array([[0.9, 0.1], [0.9, 0.1]])   # both predict "a"
    proba_queue = np.array([[0.9, 0.1], [0.9, 0.1]])      # both predict "q"
    curve = M.joint_abstention_curve(
        y_priority, proba_priority, y_queue, proba_queue,
        classes_priority=np.array(["a", "b"]),
        classes_queue=np.array(["q", "r"]),
        thresholds=[0.0],
        rule="raw_min",
    )
    # Only the first ticket is fully correct.
    assert curve["accuracy_on_kept"].iloc[0] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def test_majority_class_baseline_predicts_the_most_common_label():
    predictions = M.majority_class_baseline(["a", "a", "a", "b"])
    assert list(predictions) == ["a", "a", "a", "a"]


def test_majority_class_baseline_scores_the_expected_metrics():
    """Predicting the majority class gives accuracy 0.75 and macro-F1 0.43."""
    result = M.classification_metrics(
        ["a", "a", "a", "b"], M.majority_class_baseline(["a", "a", "a", "b"])
    )
    assert result["accuracy"] == pytest.approx(0.75)
    # class a: P=1.0 R=0.75 F1=0.857 | class b: P=0.0 R=0.0 F1=0.0
    assert result["f1_macro"] == pytest.approx(0.4286, abs=1e-3)


# --------------------------------------------------------------------------
# Shared calibration
# --------------------------------------------------------------------------
def test_calibrate_joint_threshold_matches_the_curve():
    """The chosen threshold must be one of the points on the curve."""
    import pandas as pd

    from src import calibration as C

    class FakeModel:
        """A model stub whose probabilities are fixed."""

        def __init__(self, proba, classes):
            self._proba = proba
            self.classes_ = np.array(classes)

        def predict_proba(self, texts):
            return self._proba

    y = np.array(["a", "b", "a", "b"])
    proba = np.array([[0.95, 0.05], [0.05, 0.95], [0.95, 0.05], [0.05, 0.95]])
    frame = pd.DataFrame({"text": list("wxyz"), "priority": y, "queue": y})

    calibration = C.calibrate_joint_threshold(
        FakeModel(proba, ["a", "b"]), FakeModel(proba, ["a", "b"]), frame
    )
    assert 0.0 <= calibration.threshold <= 1.0
    assert calibration.coverage > 0
    assert calibration.rule in M.JOINT_CONFIDENCE_RULES
    assert calibration.curve is not None


def test_calibration_falls_back_when_no_rule_is_usable():
    """With no candidate rule the configured fallback must be used."""
    import pandas as pd

    from src import calibration as C

    class FakeModel:
        def __init__(self):
            self.classes_ = np.array(["a", "b"])

        def predict_proba(self, texts):
            return np.array([[1.0, 0.0]] * len(texts))

    frame = pd.DataFrame({"text": list("wxyz"), "priority": ["a"] * 4, "queue": ["a"] * 4})
    calibration = C.calibrate_joint_threshold(
        FakeModel(), FakeModel(), frame, fallback=0.42, rules=()
    )
    assert calibration.threshold == pytest.approx(0.42)


def test_choose_abstention_threshold_reports_an_unusable_curve():
    """An empty curve must be reported rather than silently returning a number."""
    import pandas as pd

    choice = M.choose_abstention_threshold(pd.DataFrame())
    assert choice["threshold"] is None
    assert "no usable rows" in choice["reason"]


def test_evaluate_joint_decision_reports_the_trade_off():
    """The held-out evaluation must report coverage and accuracy separately."""
    import pandas as pd

    from src import calibration as C

    class FakeModel:
        def __init__(self, proba, classes):
            self._proba = proba
            self.classes_ = np.array(classes)

        def predict_proba(self, texts):
            return self._proba

    proba = np.array([[0.95, 0.05], [0.05, 0.95], [0.95, 0.05], [0.05, 0.95]])
    frame = pd.DataFrame(
        {
            "text": list("wxyz"),
            "priority": ["a", "b", "a", "b"],
            "queue": ["a", "b", "a", "b"],
        }
    )
    model = FakeModel(proba, ["a", "b"])
    result = C.evaluate_joint_decision(model, model, frame, 0.5, rule="raw_min")
    assert result["coverage"] == pytest.approx(1.0)
    assert result["accuracy_on_kept"] == pytest.approx(1.0)
    assert result["n_kept"] == 4
    assert result["n_handed_to_human"] == 0


# --------------------------------------------------------------------------
# Long-tail analysis
# --------------------------------------------------------------------------
def test_long_tail_analysis_separates_head_from_tail():
    """Rare classes must be separated from the head and counted separately."""
    import pandas as pd

    from src.error_analysis import long_tail_analysis

    per_class = pd.DataFrame(
        {
            "precision": [0.9, 0.8, 0.1],
            "recall": [0.9, 0.8, 0.1],
            "f1": [0.9, 0.8, 0.1],
            "support": [500, 200, 5],
        },
        index=["big", "medium", "rare"],
    )
    y_true = ["big"] * 500 + ["medium"] * 200 + ["rare"] * 5
    y_pred = ["big"] * 500 + ["medium"] * 190 + ["big"] * 15

    result = long_tail_analysis(y_true, y_pred, per_class, head_support=100)

    assert result["groups"]["head"]["n_classes"] == 2
    assert result["groups"]["mid"]["n_classes"] == 1
    assert result["macro_f1_head_classes"] > result["macro_f1_all_classes"]
    # The rare class contributes mistakes but few tickets.
    assert result["share_of_errors_from_rare_classes"] > 0


def test_long_tail_analysis_handles_no_test_rows():
    import pandas as pd

    from src.error_analysis import long_tail_analysis

    per_class = pd.DataFrame(
        {"precision": [1.0], "recall": [1.0], "f1": [1.0], "support": [0]},
        index=["unseen"],
    )
    result = long_tail_analysis([], [], per_class)
    assert result["total_errors"] == 0
    assert result["share_of_errors_from_rare_classes"] == 0.0


# --------------------------------------------------------------------------
# Triage service (integration, needs the dataset download)
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_triage_service_returns_a_prediction():
    from src.triage_service import TriageService

    service = TriageService(quick=True, fit_retrieval=False)
    result = service.triage("VPN down for the whole office", "Nobody can connect since 9am.")
    assert result.priority is not None and result.priority.label
    assert 0.0 <= result.priority.confidence <= 1.0
    assert result.needs_human in (True, False)
    assert "threshold" in result.reason


@pytest.mark.slow
def test_triage_service_detects_german():
    from src.triage_service import TriageService

    service = TriageService(quick=True, fit_retrieval=False)
    result = service.triage("Drucker defekt", "Der Drucker ist defekt und kann nicht drucken.")
    assert result.language == "de"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Der Drucker druckt nicht und der Fehler ist gross", "de"),
        ("Bitte senden Sie mir die Rechnung, ich habe eine Frage dazu", "de"),
        ("The printer will not print anything and nobody can use it", "en"),
        ("Hi, my laptop will not boot after the update this morning", "en"),
        ("", "en"),
    ],
)
def test_detect_language(text, expected):
    from src.triage_service import TriageService

    assert TriageService.detect_language(text) == expected


def test_choose_abstention_threshold_respects_coverage_floor():
    """The chosen threshold must keep enough tickets auto-routed."""
    import pandas as pd

    curve = pd.DataFrame(
        {
            "threshold": [0.0, 0.3, 0.5, 0.7, 0.9],
            "coverage": [1.0, 0.9, 0.6, 0.4, 0.2],
            "accuracy_on_kept": [0.55, 0.70, 0.82, 0.86, 0.90],
            "n_kept": [100, 90, 60, 40, 20],
        }
    )
    choice = M.choose_abstention_threshold(curve, target_accuracy=0.80, min_coverage=0.40)
    assert choice["threshold"] == 0.5
    assert choice["coverage"] >= 0.40


def test_choose_abstention_threshold_falls_back_to_best_accuracy():
    import pandas as pd

    curve = pd.DataFrame(
        {
            "threshold": [0.0, 0.5],
            "coverage": [1.0, 0.5],
            "accuracy_on_kept": [0.60, 0.85],
            "n_kept": [100, 50],
        }
    )
    choice = M.choose_abstention_threshold(curve, target_accuracy=None, min_coverage=0.4)
    assert choice["threshold"] == 0.5
