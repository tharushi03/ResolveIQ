"""The SmartTriage service: the product layer on top of the trained models.

A single :class:`TriageService` holds the fitted models and exposes the three
things the demo app needs:

* ``triage(ticket)``  - predicted category, priority and routing queue, plus
  the confidence behind each prediction.
* ``suggest_answer(ticket)`` - the closest past ticket and its answer.
* abstention support - when confidence is too low the ticket is handed to a
  human instead of being auto-routed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import calibration as C
from . import data as D
from . import models as M
from . import retrieval as R

#: Default abstention threshold. The real value is calibrated from the
#: coverage/accuracy curve (see :func:`src.calibration.calibrate_joint_threshold`
#: and the ``abstention_threshold_joint_A_de`` entry in artifacts/results.json).
DEFAULT_ABSTAIN_THRESHOLD = C.DEFAULT_ABSTAIN_THRESHOLD


@dataclass
class Prediction:
    """One model's output for one ticket."""

    label: str
    confidence: float
    alternatives: list = field(default_factory=list)
    #: Size of the model's label space. Needed to put its confidence on the
    #: same scale as another model's, which has a different number of classes.
    n_classes: int = 2
    #: Confidence rescaled to excess over chance.
    normalised_confidence: float | None = None

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "normalised_confidence": (
                round(float(self.normalised_confidence), 4)
                if self.normalised_confidence is not None
                else None
            ),
            "alternatives": [
                {"label": label, "probability": round(float(p), 4)}
                for label, p in self.alternatives
            ],
        }


@dataclass
class TriageResult:
    """Everything the app shows for one incoming ticket."""

    text: str
    language: str
    priority: Prediction | None
    queue: Prediction | None
    category: Prediction | None
    needs_human: bool
    reason: str
    suggested_ticket: str | None = None
    suggested_answer: str | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "language": self.language,
            "priority": self.priority.to_dict() if self.priority else None,
            "queue": self.queue.to_dict() if self.queue else None,
            "category": self.category.to_dict() if self.category else None,
            "needs_human": self.needs_human,
            "reason": self.reason,
            "suggested_ticket": self.suggested_ticket,
            "suggested_answer": self.suggested_answer,
        }


class TriageService:
    """Loads the data, fits the models and serves triage predictions.

    Parameters
    ----------
    quick:
        Fit on a small sample. Useful for the demo and for tests.
    abstain_threshold:
        Minimum confidence required to auto-route a ticket.
    """

    def __init__(
        self,
        *,
        quick: bool = False,
        abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
        seed: int = 42,
        fit_retrieval: bool = True,
        calibrate: bool = True,
        target_accuracy: float = 0.80,
        min_coverage: float = 0.40,
    ) -> None:
        self.quick = quick
        self.seed = seed
        self.abstain_threshold = abstain_threshold
        self.fit_retrieval = fit_retrieval
        self.calibrate = calibrate
        self.target_accuracy = target_accuracy
        self.min_coverage = min_coverage

        self.data_a = D.load_dataset_a().frame
        self.data_b = D.load_dataset_b()
        self.calibration_details: dict = {}
        self.rules: dict = {}

        if quick:
            self.data_a = self.data_a.sample(
                min(6000, len(self.data_a)), random_state=seed
            ).reset_index(drop=True)
            self.data_b = self.data_b.sample(
                min(2000, len(self.data_b)), random_state=seed
            ).reset_index(drop=True)

        self.en = self.data_a[self.data_a["language"] == "en"].reset_index(drop=True)
        self.de = self.data_a[self.data_a["language"] == "de"].reset_index(drop=True)

        self._fit_priority()
        self._fit_queue()
        self._fit_synthetic_category()
        self.thresholds = {
            language: (self._calibrate(language) if calibrate else abstain_threshold)
            for language in ("en", "de")
        }

        if fit_retrieval:
            self._fit_retrieval()

    def thresholds_for(self, language: str) -> dict:
        """The abstention threshold in force for one language."""
        return {"priority_and_queue": self.thresholds.get(language, self.abstain_threshold)}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _fit_priority(self) -> None:
        """Separate models per language because the priority scales differ."""
        self.priority_models = {}
        for name, frame in (("en", self.en), ("de", self.de)):
            train, _, _ = D.body_group_split3(frame, seed=self.seed)
            model = M.tfidf_logreg()
            model.fit(train["text"], train["priority"])
            self.priority_models[name] = model

    def _fit_queue(self) -> None:
        """Routing models, one per language, for the same reason."""
        self.queue_models = {}
        for name, frame in (("en", self.en), ("de", self.de)):
            train, _, _ = D.body_group_split3(frame, seed=self.seed)
            model = M.tfidf_logreg()
            model.fit(train["text"], train["queue"])
            self.queue_models[name] = model

    def _fit_synthetic_category(self) -> None:
        """Topic model for the synthetic IT dataset, used as a second opinion."""
        train, _ = D.body_group_split(self.data_b, seed=self.seed)
        model = M.tfidf_logreg()
        model.fit(train["text"], train["category"])
        self.category_model = model

    def _calibrate(self, language: str) -> float:
        """Calibrate one abstention threshold on the joint auto-routing decision.

        A ticket is auto-routed only when the priority and the routing queue
        are both confident, so the threshold is calibrated on that joint
        decision. Calibrating each task separately would give two thresholds
        whose coverage multiplies, which is confusing to explain and hard to
        tune.

        The threshold and the confidence rule are chosen on a calibration
        split that the models were not fitted on, so the reported accuracy
        comes from a genuinely held-out set.
        """
        frame = self.en if language == "en" else self.de
        train, calib, _ = D.body_group_split3(frame, seed=self.seed)

        priority_model = M.tfidf_logreg().fit(train["text"], train["priority"])
        queue_model = M.tfidf_logreg().fit(train["text"], train["queue"])

        calibration = C.calibrate_joint_threshold(
            priority_model,
            queue_model,
            calib,
            target_accuracy=self.target_accuracy,
            min_coverage=self.min_coverage,
            fallback=self.abstain_threshold,
        )
        self.calibration_details[language] = calibration
        self.rules[language] = calibration.rule
        return calibration.threshold

    def _fit_retrieval(self) -> None:
        """Index past tickets and their answers for the suggestion feature."""
        corpus = self.data_a.dropna(subset=["answer"]).reset_index(drop=True)
        if len(corpus) > 20000:
            corpus = corpus.sample(20000, random_state=self.seed).reset_index(drop=True)
        self.retrieval_corpus = corpus
        self.retrieval_vectorizer, self.retrieval_matrix = R.build_tfidf_index(corpus["text"])

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    # German function words that also appear in the ticket bodies.
    _GERMAN_MARKERS = (
        "der", "die", "das", "und", "nicht", "für", "mit", "ist", "sind",
        "werden", "eine", "ich", "sie", "von", "wir", "sie", "bitte",
        "kein", "keine", "auch", "nach", "oder", "über", "unter", "hallo",
        "guten", "morgen", "danke", "fehler", "funktioniert", "nicht",
        "kann", "kein", "keine", "wird", "wurde", "problem", "wunsch",
    )

    _ENGLISH_MARKERS = (
        "the", "and", "not", "for", "with", "is", "are", "was", "please",
        "cannot", "can't", "issue", "problem", "request", "thank", "hello",
        "hi", "dear", "team", "help", "work", "working", "ticket",
    )

    @classmethod
    def detect_language(cls, text: str) -> str:
        """Guess the ticket language so the right model is used.

        The real system would read the language off the ticket metadata; this
        only has to choose between the English and German models, so a stop
        word vote is enough. An empty or short text defaults to English,
        which is the safer default because the English label space is the
        smaller of the two.
        """
        words = re.findall(r"[a-zäöüß]+", text.lower())
        if not words:
            return "en"

        german = sum(1 for w in words if w in cls._GERMAN_MARKERS)
        english = sum(1 for w in words if w in cls._ENGLISH_MARKERS)

        # A single German-only word in a short ticket is a strong signal,
        # because English tickets rarely contain one.
        if german >= 2 or (german > english and german >= 1):
            return "de"
        return "en"

    def _predict_one(self, model, text: str, top_k: int = 3) -> Prediction:
        proba = model.predict_proba([text])[0]
        classes = model.classes_
        order = np.argsort(-proba)[:top_k]
        best = Prediction(
            label=str(classes[order[0]]),
            confidence=float(proba[order[0]]),
            n_classes=len(classes),
        )
        best.normalised_confidence = float(
            M.excess_over_chance(proba[order[0]], len(classes))
        )
        best.alternatives = [(str(classes[i]), float(proba[i])) for i in order[1:]]
        return best

    def _joint_confidence(self, priority: Prediction, queue: Prediction, rule: str) -> float:
        """Combine the two predictions' confidences under the calibrated rule.

        The rule is applied to the raw confidences plus each model's label
        space size, which is what the calibration saw, so the runtime number
        is directly comparable with the calibrated threshold.
        """
        value = M.combine_confidences(
            priority.confidence,
            queue.confidence,
            priority.n_classes,
            queue.n_classes,
            rule=rule,
        )
        return float(np.asarray(value).reshape(-1)[0])

    def triage(self, subject: str, body: str = "", *, suggest_answer: bool = True) -> TriageResult:
        """Triage one incoming ticket."""
        text = f"{subject} {body}".strip()
        language = self.detect_language(text)

        priority = self._predict_one(self.priority_models[language], text)
        queue = self._predict_one(self.queue_models[language], text)

        # The synthetic model speaks IT topics, so it only makes sense for
        # English tickets. Its label space differs from the queue space.
        category = self._predict_one(self.category_model, text) if language == "en" else None

        threshold = self.thresholds.get(language, self.abstain_threshold)
        rule = self.rules.get(language, C.DEFAULT_RULE)
        # The threshold was calibrated on the joint decision, which combines
        # the two confidences under one rule. Recomputing that combination
        # here keeps the runtime decision on the same scale as the
        # calibration, which a raw probability would not be.
        joint_confidence = self._joint_confidence(priority, queue, rule)
        needs_human = joint_confidence < threshold

        if needs_human:
            reason = (
                f"confidence {joint_confidence:.2f} is below the {threshold:.2f} threshold, "
                "so a human should confirm this ticket"
            )
        else:
            reason = (
                f"confidence {joint_confidence:.2f} is above the {threshold:.2f} threshold, "
                "so the ticket can be auto-routed"
            )

        suggested_ticket = None
        suggested_answer = None
        if suggest_answer and self.fit_retrieval:
            suggested_ticket, suggested_answer = self.suggest_answer(text)

        return TriageResult(
            text=text,
            language=language,
            priority=priority,
            queue=queue,
            category=category,
            needs_human=needs_human,
            reason=reason,
            suggested_ticket=suggested_ticket,
            suggested_answer=suggested_answer,
        )

    def suggest_answer(self, text: str, top_k: int = 1) -> tuple[str | None, str | None]:
        """Return the closest past ticket and its answer."""
        indices = R.retrieve_tfidf(
            [text], self.retrieval_matrix, self.retrieval_vectorizer, top_k=top_k
        )
        if indices.size == 0:
            return None, None
        best = int(indices[0][0])
        row = self.retrieval_corpus.iloc[best]
        subject = row.get("subject")
        subject = "" if pd.isna(subject) else str(subject)
        answer = row.get("answer")
        answer = None if pd.isna(answer) else str(answer)
        return subject, answer


def build_demo_examples(limit: int = 5) -> list:
    """A handful of real tickets for the demo, one per language."""
    service = TriageService(quick=True)
    examples = []
    for language, frame in (("en", service.en), ("de", service.de)):
        for _, row in frame.head(limit).iterrows():
            examples.append(
                {
                    "language": language,
                    "subject": str(row.get("subject", "")),
                    "body": str(row.get("body", ""))[:400],
                    "true_priority": row.get("priority"),
                    "true_queue": row.get("queue"),
                }
            )
    return examples
