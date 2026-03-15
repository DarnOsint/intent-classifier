"""
IntentClassifier — primary public API for intent classification.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .models import ClassifierModel
from .result import AlternativeIntent, ClassificationResult


class IntentClassifier:
    """
    Lightweight intent classifier supporting keyword, TF-IDF, and ensemble models.

    Quick start
    -----------
    >>> clf = IntentClassifier()
    >>> clf.add_intent("greet", ["hello", "hi there", "good morning", "hey"])
    >>> clf.add_intent("bye",   ["goodbye", "see you", "farewell", "bye"])
    >>> result = clf.classify("Hey, good morning!")
    >>> print(result.intent, result.confidence)

    Parameters
    ----------
    model : str
        One of ``"ensemble"`` (default), ``"keyword"``, or ``"tfidf"``.
    keyword_weight : float
        Weight for keyword model inside the ensemble (default 0.4).
    tfidf_weight : float
        Weight for TF-IDF model inside the ensemble (default 0.6).
    fallback_intent : str
        Intent name returned when nothing matches (default ``"unknown"``).
    confidence_threshold : float
        Minimum confidence to accept a prediction (default 0.0 — always return best).
    """

    def __init__(
        self,
        model: str = "ensemble",
        keyword_weight: float = 0.4,
        tfidf_weight: float = 0.6,
        fallback_intent: str = "unknown",
        confidence_threshold: float = 0.0,
    ) -> None:
        if model not in ("ensemble", "keyword", "tfidf"):
            raise ValueError(f"model must be 'ensemble', 'keyword', or 'tfidf', got {model!r}")

        self._model_name = model
        self._keyword_weight = keyword_weight
        self._tfidf_weight = tfidf_weight
        self._fallback_intent = fallback_intent
        self._confidence_threshold = confidence_threshold

        self._intents: Dict[str, List[str]] = {}
        self._model = ClassifierModel(self._intents)

    # ------------------------------------------------------------------
    # Intent management
    # ------------------------------------------------------------------

    def add_intent(self, name: str, examples: List[str]) -> "IntentClassifier":
        """
        Register a new intent (or extend an existing one).

        Parameters
        ----------
        name : str
            Intent label (e.g. ``"book_flight"``).
        examples : list[str]
            Sample phrases / keywords that express this intent.

        Returns
        -------
        IntentClassifier
            Self, for fluent chaining.
        """
        if not name:
            raise ValueError("Intent name must be a non-empty string.")
        if not examples:
            raise ValueError("Provide at least one example phrase.")

        if name in self._intents:
            # Extend rather than replace
            existing = set(self._intents[name])
            self._intents[name].extend(e for e in examples if e not in existing)
        else:
            self._intents[name] = list(examples)

        self._model.update_intents(self._intents)
        return self

    def remove_intent(self, name: str) -> "IntentClassifier":
        """
        Remove an intent by name.

        Parameters
        ----------
        name : str
            Intent label to remove.

        Returns
        -------
        IntentClassifier
            Self, for fluent chaining.
        """
        self._intents.pop(name, None)
        self._model.update_intents(self._intents)
        return self

    def list_intents(self) -> List[str]:
        """Return the list of currently registered intent names."""
        return list(self._intents.keys())

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, text: str) -> ClassificationResult:
        """
        Classify *text* and return a :class:`ClassificationResult`.

        Parameters
        ----------
        text : str
            Raw input text from a user / agent.

        Returns
        -------
        ClassificationResult
            Top intent, confidence, alternatives, and matched keywords.
        """
        if not self._intents:
            return ClassificationResult(
                intent=self._fallback_intent,
                confidence=0.0,
                model_used=self._model_name,
                raw_text=text,
            )

        ranked = self._run_model(text)

        if not ranked:
            return ClassificationResult(
                intent=self._fallback_intent,
                confidence=0.0,
                model_used=self._model_name,
                raw_text=text,
            )

        top_intent, top_score, top_matched = ranked[0]

        # Apply confidence threshold
        if top_score < self._confidence_threshold:
            top_intent = self._fallback_intent

        alternatives = [
            AlternativeIntent(intent=r[0], confidence=r[1])
            for r in ranked[1:]
        ]

        return ClassificationResult(
            intent=top_intent,
            confidence=top_score,
            alternatives=alternatives,
            matched_keywords=top_matched,
            model_used=self._model_name,
            raw_text=text,
        )

    def get_top_k(self, text: str, k: int = 3) -> List[ClassificationResult]:
        """
        Return the top-*k* intent predictions for *text*.

        Parameters
        ----------
        text : str
            Input text.
        k : int
            Number of results to return (default 3).

        Returns
        -------
        list[ClassificationResult]
            Ordered from most to least confident.
        """
        if not self._intents:
            return []

        ranked = self._run_model(text)
        results: List[ClassificationResult] = []

        for i, (intent, score, matched) in enumerate(ranked[:k]):
            alternatives = [
                AlternativeIntent(r[0], r[1]) for r in ranked if r[0] != intent
            ]
            results.append(
                ClassificationResult(
                    intent=intent,
                    confidence=score,
                    alternatives=alternatives,
                    matched_keywords=matched,
                    model_used=self._model_name,
                    raw_text=text,
                )
            )

        return results

    def get_confidence(self, text: str) -> float:
        """
        Return only the confidence score for the top-predicted intent.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        float
            Confidence in [0.0, 1.0].
        """
        return self.classify(text).confidence

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_model(self, text: str):
        """Dispatch to the selected model strategy."""
        if self._model_name == "keyword":
            return self._model.keyword_model(text)
        if self._model_name == "tfidf":
            return self._model.tfidf_model(text)
        # ensemble (default)
        return self._model.ensemble_model(
            text,
            keyword_weight=self._keyword_weight,
            tfidf_weight=self._tfidf_weight,
        )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"IntentClassifier(model={self._model_name!r}, "
            f"intents={self.list_intents()}, "
            f"threshold={self._confidence_threshold})"
        )

    def __len__(self) -> int:
        """Number of registered intents."""
        return len(self._intents)
