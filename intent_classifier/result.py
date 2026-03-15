"""
ClassificationResult — structured output for intent classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class AlternativeIntent:
    """A runner-up intent with its confidence score."""

    intent: str
    confidence: float

    def to_dict(self) -> Dict:
        return {"intent": self.intent, "confidence": round(self.confidence, 4)}


@dataclass
class ClassificationResult:
    """
    Holds the full result of a single classification call.

    Attributes
    ----------
    intent : str
        The top-predicted intent label.
    confidence : float
        Confidence score in [0.0, 1.0] for the top intent.
    alternatives : list[AlternativeIntent]
        Ranked list of other candidate intents (excluding the top one).
    matched_keywords : list[str]
        Keywords from the intent definition that were found in the text.
    model_used : str
        Which model produced this result ("keyword", "tfidf", or "ensemble").
    raw_text : str
        The original text that was classified.
    """

    intent: str
    confidence: float
    alternatives: List[AlternativeIntent] = field(default_factory=list)
    matched_keywords: List[str] = field(default_factory=list)
    model_used: str = "ensemble"
    raw_text: str = ""

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def is_confident(self, threshold: float = 0.5) -> bool:
        """Return True if the top-intent confidence meets *threshold*."""
        return self.confidence >= threshold

    def top_k_intents(self, k: int = 3) -> List[AlternativeIntent]:
        """Return the top-*k* intents (including the winner) as a list."""
        top = [AlternativeIntent(self.intent, self.confidence)]
        top.extend(self.alternatives)
        return top[:k]

    def to_dict(self) -> Dict:
        """Serialise to a plain dictionary (JSON-safe)."""
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "alternatives": [a.to_dict() for a in self.alternatives],
            "matched_keywords": self.matched_keywords,
            "model_used": self.model_used,
            "raw_text": self.raw_text,
        }

    def __repr__(self) -> str:
        alts = ", ".join(f"{a.intent}({a.confidence:.2f})" for a in self.alternatives[:2])
        return (
            f"ClassificationResult(intent={self.intent!r}, "
            f"confidence={self.confidence:.4f}, "
            f"alternatives=[{alts}], "
            f"model={self.model_used!r})"
        )
