"""
IntentTrainer — manage, persist, and load intent training data.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Pydantic schema for on-disk training data
# ---------------------------------------------------------------------------


class TrainingRecord(BaseModel):
    """Validated record for a single intent's training data."""

    intent: str
    examples: List[str]

    @field_validator("intent")
    @classmethod
    def intent_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("intent name must not be empty")
        return v.strip()

    @field_validator("examples")
    @classmethod
    def examples_not_empty(cls, v: List[str]) -> List[str]:
        cleaned = [e.strip() for e in v if e.strip()]
        if not cleaned:
            raise ValueError("examples list must contain at least one non-empty string")
        return cleaned


class TrainingData(BaseModel):
    """Root schema for the JSON training file."""

    version: str = "1.0"
    intents: List[TrainingRecord]


# ---------------------------------------------------------------------------
# IntentTrainer
# ---------------------------------------------------------------------------


class IntentTrainer:
    """
    Manage training examples for an :class:`~intent_classifier.IntentClassifier`.

    The trainer keeps an in-memory store of ``{intent: [examples]}`` and
    provides methods to add / remove examples, train a classifier, and
    save / load the dataset to / from JSON.

    Parameters
    ----------
    intents : dict[str, list[str]] | None
        Optional pre-loaded intent definitions to start with.
    """

    def __init__(self, intents: Optional[Dict[str, List[str]]] = None) -> None:
        self._data: Dict[str, List[str]] = {}
        if intents:
            for name, examples in intents.items():
                self.add_example(name, examples)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Data management
    # ------------------------------------------------------------------

    def add_example(self, intent: str, text: str | List[str]) -> "IntentTrainer":
        """
        Add one or more example phrases for *intent*.

        Parameters
        ----------
        intent : str
            Intent label.
        text : str | list[str]
            A single phrase or a list of phrases.

        Returns
        -------
        IntentTrainer
            Self, for fluent chaining.
        """
        examples = [text] if isinstance(text, str) else list(text)
        if intent not in self._data:
            self._data[intent] = []
        existing = set(self._data[intent])
        self._data[intent].extend(e for e in examples if e and e not in existing)
        return self

    def remove_example(self, intent: str, text: str) -> "IntentTrainer":
        """
        Remove a specific example phrase from *intent*.

        Parameters
        ----------
        intent : str
            Intent label.
        text : str
            Exact phrase to remove.

        Returns
        -------
        IntentTrainer
            Self, for fluent chaining.
        """
        if intent in self._data:
            try:
                self._data[intent].remove(text)
            except ValueError:
                pass  # Not present — silently ignore
            if not self._data[intent]:
                del self._data[intent]
        return self

    def remove_intent(self, intent: str) -> "IntentTrainer":
        """Delete an entire intent and all its examples."""
        self._data.pop(intent, None)
        return self

    def list_intents(self) -> List[str]:
        """Return the list of registered intent names."""
        return list(self._data.keys())

    def get_examples(self, intent: str) -> List[str]:
        """Return examples for *intent*, or an empty list if not found."""
        return list(self._data.get(intent, []))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, intents: Optional[Dict[str, List[str]]] = None) -> "IntentClassifier":  # type: ignore[name-defined]
        """
        Build and return a configured :class:`~intent_classifier.IntentClassifier`.

        Parameters
        ----------
        intents : dict | None
            If provided, *replaces* the trainer's internal data before training.

        Returns
        -------
        IntentClassifier
            Ready-to-use classifier pre-loaded with all training examples.
        """
        from .classifier import IntentClassifier  # local import to avoid circularity

        if intents is not None:
            self._data = {}
            for name, examples in intents.items():
                self.add_example(name, examples)  # type: ignore[arg-type]

        if not self._data:
            raise RuntimeError("No training data available. Add intents before calling train().")

        clf = IntentClassifier()
        for intent, examples in self._data.items():
            clf.add_intent(intent, examples)
        return clf

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Persist the current training data to a JSON file.

        Parameters
        ----------
        path : str | Path
            Destination file path (created or overwritten).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        records = [
            TrainingRecord(intent=k, examples=v) for k, v in self._data.items()
        ]
        payload = TrainingData(intents=records)

        with open(path, "w", encoding="utf-8") as fh:
            fh.write(payload.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "IntentTrainer":
        """
        Load training data from a JSON file produced by :meth:`save`.

        Parameters
        ----------
        path : str | Path
            Path to the JSON file.

        Returns
        -------
        IntentTrainer
            New trainer instance pre-populated with the loaded data.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Training file not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            raw: Dict[str, Any] = json.load(fh)

        payload = TrainingData(**raw)
        trainer = cls()
        for record in payload.intents:
            trainer.add_example(record.intent, record.examples)
        return trainer

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return a summary of the training data."""
        total = sum(len(v) for v in self._data.values())
        return {
            "intent_count": len(self._data),
            "total_examples": total,
            "per_intent": {k: len(v) for k, v in self._data.items()},
        }

    def __repr__(self) -> str:
        return f"IntentTrainer(intents={self.list_intents()}, total_examples={sum(len(v) for v in self._data.values())})"
