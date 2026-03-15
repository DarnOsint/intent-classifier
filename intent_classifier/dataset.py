"""
IntentDataset — load, split, augment, and export labelled intent datasets.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class IntentDataset:
    """
    Dataset helper for intent classification training data.

    Stores a flat list of ``(text, intent)`` pairs and provides
    utilities to load from JSON / CSV, split into train/test sets,
    apply simple text augmentation, and export back to a list.

    Parameters
    ----------
    records : list[tuple[str, str]] | None
        Optional initial dataset as ``[(text, intent), …]``.
    """

    def __init__(self, records: Optional[List[Tuple[str, str]]] = None) -> None:
        self._records: List[Tuple[str, str]] = list(records or [])

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load_json(cls, path: str | Path) -> "IntentDataset":
        """
        Load a dataset from a JSON file.

        Accepted formats
        ----------------
        1. List of objects::

            [{"text": "hello", "intent": "greet"}, …]

        2. Dict of intent → examples::

            {"greet": ["hello", "hi"], "bye": ["goodbye"]}

        Parameters
        ----------
        path : str | Path
            Path to the JSON file.

        Returns
        -------
        IntentDataset
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)

        records: List[Tuple[str, str]] = []

        if isinstance(raw, list):
            for item in raw:
                text = item.get("text") or item.get("utterance") or item.get("sentence", "")
                intent = item.get("intent") or item.get("label", "")
                if text and intent:
                    records.append((str(text), str(intent)))

        elif isinstance(raw, dict):
            # Support both {"intent": [examples]} and TrainingData format
            intents_list = raw.get("intents", raw)
            if isinstance(intents_list, list):
                # TrainingData format: [{"intent": name, "examples": [...]}]
                for item in intents_list:
                    intent = item.get("intent", "")
                    for ex in item.get("examples", []):
                        if ex and intent:
                            records.append((str(ex), str(intent)))
            else:
                for intent, examples in intents_list.items():
                    for ex in examples:
                        records.append((str(ex), str(intent)))

        return cls(records)

    @classmethod
    def load_csv(
        cls,
        path: str | Path,
        text_col: str = "text",
        intent_col: str = "intent",
        delimiter: str = ",",
    ) -> "IntentDataset":
        """
        Load a dataset from a CSV file.

        Parameters
        ----------
        path : str | Path
            Path to the CSV file.
        text_col : str
            Column name for the input text (default ``"text"``).
        intent_col : str
            Column name for the intent label (default ``"intent"``).
        delimiter : str
            CSV field delimiter (default ``","``).

        Returns
        -------
        IntentDataset
        """
        path = Path(path)
        records: List[Tuple[str, str]] = []

        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            for row in reader:
                text = row.get(text_col, "").strip()
                intent = row.get(intent_col, "").strip()
                if text and intent:
                    records.append((text, intent))

        return cls(records)

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def split(
        self,
        ratio: float = 0.8,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ) -> Tuple["IntentDataset", "IntentDataset"]:
        """
        Split the dataset into training and test subsets.

        Parameters
        ----------
        ratio : float
            Fraction of data to use for training (default 0.8).
        shuffle : bool
            Shuffle before splitting (default True).
        seed : int | None
            Random seed for reproducibility.

        Returns
        -------
        tuple[IntentDataset, IntentDataset]
            ``(train_dataset, test_dataset)``
        """
        if not (0.0 < ratio < 1.0):
            raise ValueError(f"ratio must be in (0, 1), got {ratio}")

        data = list(self._records)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(data)

        split_idx = int(len(data) * ratio)
        return cls_from(data[:split_idx]), cls_from(data[split_idx:])

    # ------------------------------------------------------------------
    # Augmentation
    # ------------------------------------------------------------------

    def augment(
        self,
        factor: int = 2,
        techniques: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> "IntentDataset":
        """
        Augment the dataset by generating synthetic variations.

        Parameters
        ----------
        factor : int
            Multiply the dataset size by this factor (default 2).
        techniques : list[str] | None
            Subset of ``["synonym_swap", "case_vary", "punctuation", "shuffle_words"]``.
            Defaults to all four.
        seed : int | None
            Random seed.

        Returns
        -------
        IntentDataset
            New dataset containing original + synthetic records.
        """
        if factor < 2:
            return IntentDataset(list(self._records))

        all_techniques = ["synonym_swap", "case_vary", "punctuation", "shuffle_words"]
        techniques = techniques or all_techniques
        rng = random.Random(seed)

        augmented = list(self._records)

        for text, intent in self._records:
            for _ in range(factor - 1):
                technique = rng.choice(techniques)
                new_text = _apply_augmentation(text, technique, rng)
                augmented.append((new_text, intent))

        return IntentDataset(augmented)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_list(self) -> List[Dict[str, str]]:
        """
        Export the dataset as a list of dicts.

        Returns
        -------
        list[dict]
            Each dict has ``"text"`` and ``"intent"`` keys.
        """
        return [{"text": t, "intent": i} for t, i in self._records]

    def to_intent_dict(self) -> Dict[str, List[str]]:
        """
        Export as ``{intent: [examples, …]}`` dict (suitable for a trainer).

        Returns
        -------
        dict[str, list[str]]
        """
        result: Dict[str, List[str]] = {}
        for text, intent in self._records:
            result.setdefault(intent, []).append(text)
        return result

    def save_json(self, path: str | Path) -> None:
        """Save dataset to JSON in list-of-dicts format."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_list(), fh, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Stats / helpers
    # ------------------------------------------------------------------

    def intents(self) -> List[str]:
        """Return sorted list of unique intent labels in this dataset."""
        return sorted({intent for _, intent in self._records})

    def stats(self) -> Dict[str, Any]:
        """Return size and per-intent distribution."""
        dist: Dict[str, int] = {}
        for _, intent in self._records:
            dist[intent] = dist.get(intent, 0) + 1
        return {"total": len(self._records), "intent_distribution": dist}

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    def __repr__(self) -> str:
        return f"IntentDataset(records={len(self._records)}, intents={len(self.intents())})"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def cls_from(records: List[Tuple[str, str]]) -> IntentDataset:
    """Convenience constructor (avoids re-importing IntentDataset inside methods)."""
    return IntentDataset(records)


# Tiny synonym table — used by augmentation
_SYNONYMS: Dict[str, List[str]] = {
    "hello": ["hi", "hey", "greetings"],
    "hi": ["hello", "hey", "howdy"],
    "bye": ["goodbye", "farewell", "see you", "later"],
    "good": ["great", "fine", "excellent"],
    "bad": ["poor", "terrible", "awful"],
    "want": ["need", "would like", "require"],
    "show": ["display", "present", "list"],
    "help": ["assist", "support", "aid"],
    "find": ["search", "look for", "locate"],
    "book": ["reserve", "schedule", "arrange"],
    "cancel": ["abort", "stop", "end"],
    "open": ["launch", "start", "begin"],
}


def _apply_augmentation(text: str, technique: str, rng: random.Random) -> str:
    """Apply one augmentation technique and return the new string."""
    if technique == "synonym_swap":
        words = text.split()
        for i, word in enumerate(words):
            clean = re.sub(r"[^\w]", "", word.lower())
            if clean in _SYNONYMS:
                words[i] = rng.choice(_SYNONYMS[clean])
        return " ".join(words)

    if technique == "case_vary":
        # Randomly capitalise a few words
        words = text.split()
        indices = rng.sample(range(len(words)), k=max(1, len(words) // 3))
        for i in indices:
            words[i] = words[i].capitalize()
        return " ".join(words)

    if technique == "punctuation":
        punct_options = ["", ".", "!", "?", "...", ","]
        suffix = rng.choice(punct_options)
        return text.rstrip(".!?,") + suffix

    if technique == "shuffle_words":
        words = text.split()
        if len(words) > 2:
            # Only shuffle the non-first word to keep some semantic coherence
            tail = words[1:]
            rng.shuffle(tail)
            return " ".join([words[0]] + tail)
        return text

    return text
