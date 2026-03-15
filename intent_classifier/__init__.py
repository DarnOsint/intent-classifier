"""
intent-classifier
=================

A lightweight intent classification library for AI agents and chatbots.

Supported strategies
--------------------
- **Keyword matching** — fast whole-word phrase lookup.
- **TF-IDF** — cosine similarity against per-intent corpora.
- **Ensemble** — weighted blend of the two approaches.

Quick start
-----------
>>> from intent_classifier import IntentClassifier
>>> clf = IntentClassifier()
>>> clf.add_intent("greet", ["hello", "hi", "good morning", "hey there"])
>>> clf.add_intent("bye",   ["goodbye", "see you", "farewell", "bye"])
>>> result = clf.classify("Hey, good morning!")
>>> print(result.intent, result.confidence)
greet 0.8623
"""

from .classifier import IntentClassifier
from .dataset import IntentDataset
from .features import FeatureExtractor
from .models import ClassifierModel
from .result import AlternativeIntent, ClassificationResult
from .training import IntentTrainer

__all__ = [
    "IntentClassifier",
    "IntentTrainer",
    "FeatureExtractor",
    "ClassifierModel",
    "ClassificationResult",
    "AlternativeIntent",
    "IntentDataset",
]

__version__ = "0.1.0"
__author__ = "DarnOsint"
__license__ = "MIT"
