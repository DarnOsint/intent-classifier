"""
ClassifierModel — pluggable model back-ends for intent classification.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .features import FeatureExtractor


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalise_scores(scores: Dict[str, float]) -> Dict[str, float]:
    """Softmax-normalise a dict of raw scores into probabilities."""
    import math

    if not scores:
        return {}

    # Shift for numerical stability
    max_val = max(scores.values())
    exps = {k: math.exp(v - max_val) for k, v in scores.items()}
    total = sum(exps.values())
    if total == 0:
        return {k: 0.0 for k in scores}
    return {k: v / total for k, v in exps.items()}


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class ClassifierModel:
    """
    Container for the three model strategies available in this library.

    Usage
    -----
    Models are stateless *factories* — they accept the current intent
    definitions at call time and return a ranked list of
    ``(intent, score)`` tuples.

    Parameters
    ----------
    intents : dict[str, list[str]]
        Mapping of intent name → list of example phrases.
    """

    def __init__(self, intents: Optional[Dict[str, List[str]]] = None) -> None:
        self._intents: Dict[str, List[str]] = intents or {}
        self._fx = FeatureExtractor()

    # ------------------------------------------------------------------
    # Model strategies
    # ------------------------------------------------------------------

    def keyword_model(self, text: str) -> List[Tuple[str, float, List[str]]]:
        """
        Classify *text* using keyword / phrase matching.

        Scores each intent by the fraction of its example phrases that
        appear (whole-word) in the text.

        Returns
        -------
        list of (intent, score, matched_keywords)
            Sorted descending by score.
        """
        clean = FeatureExtractor.preprocess(text)
        results: List[Tuple[str, float, List[str]]] = []

        for intent, examples in self._intents.items():
            # Treat every example as a keyword/phrase
            score, matched = FeatureExtractor.keyword_match(clean, examples)
            results.append((intent, score, matched))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def tfidf_model(self, text: str) -> List[Tuple[str, float, List[str]]]:
        """
        Classify *text* using TF-IDF cosine similarity.

        Each intent is represented as the concatenation of its example
        phrases; the query text is compared against each intent document.

        Returns
        -------
        list of (intent, score, matched_keywords)
            Sorted descending by score.
        """
        clean = FeatureExtractor.preprocess(text, remove_stopwords=True)

        # Build one document per intent
        intent_docs: Dict[str, str] = {
            intent: " ".join(examples)
            for intent, examples in self._intents.items()
        }
        corpus = list(intent_docs.values()) + [clean]

        query_vec = FeatureExtractor.tfidf(clean, corpus)
        results: List[Tuple[str, float, List[str]]] = []

        for intent, doc in intent_docs.items():
            doc_clean = FeatureExtractor.preprocess(doc, remove_stopwords=True)
            doc_vec = FeatureExtractor.tfidf(doc_clean, corpus)
            sim = FeatureExtractor.cosine_similarity(query_vec, doc_vec)
            # Keyword match for meta-information only
            _, matched = FeatureExtractor.keyword_match(clean, self._intents[intent])
            results.append((intent, sim, matched))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def ensemble_model(
        self,
        text: str,
        keyword_weight: float = 0.4,
        tfidf_weight: float = 0.6,
    ) -> List[Tuple[str, float, List[str]]]:
        """
        Weighted ensemble of keyword and TF-IDF models.

        Parameters
        ----------
        text : str
            Input text to classify.
        keyword_weight : float
            Weight applied to keyword model scores (default 0.4).
        tfidf_weight : float
            Weight applied to TF-IDF model scores (default 0.6).

        Returns
        -------
        list of (intent, score, matched_keywords)
            Sorted descending by blended score.
        """
        kw_results = {r[0]: (r[1], r[2]) for r in self.keyword_model(text)}
        tf_results = {r[0]: (r[1], r[2]) for r in self.tfidf_model(text)}

        all_intents = set(kw_results) | set(tf_results)
        blended: Dict[str, float] = {}
        matched_map: Dict[str, List[str]] = {}

        for intent in all_intents:
            kw_score = kw_results.get(intent, (0.0, []))[0]
            tf_score = tf_results.get(intent, (0.0, []))[0]
            blended[intent] = keyword_weight * kw_score + tfidf_weight * tf_score
            # Merge matched keyword lists
            kw_matched = kw_results.get(intent, (0.0, []))[1]
            tf_matched = tf_results.get(intent, (0.0, []))[1]
            matched_map[intent] = list(dict.fromkeys(kw_matched + tf_matched))

        normalised = _normalise_scores(blended)
        results = [
            (intent, normalised[intent], matched_map[intent])
            for intent in normalised
        ]
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def get_model_info(self) -> Dict[str, Any]:
        """
        Return a summary of available models and current configuration.

        Returns
        -------
        dict
            Keys: models, intent_count, total_examples, strategies.
        """
        total_examples = sum(len(v) for v in self._intents.values())
        return {
            "models": ["keyword", "tfidf", "ensemble"],
            "intent_count": len(self._intents),
            "total_examples": total_examples,
            "strategies": {
                "keyword": "Whole-word phrase matching with fractional coverage score",
                "tfidf": "TF-IDF cosine similarity against per-intent corpora",
                "ensemble": "Weighted blend (keyword 40% + tfidf 60%) with softmax normalisation",
            },
        }

    # ------------------------------------------------------------------
    # Internal state management
    # ------------------------------------------------------------------

    def update_intents(self, intents: Dict[str, List[str]]) -> None:
        """Replace the internal intent definitions."""
        self._intents = intents

    def get_intents(self) -> Dict[str, List[str]]:
        """Return a shallow copy of the current intent definitions."""
        return dict(self._intents)
