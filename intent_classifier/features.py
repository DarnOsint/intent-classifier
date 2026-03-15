"""
FeatureExtractor — text preprocessing and feature-engineering utilities.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Small built-in stopword list (no NLTK dependency required)
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "it", "its", "as", "be",
        "was", "are", "were", "been", "has", "have", "had", "do", "does",
        "did", "will", "would", "could", "should", "may", "might", "can",
        "this", "that", "these", "those", "i", "me", "my", "we", "our",
        "you", "your", "he", "she", "his", "her", "they", "their", "what",
        "which", "who", "whom", "when", "where", "why", "how", "not", "no",
    }
)


class FeatureExtractor:
    """
    Stateless collection of text feature extraction methods.

    All methods are pure functions (no side-effects) and can be used
    independently or composed together.
    """

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------

    @staticmethod
    def preprocess(
        text: str,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_stopwords: bool = False,
        stem: bool = False,
    ) -> str:
        """
        Clean and normalise raw text.

        Parameters
        ----------
        text : str
            Raw input text.
        lowercase : bool
            Convert to lowercase (default True).
        remove_punctuation : bool
            Strip punctuation characters (default True).
        remove_stopwords : bool
            Remove common English stopwords (default False).
        stem : bool
            Apply a simple suffix-stripping stemmer (default False).

        Returns
        -------
        str
            Cleaned text string.
        """
        if not isinstance(text, str):
            text = str(text)

        if lowercase:
            text = text.lower()

        if remove_punctuation:
            text = text.translate(str.maketrans("", "", string.punctuation))

        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        if remove_stopwords:
            tokens = [t for t in text.split() if t not in _STOPWORDS]
            text = " ".join(tokens)

        if stem:
            text = " ".join(FeatureExtractor._simple_stem(t) for t in text.split())

        return text

    @staticmethod
    def _simple_stem(word: str) -> str:
        """Rudimentary suffix-stripping stemmer (no external deps)."""
        suffixes = ("ing", "tion", "ations", "ness", "ment", "er", "est", "ly", "ed", "s")
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word

    # ------------------------------------------------------------------
    # N-grams
    # ------------------------------------------------------------------

    @staticmethod
    def ngrams(text: str, n: int = 2) -> List[str]:
        """
        Extract character or word n-grams from *text*.

        Parameters
        ----------
        text : str
            Pre-processed input text.
        n : int
            Gram size (1 = unigrams, 2 = bigrams, …).

        Returns
        -------
        list[str]
            List of n-gram strings joined by underscores.
        """
        tokens = text.split()
        if n == 1:
            return tokens
        return ["_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    # ------------------------------------------------------------------
    # Keyword matching
    # ------------------------------------------------------------------

    @staticmethod
    def keyword_match(
        text: str,
        keywords: List[str],
        case_sensitive: bool = False,
    ) -> Tuple[float, List[str]]:
        """
        Score *text* against a list of keywords.

        Parameters
        ----------
        text : str
            Input text (may be raw or pre-processed).
        keywords : list[str]
            Keywords / phrases to look for.
        case_sensitive : bool
            Whether matching is case-sensitive (default False).

        Returns
        -------
        tuple[float, list[str]]
            (score, matched_keywords) where *score* is
            ``len(matched) / len(keywords)`` clipped to [0, 1].
        """
        if not keywords:
            return 0.0, []

        compare_text = text if case_sensitive else text.lower()
        matched = []
        for kw in keywords:
            compare_kw = kw if case_sensitive else kw.lower()
            # Whole-word match using word boundaries
            pattern = r"\b" + re.escape(compare_kw) + r"\b"
            if re.search(pattern, compare_text):
                matched.append(kw)

        score = len(matched) / len(keywords)
        return min(score, 1.0), matched

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------

    @staticmethod
    def tfidf(
        text: str,
        corpus: List[str],
        top_n: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Compute TF-IDF weights for terms in *text* relative to *corpus*.

        Parameters
        ----------
        text : str
            The document to score.
        corpus : list[str]
            Collection of reference documents (should include *text*).
        top_n : int | None
            If given, return only the *top_n* highest-weighted terms.

        Returns
        -------
        dict[str, float]
            Mapping of term → TF-IDF weight.
        """
        tokens = text.lower().split()
        if not tokens:
            return {}

        # Term frequency (normalised)
        tf_counts = Counter(tokens)
        tf = {term: count / len(tokens) for term, count in tf_counts.items()}

        # Inverse document frequency
        N = len(corpus)
        idf: Dict[str, float] = {}
        for term in tf:
            df = sum(1 for doc in corpus if term in doc.lower().split())
            idf[term] = math.log((N + 1) / (df + 1)) + 1.0  # smoothed

        scores = {term: tf[term] * idf[term] for term in tf}

        if top_n is not None:
            scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n])

        return scores

    @staticmethod
    def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        """
        Cosine similarity between two sparse term-weight dictionaries.

        Parameters
        ----------
        vec_a, vec_b : dict[str, float]
            Sparse TF-IDF (or any) vectors.

        Returns
        -------
        float
            Similarity in [0.0, 1.0].
        """
        common = set(vec_a) & set(vec_b)
        if not common:
            return 0.0

        dot = sum(vec_a[t] * vec_b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot / (norm_a * norm_b)
