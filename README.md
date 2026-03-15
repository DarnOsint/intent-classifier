## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# intent-classifier

A lightweight, dependency-minimal intent classification library for AI agents and chatbots.
No large ML frameworks required — just Python, Pydantic, and NumPy.

## Features

- **Three classification strategies** — keyword matching, TF-IDF cosine similarity, and a weighted ensemble.
- **Zero-shot friendly** — add intents at runtime with plain example phrases; no model retraining needed.
- **Structured results** — every prediction returns a `ClassificationResult` with intent, confidence, alternatives, and matched keywords.
- **Dataset utilities** — load from JSON or CSV, split train/test, apply text augmentation.
- **Persistence** — save and reload training data as JSON via `IntentTrainer`.
- **Pure Python core** — no NLTK, no spaCy, no transformers required.

## Installation

```bash
pip install -r requirements.txt
```

Or install directly:

```bash
pip install pydantic numpy
```

Then copy the `intent_classifier/` package into your project, or install via pip once published.

## Quick Start

```python
from intent_classifier import IntentClassifier

clf = IntentClassifier()

clf.add_intent("greet", ["hello", "hi there", "good morning", "hey"])
clf.add_intent("bye",   ["goodbye", "see you", "farewell", "bye"])
clf.add_intent("book_flight", ["book a flight", "reserve a seat", "fly to london"])

result = clf.classify("Hey, good morning!")
print(result.intent)      # greet
print(result.confidence)  # 0.8623
print(result.to_dict())
```

## API Reference

### `IntentClassifier`

The primary classification interface.

```python
IntentClassifier(
    model="ensemble",           # "ensemble" | "keyword" | "tfidf"
    keyword_weight=0.4,         # ensemble keyword weight
    tfidf_weight=0.6,           # ensemble TF-IDF weight
    fallback_intent="unknown",  # returned when confidence < threshold
    confidence_threshold=0.0,   # minimum confidence to accept prediction
)
```

| Method | Description |
|---|---|
| `add_intent(name, examples)` | Register (or extend) an intent with example phrases |
| `remove_intent(name)` | Remove an intent |
| `classify(text)` | Return a `ClassificationResult` for the top intent |
| `get_top_k(text, k=3)` | Return the top-k `ClassificationResult` objects |
| `get_confidence(text)` | Return the confidence float for the top intent |
| `list_intents()` | List all registered intent names |

### `ClassificationResult`

```python
result.intent            # str  — top intent label
result.confidence        # float — score in [0.0, 1.0]
result.alternatives      # list[AlternativeIntent] — runner-up intents
result.matched_keywords  # list[str] — keywords found in input
result.model_used        # str — "keyword" | "tfidf" | "ensemble"
result.raw_text          # str — original input
result.is_confident(0.6) # bool
result.to_dict()         # JSON-serialisable dict
```

### `IntentTrainer`

Manage, persist, and reload training data.

```python
from intent_classifier import IntentTrainer

trainer = IntentTrainer()
trainer.add_example("greet", ["hello", "hi", "hey"])
trainer.add_example("bye",   ["goodbye", "see you"])

clf = trainer.train()          # returns IntentClassifier

trainer.save("intents.json")
trainer2 = IntentTrainer.load("intents.json")
```

### `IntentDataset`

Load and prepare datasets.

```python
from intent_classifier import IntentDataset

# Load from JSON [{"text": ..., "intent": ...}] or {"intent": [examples]}
ds = IntentDataset.load_json("data.json")

# Load from CSV with text and intent columns
ds = IntentDataset.load_csv("data.csv", text_col="text", intent_col="label")

# Split
train, test = ds.split(ratio=0.8, seed=42)

# Augment (synonym swap, case vary, punctuation, word shuffle)
augmented = ds.augment(factor=2, seed=42)

# Export
records = ds.to_list()          # list of {"text": ..., "intent": ...}
intent_dict = ds.to_intent_dict()  # {"intent": ["example", ...]}
```

### `FeatureExtractor`

Stateless text utilities.

```python
from intent_classifier import FeatureExtractor

clean   = FeatureExtractor.preprocess("Hello World!", remove_stopwords=True)
grams   = FeatureExtractor.ngrams("book a flight", n=2)
score, matched = FeatureExtractor.keyword_match("I want to fly", ["fly", "book"])
weights = FeatureExtractor.tfidf("book a flight", corpus=[...])
sim     = FeatureExtractor.cosine_similarity(vec_a, vec_b)
```

### `ClassifierModel`

Direct access to the three model back-ends.

```python
from intent_classifier import ClassifierModel

model = ClassifierModel(intents={"greet": ["hello", "hi"], "bye": ["goodbye"]})
model.keyword_model("hello there")   # [(intent, score, matched_keywords), ...]
model.tfidf_model("hello there")
model.ensemble_model("hello there")
model.get_model_info()               # dict of model metadata
```

## Examples

```bash
python examples/classify_intents.py
python examples/train_classifier.py
```

## Model Strategies

| Strategy | Speed | Accuracy | Best for |
|---|---|---|---|
| `keyword` | Fastest | Moderate | Simple chatbots, strict phrase matching |
| `tfidf` | Fast | Good | Varied phrasing, semantically rich inputs |
| `ensemble` | Fast | Best | Production agents, mixed input styles |

## Project Structure

```
intent-classifier/
├── intent_classifier/
│   ├── __init__.py      # Public API exports
│   ├── classifier.py    # IntentClassifier
│   ├── training.py      # IntentTrainer
│   ├── features.py      # FeatureExtractor
│   ├── models.py        # ClassifierModel (keyword / tfidf / ensemble)
│   ├── result.py        # ClassificationResult
│   └── dataset.py       # IntentDataset
├── examples/
│   ├── classify_intents.py
│   └── train_classifier.py
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT License — Copyright (c) 2025 DarnOsint. See [LICENSE](LICENSE).
