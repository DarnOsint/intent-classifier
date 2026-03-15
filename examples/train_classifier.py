"""
examples/train_classifier.py
-----------------------------
Demonstrates the IntentTrainer and IntentDataset workflow:

  1. Build a dataset programmatically.
  2. Augment and split it.
  3. Train a classifier from the training split.
  4. Evaluate on the test split.
  5. Save and reload the trainer state.
  6. Load data from a JSON file.

Run from the project root:
    python examples/train_classifier.py
"""

import json
import os
import tempfile

from intent_classifier import IntentClassifier, IntentDataset, IntentTrainer

# ---------------------------------------------------------------------------
# 1. Populate a trainer manually
# ---------------------------------------------------------------------------

print("=" * 60)
print("  intent-classifier — train_classifier.py demo")
print("=" * 60)

trainer = IntentTrainer()

trainer.add_example("greet", ["hello", "hi there", "good morning", "hey", "howdy"])
trainer.add_example("bye",   ["goodbye", "see you", "farewell", "bye", "take care"])
trainer.add_example("weather", [
    "what is the weather",
    "will it rain",
    "temperature today",
    "weather forecast",
    "is it sunny outside",
])
trainer.add_example("book_flight", [
    "book a flight",
    "reserve plane ticket",
    "fly to london",
    "cheapest flights",
    "buy an airline ticket",
])
trainer.add_example("cancel_booking", [
    "cancel my booking",
    "cancel reservation",
    "I want to cancel",
    "refund my ticket",
    "undo my reservation",
])

print("\n--- Trainer stats ---")
print(json.dumps(trainer.stats(), indent=2))

# ---------------------------------------------------------------------------
# 2. Train a classifier from the trainer
# ---------------------------------------------------------------------------

clf: IntentClassifier = trainer.train()

print("\n--- Trained classifier ---")
print(clf)

# Quick smoke-test
for phrase, expected in [
    ("Hey, good morning!", "greet"),
    ("book a seat to Paris", "book_flight"),
    ("cancel my reservation", "cancel_booking"),
]:
    result = clf.classify(phrase)
    status = "PASS" if result.intent == expected else "FAIL"
    print(f"  [{status}] {phrase!r}  →  {result.intent}  ({result.confidence:.4f})")

# ---------------------------------------------------------------------------
# 3. Save and reload the trainer
# ---------------------------------------------------------------------------

with tempfile.TemporaryDirectory() as tmpdir:
    save_path = os.path.join(tmpdir, "intents.json")
    trainer.save(save_path)
    print(f"\n--- Saved trainer to {save_path} ---")

    loaded_trainer = IntentTrainer.load(save_path)
    print(f"Loaded trainer: {loaded_trainer}")

    clf2 = loaded_trainer.train()
    result = clf2.classify("good morning, how are you?")
    print(f"\nAfter reload, classify 'good morning' → {result.intent} ({result.confidence:.4f})")

# ---------------------------------------------------------------------------
# 4. IntentDataset — build from records and augment
# ---------------------------------------------------------------------------

print("\n--- IntentDataset ---")

raw_data = [
    ("hello there", "greet"),
    ("hi how are you", "greet"),
    ("goodbye friend", "bye"),
    ("see you tomorrow", "bye"),
    ("book me a flight", "book_flight"),
    ("reserve a seat on the plane", "book_flight"),
    ("what is the weather today", "weather"),
    ("will it rain this afternoon", "weather"),
    ("cancel my booking please", "cancel_booking"),
    ("I need to cancel my reservation", "cancel_booking"),
]

dataset = IntentDataset(raw_data)
print(f"Original dataset: {dataset}")
print(json.dumps(dataset.stats(), indent=2))

# Augment ×2
augmented = dataset.augment(factor=2, seed=42)
print(f"\nAugmented dataset: {augmented}")

# Train/test split
train_ds, test_ds = augmented.split(ratio=0.8, seed=42)
print(f"Train split: {len(train_ds)} records")
print(f"Test  split: {len(test_ds)} records")

# ---------------------------------------------------------------------------
# 5. Train from IntentDataset
# ---------------------------------------------------------------------------

trainer2 = IntentTrainer(intents=train_ds.to_intent_dict())
clf3 = trainer2.train()

print("\n--- Evaluating on test split ---")
correct = 0
for text, expected_intent in test_ds:
    predicted = clf3.classify(text).intent
    if predicted == expected_intent:
        correct += 1

accuracy = correct / len(test_ds) if test_ds else 0.0
print(f"Accuracy: {correct}/{len(test_ds)} = {accuracy:.2%}")

# ---------------------------------------------------------------------------
# 6. Load from JSON
# ---------------------------------------------------------------------------

sample_json = [
    {"text": "hey there", "intent": "greet"},
    {"text": "good evening", "intent": "greet"},
    {"text": "bye bye", "intent": "bye"},
    {"text": "book flight to Rome", "intent": "book_flight"},
]

with tempfile.TemporaryDirectory() as tmpdir:
    json_path = os.path.join(tmpdir, "sample.json")
    with open(json_path, "w") as f:
        json.dump(sample_json, f)

    loaded_ds = IntentDataset.load_json(json_path)
    print(f"\n--- Loaded from JSON: {loaded_ds} ---")
    for item in loaded_ds.to_list():
        print(f"  {item}")

print("\nDone.")
