"""
examples/classify_intents.py
-----------------------------
Demonstrates the three classification strategies available in intent-classifier.

Run from the project root:
    python examples/classify_intents.py
"""

from intent_classifier import IntentClassifier

# ---------------------------------------------------------------------------
# 1. Build a classifier with a handful of intents
# ---------------------------------------------------------------------------

clf = IntentClassifier(model="ensemble")

clf.add_intent(
    "greet",
    ["hello", "hi there", "good morning", "hey", "what's up", "howdy", "greetings"],
)
clf.add_intent(
    "bye",
    ["goodbye", "see you later", "farewell", "bye", "take care", "catch you later"],
)
clf.add_intent(
    "weather",
    [
        "what's the weather like",
        "will it rain today",
        "temperature outside",
        "weather forecast",
        "is it sunny",
        "weather update",
    ],
)
clf.add_intent(
    "book_flight",
    [
        "book a flight",
        "reserve a seat",
        "fly to london",
        "cheapest flights",
        "ticket to new york",
        "book plane ticket",
        "schedule flight",
    ],
)
clf.add_intent(
    "cancel_booking",
    [
        "cancel my booking",
        "cancel reservation",
        "cancel flight",
        "refund my ticket",
        "I want to cancel",
        "undo my reservation",
    ],
)
clf.add_intent(
    "help",
    [
        "help me",
        "I need help",
        "can you assist",
        "support please",
        "what can you do",
        "how does this work",
    ],
)

print("=" * 60)
print("  intent-classifier — classify_intents.py demo")
print("=" * 60)

# ---------------------------------------------------------------------------
# 2. Basic classification
# ---------------------------------------------------------------------------

test_phrases = [
    "Hey! Good morning to you!",
    "Can I book a flight to Paris?",
    "I need to cancel my reservation urgently.",
    "Is it going to rain tomorrow?",
    "Goodbye, have a great day!",
    "Could you please help me with something?",
    "What is the capital of France?",   # No strong match → low confidence
]

print("\n--- Single classification ---\n")
for phrase in test_phrases:
    result = clf.classify(phrase)
    print(f"Input    : {phrase!r}")
    print(f"Intent   : {result.intent}  (confidence: {result.confidence:.4f})")
    print(f"Keywords : {result.matched_keywords}")
    print(f"Model    : {result.model_used}")
    print()

# ---------------------------------------------------------------------------
# 3. Top-k results
# ---------------------------------------------------------------------------

print("\n--- Top-3 predictions ---\n")
sample = "I want to fly to Tokyo and book my seat."
top_k = clf.get_top_k(sample, k=3)
print(f"Input: {sample!r}\n")
for rank, res in enumerate(top_k, start=1):
    print(f"  #{rank}  intent={res.intent!r}  confidence={res.confidence:.4f}")

# ---------------------------------------------------------------------------
# 4. Confidence-only query
# ---------------------------------------------------------------------------

print("\n--- Confidence scores ---\n")
confidence_tests = [
    "book a ticket to Berlin",
    "cancel my order",
    "good morning everyone",
]
for phrase in confidence_tests:
    score = clf.get_confidence(phrase)
    print(f"  {phrase!r}  →  {score:.4f}")

# ---------------------------------------------------------------------------
# 5. Serialise a result to dict
# ---------------------------------------------------------------------------

print("\n--- to_dict() serialisation ---\n")
import json

result = clf.classify("book me a flight to Rome please")
print(json.dumps(result.to_dict(), indent=2))

# ---------------------------------------------------------------------------
# 6. Model comparison
# ---------------------------------------------------------------------------

print("\n--- Model comparison ---\n")
phrase = "I need to cancel my flight booking"
for model_name in ("keyword", "tfidf", "ensemble"):
    c = IntentClassifier(model=model_name)
    for name, examples in clf._intents.items():
        c.add_intent(name, examples)
    r = c.classify(phrase)
    print(f"  [{model_name:8s}]  intent={r.intent!r}  confidence={r.confidence:.4f}")

print("\nDone.")
