import json
import torch

from core.config import MODEL_FILE, VOCAB_FILE, VOCAB_SIZE
from core.model import RatingMLP
from core.text import clean_text, find_tokens

# 1. Load the vocabulary
with open(VOCAB_FILE, "r", encoding="utf-8") as f:
    vocab = json.load(f)

token_to_idx = {token: idx for idx, token in enumerate(vocab)}


# 2. Load the trained model
model = RatingMLP()
model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu", weights_only=True))
model.eval()


def predict_rating(raw_text: str):
    cleaned = clean_text(raw_text)
    words = cleaned.split()
    matched_tokens = find_tokens(words, token_to_idx)
    active_indices = {token_to_idx[token] for token in matched_tokens}

    x = torch.zeros(VOCAB_SIZE, dtype=torch.float32)
    if active_indices:
        x[list(active_indices)] = 1.0

    with torch.no_grad():
        raw_score = model(x.unsqueeze(0)).item()
        clamped_score = max(1.0, min(10.0, raw_score))

    return clamped_score, matched_tokens


# 3. Automatic check on sample reviews
samples = [
    "This movie was a complete waste of time. Boring plot, terrible acting, unwatchable.",
    "It was okay, nothing special. Good visuals, but the story is quite predictable.",
    "Great cinematography and strong cast, though the ending felt a bit rushed.",
    "An absolute masterpiece! Brilliant direction, emotional story and unforgettable music.",
]

print("--- Sample reviews ---")
for text in samples:
    score, tokens = predict_rating(text)
    print(f"Rating: {score:.1f}/10 | Review: {text}")

# 4. Interactive input of your own reviews
print("\n--- Enter your own review in English (or 'exit' to quit) ---")
while True:
    user_text = input("\nReview: ").strip()
    if user_text.lower() in {"exit", "quit"}:
        break
    if not user_text:
        continue

    score, tokens = predict_rating(user_text)
    print(f"Predicted rating: {score:.2f} / 10 (rounded: {round(score)})")
    print(f"Found in vocabulary ({len(tokens)}): {', '.join(tokens[:15])}")