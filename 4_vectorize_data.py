import json

from core.config import CLEAN_REVIEWS, VECTORIZED_REVIEWS, VOCAB_FILE
from core.text import find_tokens

with open(VOCAB_FILE, "r", encoding="utf-8") as f:
    vocab = json.load(f)

token_to_idx = {token: idx for idx, token in enumerate(vocab)}

with (
    open(CLEAN_REVIEWS, "r", encoding="utf-8") as src,
    open(VECTORIZED_REVIEWS, "w", encoding="utf-8") as dst,
):
    for line in src:
        if not line.strip():
            continue

        item = json.loads(line)
        words = item["review"].split()
        active_indices = {token_to_idx[token] for token in find_tokens(words, token_to_idx)}

        if active_indices:
            out_item = {
                "idx": sorted(active_indices),
                "rating": item["rating"],
            }
            dst.write(json.dumps(out_item) + "\n")