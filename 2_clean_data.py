import json

from core.config import CLEAN_REVIEWS, RAW_REVIEWS
from core.text import clean_text

seen = set()

with (
    open(RAW_REVIEWS, "r", encoding="utf-8") as src,
    open(CLEAN_REVIEWS, "w", encoding="utf-8") as dst,
):
    for line in src:
        if not line.strip():
            continue

        item = json.loads(line)
        rating = item.get("rating")

        if not isinstance(rating, int) or not (1 <= rating <= 10):
            continue

        cleaned = clean_text(item.get("review", ""))
        if not cleaned or cleaned in seen:
            continue

        seen.add(cleaned)
        dst.write(
            json.dumps({"review": cleaned, "rating": rating}, ensure_ascii=False)
            + "\n"
        )