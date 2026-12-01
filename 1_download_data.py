from pathlib import Path
import json
from huggingface_hub import snapshot_download

from core.config import RAW_REVIEWS

repo_dir = snapshot_download("Daksh0505/IMDB-Reviews", repo_type="dataset", allow_patterns="*.json*")

with open(RAW_REVIEWS, "w", encoding="utf-8") as out:
    for path in Path(repo_dir).rglob("*.json*"):
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in raw.splitlines() if line]

        for movie in (data if isinstance(data, list) else [data]):
            reviews = movie.get("reviews") or []
            if isinstance(reviews, dict):
                reviews = [reviews]

            for r in reviews:
                try:
                    if r.get("review"):
                        out.write(json.dumps({"review": r["review"], "rating": int(r["rating"])}, ensure_ascii=False) + "\n")
                except (ValueError, TypeError):
                    pass