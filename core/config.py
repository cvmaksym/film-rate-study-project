"""All paths and shared project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"      # datasets
MODELS_DIR = ROOT / "models"  # vocabulary and trained model

RAW_REVIEWS = DATA_DIR / "imdb_reviews.jsonl"
CLEAN_REVIEWS = DATA_DIR / "imdb_reviews_clear.jsonl"
VECTORIZED_REVIEWS = DATA_DIR / "binary_vocab_final.jsonl"

VOCAB_FILE = MODELS_DIR / "vocab.json"
MODEL_FILE = MODELS_DIR / "best_model.pth"

VOCAB_SIZE = 10_000

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
