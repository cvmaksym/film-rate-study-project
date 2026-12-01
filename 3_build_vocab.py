import json
from sklearn.feature_extraction.text import CountVectorizer

from core.config import CLEAN_REVIEWS, VOCAB_FILE, VOCAB_SIZE

reviews = []
with open(CLEAN_REVIEWS, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            reviews.append(json.loads(line)["review"])

vectorizer = CountVectorizer(ngram_range=(1, 2), max_features=VOCAB_SIZE, binary=True)
X = vectorizer.fit_transform(reviews)

words = vectorizer.get_feature_names_out()
counts = X.sum(axis=0).A1
sorted_vocab = [
    word for word, _ in sorted(zip(words, counts), key=lambda x: x[1], reverse=True)
]

with open(VOCAB_FILE, "w", encoding="utf-8") as out:
    json.dump(sorted_vocab, out, ensure_ascii=False, indent=2)