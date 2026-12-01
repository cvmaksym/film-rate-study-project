"""Text processing: cleaning and matching words and phrases against the vocabulary."""
import html
import re

TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_WORD_RE = re.compile(r"[^a-z']+|(?<![a-z])'|'(?![a-z])")


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text).lower()
    text = URL_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    return " ".join(text.split())


def find_tokens(words, token_to_idx):
    """Walk through the words, taking a bigram if it is in the vocabulary, otherwise a single word."""
    matched_tokens = []

    i = 0
    while i < len(words):
        if i + 1 < len(words):
            bigram = f"{words[i]} {words[i + 1]}"
            if bigram in token_to_idx:
                matched_tokens.append(bigram)
                i += 2
                continue

        if words[i] in token_to_idx:
            matched_tokens.append(words[i])
        i += 1

    return matched_tokens
