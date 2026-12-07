"""Shared text preprocessing/vectorization for the chatbot's intent classifier.

Used identically by chatbot/train.py (training) and chatbot/nlu.py (inference) so the two
stages can never drift apart (classic training-serving skew bug).
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")


@lru_cache(maxsize=1)
def _get_lemmatizer():
    """Lazily download nltk corpora and return a lemmatizer, or None if unavailable (offline/CI)."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer

        for resource in ["punkt_tab", "punkt", "wordnet", "omw-1.4"]:
            try:
                nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)
        return WordNetLemmatizer()
    except Exception:
        return None


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, tokenize, and lemmatize; falls back to a plain split if nltk is unavailable."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    lemmatizer = _get_lemmatizer()
    if lemmatizer is None:
        return [tok for tok in cleaned.split() if tok]

    try:
        import nltk

        tokens = nltk.word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()
    return [lemmatizer.lemmatize(tok) for tok in tokens if tok]


def build_vocab(token_lists: list[list[str]]) -> list[str]:
    """Build a sorted vocabulary from a corpus of already-tokenized documents."""
    vocab: set[str] = set()
    for tokens in token_lists:
        vocab.update(tokens)
    return sorted(vocab)


def bow_vector(tokens: list[str], vocab: list[str]) -> np.ndarray:
    """Binary bag-of-words vector for one document, ordered to match `vocab`."""
    index = {word: i for i, word in enumerate(vocab)}
    vec = np.zeros(len(vocab), dtype=np.float32)
    for tok in tokens:
        if tok in index:
            vec[index[tok]] = 1.0
    return vec


def vectorize_corpus_bow(token_lists: list[list[str]], vocab: list[str]) -> np.ndarray:
    """Bag-of-words matrix for a corpus, one row per document."""
    return np.stack([bow_vector(tokens, vocab) for tokens in token_lists])


def build_keras_tokenizer(token_lists: list[list[str]], max_vocab_size: int):
    """Fit a Keras Tokenizer on pre-tokenized/lemmatized documents (for the LSTM variant)."""
    from tensorflow.keras.preprocessing.text import Tokenizer

    texts = [" ".join(tokens) for tokens in token_lists]
    tokenizer = Tokenizer(num_words=max_vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer, token_lists: list[list[str]], max_sequence_length: int) -> np.ndarray:
    """Convert pre-tokenized documents to padded integer sequences using a fitted Keras Tokenizer."""
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    texts = [" ".join(tokens) for tokens in token_lists]
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_sequence_length, padding="post", truncating="post")
