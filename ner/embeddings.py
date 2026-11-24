"""Custom Skip-gram (Word2Vec) embeddings trained on the training corpus."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .features import Vocabulary


def train_skipgram(sentences: Sequence[Sequence[str]], dim: int = 100, window: int = 5,
                   negative: int = 10, epochs: int = 15, seed: int = 42):
    from gensim.models import Word2Vec

    lowered = [[t.lower() for t in s] for s in sentences]
    return Word2Vec(sentences=lowered, vector_size=dim, window=window, min_count=1, sg=1,
                    negative=negative, epochs=epochs, seed=seed, workers=1)


def embedding_matrix(w2v, vocab: Vocabulary, dim: int) -> np.ndarray:
    """Rows aligned with the vocabulary; words missing from Word2Vec keep a zero vector."""
    matrix = np.zeros((len(vocab), dim), dtype=np.float32)
    for word, idx in vocab.word2idx.items():
        if word in w2v.wv:
            matrix[idx] = w2v.wv[word]
    return matrix
