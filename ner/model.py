"""Stacked bidirectional LSTM tagger with an optional word-shape input."""
from __future__ import annotations

import numpy as np

from .data import LABELS
from .features import CASINGS


def build_tagger(embeddings: np.ndarray, max_len: int, use_casing: bool = True, casing_dim: int = 8):
    from tensorflow import keras
    from tensorflow.keras import layers

    words = keras.Input(shape=(max_len,), dtype="int32", name="words")
    x = layers.Embedding(embeddings.shape[0], embeddings.shape[1], mask_zero=True, trainable=True,
                         embeddings_initializer=keras.initializers.Constant(embeddings), name="skipgram")(words)
    inputs = [words]
    if use_casing:
        shape = keras.Input(shape=(max_len,), dtype="int32", name="casing")
        c = layers.Embedding(len(CASINGS), casing_dim, name="casing_embedding")(shape)
        x = layers.Concatenate(name="word_and_shape")([x, c])
        inputs.append(shape)

    x = layers.Bidirectional(layers.LSTM(100, return_sequences=True, recurrent_dropout=0.1), name="bilstm_1")(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, recurrent_dropout=0.1), name="bilstm_2")(x)
    out = layers.TimeDistributed(layers.Dense(len(LABELS), activation="softmax"), name="tags")(x)

    model = keras.Model(inputs, out, name="bilstm_ner" + ("_casing" if use_casing else ""))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
