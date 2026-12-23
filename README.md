# Named Entity Recognition with a BiLSTM and Custom Skip-gram Embeddings

[![tests](https://github.com/ZIADAYMAN81/ner-bilstm-skipgram/actions/workflows/tests.yml/badge.svg)](https://github.com/ZIADAYMAN81/ner-bilstm-skipgram/actions/workflows/tests.yml)

> Natural Language Processing coursework, The British University in Egypt, 2026. Author: Ziad Ayman.

A named entity recogniser that finds **people, organisations, locations and other names** in English text. It is trained on the **CoNLL-2003** benchmark with word embeddings learned from scratch (Skip-gram Word2Vec) and a two-layer **bidirectional LSTM** tagger in TensorFlow/Keras.

![The model marks Mohamed Salah as a person, Liverpool and Manchester United as organisations and Anfield as a place. Word-shape features raise the F1 score from 0.69 to 0.78](docs/results.png)

## Results (CoNLL-2003 test set, entity-level, seqeval)

| Model | Precision | Recall | **F1** |
|---|---|---|---|
| BiLSTM, words only (original coursework design) | 0.657 | 0.718 | 0.686 |
| **BiLSTM + word-shape features** | **0.761** | **0.803** | **0.781** |

Adding word-shape features raised entity F1 by **9.5 points**, with gains on every type: most on other names (0.55 → 0.70), then locations (0.72 → 0.82) and people (0.75 → 0.85). Both models were trained on the same machine with identical settings (seed 42, early stopping on validation loss). Full per-entity reports are in [`results/`](results/).

## How it works
1. **Data:** CoNLL-2003 (14,041 training, 3,250 validation and 3,453 test sentences; 9 IOB2 tags), loaded from a Parquet mirror because recent `datasets` releases no longer run the original loading script.
2. **Skip-gram embeddings:** 100-dimensional Word2Vec vectors trained on the training corpus only (window 5, 10 negative samples, 15 epochs). The learned space is meaningful: the nearest neighbours of *london* are *paris, dublin, belgrade, johannesburg, ankara*.
3. **Word-shape feature (added in this version):** tokens are lower-cased for the embedding, which hides capitalisation, one of the strongest signals for names. Each token's shape (*initial capital, all capitals, lower case, mixed, numeric, contains digit, punctuation*) is encoded separately and concatenated with the word vector.
4. **Tagger:** two stacked bidirectional LSTMs (100 and 64 units) with a per-token softmax over the 9 tags, padding masked out.
5. **Evaluation:** entity-level precision, recall and F1 with `seqeval`, the standard CoNLL metric.

## Project structure
```
ner/
├── data.py         # CoNLL-2003 loading and token cleaning
├── features.py     # vocabulary, word-shape features, padding and encoding
├── embeddings.py   # Skip-gram training and embedding matrix
├── model.py        # BiLSTM tagger with optional word-shape input
├── train.py        # training, evaluation, saving (command line)
└── predict.py      # tag any sentence (command line)
tests/              # unit tests for features, tokenisation and entity grouping
results/            # metrics, training history and per-entity reports for both models
```

## Getting started
```bash
pip install -r requirements.txt

python -m ner.train --out models/bilstm_casing                   # about 20 minutes on a laptop CPU
python -m ner.train --out models/bilstm_words --no-casing         # original words-only baseline

python -m ner.predict "Angela Merkel met Emmanuel Macron in Paris." --model models/bilstm_casing
python -m pytest -q
```

## Next steps
- A **conditional random field** output layer to enforce valid tag sequences.
- **Character-level** embeddings for rare and unseen words.
- A comparison against a fine-tuned transformer such as BERT.

## Tech stack
Python · TensorFlow / Keras · gensim (Word2Vec) · Hugging Face Datasets · seqeval · NumPy · pytest

## License
MIT, see [LICENSE](LICENSE).
