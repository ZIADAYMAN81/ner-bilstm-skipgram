from ner.features import CASINGS, Vocabulary, casing
from ner.predict import group_entities, tokenize


def test_casing_categories():
    assert casing("Paris") == "initial_upper"
    assert casing("NASA") == "all_upper"
    assert casing("iPhone") == "mixed"
    assert casing("the") == "lower"
    assert casing("1996") == "numeric"
    assert casing("4th") == "contains_digit"
    assert casing(",") == "punctuation"
    assert all(casing(t) in CASINGS for t in ["Paris", "x", "--", "A1"])


def test_vocabulary_padding_and_unknown_words():
    vocab = Vocabulary.build([["EU", "rejects", "German", "call"]], max_len=6)
    words = vocab.encode_words([["EU", "loves", "germany"]])
    assert words.shape == (1, 6)
    assert words[0, 0] == vocab.word2idx["eu"]
    assert words[0, 1] == vocab.word2idx["<UNK>"]
    assert list(words[0, 3:]) == [0, 0, 0]


def test_tokenize_and_group_entities():
    tokens = tokenize("Angela Merkel visited New York.")
    assert tokens == ["Angela", "Merkel", "visited", "New", "York", "."]
    tags = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"]
    assert group_entities(tokens, tags) == [("Angela Merkel", "PER"), ("New York", "LOC")]
