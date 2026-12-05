"""Split assignment: sizes, balance, determinism and the corpus's own splits."""

import random
from collections import Counter

from corpus_prep.config import SplitConfig
from corpus_prep.schema import Context, Conversation, Turn
from corpus_prep.split import split_corpus


def conv(i, n_turns=2, **metadata):
    turns = [Turn("user", "C", "x") for _ in range(n_turns)]
    return Conversation(f"t:{i:03d}", "t", "text", turns, Context(metadata=metadata))


def cfg(**changes):
    base = {
        "stratify_by": ["kind"],
        "native": None,
        "fractions": {"train": 0.8, "dev": 0.1, "held_out": 0.1},
        "caps": {"train": 50, "dev": 5, "held_out": 5},
        "reconstruction": 20,
        "slice_train": 10,
    }
    return SplitConfig(**{**base, **changes})


# 70 conversations of kind a and 30 of kind b
CORPUS = [conv(i, kind="a" if i < 70 else "b") for i in range(100)]
KIND = {c.id: c.context.metadata["kind"] for c in CORPUS}


def test_splits_do_not_overlap():
    s = split_corpus(CORPUS, cfg(), "t", seed=42)
    assert (len(s["train"]), len(s["dev"]), len(s["held_out"])) == (50, 5, 5)
    ids = s["train"] + s["dev"] + s["held_out"]
    assert len(set(ids)) == len(ids)


def test_subsets_come_from_the_right_splits():
    s = split_corpus(CORPUS, cfg(), "t", seed=42)
    assert len(s["reconstruction"]) == 20
    assert set(s["reconstruction"]) <= set(s["train"])
    slice_train = set(s["slice"]) - set(s["dev"]) - set(s["held_out"])
    assert len(slice_train) == 10
    assert slice_train <= set(s["train"])
    assert set(s["dev"]) | set(s["held_out"]) <= set(s["slice"])


def test_groups_keep_their_share():
    """A 70/30 corpus gives a 35/15 train split of 50, not whatever the shuffle yields."""
    s = split_corpus(CORPUS, cfg(), "t", seed=42)
    assert Counter(KIND[i] for i in s["train"]) == {"a": 35, "b": 15}
    assert Counter(KIND[i] for i in s["reconstruction"]) == {"a": 14, "b": 6}


def test_input_order_does_not_change_the_split():
    shuffled = CORPUS[:]
    random.Random(0).shuffle(shuffled)
    assert split_corpus(shuffled, cfg(), "t", seed=42) == split_corpus(CORPUS, cfg(), "t", seed=42)


def test_seed_and_corpus_name_change_the_split():
    base = split_corpus(CORPUS, cfg(), "t", seed=42)
    assert split_corpus(CORPUS, cfg(), "t", seed=43)["train"] != base["train"]
    assert split_corpus(CORPUS, cfg(), "other", seed=42)["train"] != base["train"]


def test_native_splits_are_kept():
    """With ``native`` set, no conversation moves out of the corpus's own split."""
    corpus = [conv(i, kind="a", native_split=("train", "dev", "test")[i % 3]) for i in range(60)]
    native = {c.id: c.context.metadata["native_split"] for c in corpus}
    s = split_corpus(
        corpus, cfg(native={"train": "train", "dev": "dev", "held_out": "test"}), "t", seed=42
    )
    assert {native[i] for i in s["train"]} == {"train"}
    assert {native[i] for i in s["dev"]} == {"dev"}
    assert {native[i] for i in s["held_out"]} == {"test"}
    # the native train split has 20 conversations, under the cap of 50
    assert len(s["train"]) == 20


def test_tiny_corpus_still_splits():
    s = split_corpus(CORPUS[:7], cfg(), "t", seed=42)
    ids = s["train"] + s["dev"] + s["held_out"]
    assert len(set(ids)) == len(ids) <= 7
    assert len(s["train"]) == 5  # int(0.8 * 7)
    assert set(s["reconstruction"]) == set(s["train"])


def test_length_quartiles_balance_short_and_long():
    corpus = [conv(i, n_turns=i + 1) for i in range(40)]
    length = {c.id: len(c.turns) for c in corpus}
    s = split_corpus(corpus, cfg(stratify_by="length_quartiles", caps={"train": 8, "dev": 4, "held_out": 4}), "t", seed=1)
    quartile = Counter((length[i] - 1) // 10 for i in s["train"])
    assert quartile == {0: 2, 1: 2, 2: 2, 3: 2}
