"""Pattern mining on turns with a planted pattern."""

from corpus_prep.config import load_config
from corpus_prep.placement.mining import mine

CFG = load_config().placement.mining.model_copy(
    update={"min_support": 5, "min_support_share": 0.0}
)


def turns():
    """40 conversations, each with one positive, one negative and one mixed-phrase turn each side."""
    out = []
    for c in range(40):
        conv = f"c{c}"
        out.append((f"i have pulled up your account number{c}".split(), 1.0, conv))
        out.append((f"how can i help you today number{c}".split(), 0.0, conv))
        # "thank you so much" appears on both sides
        out.append((f"thank you so much for that word{c}".split(), 1.0, conv))
        out.append((f"thank you so much for waiting word{c}".split(), 0.0, conv))
    # a strong phrase seen in 3 conversations only
    for c in range(3):
        out.append(("the manager has been notified".split(), 1.0, f"c{c}"))
    # a turn the sources could not decide is not evidence for either side
    for c in range(40):
        out.append(("maybe this one is unclear".split(), 0.5, f"c{c}"))
    return out


def patterns(side):
    return [p["pattern"] for p in mine(turns(), CFG, seed=42)[side]]


def test_finds_the_planted_patterns():
    assert "pulled up" in patterns("positive")
    assert "how can" in patterns("negative")


def test_phrase_on_both_sides_is_not_a_pattern():
    found = patterns("positive") + patterns("negative")
    assert not any("thank you" in p for p in found)


def test_rare_phrase_lacks_support():
    assert not any("manager" in p for p in patterns("positive"))


def test_undecided_turns_are_ignored():
    found = patterns("positive") + patterns("negative")
    assert not any("unclear" in p for p in found)


def test_longer_pattern_inside_a_kept_one_is_dropped():
    """ "pulled up your" matches nothing that "pulled up" does not already match."""
    found = patterns("positive")
    assert "pulled up your" not in found
    assert "i have pulled up" not in found


def test_same_seed_same_patterns():
    assert mine(turns(), CFG, seed=42) == mine(turns(), CFG, seed=42)
