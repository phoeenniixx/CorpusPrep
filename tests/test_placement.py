"""Label sources, the cascade and discovery, with a stub model and stub embeddings."""

import numpy as np
import pytest

from corpus_prep import entities, registry
from corpus_prep.config import load_config
from corpus_prep.llm import LLMError
from corpus_prep.placement.cascade import PlacementCascade
from corpus_prep.placement.classifier import PlacementClassifier
from corpus_prep.placement.discovery import discover, load_cascade
from corpus_prep.schema import Conversation, Turn

YES, NO, ABSTAIN = 1, 0, -1
TYPES = entities.default_types()


def conv(*turns, conv_id="c"):
    """Build a tagged conversation from ("A" or "C", text) pairs."""
    roles = {"A": "agent", "C": "user"}
    c = Conversation(conv_id, "test", "text", [Turn(roles[s], s, text) for s, text in turns])
    return entities.tag(c, TYPES)


def source(name, **params):
    return registry.get("label_source", name)(**params)


class StubLLM:
    """Calls "pulled up" a system report, "hello" and "anything else" a greeting or closing."""

    def __init__(self, fail=False):
        self.fail = fail
        self.asked = 0

    def ask(self, prompt, schema, **kwargs):
        self.asked += 1
        if self.fail:
            raise LLMError("down")
        message = prompt.split("The agent's next message:")[1].split("Answer two questions")[0].lower()
        if "pulled up" in message:
            return {"kind": "reports_system_info"}
        if "hello" in message or "anything else" in message:
            return {"kind": "greeting_or_closing"}
        return {"kind": "asks_customer"}

    def choose(self, prompt, schema, fields, **kwargs):
        return self.ask(prompt, schema)

    def map(self, fn, items):
        return [fn(item) for item in items]


class StubEmbedder:
    """Two features: the agent says "pulled up", the agent says "anything else"."""

    def embed(self, texts):
        return np.array(
            [[float("pulled up" in t), float("anything else" in t), 1.0] for t in texts]
        )


# --- sources ---------------------------------------------------------------


def test_new_entity_votes_on_unsaid_values_only():
    c = conv(
        ("C", "my order is ab12345"),
        ("A", "order ab12345 ships on March 3rd"),
        ("A", "so that is ab12345, correct?"),
    )
    s = source("new_entity")
    assert s.vote(c, 1) == YES  # the date is new
    assert s.vote(c, 2) == ABSTAIN  # the id was said by the customer


def test_new_entity_ignores_dates_and_times_without_a_digit():
    c = conv(("C", "hi"), ("A", "how are you today?"), ("A", "good afternoon"), ("A", "it left at 9:15 am"))
    s = source("new_entity")
    assert [s.vote(c, i) for i in (1, 2, 3)] == [ABSTAIN, ABSTAIN, YES]


def test_new_entity_counts_values_said_but_not_tagged():
    """A lowercase city is not tagged as an entity, but it was still said."""
    c = conv(("C", "i want to go to denver"), ("A", "Denver, got it."))
    assert source("new_entity").vote(c, 1) == ABSTAIN


def test_after_identifiers_votes_once_per_new_identifier():
    c = conv(
        ("A", "may I have your order id?"),
        ("C", "it is ab12345"),
        ("A", "thanks, what is the problem?"),
        ("C", "ab12345 never arrived"),
        ("A", "sorry to hear that"),
    )
    s = source("after_identifiers")
    assert s.vote(c, 0) == ABSTAIN
    assert s.vote(c, 2) == YES
    assert s.vote(c, 4) == ABSTAIN  # the id is not new the second time


def test_wait_phrase_votes_on_the_next_agent_turn():
    seeds = dict(result=[r"\bi found\b"], wait=[r"\blet me check\b"], no_system=[r"\banything else\b"])
    c = conv(
        ("A", "let me check that"),
        ("C", "ok"),
        ("A", "it is on its way"),
        ("C", "thanks"),
        ("A", "anything else?"),
        ("A", "I found one more thing, anything else?"),
    )
    s = source("seed_phrases", **seeds)
    assert s.vote(c, 0) == ABSTAIN  # the lookup has not happened yet
    assert s.vote(c, 2) == YES
    assert s.vote(c, 4) == NO
    assert s.vote(c, 5) == YES  # a result phrase outranks a closing phrase


def test_closing_phrase_votes_no_only_when_the_whole_turn_closes():
    s = source("seed_phrases", no_system=[r"\banything else\b"])
    c = conv(
        ("A", "Great. Is there anything else?"),
        ("A", "Your label goes out by mail shortly. Is there anything else?"),
    )
    assert s.vote(c, 0) == NO
    assert s.vote(c, 1) == ABSTAIN  # the first sentence may report an action


def test_mined_pattern_matches_any_value_of_a_type():
    s = source("mined_patterns", positive=["flight for <MONEY>"], negative=["how can i"])
    c = conv(("A", "I have a flight for $337"), ("A", "How can I help?"), ("A", "ok"))
    assert [s.vote(c, i) for i in range(3)] == [YES, NO, ABSTAIN]


def test_model_labeller_votes_only_on_its_sample():
    convs = [
        conv(("A", "hello"), ("C", "hi"), ("A", "I pulled up your account"), conv_id=f"c{k}")
        for k in range(10)
    ]
    llm = StubLLM()
    s = source("model_labeller", llm=llm, sample=6, context_turns=4, seed=1).fit(convs)
    votes = [s.vote(c, i) for c in convs for i in (0, 2)]
    assert llm.asked == 6
    assert votes.count(ABSTAIN) == 14
    for c in convs:
        assert s.vote(c, 0) in (NO, ABSTAIN)
        assert s.vote(c, 2) in (YES, ABSTAIN)


def test_model_labeller_abstains_on_a_kind_that_says_nothing():
    """An agent often looks something up and then only asks the next question."""
    c = conv(("A", "hello"), ("C", "hi"), ("A", "what is your order id?"), ("A", "I pulled up your order"))
    s = source("model_labeller", llm=StubLLM(), sample=10, context_turns=4, seed=1).fit([c])
    assert [s.vote(c, i) for i in (0, 2, 3)] == [NO, ABSTAIN, YES]


def test_model_labeller_abstains_when_the_model_fails():
    convs = [conv(("A", "hello"), conv_id="c0")]
    s = source("model_labeller", llm=StubLLM(fail=True), sample=5, seed=1).fit(convs)
    assert s.vote(convs[0], 0) == ABSTAIN
    assert s.failed_ == 1


# --- cascade ---------------------------------------------------------------

CFG = load_config()


class Fixed:
    """A stand-in source that always gives the same vote."""

    def __init__(self, vote):
        self._vote = vote

    def get_tag(self, name):
        return False

    def vote(self, conv, i):
        return self._vote


def stats(decides_yes=False, decides_no=False):
    return {
        "yes": {"votes": 50, "precision": 0.95, "decides": decides_yes},
        "no": {"votes": 50, "precision": 0.95, "decides": decides_no},
    }


def cascade(sources, signal_sources, classifier="default", llm=None):
    if classifier == "default":
        # scores 0.92 on "pulled up", 0.08 on "anything else", 0.5 on anything else
        classifier = PlacementClassifier([2.5, -2.5, 0.0], 0.0)
    return PlacementCascade(
        {"sources": signal_sources}, sources, classifier, StubEmbedder(), llm or StubLLM(), CFG.placement
    )


ONE = conv(("C", "hi"), ("A", "I pulled up your account"))


def test_deciding_source_ends_the_cascade():
    llm = StubLLM()
    c = cascade({"s": Fixed(NO)}, {"s": stats(decides_no=True)}, llm=llm)
    assert c.place([ONE])["c"][1] == {"call": False, "by": "sources"}
    assert llm.asked == 0


def test_source_that_may_not_decide_is_passed_over():
    c = cascade({"s": Fixed(NO)}, {"s": stats(decides_no=False)})
    assert c.place([ONE])["c"][1] == {"call": True, "by": "classifier"}


def test_deciding_sources_that_disagree_do_not_decide():
    sources = {"a": Fixed(YES), "b": Fixed(NO)}
    signal = {"a": stats(decides_yes=True), "b": stats(decides_no=True)}
    assert cascade(sources, signal).place([ONE])["c"][1]["by"] == "classifier"


def test_score_in_the_band_goes_to_the_generator():
    unclear = conv(("C", "hi"), ("A", "hello again"))
    llm = StubLLM()
    decision = cascade({}, {}, llm=llm).place([unclear])["c"][1]
    assert decision == {"call": False, "by": "generator"}
    assert llm.asked == 1


def test_generator_kind_that_says_nothing_leaves_it_to_the_classifier():
    unclear = conv(("C", "hi"), ("A", "ok then"))
    decision = cascade({}, {}).place([unclear])["c"][1]
    assert decision == {"call": True, "by": "classifier_fallback"}  # score is exactly 0.5
    # and with no classifier there is no evidence for a call
    decision = cascade({}, {}, classifier=None).place([unclear])["c"][1]
    assert decision == {"call": False, "by": "generator"}


def test_without_a_classifier_the_generator_decides():
    llm = StubLLM()
    decision = cascade({}, {}, classifier=None, llm=llm).place([ONE])["c"][1]
    assert decision == {"call": True, "by": "generator"}


def test_failed_generator_falls_back_to_the_classifier():
    unclear = conv(("C", "hi"), ("A", "ok then"))
    decision = cascade({}, {}, llm=StubLLM(fail=True)).place([unclear])["c"][1]
    assert decision == {"call": True, "by": "classifier_fallback"}  # score is exactly 0.5


def test_only_agent_turns_get_a_decision():
    c = conv(("A", "hello"), ("C", "hi"), ("A", "anything else?"))
    assert sorted(cascade({}, {}).place([c])["c"]) == [0, 2]


# --- discovery -------------------------------------------------------------


def train_set(n=40):
    return [
        conv(
            ("A", "Hello, how can I help you?"),
            ("C", f"my order is ab{1000 + k}5"),
            ("A", "I pulled up your order and it has shipped"),
            ("C", "thanks"),
            ("A", "Is there anything else I can do?"),
            conv_id=f"c{k:02d}",
        )
        for k in range(n)
    ]


@pytest.fixture
def cfg():
    return load_config(
        overrides=[
            "placement.label_sample=60",
            "placement.classifier.min_train_turns=50",
            "placement.mining.min_support=5",
        ]
    )


def test_discovery_freezes_signals_a_cascade_can_reload(cfg, tmp_path):
    signals = discover(train_set(), "test", cfg, StubLLM(), StubEmbedder(), str(tmp_path))
    assert signals["agent_turns"] == 120
    assert abs(signals["share_needing_call"] - 1 / 3) < 0.01
    assert any("pulled up" in p["pattern"] for p in signals["patterns"]["positive"])
    assert signals["classifier"]["train_agreement"] == 1.0

    llm = StubLLM()
    cascade = load_cascade("test", cfg, llm, StubEmbedder(), str(tmp_path))
    unseen = conv(
        ("A", "Hello, how can I help you?"),
        ("C", "where is order zz99991"),
        ("A", "I pulled up your order and it has shipped"),
        ("C", "ok"),
        ("A", "Is there anything else I can do?"),
        conv_id="new",
    )
    placed = cascade.place([unseen])["new"]
    assert [placed[i]["call"] for i in (0, 2, 4)] == [False, True, False]
    # every turn was decided by a source or the classifier
    assert llm.asked == 0


def test_small_corpus_skips_the_classifier(cfg, tmp_path):
    signals = discover(train_set(n=10), "test", cfg, StubLLM(), StubEmbedder(), str(tmp_path))
    assert signals["classifier"] is None
    assert "under the minimum" in signals["classifier_skipped"]
    cascade = load_cascade("test", cfg, StubLLM(), StubEmbedder(), str(tmp_path))
    assert cascade.classifier is None
