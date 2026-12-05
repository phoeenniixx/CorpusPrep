"""The three sanitizers on small hand-made conversations."""

import numpy as np
import pytest

from corpus_prep import entities
from corpus_prep.sanitizers.contradiction_repair import ContradictionRepair
from corpus_prep.sanitizers.repetition_cap import RepetitionCap
from corpus_prep.sanitizers.voice_format import VoiceFormat
from corpus_prep.schema import Conversation, Drop, ToolCall, Turn

TYPES = entities.default_types()
CATALOG = {"tools": [{"name": "check_refund", "result": {"success": {"type": "bool"}, "amount": {"type": "money"}}}]}


class Rewriter:
    """A model that answers every rewrite request with one fixed text.

    Asked whether a sentence disagrees with a policy, it answers ``disagrees``.
    """

    def __init__(self, text, disagrees=True):
        self.text, self.disagrees, self.asked, self.checked = text, disagrees, 0, []

    def ask(self, prompt, schema, **kwargs):
        if "disagrees" in schema["properties"]:
            self.checked.append(prompt.split("said this to a customer:\n")[1].split("\n")[0])
            return {"disagrees": self.disagrees}
        self.asked += 1
        return {"text": self.text}


class WordEmbedder:
    """One dimension per word, so texts that share words are similar."""

    def __init__(self):
        self.vocab = {}

    def embed(self, texts):
        X = np.zeros((len(texts), 256))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                X[row, self.vocab.setdefault(word, len(self.vocab))] = 1.0
        return X


class TopicEmbedder:
    """Sees only whether a text is about a refund, and nothing of its wording."""

    def embed(self, texts):
        return np.array([[1.0, 0.0] if "refund" in t else [0.0, 1.0] for t in texts])


def conv(conv_id, *turns, corpus="test"):
    roles = {"A": "agent", "C": "user"}
    return entities.tag(Conversation(conv_id, corpus, "text", [Turn(roles[s], s, text) for s, text in turns]), TYPES)


def refund_conv(agent_text, amount="$54"):
    """The system returned ``amount`` right before the agent's turn."""
    c = conv("c", ("C", "how much do I get back?"), ("A", agent_text))
    c.turns[1].tool_calls.append(ToolCall("check_refund", {}, {"success": True, "amount": amount}))
    return c


def repair(c, llm=None):
    return ContradictionRepair().apply(c, {"llm": llm, "catalogs": {"test": CATALOG}})


def test_single_wrong_value_is_swapped_for_the_result():
    out = repair(refund_conv("Your refund is $50, sent today."))
    assert out.turns[1].text == "Your refund is $54, sent today."
    assert out.turns[0].text == "how much do I get back?"


@pytest.mark.parametrize("text", ["Your refund is 54 dollars.", "Your refund is on its way.", "It is $54.00, not $50."])
def test_turn_that_agrees_or_states_no_amount_is_left_alone(text):
    """The same amount written another way, no amount, or the amount among others."""
    llm = Rewriter("unused")
    assert repair(refund_conv(text), llm).turns[1].text == text
    assert llm.asked == 0


def test_rewrite_is_kept_only_if_it_agrees_and_stays_close():
    """Two amounts and neither is the result's, so no single swap is safe."""
    said = "You paid $60 and your refund is $50."

    good = Rewriter("You paid $60 and your refund is $54.")
    assert repair(refund_conv(said), good).turns[1].text == good.text

    still_wrong = repair(refund_conv(said), Rewriter("You paid $60 and your refund is $51."))
    drifted = repair(refund_conv(said), Rewriter("We are sending $54 to the card on file within three working days."))
    assert isinstance(still_wrong, Drop) and "did not fix" in still_wrong.reason
    assert isinstance(drifted, Drop) and "drifted" in drifted.reason


def test_voice_format_speaks_values_once():
    c = conv("c", ("C", "it cost $54"), ("A", "**Sure!** Your refund of $54.50 for order 4417 arrives in 3 days 🙂"))
    VoiceFormat().apply(c)
    spoken = c.turns[1].text
    assert "fifty-four dollars and fifty cents" in spoken and "three days" in spoken
    assert not any(ch.isdigit() or ch in "*🙂$" for ch in spoken)
    assert c.turns[0].text == "it cost $54"

    # a second pass must not touch a turn that is already spoken
    VoiceFormat().apply(c)
    assert c.turns[1].text == spoken
    assert c.turns[1].meta["written"].startswith("**Sure!**")


def test_voice_format_can_leave_digits():
    c = conv("c", ("A", "Your refund of $54 is *done*"))
    VoiceFormat(numbers="digits").apply(c)
    assert c.turns[0].text == "Your refund of $54 is done"


def test_repetition_cap_keeps_the_first_copies_per_corpus():
    """Eight greetings that differ only in the name, in each of two corpora."""
    names = ["Joe Hill", "Ann Lee", "Sam Ross", "Kim Park", "Lou Reed", "Max Ford", "Eve Stone", "Ray Cole"]
    convs = [
        conv(f"{corpus}{k}", ("C", f"I am {name}"), ("A", f"Thanks, {name}."), ("A", f"Unique line {corpus}{k}x"), corpus=corpus)
        for corpus in ("a", "b")
        for k, name in enumerate(names)
    ]
    convs[7].turns[1].tool_calls.append(ToolCall("look_up", {}, {}))
    RepetitionCap(max_share=0.0, min_keep=3).apply_all(convs)

    trained = {c.id for c in convs if c.turns[1].meta.get("loss") is not False}
    # three per corpus, and the turn with a tool call on top of them
    assert trained == {"a0", "a1", "a2", "a7", "b0", "b1", "b2"}
    assert all("loss" not in c.turns[2].meta and "loss" not in c.turns[0].meta for c in convs)


def test_repetition_cap_grows_with_the_corpus():
    convs = [conv(f"c{k:03d}", ("A", "How can I help?"), ("A", f"Unique line number x{k}x")) for k in range(100)]
    RepetitionCap(max_share=0.1, min_keep=3).apply_all(convs)
    # 200 agent turns, so one phrasing may hold 20 of them
    assert sum(c.turns[0].meta.get("loss") is not False for c in convs) == 20


def test_rewrite_with_the_same_words_and_another_meaning_is_rejected():
    """The wording barely moves, but the refund has turned into a fee."""
    c = refund_conv("You paid $60 and your refund is $50.")
    ctx = {"llm": Rewriter("You paid $60 and your fee is $54."), "catalogs": {"test": CATALOG}, "embedder": TopicEmbedder()}
    out = ContradictionRepair().apply(c, ctx)
    assert isinstance(out, Drop) and "drifted in meaning" in out.reason


LIMIT = "Returns are only possible within 30 days of purchase."


def policy_ctx(llm):
    prompt = {"base_policies": [], "goals": [{"name": "return_item", "policies": [{"text": LIMIT}]}]}
    return {"llm": llm, "catalogs": {"test": CATALOG}, "prompts": {"test": prompt}, "embedder": WordEmbedder()}


def policy_conv(said, goal="return_item"):
    c = conv("c", ("C", "can I send it back?"), ("A", said))
    c.context.metadata["goal"] = goal
    return c


def test_turn_that_gives_another_limit_than_the_policy_is_rewritten():
    wrong = "Sure. Returns are only possible within 60 days of purchase. Your order arrives in 5 days."
    fixed = "Sure. Returns are only possible within 30 days of purchase. Your order arrives in 5 days."
    llm = Rewriter(fixed)
    out = ContradictionRepair().apply(policy_conv(wrong), policy_ctx(llm))
    assert out.turns[1].text == fixed
    # only the sentence about the return limit went to the model, not the one about delivery
    assert llm.checked == ["Returns are only possible within 60 days of purchase."]

    # a rewrite that still gives another limit drops the conversation
    out = ContradictionRepair().apply(policy_conv(wrong), policy_ctx(Rewriter(wrong.replace("60", "45"))))
    assert isinstance(out, Drop) and "policy" in out.reason


@pytest.mark.parametrize(
    "said, goal, disagrees",
    [
        (LIMIT, "return_item", True),  # states the policy's own number
        ("Returns are only possible within 60 days of purchase.", "get_refund", True),  # the policy is for another goal
        ("Returns are only possible within 60 days of purchase.", "return_item", False),  # the model sees no conflict
    ],
)
def test_turn_is_left_alone_when_no_policy_of_its_goal_is_broken(said, goal, disagrees):
    llm = Rewriter("unused", disagrees=disagrees)
    out = ContradictionRepair().apply(policy_conv(said, goal), policy_ctx(llm))
    assert out.turns[1].text == said and llm.asked == 0


def test_web_address_is_rewritten_or_the_turn_is_left_untrained():
    said = "Go to www.acme.com/returns and print the label for order ab44175."

    c = conv("c", ("A", said))
    VoiceFormat(numbers="digits").apply(c, {"llm": Rewriter("I will send you a link to print the label for order ab44175.")})
    assert c.turns[0].text == "I will send you a link to print the label for order ab44175."
    assert "loss" not in c.turns[0].meta

    # a rewrite that loses the order id, or keeps the address, is not used
    for bad in ("I will send you a link to print the label.", said):
        c = conv("c", ("A", said))
        VoiceFormat(numbers="digits").apply(c, {"llm": Rewriter(bad)})
        assert c.turns[0].meta["loss"] is False and "www.acme.com" in c.turns[0].text

    # an email address is no web address
    c = conv("c", ("A", "I sent it to jo@email.com today."))
    VoiceFormat(numbers="digits").apply(c)
    assert "loss" not in c.turns[0].meta


def test_over_long_turn_is_shortened_by_the_model():
    said = (
        "i am so sorry about the trouble you have had with this and i really do want to make it right for you, "
        "so if you can just stay with me for a little while longer i will go ahead and look at what happened "
        "and then i will tell you what we can do for order ab44175."
    )
    c = conv("c", ("A", said))
    VoiceFormat(numbers="digits", max_words=30).apply(c, {"llm": Rewriter("Please wait for order ab44175.")})
    assert c.turns[0].text == "Please wait for order ab44175."


def test_capitals_are_lowered_except_acronyms():
    c = conv("c", ("A", "PLEASE keep your PIN safe. thanks for WAITING!"))
    VoiceFormat().apply(c)
    assert c.turns[0].text == "Please keep your PIN safe. Thanks for waiting!"


def test_close_wordings_share_one_cap_when_an_embedder_is_given():
    """Three of "How can I help you?" and three with "today" added are one stock greeting."""
    said = ["How can I help you?"] * 3 + ["How can I help you today?"] * 3
    convs = [conv(f"c{k}", ("A", text), ("A", f"Unique line number x{k}x")) for k, text in enumerate(said)]
    for c in convs:
        c.context.metadata["goal"] = "return_item"

    def trained(ctx):
        for c in convs:
            c.turns[0].meta.pop("loss", None)
        RepetitionCap(max_share=0.0, min_keep=2, similarity=0.8, rare_signature=0).apply_all(convs, ctx)
        return [c.id for c in convs if c.turns[0].meta.get("loss") is not False]

    assert trained(None) == ["c0", "c1", "c3", "c4"]  # two of each wording
    assert trained({"embedder": WordEmbedder()}) == ["c0", "c1"]  # two of the greeting


def test_conversation_with_a_rare_outcome_keeps_all_its_turns_trained():
    """Ten returns open alike. In one the lookup failed, and that one is the model's only example of it."""
    convs = [conv(f"c{k}", ("A", "How can I help you?"), ("A", "One moment please.")) for k in range(10)]
    for c in convs:
        c.context.metadata["goal"] = "return_item"
        c.turns[1].tool_calls.append(ToolCall("check_refund", {}, {"success": c.id != "c9"}))
    RepetitionCap(max_share=0.0, min_keep=2, rare_signature=1).apply_all(convs)
    assert [c.id for c in convs if c.turns[0].meta.get("loss") is not False] == ["c0", "c1", "c9"]
