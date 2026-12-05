"""Prompt reconstruction and goal detection, with a stub model and stub embeddings."""

import numpy as np
import pytest

from corpus_prep import entities
from corpus_prep.config import load_config
from corpus_prep.injection.goal import load_workflows
from corpus_prep.llm import LLMError
from corpus_prep.prompt.reconstruct import build_prompt
from corpus_prep.schema import Conversation, Turn

TYPES = entities.default_types()
CFG = load_config(
    overrides=["prompt.min_goal_support=2", "prompt.goal_similarity=0.7", "prompt.min_policy_support=2"]
).prompt
LIMIT = "Returns are only possible within 30 days of purchase."
LIMIT_90 = "Returns are only possible within 90 days of purchase."
LIMIT_PLAIN = "Returns are only possible within some days of purchase."
FEE = "There is a 5 dollar fee for every label we print."
QUESTION = "Can I have your zip code and your phone number?"
SENTENCES = [LIMIT, LIMIT_90, LIMIT_PLAIN, FEE, QUESTION]


class StubEmbedder:
    """One dimension per word, so strings that share words are similar."""

    def __init__(self):
        self.vocab = {}

    def embed(self, texts):
        X = np.zeros((len(texts), 128))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                X[row, self.vocab.setdefault(word, len(self.vocab))] = 1.0
        return X


class StubLLM:
    """Reads the goal off the customer's words and quotes the two known policies.

    "refund" in the transcript means the goal ``get refund``, otherwise
    ``return item``, or ``return customer item`` when the transcript says
    "please". As policies it points at every one of ``SENTENCES`` the
    transcript has, the question among them, and always at one sentence
    that stands in no transcript.
    """

    def __init__(self, goal=None, turn="1", reword=None):
        self.goal, self.turn, self.reword = goal, turn, reword

    def ask(self, prompt, schema, **kwargs):
        if "steps" in schema["properties"]:
            # asked to reword a workflow's steps. ``reword`` maps the numbered lines to new ones.
            if self.reword is None:
                raise LLMError("down")
            return {"steps": self.reword(prompt.split("Steps:\n")[1].split("\n\n")[0].splitlines())}
        if "goal_verb" not in schema["properties"]:
            return {"goal": self.goal or schema["properties"]["goal"]["enum"][0], "turn": self.turn}
        text = prompt.split("Transcript:")[1].split("Answer in these fields")[0]
        policies = ["we are always nice to people"] + [s for s in SENTENCES if s in text]
        if "refund" in text:
            return {"goal_verb": "get", "goal_object": "refund", "policies": policies}
        obj = "customer item" if "please" in text else "Item"
        return {"goal_verb": "return", "goal_object": obj, "policies": policies}

    def map(self, fn, items):
        return [fn(item) for item in items]


def conv(conv_id, *turns):
    roles = {"A": "agent", "C": "user"}
    c = Conversation(conv_id, "test", "text", [Turn(roles[s], s, text) for s, text in turns])
    return entities.tag(c, TYPES)


def return_conv(k, order_first=True, extra=(), please=""):
    """A return. The customer gives an order id and an email, in either order."""
    ask = [("C", f"my order is ab{1000 + k}5"), ("A", "thanks"), ("C", f"my email is jo{k}@example.com")]
    if not order_first:
        ask = [ask[2], ask[1], ask[0]]
    return conv(f"r{k}", ("C", f"I want to return this{please}"), *ask, ("A", "I pulled up your order"), *extra)


def build(convs, tools=(), results=None, arguments=None, llm=None, **changes):
    catalog = {
        "tools": [
            {
                "name": name,
                "examples": examples,
                "arguments": {a: {"type": t} for a, t in (arguments or {}).get(name, {}).items()},
                # result fields with the share of calls after which agents state them
                "result": {f: {"filled": share} for f, share in (results or {}).get(name, {}).items()},
            }
            for name, examples in tools
        ]
    }
    return build_prompt(convs, catalog, "test", CFG.model_copy(update=changes), llm or StubLLM(), StubEmbedder())


def goal(prompt, name):
    return next(g for g in prompt["goals"] if g["name"] == name)


def test_steps_follow_the_usual_order_of_the_conversations():
    """Three of four customers give the order id first, and the call comes after both values."""
    convs = [return_conv(k, order_first=k != 3) for k in range(4)]
    examples = [{"conv": c.id, "turn": 4} for c in convs]
    steps = goal(build(convs, [("look_up_order", examples)]), "return_item")["steps"]
    assert [(s["do"], s["what"], s["required"]) for s in steps] == [
        ("ask_for", "id", True),
        ("ask_for", "email", True),
        ("call", "look_up_order", True),
    ]


@pytest.mark.parametrize("used_by_tool, expected", [(4, ["order_id", "email"]), (2, ["order_id", "email"]), (0, ["id", "email"])])
def test_ask_step_is_named_after_the_argument_a_tool_took(used_by_tool, expected):
    """The lookup took the customer's id as ``order_id`` in all, half or none of four conversations."""
    convs = [return_conv(k) for k in range(4)]
    examples = [
        {"conv": c.id, "turn": 4, "inputs": {"order_id": f"AB{1000 + k}5"} if k < used_by_tool else {}}
        for k, c in enumerate(convs)
    ]
    prompt = build(convs, [("look_up_order", examples)], arguments={"look_up_order": {"order_id": "id"}})
    steps = goal(prompt, "return_item")["steps"]
    # with half, both names pass the threshold, and the bare type gives way to the argument name
    assert [s["what"] for s in steps if s["do"] == "ask_for"] == expected
    if used_by_tool:
        assert "Ask for the customer's order id." in goal(prompt, "return_item")["workflow"]


def test_call_follows_the_value_it_needs_even_when_it_happens_early():
    """Short chats give the id halfway through. Long ones give it at the start and look it up at once.

    On average the lookup sits earlier than the id, yet in every chat that
    has both the id comes first.
    """
    short = [conv(f"s{k}", ("C", "I want to return this"), ("C", f"my order is ab{1000 + k}5")) for k in range(3)]
    filler = [("A", "one moment")] * 7
    long = [
        conv(f"l{k}", ("C", "I want to return this"), ("C", f"my order is ab{2000 + k}5"), ("A", "I pulled up your order"), *filler)
        for k in range(2)
    ]
    examples = [{"conv": c.id, "turn": 2} for c in long]
    steps = goal(build(short + long, [("look_up_order", examples)]), "return_item")["steps"]
    assert [(s["do"], s["what"]) for s in steps] == [("ask_for", "id"), ("call", "look_up_order")]


def test_two_values_never_given_together_become_a_step_with_a_fallback():
    """Four customers give an email and two give an order id, and nobody gives both."""

    def one(k):
        value = f"my email is jo{k}@example.com" if k < 4 else f"my order is ab{1000 + k}5"
        return conv(f"r{k}", ("C", "I want to return this"), ("C", value), ("A", "thanks"))

    [step] = goal(build([one(k) for k in range(6)]), "return_item")["steps"]
    assert (step["what"], step["or"], step["required"], step["share"]) == ("email", "id", True, 1.0)
    workflow = goal(build([one(k) for k in range(6)]), "return_item")["workflow"]
    assert "1. Ask for the customer's email. If they cannot give it, ask for their id." in workflow

    # customers who give both values need both steps
    steps = goal(build([return_conv(k) for k in range(6)]), "return_item")["steps"]
    assert [s["what"] for s in steps] == ["id", "email"] and not any("or" in s for s in steps)


def test_reworded_steps_are_kept_only_if_nothing_was_lost():
    convs = [return_conv(k) for k in range(4)]
    tools = [("look_up_order", [{"conv": c.id, "turn": 4} for c in convs])]

    def run(reword):
        return goal(build(convs, tools, llm=StubLLM(reword=reword)), "return_item")

    polite = run(lambda lines: [f"Please {line.split('. ', 1)[1].lower()}" for line in lines])
    assert polite["smoothed"] and "1. Please ask for the customer's id." in polite["workflow"]

    # a rewording that loses the tool name, or a step, is thrown away
    for lossy in (lambda lines: [line.replace("look_up_order", "the order tool") for line in lines], lambda lines: lines[:-1]):
        kept = run(lossy)
        assert not kept["smoothed"]
        assert "3. Call look_up_order." in kept["workflow"]


def test_step_seen_in_few_conversations_is_optional_or_left_out():
    convs = [return_conv(k) for k in range(10)]
    # 4 of 10 conversations call a second tool, and 1 of 10 a third
    second = [{"conv": c.id, "turn": 4} for c in convs[:4]]
    third = [{"conv": convs[0].id, "turn": 2}]
    steps = goal(build(convs, [("send_label", second), ("check_stock", third)]), "return_item")["steps"]
    calls = {s["what"]: s["required"] for s in steps if s["do"] == "call"}
    assert calls == {"send_label": False}


def test_policy_is_a_statement_agents_repeat_word_for_word():
    """Of five sentences the model points at, only the repeated statement is a policy."""
    limit, fee, question = ("A", LIMIT), ("A", FEE), ("A", QUESTION)
    convs = [return_conv(0, extra=[limit, fee, question]), return_conv(1, extra=[limit, question]), return_conv(2)]
    prompt = build(convs)
    # the fee was stated once, the question is no rule, and one sentence stands in no transcript
    assert [p["text"] for p in goal(prompt, "return_item")["policies"]] == [LIMIT]
    assert prompt["base_policies"] == []
    assert LIMIT in goal(prompt, "return_item")["workflow"]


def test_policy_under_two_goals_moves_to_the_base_prompt():
    refund = [conv(f"f{k}", ("C", "I want a refund"), ("A", LIMIT)) for k in range(2)]
    convs = [return_conv(0, extra=[("A", LIMIT)]), return_conv(1), *refund]
    prompt = build(convs)
    assert [p["text"] for p in prompt["base_policies"]] == [LIMIT]
    assert LIMIT in prompt["base_prompt"]
    assert all(g["policies"] == [] for g in prompt["goals"])


def test_policy_stated_with_two_numbers_needs_a_clear_majority():
    """Agents give the return limit as 30 days in some conversations and 90 in others."""

    def policies(*said):
        convs = [return_conv(k, extra=[("A", sentence)]) for k, sentence in enumerate(said)]
        prompt = build(convs)
        return [(p["text"], len(p["support"])) for p in goal(prompt, "return_item")["policies"]], prompt

    kept, prompt = policies(LIMIT, LIMIT, LIMIT, LIMIT_90)
    assert kept == [(LIMIT, 3)]
    assert prompt["policy_conflicts"] == []

    kept, prompt = policies(LIMIT, LIMIT, LIMIT_90, LIMIT_90)
    assert kept == []
    assert [c["numbers"] for c in prompt["policy_conflicts"]] == [["30", "90"]]
    assert "days" not in goal(prompt, "return_item")["workflow"]

    # a wording without the number backs the policy, and the prompt keeps the number
    kept, prompt = policies(LIMIT, LIMIT_PLAIN, LIMIT_PLAIN)
    assert kept == [(LIMIT, 3)]
    assert prompt["policy_conflicts"] == []


def test_least_supported_policy_is_cut_when_the_workflow_is_too_long():
    limit, fee = ("A", LIMIT), ("A", FEE)
    convs = [return_conv(0, extra=[limit, fee]), return_conv(1, extra=[limit, fee]), return_conv(2, extra=[limit])]
    full = goal(build(convs), "return_item")
    assert [p["text"] for p in full["policies"]] == [LIMIT, FEE]

    prompt = build(convs, max_chars=len(full["workflow"]) - 1)
    cut = goal(prompt, "return_item")
    assert [p["text"] for p in cut["policies"]] == [LIMIT]
    assert "5 dollar fee" not in cut["workflow"] and len(cut["workflow"]) < len(full["workflow"])
    assert prompt["policies_cut_for_length"] == [FEE]


def test_step_every_goal_opens_with_moves_to_the_base_prompt():
    """Returns and refunds both start with the order id, then go separate ways."""
    returns = [return_conv(k) for k in range(2)]
    refunds = [
        conv(f"f{k}", ("C", "I want a refund"), ("C", f"my order is ab{2000 + k}5"), ("A", "I sent the refund"))
        for k in range(2)
    ]
    tools = [
        ("look_up_order", [{"conv": c.id, "turn": 4} for c in returns]),
        ("create_refund", [{"conv": c.id, "turn": 2} for c in refunds]),
    ]
    # agents state the refund amount after 9 calls in 10 and the account email after 4 in 10
    results = {"create_refund": {"success": 1.0, "refund_amount": 0.9, "account_email": 0.4}}
    prompt = build(returns + refunds, tools, results=results)

    assert prompt["opening_steps"] == [["ask_for", "id"]] and prompt["closing_steps"] == []
    assert "Ask for the customer's id." in prompt["base_prompt"]
    steps = {g["name"]: [(s["do"], s["what"]) for s in g["steps"]] for g in prompt["goals"]}
    assert steps == {
        "get_refund": [("call", "create_refund")],
        "return_item": [("ask_for", "email"), ("call", "look_up_order")],
    }
    # what agents usually say is always told, a rarer detail only when needed,
    # and nothing for a tool that returns only success
    workflow = goal(prompt, "get_refund")["workflow"]
    assert "2. Tell the customer the refund amount it returns." in workflow
    assert "3. Mention the account email only if the customer asks or needs it for the next step." in workflow
    assert "Tell the customer" not in goal(prompt, "return_item")["workflow"]


def test_goals_merge_by_object_and_rare_ones_are_dropped():
    convs = [return_conv(0), return_conv(1), return_conv(2, please=" please")]
    convs.append(conv("f0", ("C", "I want a refund"), ("A", "sure")))
    prompt = build(convs)
    assert [(g["name"], len(g["support"])) for g in prompt["goals"]] == [("return_item", 3)]
    assert prompt["dropped_goals"] == [{"goal": "get refund", "support": 1}]
    assert "return_item" in prompt["base_prompt"] and "get_refund" not in prompt["base_prompt"]


def test_workflow_loads_on_the_agent_turn_after_the_goal_is_clear():
    prompt = build([return_conv(k) for k in range(2)])
    c = conv("x", ("A", "hello"), ("C", "hi"), ("A", "how can I help?"), ("C", "a return"), ("A", "sure"))

    assert load_workflows([c], prompt, StubLLM(turn="2")) == []
    assert [len(t.tool_calls) for t in c.turns] == [0, 0, 0, 0, 1]
    [call] = c.turns[4].tool_calls
    assert call.args == {"goal": "return_item"}
    assert call.result == {"workflow": goal(prompt, "return_item")["workflow"]}
    assert c.context.metadata["goal"] == "return_item"


def test_unknown_goal_and_late_goal_load_nothing():
    prompt = build([return_conv(k) for k in range(2)])
    unknown = conv("u", ("C", "hi"), ("A", "hello"))
    late = conv("l", ("A", "hello"), ("C", "a return"))
    drops = load_workflows([unknown], prompt, StubLLM(goal="none"))
    drops += load_workflows([late], prompt, StubLLM())
    assert [d["reason"] for d in drops] == ["no goal fits", "no agent turn after the goal became clear"]
    assert unknown.context.metadata["goal"] == "unknown"
    assert not any(t.tool_calls for t in unknown.turns + late.turns)


def test_tool_called_twice_is_placed_at_its_last_call():
    """The agent opens the order screen at once, and looks the order up again when the id is in."""
    convs = [
        conv(f"c{k}", ("C", "I want to return this"), ("A", "let me look"), ("C", f"my order is ab{1000 + k}5"), ("A", "found it"))
        for k in range(3)
    ]
    examples = [{"conv": c.id, "turn": turn} for c in convs for turn in (1, 3)]
    steps = goal(build(convs, [("look_up_order", examples)]), "return_item")["steps"]
    assert [(s["do"], s["what"]) for s in steps] == [("ask_for", "id"), ("call", "look_up_order")]
