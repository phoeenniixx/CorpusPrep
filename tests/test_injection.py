"""Tool call injection and results, with a stub model."""

import pytest

from corpus_prep import entities
from corpus_prep.config import load_config
from corpus_prep.injection.injector import inject
from corpus_prep.llm import LLMError
from corpus_prep.schema import Conversation, Turn

TYPES = entities.default_types()
CFG = load_config().injection

CATALOG = {
    "tools": [
        {
            "name": "look_up_order",
            "description": "Looks up an order.",
            "arguments": {"order_id": {"type": "id", "required": True}},
            "result": {"success": {"type": "bool"}, "ship_date": {"type": "date"}},
        },
        {
            "name": "send_email",
            "description": "Sends an email.",
            "arguments": {"email": {"type": "email", "required": False}},
            "result": {"success": {"type": "bool"}},
        },
    ]
}


def conv(*turns, conv_id="c"):
    """Build a tagged conversation from ("A" or "C", text) pairs."""
    roles = {"A": "agent", "C": "user"}
    c = Conversation(conv_id, "test", "text", [Turn(roles[s], s, text) for s, text in turns])
    return entities.tag(c, TYPES)


class StubLLM:
    """Answers each kind of injection question from fixed settings.

    The tool is ``tool``, or ``send_email`` when the agent's message says
    "sent". An argument or result field gets ``pick`` when that is offered,
    and otherwise the last value offered.
    """

    def __init__(self, tool="look_up_order", pick=None, fail=False, second_choice="none"):
        self.tool, self.pick, self.fail, self.second_choice = tool, pick, fail, second_choice
        self.asked = []  # (kind of question, schema)

    def ask(self, prompt, schema, **kwargs):
        if self.fail:
            raise LLMError("down")
        if "Pick that tool." in prompt:
            self.asked.append(("tool", schema))
            message = prompt.split("The agent's next message:\nAGENT: ")[1].split("\n")[0]
            tool = "send_email" if "sent" in message and self.tool != "none" else self.tool
            offered = schema["properties"]["tool"]["enum"]
            return {"tool": next(t for t in (tool, self.second_choice, "none") if t in offered)}
        self.asked.append(("arguments" if "For each argument below" in prompt else "result", schema))
        return {
            name: self.pick if self.pick in spec["enum"] else spec["enum"][-1]
            for name, spec in schema["properties"].items()
        }

    def choose(self, prompt, schema, fields, **kwargs):
        return self.ask(prompt, schema)

    def map(self, fn, items):
        return [fn(item) for item in items]


def run(c, flagged, llm=None, catalog=CATALOG):
    llm = llm or StubLLM()
    convs, drops = inject([c], {c.id: flagged}, catalog, CFG, llm)
    return convs[0], drops, llm


def test_call_takes_its_values_from_the_conversation():
    c = conv(("C", "my order is ab10005"), ("A", "I pulled up your order, it ships on March 3rd"))
    c, drops, llm = run(c, [1])
    [call] = c.turns[1].tool_calls
    assert (call.name, call.args, call.inferred) == ("look_up_order", {"order_id": "ab10005"}, True)
    assert call.result == {"success": True, "ship_date": "March 3rd"}
    assert c.turns[1].meta["result_sources"] == {"success": "behaviour", "ship_date": 1}
    assert drops == []
    # one value fits the one required argument, so the model was only asked for the tool
    assert [kind for kind, _ in llm.asked] == ["tool"]
    # the call survives a round trip through JSON
    assert Conversation.from_dict(c.to_dict()).turns[1].tool_calls == [call]


def test_model_picks_an_argument_only_from_values_of_its_type_said_before():
    c = conv(
        ("C", "my order is ab10005, or maybe zz99991, and my email is jo@example.com"),
        ("A", "I pulled up your order qq77772, it ships on March 3rd"),
    )
    c, _, llm = run(c, [1], StubLLM(pick="ab10005"))
    kind, schema = llm.asked[1]
    assert kind == "arguments"
    # not the email, and not the id the agent says after the call
    assert schema["properties"]["order_id"]["enum"] == ["ab10005", "zz99991"]
    assert c.turns[1].tool_calls[0].args == {"order_id": "ab10005"}


def test_required_argument_with_no_value_means_no_call():
    c = conv(("C", "where is my order"), ("A", "I pulled up your order, it ships on March 3rd"))
    c, drops, _ = run(c, [1])
    assert c.turns[1].tool_calls == []
    assert drops == [
        {
            "stage": "injection",
            "conv": "c",
            "turn": 1,
            "reason": "no id value was said for the required argument order_id",
        }
    ]


def test_no_fitting_tool_means_no_call():
    c = conv(("C", "my order is ab10005"), ("A", "I pulled up your order"))
    c, drops, _ = run(c, [1], StubLLM(tool="none"))
    assert c.turns[1].tool_calls == []
    assert drops[0]["reason"] == "no tool fits"


def test_optional_argument_can_be_left_out():
    c = conv(("C", "my email is jo@example.com"), ("A", "I sent it"))
    with_email, _, _ = run(c, [1], StubLLM(pick="jo@example.com"))
    assert with_email.turns[1].tool_calls[0].args == {"email": "jo@example.com"}
    # with its only argument left out the call would send nothing, so it is not made
    c = conv(("C", "my email is jo@example.com"), ("A", "I sent it"))
    without, drops, _ = run(c, [1], StubLLM(pick="none"))
    assert without.turns[1].tool_calls == []
    assert drops[0]["reason"] == "no value was said for any argument of the tool"


CHECKS = {
    "tools": [
        {
            "name": "check_order",
            "description": "Checks an order.",
            "arguments": {"order_id": {"type": "id", "required": True}},
            "result": {"success": {"type": "bool"}},
        },
        CATALOG["tools"][1],
    ]
}


def repeat_conv(second_ask, then):
    return conv(
        ("C", "my order is ab10005"),
        ("A", "Thanks, one moment"),
        ("C", second_ask),
        ("A", then),
    )


def test_call_that_repeats_an_earlier_one_is_not_made():
    """The agent only asks the next question, and the order was already checked with this id."""
    c, drops, _ = run(repeat_conv("ok", "And what did it cost?"), [1, 3], StubLLM(tool="check_order"), CHECKS)
    assert [len(t.tool_calls) for t in c.turns] == [0, 1, 0, 0]
    assert [(d["turn"], d["reason"]) for d in drops] == [(3, "an earlier call already covers this turn")]

    # a new order id makes it a new call
    c, drops, _ = run(repeat_conv("also order zz99991", "One moment"), [1, 3], StubLLM(tool="check_order", pick="zz99991"), CHECKS)
    assert [k.args for t in c.turns for k in t.tool_calls] == [{"order_id": "ab10005"}, {"order_id": "zz99991"}]
    assert drops == []


def test_model_picks_again_when_its_first_tool_would_repeat():
    """Something did happen at the turn, only not another order check."""
    llm = StubLLM(tool="check_order", pick="jo@example.com", second_choice="send_email")
    c, drops, _ = run(repeat_conv("my email is jo@example.com", "It is on its way"), [1, 3], llm, CHECKS)
    assert [(k.name, k.args) for k in c.turns[3].tool_calls] == [("send_email", {"email": "jo@example.com"})]
    assert drops == []

    # with nothing new from the customer there is no second pick
    llm = StubLLM(tool="check_order", second_choice="send_email")
    c, drops, _ = run(repeat_conv("ok thanks", "It is on its way"), [1, 3], llm, CHECKS)
    assert c.turns[3].tool_calls == []
    assert [kind for kind, _ in llm.asked] == ["tool", "tool"]


def test_failure_phrase_makes_the_call_unsuccessful():
    c = conv(("C", "my order is ab10005"), ("A", "I couldn't find that order, sorry"))
    c, _, _ = run(c, [1])
    assert c.turns[1].tool_calls[0].result["success"] is False


def test_tool_is_offered_only_where_the_agent_states_its_result():
    """The ship date said after the second call must not earn the first turn a lookup."""
    c = conv(
        ("C", "my order is ab10005"),
        ("A", "Thanks, one moment"),
        ("C", "and when does it ship?"),
        ("A", "I pulled up your order, it ships on March 3rd"),
    )
    c, drops, llm = run(c, [1, 3])
    # at turn 1 only the tool that returns nothing but success was on offer
    assert llm.asked[0][1]["properties"]["tool"]["enum"] == ["send_email", "none"]
    assert c.turns[1].tool_calls == [] and [d["turn"] for d in drops] == [1]
    assert c.turns[3].tool_calls[0].result == {"success": True, "ship_date": "March 3rd"}


@pytest.mark.parametrize("filled, called", [(0.9, False), (0.2, True)])
def test_tool_whose_result_is_rarely_stated_needs_no_stated_value(filled, called):
    """Agents state the ship date after ``filled`` of the lookups. This turn states none."""
    look_up = {**CATALOG["tools"][0], "result": {"success": {"type": "bool"}, "ship_date": {"type": "date", "filled": filled}}}
    c = conv(("C", "my order is ab10005"), ("A", "Thanks, I have it here"))
    c, drops, _ = run(c, [1], catalog={"tools": [look_up]})
    assert [call.name for call in c.turns[1].tool_calls] == ["look_up_order"] * called
    assert [d["reason"] for d in drops] == ["no tool fits what the agent says next"] * (not called)
    if called:
        assert c.turns[1].tool_calls[0].result == {"success": True}


def test_failed_call_can_be_any_tool_and_returns_no_values():
    c = conv(("C", "my order is ab10005"), ("A", "I couldn't find that order, sorry"))
    c, _, _ = run(c, [1])
    [call] = c.turns[1].tool_calls
    assert (call.name, call.result) == ("look_up_order", {"success": False})


def test_model_picks_between_several_result_values_or_none():
    text = "I pulled up your order, it ships on March 3rd and arrives on March 9th"
    c, _, llm = run(conv(("C", "my order is ab10005"), ("A", text)), [1], StubLLM(pick="March 9th"))
    kind, schema = llm.asked[-1]
    assert kind == "result"
    assert schema["properties"]["ship_date"]["enum"] == ["March 3rd", "March 9th", "none"]
    assert c.turns[1].tool_calls[0].result["ship_date"] == "March 9th"
    assert c.turns[1].meta["result_sources"]["ship_date"] == 1

    # a field the model finds no value for is left out, not set to null
    c, _, _ = run(conv(("C", "my order is ab10005"), ("A", text)), [1], StubLLM(pick="none"))
    assert c.turns[1].tool_calls[0].result == {"success": True}


def test_enum_fields_take_only_catalog_values_that_stand_in_the_conversation():
    catalog = {
        "tools": [
            {
                "name": "book_seat",
                "description": "Books a seat.",
                "arguments": {"seating_class": {"type": "enum", "values": ["economy", "business"], "required": True}},
                "result": {
                    "success": {"type": "bool"},
                    "seat_status": {"type": "enum", "values": ["confirmed", "waitlisted"]},
                },
            }
        ]
    }
    c = conv(("C", "Economy, please"), ("A", "Your seat is confirmed"))
    c, _, _ = run(c, [1], StubLLM(tool="book_seat"), catalog)
    [call] = c.turns[1].tool_calls
    assert call.args == {"seating_class": "economy"}
    assert call.result == {"success": True, "seat_status": "confirmed"}

    # "first" is no value the catalog knows, so the required argument has none
    c = conv(("C", "first class, please"), ("A", "Your seat is confirmed"))
    c, drops, _ = run(c, [1], StubLLM(tool="book_seat"), catalog)
    assert c.turns[1].tool_calls == [] and len(drops) == 1


def test_failed_request_drops_that_call_only():
    c = conv(("C", "my order is ab10005"), ("A", "I pulled up your order"))
    c, drops, _ = run(c, [1], StubLLM(fail=True))
    assert c.turns[1].tool_calls == []
    assert drops[0]["reason"].startswith("model request failed")


def test_empty_catalog_reports_every_flagged_turn_and_asks_nothing():
    c = conv(("C", "my order is ab10005"), ("A", "I pulled up your order"))
    c, drops, llm = run(c, [1], catalog={"tools": []})
    assert c.turns[1].tool_calls == [] and llm.asked == []
    assert [(d["turn"], d["reason"]) for d in drops] == [(1, "the catalog has no tools")]
