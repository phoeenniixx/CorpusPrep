"""The catalog builder, with a stub model and stub embeddings."""

import numpy as np
import pytest

from corpus_prep import entities
from corpus_prep.catalog.builder import build_catalog, describe, merge_similar
from corpus_prep.config import load_config
from corpus_prep.llm import LLMError
from corpus_prep.schema import Conversation, Turn

TYPES = entities.default_types()
# the stability check and the catalog steps are off here and switched on by the tests that cover them
CFG = load_config(
    overrides=["catalog.merge_similarity=0.7", "catalog.resamples=0", "catalog.steps=[]", "catalog.describe_batch=1"]
).catalog


def conv(conv_id, *turns):
    """Build a tagged conversation from ("A" or "C", text) pairs."""
    roles = {"A": "agent", "C": "user"}
    c = Conversation(conv_id, "test", "text", [Turn(roles[s], s, text) for s, text in turns])
    return entities.tag(c, TYPES)


class StubEmbedder:
    """One dimension per word, so strings that share words are similar."""

    def __init__(self):
        self.vocab = {}

    def embed(self, texts):
        X = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for word in text.split():
                X[row, self.vocab.setdefault(word, len(self.vocab))] = 1.0
        return X


class StubLLM:
    """Describes a turn from the words in the agent's message.

    "pulled up" is a look-up and "cancelled" a cancel. The object is the
    word after "your", or ``objects[conversation's first id]`` when given.
    Every offered input is picked, an email labelled "email" and anything
    else "order id". Every offered output is picked and labelled "ship date".

    ``details`` and ``facts`` are the quotes it gives, the same for every turn.
    """

    def __init__(
        self, name="look_up_order", fail_naming=False, objects=None, details=(), facts=(), id_label=None
    ):
        self.name, self.fail_naming, self.objects = name, fail_naming, objects or {}
        self.pick_back = None  # agent message -> the tool picked for it, for the pick-back test
        self.match = None  # the known kind it picks whenever that is offered
        self.argument_text = "the order number"  # its description of every argument
        self.id_label = id_label or (lambda value: "Order ID")
        self.details, self.facts = list(details), list(facts)
        self.schemas = []

    def ask(self, prompt, schema, **kwargs):
        if "Describe what the agent types" in prompt:
            return {arg: self.argument_text for arg in schema["properties"]}
        if prompt.startswith("A support agent uses"):
            if self.fail_naming:
                raise LLMError("down")
            return {"name": self.name, "description": " Looks something up. "}
        message = prompt.split("The agent's next message:\nAGENT: ")[1].split("\n")[0]
        if "Pick that tool." in prompt:
            return {"tool": self.pick_back(message)}
        self.schemas.append(schema)
        if "broken" in message:
            raise LLMError("down")
        offered = {
            key: schema["properties"][key]["items"]["properties"]["value"]["enum"]
            for key in ("inputs", "outputs")
            if key in schema["properties"]
        }
        obj = message.split("your ")[1].split()[0].strip(",.")
        for marker, replacement in self.objects.items():
            if marker in prompt:
                obj = replacement
        answer = {"operation": "cancel" if "cancelled" in message else "look_up", "object": obj}
        if "kind" in schema["properties"]:
            answer["kind"] = self.match if self.match in schema["properties"]["kind"]["enum"] else "new"
        answer["facts"] = self.facts
        if "details" in schema["properties"]:
            answer["details"] = self.details
        if "inputs" in offered:
            answer["inputs"] = [
                {"value": v, "label": "email" if "@" in v else self.id_label(v)} for v in offered["inputs"]
            ]
        if "outputs" in offered:
            answer["outputs"] = [{"value": v, "label": "ship date"} for v in offered["outputs"]]
        return answer

    def choose(self, prompt, schema, fields, **kwargs):
        return self.ask(prompt, schema)

    def map(self, fn, items):
        return [fn(item) for item in items]


def order_conv(k, extra=""):
    return conv(
        f"c{k}",
        ("C", f"my order is ab{1000 + k}5{extra}"),
        ("A", "I pulled up your order, it ships on March 3rd"),
    )


def build(convs, llm=None, cfg=CFG, flagged=None):
    flagged = flagged or {c.id: [1] for c in convs}
    return build_catalog(convs, flagged, "test", cfg, llm or StubLLM(), StubEmbedder())


def test_descriptions_of_one_operation_and_object_become_one_tool():
    convs = [order_conv(k) for k in range(3)]
    catalog = build(convs, StubLLM(objects={"ab10025": "customer order"}))
    assert catalog["flagged_turns"] == 3 and catalog["described"] == 3
    [tool] = catalog["tools"]
    assert tool["name"] == "look_up_order"
    assert tool["description"] == "Looks something up."
    assert tool["arguments"] == {"order_id": {"type": "id", "required": True}}
    assert tool["result"] == {"success": {"type": "bool"}, "ship_date": {"type": "date", "filled": 1.0}}
    assert tool["support"] == ["c0", "c1", "c2"]
    # the near-duplicate object was merged, and the merge is on record
    assert catalog["merges"] == [{"object": "customer order", "merged_into": "order", "by": "embedding"}]


def test_shared_inputs_decide_on_object_words_that_embeddings_leave_open():
    """ "customer order" is 0.71 similar to "order", under the merge mark and over the ask mark."""
    cfg = load_config(overrides=["catalog.merge_similarity=0.9", "catalog.ask_similarity=0.65"]).catalog
    llm = StubLLM(objects={"zz": "customer order"})

    # both words' calls take an order id
    same = conv("zz", ("C", "zz my order is ab10095"), ("A", "I pulled up your order"))
    catalog = build([order_conv(k) for k in range(3)] + [same], llm, cfg=cfg)
    assert catalog["merges"] == [{"object": "customer order", "merged_into": "order", "by": "inputs"}]
    assert len(catalog["tools"][0]["support"]) == 4

    # the other word's call takes an email
    other = conv("zz", ("C", "zz my email is jo@example.com"), ("A", "I pulled up your order"))
    catalog = build([order_conv(k) for k in range(3)] + [other], llm, cfg=cfg)
    assert catalog["merges"] == []
    assert len(catalog["tools"][0]["support"]) == 3


def test_quoted_fact_becomes_an_enum_field_with_the_values_seen_twice():
    def status_conv(k, status):
        return conv(f"c{k}", ("C", f"my order is ab{1000 + k}5"), ("A", f"I pulled up your order, it is {status}"))

    convs = [status_conv(k, s) for k, s in enumerate(["shipped", "shipped", "delayed", "delayed", "lost"])]
    facts = [{"label": "Order Status", "value": v} for v in ("shipped", "delayed", "lost")]
    [tool] = build(convs, StubLLM(facts=facts))["tools"]
    # each turn keeps only the quote that stands in it, and "lost" was seen once
    # and the agent states one of the two kept values after 4 of the 5 calls
    assert tool["result"]["order_status"] == {"type": "enum", "values": ["shipped", "delayed"], "filled": 0.8}


@pytest.mark.parametrize("statuses, result", [(["shipped", "shipped", "great", "great"], ["shipped"]), (["great"] * 4, None)])
def test_result_value_agents_say_everywhere_is_removed(statuses, result):
    """Agents say "great" after half the look-ups and in every closing turn, "shipped" only after look-ups."""

    def status_conv(k, status):
        return conv(
            f"c{k}",
            ("C", f"my order is ab{1000 + k}5"),
            ("A", f"I pulled up your order, it is {status}"),
            ("C", "thanks"),
            ("A", "Great, have a nice day"),
        )

    convs = [status_conv(k, s) for k, s in enumerate(statuses)]
    llm = StubLLM(facts=[{"label": "order status", "value": v} for v in ("shipped", "great")])
    [tool] = build(convs, llm, cfg=CFG.model_copy(update={"steps": ["result_values"]}))["tools"]
    # a field with no value left goes with them
    assert tool["result"].get("order_status", {}).get("values") == result
    assert tool["removed_result_values"] == {"order_status": ["great"]}


@pytest.mark.parametrize("stated, kept", [(2, False), (4, True)])
def test_result_field_the_agent_rarely_states_is_dropped(stated, kept):
    """A field that injection could fill after 2 calls in 10 would be empty in most results."""

    def status_conv(k):
        said = "I pulled up your order" + (", it is shipped" if k < stated else "")
        return conv(f"c{k}", ("C", f"my order is ab{1000 + k}5"), ("A", said))

    facts = [{"label": "order status", "value": "shipped"}]
    cfg = CFG.model_copy(update={"min_result_fill": 0.3})
    [tool] = build([status_conv(k) for k in range(10)], StubLLM(facts=facts), cfg=cfg)["tools"]
    assert ("order_status" in tool["result"]) is kept
    assert tool["unfilled_fields"] == ([] if kept else ["order_status"])


def test_quoted_detail_must_be_the_customers_own_words_and_no_typed_value():
    c = conv("c0", ("A", "window or aisle?"), ("C", "aisle please, order ab10005"), ("A", "I pulled up your seat"))
    details = [
        {"label": "seat side", "value": "Aisle"},
        {"label": "other side", "value": "window"},  # the agent said it, not the customer
        {"label": "order", "value": "ab10005"},  # a typed value, offered as an input already
        {"label": "wish", "value": "first class"},  # nobody said it
    ]
    d = describe(StubLLM(details=details), c, 2, CFG)
    assert [x for x in d["inputs"] if x[0] == "enum"] == [("enum", "seat side", "aisle")]


def test_tool_seen_in_one_conversation_is_dropped():
    convs = [order_conv(k) for k in range(2)]
    convs.append(conv("c9", ("C", "cancel it"), ("A", "I cancelled your booking")))
    catalog = build(convs)
    assert [t["operation"] for t in catalog["tools"]] == ["look_up"]
    assert catalog["dropped"] == [
        {"operation": "cancel", "object": "booking", "support": 1, "reason": "low support"}
    ]


def test_argument_in_under_the_required_share_of_examples_is_optional():
    convs = [order_conv(k, extra=" and my email is jo@example.com" if k < 2 else "") for k in range(4)]
    [tool] = build(convs)["tools"]
    assert tool["arguments"] == {
        "email": {"type": "email", "required": False},
        "order_id": {"type": "id", "required": True},
    }


def test_two_labels_never_seen_together_are_one_argument():
    """Half the calls say "order id" and half say "customer order id" for the one id they take."""
    convs = [order_conv(k) for k in range(4)]
    llm = StubLLM(id_label=lambda v: "order id" if v in ("ab10005", "ab10015") else "customer order id")
    [tool] = build(convs, llm)["tools"]
    assert tool["arguments"] == {"customer_order_id": {"type": "id", "required": True}}

    # with both labels in one call they are two arguments
    two = [conv(f"c{k}", ("C", f"order ab{k}0005 and pin xy{k}0007"), ("A", "I pulled up your order")) for k in range(3)]
    llm = StubLLM(id_label=lambda v: "order id" if v.startswith("ab") else "customer order id")
    [tool] = build(two, llm)["tools"]
    assert sorted(tool["arguments"]) == ["customer_order_id", "order_id"]


def test_label_that_only_names_the_type_takes_a_specific_one():
    """The model labels some ids just "id". The corpus knows "order id" (5 times) and "pin" (3 times)."""
    two = [conv(f"c{k}", ("C", f"order ab{k}0005 and pin xy{k}0007"), ("A", "I pulled up your order")) for k in range(3)]
    one = [order_conv(k) for k in range(3, 6)]

    def label(v):
        if v in ("ab10045", "xy20007"):  # a lone order id, and a pin next to an order id
            return "id"
        return "order id" if v.startswith("ab") else "pin"

    [tool] = build(two + one, StubLLM(id_label=label))["tools"]
    assert sorted(tool["arguments"]) == ["order_id", "pin"]
    inputs = {e["conv"]: e["inputs"] for e in tool["examples"]}
    assert inputs["c4"] == {"order_id": "ab10045"}
    assert inputs["c2"] == {"order_id": "ab20005", "pin": "xy20007"}

    # with no specific label in the corpus the bare one stays
    [tool] = build([order_conv(k) for k in range(3)], StubLLM(id_label=lambda v: "id"))["tools"]
    assert list(tool["arguments"]) == ["id"]


def test_inputs_are_offered_only_from_values_said_before_the_turn():
    c = conv(
        "c0",
        ("C", "hi"),
        ("A", "I pulled up your order"),
        ("C", "it is ab10005"),
        ("A", "I pulled up your order ab10005"),
    )
    llm = StubLLM()
    build([c, order_conv(1)], llm, flagged={"c0": [1, 3], "c1": [1]})
    first, second = llm.schemas[0]["properties"], llm.schemas[1]["properties"]
    assert "inputs" not in first and "outputs" not in first  # nothing was said yet
    assert second["inputs"]["items"]["properties"]["value"]["enum"] == ["ab10005"]
    assert "outputs" not in second  # the id is not new in the agent's message


def test_inputs_are_the_values_said_since_the_call_before():
    c = conv(
        "c0",
        ("C", "my order is ab10005"),
        ("A", "I pulled up your order"),
        ("C", "my email is jo@example.com"),
        ("A", "I pulled up your account"),
        ("C", "thanks"),
        ("A", "I pulled up your refund"),
    )
    llm = StubLLM()
    build([c], llm, flagged={"c0": [1, 3, 5]})
    offered = [s["properties"]["inputs"]["items"]["properties"]["value"]["enum"] for s in llm.schemas]
    assert offered[0] == ["ab10005"]
    assert offered[1] == ["jo@example.com"]  # the order id went into the first call
    assert offered[2] == ["ab10005", "jo@example.com"]  # nothing new was said, so all are offered


def test_failed_description_is_counted_and_the_rest_still_builds():
    convs = [order_conv(k) for k in range(2)]
    convs.append(conv("c9", ("C", "hi"), ("A", "broken")))
    catalog = build(convs)
    assert catalog["failed"] == 1 and catalog["described"] == 2
    assert len(catalog["tools"]) == 1


def test_failed_naming_falls_back_to_operation_and_object():
    [tool] = build([order_conv(k) for k in range(2)], StubLLM(fail_naming=True))["tools"]
    assert tool["name"] == "look_up_order"
    assert tool["description"] == "Look up order"


def cancel_conv(k):
    return conv(f"x{k}", ("C", "cancel it"), ("A", "I cancelled your booking"))


def test_two_groups_given_one_name_are_one_tool():
    """The model names the lookups and the cancellations alike, so it sees one tool in them."""
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    catalog = build(convs, StubLLM(name="Look-Up Order!"))
    [tool] = catalog["tools"]
    assert tool["name"] == "look_up_order" and len(tool["support"]) == 5
    # the order id came with 3 of the 5 calls, so it is an argument still, and now a required one
    assert tool["arguments"] == {"order_id": {"type": "id", "required": True}}
    assert catalog["merges"] == [{"object": "cancel booking", "merged_into": "look_up_order", "by": "name"}]


def test_tool_that_rests_on_the_fewest_conversations_is_unstable():
    """Two conversations is the threshold, so losing either one loses the cancel tool."""
    convs = [order_conv(k) for k in range(8)] + [cancel_conv(k) for k in range(2)]
    cfg = CFG.model_copy(update={"resamples": 50, "min_stability": 0.8})
    catalog = build(convs, StubLLM(fail_naming=True), cfg=cfg)
    assert [t["name"] for t in catalog["tools"]] == ["look_up_order"]
    assert catalog["dropped"] == [{"operation": "cancel", "object": "booking", "support": 2, "reason": "unstable"}]


@pytest.mark.parametrize(
    "seen_as, keep_share, tools, merges, dropped",
    [
        ("cancel_booking", 1.0, ["look_up_order", "cancel_booking"], 0, []),
        ("look_up_order", 1.0, ["look_up_order"], 1, []),
        ("none", 1.0, ["look_up_order"], 0, ["not picked back"]),
        # the cancel tool is in 2 of 5 conversations
        ("none", 0.4, ["look_up_order", "cancel_booking"], 0, []),
        ("look_up_order", 0.4, ["look_up_order"], 1, []),
    ],
)
def test_tool_the_model_cannot_pick_back_joins_another_or_goes(seen_as, keep_share, tools, merges, dropped):
    """The model is shown the cancellation turns and names the tool it thinks was used."""
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    llm = StubLLM(fail_naming=True)
    llm.pick_back = lambda message: seen_as if "cancelled" in message else "look_up_order"
    cfg = CFG.model_copy(update={"steps": [{"pick_back": {"examples": 2, "keep_share": keep_share}}]})
    catalog = build(convs, llm, cfg=cfg)
    assert [t.get("picked_back", True) for t in catalog["tools"]] == [True] + [seen_as != "none"] * (len(tools) - 1)
    assert [t["name"] for t in catalog["tools"]] == tools
    assert len(catalog["tools"][0]["support"]) == (5 if merges else 3)
    assert [m["by"] for m in catalog["merges"]] == ["pick_back"] * merges
    assert [d["reason"] for d in catalog["dropped"]] == dropped


@pytest.mark.parametrize(
    "lookups, given, min_fields, tools",
    [
        # the cancellations take an order id and return a ship date, like the look-ups
        (6, "my order is zz{k}5", 2, {"look_up_order": 8}),
        # 2 conversations are over half of 3, so the two tools are of a size
        (3, "my order is zz{k}5", 2, {"look_up_order": 3, "cancel_order": 2}),
        # the cancellations take an email, which the look-ups do not
        (6, "my email is jo{k}@example.com", 2, {"look_up_order": 6, "cancel_order": 2}),
        # two shared fields are too few to go by
        (6, "my order is zz{k}5", 3, {"look_up_order": 6, "cancel_order": 2}),
    ],
)
def test_small_tool_with_no_field_of_its_own_joins_the_larger_one(lookups, given, min_fields, tools):
    convs = [order_conv(k) for k in range(lookups)] + [
        conv(f"x{k}", ("C", given.format(k=1000 + k)), ("A", "I cancelled your order, it ships on March 3rd"))
        for k in range(2)
    ]
    llm = StubLLM(fail_naming=True, id_label=lambda v: "order id")
    catalog = build(convs, llm, cfg=CFG.model_copy(update={"steps": [{"merge_overlap": {"min_fields": min_fields}}]}))
    assert {t["name"]: len(t["support"]) for t in catalog["tools"]} == tools
    assert [m["by"] for m in catalog["merges"]] == ["overlap"] * (len(tools) == 1)


def test_pick_back_merge_keeps_the_name_of_the_larger_tool():
    """The model takes the 3 look-ups for cancellations, and the 2 cancellations for cancellations."""
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    llm = StubLLM(fail_naming=True)
    llm.pick_back = lambda message: "cancel_booking"
    catalog = build(convs, llm, cfg=CFG.model_copy(update={"steps": [{"pick_back": {"examples": 2}}]}))
    [tool] = catalog["tools"]
    assert (tool["name"], len(tool["support"])) == ("look_up_order", 5)


@pytest.mark.parametrize(
    "match, similarity, tools, used",
    [
        ("look up order", 0.0, {"look_up_order": 5}, True),
        # "cancel booking" shares no word with "look up order", so the pick does not count
        ("look up order", 0.5, {"look_up_order": 3, "cancel_booking": 2}, False),
        (None, 0.0, {"look_up_order": 3, "cancel_booking": 2}, None),
    ],
)
def test_turn_takes_a_kind_found_in_earlier_turns_when_the_model_picks_it(match, similarity, tools, used):
    """The model words the last two turns as a cancellation and picks ``match`` from the list."""
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    llm = StubLLM(fail_naming=True)
    llm.match = match
    catalog = build(convs, llm, cfg=CFG.model_copy(update={"kind_similarity": similarity}))
    assert {t["name"]: len(t["support"]) for t in catalog["tools"]} == tools
    assert catalog["kind_picks"] == (
        [{"said": "cancel booking", "picked": "look up order", "similarity": 0.0, "used": used, "turns": 2}] if match else []
    )
    offered = [s["properties"].get("kind", {}).get("enum") for s in llm.schemas]
    assert offered[:2] == [None, ["look up order", "new"]]
    if not match:
        assert offered[4] == ["look up order", "cancel booking", "new"]

def test_conversations_of_one_batch_see_only_the_kinds_of_earlier_batches():
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    llm = StubLLM(fail_naming=True)
    catalog = build(convs, llm, cfg=CFG.model_copy(update={"describe_batch": 2}))
    offered = [s["properties"].get("kind", {}).get("enum") for s in llm.schemas]
    # the fourth conversation is the first cancellation, and the third look-up shares its batch
    assert offered == [None, None, ["look up order", "new"], ["look up order", "new"], ["look up order", "cancel booking", "new"]]
    assert {t["name"]: len(t["support"]) for t in catalog["tools"]} == {"look_up_order": 3, "cancel_booking": 2}


@pytest.mark.parametrize("recent, shown", [(0, ["look up order"]), (1, ["cancel booking"])])
def test_list_of_known_kinds_holds_the_most_common_and_the_latest(recent, shown):
    """One slot. Three look-ups came first, then a cancellation, and the last turn sees the list."""
    convs = [order_conv(k) for k in range(3)] + [cancel_conv(k) for k in range(2)]
    llm = StubLLM(fail_naming=True)
    build(convs, llm, cfg=CFG.model_copy(update={"known_kinds": 1, "recent_kinds": recent}))
    assert llm.schemas[4]["properties"]["kind"]["enum"] == [*shown, "new"]


@pytest.mark.parametrize(
    "written, exported",
    [
        ("  the order   number ", "the order number"),
        # too long, so the export describes the argument by its type
        ("word " * 30, "order id, a value of type id"),
        # the model gave back a customer's value
        ("AB10005", "order id, a value of type id"),
    ],
)
def test_argument_description_reaches_the_exported_schema(written, exported):
    from corpus_prep.runtimes.json_tools import JsonTools

    llm = StubLLM()
    llm.argument_text = written
    cfg = CFG.model_copy(update={"steps": ["argument_descriptions"]})
    catalog = build([order_conv(k) for k in range(3)], llm, cfg=cfg)
    [tool] = JsonTools().tools({"goals": []}, catalog)
    assert tool["function"]["parameters"]["properties"]["order_id"]["description"] == exported


def test_corpus_block_overrides_a_stage_setting_for_that_corpus_only():
    cfg = load_config(overrides=["corpora.abcd.catalog.steps=[]", "corpora.abcd.prompt.min_goal_support=7"])
    assert cfg.for_corpus("catalog", "abcd").steps == []
    assert cfg.for_corpus("catalog", "taskmaster2").steps == cfg.catalog.steps != []
    assert cfg.for_corpus("prompt", "abcd").min_goal_support == 7
    assert cfg.for_corpus("prompt", "abcd").goal_verbs == cfg.prompt.goal_verbs
    with pytest.raises(ValueError):
        load_config(overrides=["corpora.abcd.catalog.no_such_key=1"])


def test_cap_keeps_the_best_supported_tools():
    convs = [order_conv(k) for k in range(3)]
    convs += [conv(f"x{k}", ("C", "cancel it"), ("A", "I cancelled your booking")) for k in range(2)]
    cfg = load_config(overrides=["catalog.max_tools=1"]).catalog
    catalog = build(convs, cfg=cfg)
    assert [t["operation"] for t in catalog["tools"]] == ["look_up"]
    assert catalog["dropped"][0]["reason"] == "over max_tools"


@pytest.mark.parametrize("threshold, expected", [(0.7, "order"), (0.9, "customer order")])
def test_merge_similar_joins_the_more_frequent_string(threshold, expected):
    same = merge_similar({"order": 5, "customer order": 2, "flight": 3}, StubEmbedder(), threshold)
    assert same["customer order"] == expected
    assert same["order"] == "order" and same["flight"] == "flight"


def test_one_label_under_two_types_is_one_argument():
    """A pin is read as an id in three calls and as a plain number in two."""
    pins = ["xy10007", "xy10017", "xy10027", "673", "6533"]
    convs = [conv(f"c{k}", ("C", f"my pin is {pin}"), ("A", "I pulled up your order")) for k, pin in enumerate(pins)]
    [tool] = build(convs, StubLLM(id_label=lambda v: "pin"))["tools"]
    assert tool["arguments"] == {"pin": {"type": "id", "required": True}}
    assert [e["inputs"] for e in tool["examples"]] == [{"pin": pin} for pin in pins]
