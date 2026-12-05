"""Loading, cleaning and validation in BaseDataset, and the two corpus classes."""

import json

import pytest

from corpus_prep import registry
from corpus_prep.datasets.abcd import ABCDDataset
from corpus_prep.datasets.base import BaseDataset
from corpus_prep.datasets.taskmaster2 import Taskmaster2Dataset
from corpus_prep.schema import Context, Conversation, RefAction, Reference, Turn


class ListDataset(BaseDataset):
    """Reads records from memory. A record is (id, [(speaker, text)], [action turn_idx], kind)."""

    _tags = {"short_name": "list_for_tests", "use_case_field": "kind"}
    roles = {"A": "agent", "C": "user"}

    def __init__(self, records, use_cases=None, max_failed_share=0.05):
        self.records = records
        super().__init__(path=None, use_cases=use_cases, max_failed_share=max_failed_share)

    def _read_raw(self):
        yield from self.records

    def _to_conversation(self, raw):
        conv_id, turns, action_at, kind = raw
        return Conversation(
            id=conv_id,
            corpus="test",
            modality="text",
            turns=[Turn(self.roles.get(s), s, text) for s, text in turns],
            context=Context(metadata={"kind": kind}),
            reference=Reference(actions=[RefAction(i, "act", []) for i in action_at]),
        )


def rec(conv_id="c1", turns=(("A", "hi"), ("C", "hello")), actions=(), kind="k"):
    return (conv_id, list(turns), list(actions), kind)


def test_merge_keeps_message_boundaries():
    """A message that ends without punctuation must not run into the next one."""
    turns = [
        ("A", "Hi!"),
        ("A", "How can I help?"),
        ("C", "Joseph Banter"),
        ("C", "Order ID: 9596115130"),
        ("C", "thanks"),
    ]
    [conv] = ListDataset([rec(turns=turns)]).load()
    assert [(t.role, t.text) for t in conv.turns] == [
        ("agent", "Hi! How can I help?"),
        ("user", "Joseph Banter. Order ID: 9596115130. thanks"),
    ]


@pytest.mark.parametrize(
    "action_at, expected",
    [
        (0, 0),  # before the first turn
        (2, 1),  # before raw turn 2, which is the user turn after the merge
        (1, 0),  # between two agent messages that merge into turn 0
        (4, 3),  # after the last raw turn, so after the last cleaned turn
    ],
)
def test_actions_follow_merged_turns(action_at, expected):
    """An annotation must keep pointing at the same message after turns merge."""
    turns = [("A", "a0"), ("A", "a1"), ("C", "c2"), ("A", "a3")]
    [conv] = ListDataset([rec(turns=turns, actions=[action_at])]).load()
    assert len(conv.turns) == 3
    assert conv.reference.actions[0].turn_idx == expected


def test_action_before_dropped_turn_moves_on():
    """An action placed before a whitespace-only turn moves to the next surviving turn."""
    turns = [("A", "a0"), ("C", "   "), ("A", "a2"), ("C", "c3")]
    [conv] = ListDataset([rec(turns=turns, actions=[1])]).load()
    # the empty turn is dropped, a0 and a2 merge into turn 0
    assert [t.text for t in conv.turns] == ["a0. a2", "c3"]
    assert conv.reference.actions[0].turn_idx == 0


def test_unmapped_speaker_is_skipped_and_reported():
    records = [rec(f"ok{i}") for i in range(30)] + [rec("bad", turns=[("A", "hi"), ("BOT", "x")])]
    ds = ListDataset(records)
    convs = ds.load()
    assert "bad" not in {c.id for c in convs}
    assert len(convs) == 30
    assert "BOT" in ds.load_report_["failed"]["bad"][0]


def test_too_many_failures_stop_the_load():
    records = [rec("ok"), rec("bad", turns=[("BOT", "x")])]
    with pytest.raises(ValueError, match="1 of 2"):
        ListDataset(records).load()


def test_duplicate_id_keeps_first():
    records = [rec("dup", turns=[("A", "first")]), rec("dup", turns=[("A", "second")])]
    ds = ListDataset(records, max_failed_share=1.0)
    [conv] = ds.load()
    assert conv.turns[0].text == "first"
    assert ds.load_report_["failed"] == {"dup": ["duplicate id"]}


def test_use_cases_filter_on_tagged_field():
    records = [rec("a", kind="returns"), rec("b", kind="billing"), rec("c", kind="returns")]
    ds = ListDataset(records, use_cases=["returns"])
    assert [c.id for c in ds.load()] == ["a", "c"]
    assert ds.load_report_["filtered_out"] == 1


def test_load_twice_gives_same_result():
    """The duplicate-id check must not carry state from one load to the next."""
    ds = ListDataset([rec("a"), rec("b")])
    assert [c.id for c in ds.load()] == [c.id for c in ds.load()] == ["a", "b"]


ABCD_RECORD = {
    "convo_id": 7,
    "native_split": "train",
    "scenario": {"flow": "product_defect", "subflow": "return_size", "personal": {}},
    "original": [
        ["agent", "may I have your name?"],
        ["customer", "Crystal Minh"],
        ["action", "Account has been pulled up for Crystal Minh."],
        ["agent", "thanks"],
        ["action", "The manager has been notified."],
    ],
    "delexed": [
        {"targets": ["return_size", "retrieve_utterance", None, [], 1]},
        {"targets": ["return_size", None, None, [], -1]},
        {"targets": ["return_size", "take_action", "pull-up-account", ["crystal minh"], -1]},
        {"targets": ["return_size", "retrieve_utterance", None, [], 2]},
        {"targets": ["return_size", "take_action", "notify-team", ["manager"], -1]},
    ],
}


def test_abcd_moves_actions_out_of_turns():
    """No action text may stay in the transcript, since reconstruction reads it."""
    conv = ABCDDataset(path=None)._to_conversation(ABCD_RECORD)
    assert [(t.role, t.text) for t in conv.turns] == [
        ("agent", "may I have your name?"),
        ("user", "Crystal Minh"),
        ("agent", "thanks"),
    ]
    assert [(a.turn_idx, a.name, a.values) for a in conv.reference.actions] == [
        (2, "pull-up-account", ["crystal minh"]),
        (3, "notify-team", ["manager"]),
    ]
    assert conv.id == "abcd:7"
    assert conv.context.metadata["flow"] == "product_defect"


def test_taskmaster2_slots_keep_turn_and_span():
    raw = {
        "conversation_id": "dlg-1",
        "instruction_id": "flight-6",
        "utterances": [
            {"speaker": "ASSISTANT", "text": "Where to?"},
            {
                "speaker": "USER",
                "text": "To Denver please",
                "segments": [
                    {
                        "start_index": 3,
                        "end_index": 9,
                        "text": "Denver",
                        "annotations": [{"name": "flight_search.destination1"}],
                    }
                ],
            },
        ],
    }
    conv = Taskmaster2Dataset(path=None)._to_conversation(raw)
    [slot] = conv.reference.slots
    assert (slot.turn_idx, slot.name, slot.value) == (1, "flight_search.destination1", "Denver")
    assert conv.turns[1].text[slice(*slot.span)] == "Denver"
    assert [t.role for t in conv.turns] == ["agent", "user"]
    assert conv.modality == "speech"


BANK = [
    {"ref": "b1", "topic": "card_lost", "chat": {"messages": [{"from": "rep", "body": "Hi"}, {"from": "caller", "body": "I lost my card"}]}},
    {"ref": "b2", "topic": "loan", "chat": {"messages": [{"from": "rep", "body": "Hello"}, {"from": "caller", "body": "A loan please"}]}},
]


@pytest.mark.parametrize("name", ["bank.json", "bank.jsonl", "bank.jsonl.gz", "by_split.json"])
def test_generic_dataset_reads_a_new_corpus_from_config_alone(tmp_path, name):
    """The same two chats as a list, as JSONL, zipped, and grouped by split."""
    import gzip

    path = tmp_path / name
    if name == "by_split.json":
        path.write_text(json.dumps({"train": BANK[:1], "test": BANK[1:]}))
    elif name == "bank.json":
        path.write_text(json.dumps(BANK))
    else:
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "wt") as f:
            f.write("\n".join(json.dumps(r) for r in BANK) + "\n")

    spec = {
        "generic": {
            "roles": {"rep": "agent", "caller": "user"},
            "turns": "chat.messages",
            "speaker": "from",
            "text": "body",
            "id": "ref",
            "metadata": ["topic"],
            "use_case_field": "topic",
        }
    }
    stem = name.split(".")[0]
    convs = registry.build("dataset", spec, path=str(path)).load()
    assert sorted(c.id for c in convs) == [f"{stem}:b1", f"{stem}:b2"]
    lost = next(c for c in convs if c.id.endswith("b1"))
    assert [(t.role, t.text) for t in lost.turns] == [("agent", "Hi"), ("user", "I lost my card")]

    only = registry.build("dataset", spec, path=str(path), use_cases=["loan"]).load()
    assert [c.id for c in only] == [f"{stem}:b2"]


def test_generic_dataset_rejects_a_speaker_the_config_does_not_map(tmp_path):
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(BANK))
    dataset = registry.build("dataset", {"generic": {"roles": {"rep": "agent"}, "turns": "chat.messages", "speaker": "from", "text": "body"}}, path=str(path))
    with pytest.raises(ValueError, match="unmapped speaker label 'caller'"):
        dataset.load()


def test_conversation_survives_json_round_trip():
    conv = ABCDDataset(path=None)._to_conversation(ABCD_RECORD)
    conv.turns[1].meta["src"] = [1]
    restored = Conversation.from_dict(json.loads(json.dumps(conv.to_dict())))
    assert restored == conv


def test_broken_plugin_module_raises(tmp_path, monkeypatch):
    """skbase skips a module that fails to import, which would hide the plug-in."""
    pkg = tmp_path / "brokenpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "bad.py").write_text("import not_a_real_module_xyz\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ImportError, match="brokenpkg.bad"):
        registry.all_of("cleaner", "brokenpkg")
