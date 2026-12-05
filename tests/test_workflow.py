"""The whole pipeline, prepare to inject, with a model that answers at random.

The stub model returns any answer its JSON schema allows, chosen by a seeded
random draw. The guarantees below must hold whatever the model says, so each
test runs on several seeds.
"""

import gzip
import hashlib
import json
import random

import numpy as np
import pytest

from corpus_prep import pipeline as pipeline_module
from corpus_prep.config import Config, load_config
from corpus_prep.pipeline import Pipeline
from corpus_prep.schema import read_jsonl

# planted in the reference annotations only. No model may ever see it.
SECRET = "zebra-quartz"
WORDS = ["order", "account", "status", "shipped", "order id", "full name"]


class RandomModel:
    """Answers every question with a random value that fits the schema."""

    def __init__(self, seed):
        self.seed = seed
        self.prompts = []
        self.stats = {"requests": 0, "cache_hits": 0}

    def ask(self, prompt, schema, **kwargs):
        self.prompts.append(prompt)
        return self._fill(schema, random.Random(f"{self.seed}:{prompt}"))

    def _fill(self, schema, rng):
        if "enum" in schema:
            return rng.choice(schema["enum"])
        if schema["type"] == "object":
            return {name: self._fill(sub, rng) for name, sub in schema["properties"].items()}
        if schema["type"] == "array":
            return [self._fill(schema["items"], rng) for _ in range(rng.randint(0, 2))]
        if schema["type"] == "boolean":
            return rng.random() < 0.5
        return rng.choice(WORDS)

    def choose(self, prompt, schema, fields, **kwargs):
        return self.ask(prompt, schema)

    def map(self, fn, items):
        return [fn(item) for item in items]

    def describe(self):
        return {"generator": "random"}


class HashEmbedder:
    """Gives each text a fixed vector that depends on nothing but the text."""

    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts += texts
        return np.array(
            [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts], dtype=np.float32
        )


def record(i, flow):
    """One ABCD-shaped conversation. The actions and the scenario carry the secret."""
    name = ["Crystal Minh", "Joseph Banter", "Chloe Zhang"][i % 3]
    order = f"ab{10000 + i}"
    turns = [
        ["agent", "Hello, how can I help you?"],
        ["customer", f"Hi, my name is {name} and my order is {order}"],
        ["action", f"Account has been pulled up for {SECRET}."],
        ["agent", f"Thanks, I pulled up your order and it has shipped on March {1 + i % 9}th"],
        ["customer", "ok and my email is jo@example.com"],
        ["agent", "I have sent the status to your email. Is there anything else?"],
        ["customer", "no thanks"],
        ["agent", "Have a great day!"],
    ]
    delexed = [{"targets": ["s", None, None, [], -1]} for _ in turns]
    delexed[2] = {"targets": ["s", "take_action", "pull-up-account", [SECRET], -1]}
    return {
        "convo_id": i,
        "scenario": {"flow": flow, "subflow": "s", "personal": {"note": SECRET}},
        "original": turns,
        "delexed": delexed,
    }


@pytest.fixture
def config(tmp_path):
    data = {
        "train": [record(i, "returns") for i in range(30)],
        "dev": [record(100 + i, "returns") for i in range(5)],
        "test": [record(200 + i, "returns") for i in range(5)],
    }
    path = tmp_path / "abcd.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)

    cfg = load_config().model_dump()
    cfg.update(runs_dir=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"), use_corpora=["abcd"])
    abcd = cfg["corpora"]["abcd"]
    abcd.update(path=str(path), use_cases=["returns"])
    abcd["split"].update(
        stratify_by=["flow"], caps={"train": 30, "dev": 5, "held_out": 5}, reconstruction=20, slice_train=5
    )
    cfg["corpora"] = {"abcd": abcd}
    cfg["placement"]["label_sample"] = 40
    cfg["placement"]["classifier"]["min_train_turns"] = 20
    # few operations, so random descriptions still pile up into tools
    cfg["catalog"]["operations"] = ["look_up", "send"]
    # a model that answers at random picks no tool back, so that test would empty the catalog
    cfg["catalog"]["steps"] = []
    cfg["prompt"].update(goal_verbs=["get", "return"], min_goal_support=2)
    cfg["export"]["tokenizer"] = None  # the real one is downloaded, so tests count by length
    return Config.model_validate(cfg)


def run(config, monkeypatch, seed, run_id):
    """Run every stage and return the pipeline, the model and the embedder."""
    model, embedder = RandomModel(seed), HashEmbedder()
    monkeypatch.setattr(pipeline_module, "LLMClient", lambda *args, **kwargs: model)
    monkeypatch.setattr(pipeline_module, "Embedder", lambda *args, **kwargs: embedder)
    pipeline = Pipeline(config, run_id=run_id)
    pipeline.run()
    return pipeline, model, embedder


def read(pipeline, name):
    with open(f"{pipeline.run_dir}/{name}", encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_calls_hold_the_guarantees_whatever_the_model_says(config, monkeypatch, seed):
    pipeline, _, _ = run(config, monkeypatch, seed, "r")
    tools = {t["name"]: t for t in json.loads(read(pipeline, "catalog/abcd.json"))["tools"]}
    loaded = {c.id: c for c in read_jsonl(f"{pipeline.run_dir}/loaded.jsonl")}
    injected = read_jsonl(f"{pipeline.run_dir}/injected.jsonl")
    slice_ids = json.loads(read(pipeline, "manifest.json"))["corpora"]["abcd"]["splits"]["slice"]

    assert sorted(c.id for c in injected) == slice_ids
    calls = 0
    for conv in injected:
        # injection adds calls and changes no word of the transcript
        assert [t.text for t in conv.turns] == [t.text for t in loaded[conv.id].turns]
        for i, turn in enumerate(conv.turns):
            assert turn.role == "agent" or not turn.tool_calls
            said = " ".join(t.text for t in conv.turns[:i]).lower()
            after = " ".join(t.text for t in conv.turns[i:]).lower()
            for call in turn.tool_calls:
                if call.name == "load_workflow":
                    continue  # checked in the test below
                calls += 1
                tool = tools[call.name]  # a KeyError here is a tool that is not in the catalog
                assert call.inferred
                assert set(call.args) <= set(tool["arguments"])
                assert all(spec["required"] is False or a in call.args for a, spec in tool["arguments"].items())
                for value in call.args.values():
                    assert value.lower() in said, f"{value!r} was not said before turn {i} of {conv.id}"
                # a field the agent does not state is left out
                assert {"success"} <= set(call.result) <= set(tool["result"])
                for name, value in call.result.items():
                    if isinstance(value, str) and name not in call.args:
                        assert value.lower() in after, f"{value!r} is not in what the agent said next"
    assert tools and calls, "the run made no tool or no call, so it checked nothing"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_workflow_loads_once_after_the_customer_spoke(config, monkeypatch, seed):
    """The goal, the loaded workflow and the prompt file must tell one story."""
    pipeline, _, _ = run(config, monkeypatch, seed, "r")
    prompt = json.loads(read(pipeline, "prompt/abcd.json"))
    workflows = {g["name"]: g["workflow"] for g in prompt["goals"]}
    tools = {t["name"] for t in json.loads(read(pipeline, "catalog/abcd.json"))["tools"]}
    for goal in prompt["goals"]:
        assert goal["name"] in prompt["base_prompt"]
        # a workflow can only tell the agent to call a tool that exists
        assert {s["what"] for s in goal["steps"] if s["do"] == "call"} <= tools

    loads = 0
    for conv in read_jsonl(f"{pipeline.run_dir}/injected.jsonl"):
        found = [(i, call) for i, t in enumerate(conv.turns) for call in t.tool_calls if call.name == "load_workflow"]
        assert len(found) <= 1
        goal = conv.context.metadata["goal"]
        for i, call in found:
            loads += 1
            assert conv.turns[i].tool_calls[0] is call
            assert any(t.role == "user" for t in conv.turns[:i])
            assert call.args == {"goal": goal} and call.result == {"workflow": workflows[goal]}
        assert goal in workflows or (goal == "unknown" and not found)
    assert workflows and loads, "the run found no goal or loaded no workflow, so it checked nothing"


@pytest.mark.parametrize("seed", [1, 2])
def test_no_model_sees_the_reference_annotations(config, monkeypatch, seed):
    """The recorded actions and the scenario are for scoring. A model that read them would cheat."""
    pipeline, model, embedder = run(config, monkeypatch, seed, "r")
    assert model.prompts and embedder.texts
    assert not [p for p in model.prompts if SECRET in p]
    assert not [t for t in embedder.texts if SECRET in t]
    for name in ("signals/abcd.yaml", "catalog/abcd.json", "prompt/abcd.json"):
        assert SECRET not in read(pipeline, name)
    # the annotations are still there for scoring
    assert SECRET in read(pipeline, "injected.jsonl")


def test_same_config_and_model_give_the_same_files(config, monkeypatch):
    first, _, _ = run(config, monkeypatch, 1, "first")
    second, _, _ = run(config, monkeypatch, 1, "second")
    for name in (
        "signals/abcd.yaml",
        "catalog/abcd.json",
        "prompt/abcd.json",
        "injected.jsonl",
        "sanitized.jsonl",
        "export/combined.jsonl",
        "drop_report.jsonl",
        "summary.txt",
    ):
        assert read(first, name) == read(second, name), name


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_export_carries_every_call_and_accounts_for_every_conversation(config, monkeypatch, seed):
    """An example must hold the calls of its conversation, each answered by its result."""
    pipeline, _, _ = run(config, monkeypatch, seed, "r")
    examples = [json.loads(line) for line in read(pipeline, "export/combined.jsonl").splitlines()]
    sanitized = {c.id: c for c in read_jsonl(f"{pipeline.run_dir}/sanitized.jsonl")}
    assert examples

    for example in examples:
        conv = sanitized[example["meta"]["id"]]
        offered = {t["function"]["name"]: t["function"]["parameters"] for t in example["tools"]}
        messages, made = example["messages"], []
        assert messages[0]["role"] == "system"
        for k, m in enumerate(messages):
            if m["role"] == "tool":
                assert messages[k - 1]["tool_calls"][0]["id"] == m["tool_call_id"]
            for call in m.get("tool_calls", []):
                args = json.loads(call["function"]["arguments"])
                assert set(args) <= set(offered[call["function"]["name"]]["properties"])
                assert messages[k + 1]["role"] == "tool"
                made.append((call["function"]["name"], args, json.loads(messages[k + 1]["content"])))
        assert made == [(c.name, c.args, c.result) for t in conv.turns for c in t.tool_calls]
        # the customer's words are never changed by a sanitizer
        said = [m["content"] for m in messages if m["role"] == "user"]
        assert said == [t.text for t in conv.turns if t.role == "user"]

    # a slice conversation is exported, or the drop report says which stage removed it
    drops = [json.loads(line) for line in read(pipeline, "drop_report.jsonl").splitlines()]
    removed = {d["conv"] for d in drops if d["stage"] not in ("injection", "goal_detection")}
    exported = {e["meta"]["id"] for e in examples}
    injected = {c.id for c in read_jsonl(f"{pipeline.run_dir}/injected.jsonl")}
    assert exported | removed == injected and not exported & removed


def test_long_example_is_split_and_nothing_is_trained_twice(config, monkeypatch):
    """With a limit under the longest example, the pieces must fit and together train what the whole did."""
    from corpus_prep.export.jsonl import count_tokens

    def examples_of(cfg, run_id):
        pipeline, _, _ = run(cfg, monkeypatch, 1, run_id)
        by_id = {}
        for line in read(pipeline, "export/combined.jsonl").splitlines():
            example = json.loads(line)
            by_id.setdefault(example["meta"]["id"], []).append(example)
        return {cid: sorted(pieces, key=lambda e: e["meta"].get("piece", 1)) for cid, pieces in by_id.items()}

    def trained(examples):
        """What the model learns from: assistant messages not marked as context, in order."""
        out = []
        for e in examples:
            for m in e["messages"]:
                if m["role"] == "assistant" and m.get("meta", {}).get("loss") is not False:
                    out.append(m.get("content") or m["tool_calls"][0]["function"])
        return out

    whole = examples_of(config, "whole")
    sizes = sorted(count_tokens(pieces[0], config.export) for pieces in whole.values())
    cfg = config.model_dump()
    cfg["export"]["max_tokens"] = (sizes[0] + sizes[-1]) // 2
    cfg = Config.model_validate(cfg)
    parts = examples_of(cfg, "split")

    assert any(len(pieces) > 1 for pieces in parts.values()), "no example was split, so this checked nothing"
    for cid, pieces in parts.items():
        assert trained(pieces) == trained(whole[cid]), cid
        for piece in pieces:
            assert count_tokens(piece, cfg.export) <= cfg.export.max_tokens
            messages = piece["messages"]
            for k, m in enumerate(messages):
                if m["role"] == "tool":
                    assert messages[k - 1]["tool_calls"][0]["id"] == m["tool_call_id"]
        for piece in pieces[1:]:
            # a later piece opens with context, and its own part starts at a customer message
            messages = piece["messages"]
            first = next(
                (k for k, m in enumerate(messages) if m["role"] == "assistant" and m.get("meta", {}).get("loss") is not False),
                None,  # a piece can end the conversation with turns the repetition cap left untrained
            )
            assert first is None or messages[first - 1]["role"] == "user"


def test_example_over_the_token_limit_is_dropped_and_reported(config, monkeypatch):
    cfg = config.model_dump()
    cfg["export"]["max_tokens"] = 50
    pipeline, _, _ = run(Config.model_validate(cfg), monkeypatch, 1, "r")
    assert read(pipeline, "export/combined.jsonl") == ""
    drops = [json.loads(line) for line in read(pipeline, "drop_report.jsonl").splitlines()]
    sanitized = read_jsonl(f"{pipeline.run_dir}/sanitized.jsonl")
    assert sorted(d["conv"] for d in drops if d["stage"] == "export") == sorted(c.id for c in sanitized)
    assert "0 exported of 15" in read(pipeline, "summary.txt")


def test_every_flagged_turn_ends_as_a_call_or_a_drop(config, monkeypatch):
    """A flagged turn that vanished would hide a failure from the drop report."""
    pipeline, _, _ = run(config, monkeypatch, 1, "r")
    injected = read_jsonl(f"{pipeline.run_dir}/injected.jsonl")
    with_call = {
        (c.id, i)
        for c in injected
        for i, t in enumerate(c.turns)
        if any(call.name != "load_workflow" for call in t.tool_calls)
    }
    drops = [json.loads(line) for line in read(pipeline, "drop_report.jsonl").splitlines()]
    dropped = {(d["conv"], d["turn"]) for d in drops if d["stage"] == "injection"}
    assert not with_call & dropped

    # placement is frozen in the signals, so asking it again gives the same flags
    from corpus_prep.placement.discovery import load_cascade

    cascade = load_cascade("abcd", config, RandomModel(1), HashEmbedder(), f"{pipeline.run_dir}/signals")
    flagged = {(cid, i) for cid, turns in cascade.place(injected).items() for i, d in turns.items() if d["call"]}
    assert with_call | dropped == flagged
