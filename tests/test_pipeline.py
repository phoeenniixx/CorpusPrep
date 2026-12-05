"""The prepare stage end to end on a small ABCD-shaped file, and config loading."""

import gzip
import json

import pytest
import yaml

from corpus_prep.config import Config, load_config
from corpus_prep.pipeline import Pipeline
from corpus_prep.schema import read_jsonl


def record(i, flow):
    return {
        "convo_id": i,
        "scenario": {"flow": flow, "subflow": "s"},
        "original": [
            ["agent", "may I have your name?"],
            ["customer", "Crystal Minh"],
            ["action", "Account has been pulled up for Crystal Minh."],
            ["agent", "thanks"],
        ],
        "delexed": [
            {"targets": ["s", None, None, [], -1]},
            {"targets": ["s", None, None, [], -1]},
            {"targets": ["s", "take_action", "pull-up-account", ["crystal minh"], -1]},
            {"targets": ["s", None, None, [], -1]},
        ],
    }


@pytest.fixture
def config(tmp_path):
    flows = ["returns", "billing", "other"]
    data = {
        "train": [record(i, flows[i % 3]) for i in range(30)],
        "dev": [record(100 + i, flows[i % 3]) for i in range(9)],
        "test": [record(200 + i, flows[i % 3]) for i in range(9)],
    }
    path = tmp_path / "abcd.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)

    cfg = load_config().model_dump()
    cfg["runs_dir"] = str(tmp_path / "runs")
    cfg["cache_dir"] = str(tmp_path / "cache")
    abcd = cfg["corpora"]["abcd"]
    abcd.update(path=str(path), use_cases=["returns", "billing"])
    abcd["split"].update(
        stratify_by=["flow"],
        caps={"train": 10, "dev": 4, "held_out": 4},
        reconstruction=6,
        slice_train=2,
    )
    cfg["corpora"] = {"abcd": abcd}
    cfg["use_corpora"] = ["abcd"]
    return Config.model_validate(cfg)


def test_prepare_writes_only_split_members(config):
    """loaded.jsonl holds the selected use cases only, each tagged with its split."""
    pipeline = Pipeline(config)
    pipeline.prepare()
    with open(f"{pipeline.run_dir}/manifest.json") as f:
        splits = json.load(f)["corpora"]["abcd"]["splits"]
    loaded = read_jsonl(f"{pipeline.run_dir}/loaded.jsonl")

    assert {c.context.metadata["flow"] for c in loaded} == {"returns", "billing"}
    for name in ("train", "dev", "held_out"):
        assert sorted(c.id for c in loaded if c.context.metadata["split"] == name) == splits[name]
    assert (len(splits["train"]), len(splits["dev"]), len(splits["held_out"])) == (10, 4, 4)

    conv = loaded[0]
    assert [(e.type, e.raw) for e in conv.turns[1].entities] == [("person_name", "Crystal Minh")]
    assert "pulled up" not in " ".join(t.text for t in conv.turns)


def test_prepare_twice_gives_the_same_files(config):
    first = Pipeline(config)
    first.prepare()
    files = {}
    for name in ("manifest.json", "loaded.jsonl"):
        with open(f"{first.run_dir}/{name}", "rb") as f:
            files[name] = f.read()

    second = Pipeline(config)
    second.prepare()
    assert second.run_dir == first.run_dir
    for name, content in files.items():
        with open(f"{second.run_dir}/{name}", "rb") as f:
            assert f.read() == content, name


def test_changed_config_gets_its_own_run(config):
    changed = config.model_copy(update={"seed": 7})
    assert Pipeline(changed).run_dir != Pipeline(config).run_dir


def test_config_file_changes_only_its_own_keys(tmp_path):
    """A file with two nested keys must leave every sibling key at its default."""
    default = load_config()
    path = tmp_path / "mine.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "placement": {"label_sample": 50, "classifier": {"C": 0.5}},
                "corpora": {"abcd": {"split": {"caps": {"train": 80}}}},
                "use_corpora": ["abcd"],
            }
        )
    )
    cfg = load_config(str(path))
    assert cfg.placement.label_sample == 50
    assert cfg.placement.classifier.C == 0.5
    assert cfg.placement.classifier.band == default.placement.classifier.band
    assert cfg.placement.mining == default.placement.mining
    assert cfg.corpora["abcd"].split.caps.train == 80
    assert cfg.corpora["abcd"].split.caps.dev == default.corpora["abcd"].split.caps.dev
    assert cfg.corpora["taskmaster2"] == default.corpora["taskmaster2"]
    # a list is replaced whole, not merged
    assert cfg.use_corpora == ["abcd"]


def test_set_overrides_win_over_the_config_file(tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text(yaml.safe_dump({"seed": 7, "placement": {"label_sample": 50}}))
    cfg = load_config(str(path), ["placement.label_sample=300", "use_corpora=[taskmaster2]"])
    assert (cfg.seed, cfg.placement.label_sample, cfg.use_corpora) == (7, 300, ["taskmaster2"])
