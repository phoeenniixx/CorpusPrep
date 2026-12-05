"""Runs the stages in order and writes each stage's output under ``runs/<run_id>/``."""

import json
import os
from collections import Counter

import yaml

from corpus_prep import entities, registry
from corpus_prep.config import Config
from corpus_prep.embeddings import Embedder
from corpus_prep.llm import LLMClient
from corpus_prep.catalog.builder import build_catalog
from corpus_prep.injection.goal import load_workflows
from corpus_prep.injection.injector import inject
from corpus_prep.prompt.reconstruct import build_prompt
from corpus_prep.placement.discovery import discover, load_cascade
from corpus_prep.export.jsonl import export
from corpus_prep.export.summary import summarize
from corpus_prep.schema import Conversation, Drop, read_jsonl, write_jsonl
from corpus_prep.split import file_sha256, split_corpus


class Pipeline:
    """One run of the pipeline over the corpora named in the config.

    Parameters
    ----------
    config : Config
    run_id : str, optional
        Name of the run directory. The default is the first 12 characters of
        the config hash, so the same config always writes to the same place.
    """

    def __init__(self, config: Config, run_id: str | None = None):
        self.config = config
        self.run_id = run_id or config.hash()[:12]
        self.run_dir = os.path.join(config.runs_dir, self.run_id)

    def prepare(self) -> list[Conversation]:
        """Load, pre-clean, split and tag entities. Model-free.

        Writes ``manifest.json`` with the splits before anything else, then
        ``config.yaml``, ``load_report.json`` and ``loaded.jsonl``. Only the
        conversations that landed in a split are tagged and written. Each
        one carries its split in ``context.metadata["split"]``.
        """
        cfg = self.config
        os.makedirs(self.run_dir, exist_ok=True)
        manifest = {"run_id": self.run_id, "seed": cfg.seed, "config_hash": cfg.hash(), "corpora": {}}
        load_report, selected = {}, []

        for name in sorted(cfg.use_corpora):
            corpus = cfg.corpora[name]
            dataset = registry.build(
                "dataset",
                corpus.dataset,
                path=corpus.path,
                cleaners=[registry.build("cleaner", spec) for spec in corpus.cleaners],
                use_cases=corpus.use_cases,
                max_failed_share=corpus.max_failed_share,
            )
            convs = dataset.load()
            if not convs:
                raise ValueError(f"corpus {name} loaded no conversations from {corpus.path}")
            load_report[name] = dataset.load_report_

            splits = split_corpus(convs, corpus.split, name, cfg.seed)
            manifest["corpora"][name] = {
                "data_sha256": file_sha256(corpus.path),
                "use_cases": corpus.use_cases,
                "stratify_by": corpus.split.stratify_by,
                "splits": splits,
            }
            split_of = {i: s for s in ("train", "dev", "held_out") for i in splits[s]}
            for conv in convs:
                if conv.id in split_of:
                    conv.corpus = name
                    conv.context.metadata["split"] = split_of[conv.id]
                    selected.append(conv)

        self._write_json("manifest.json", manifest)
        with open(os.path.join(self.run_dir, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.model_dump(mode="json"), f, sort_keys=False)
        self._write_json("load_report.json", load_report)

        selected.sort(key=lambda c: c.id)
        entities.tag_all(selected, entities.default_types())
        write_jsonl(os.path.join(self.run_dir, "loaded.jsonl"), selected)
        return selected

    def discover(self) -> dict[str, dict]:
        """Learn each corpus's placement signals from its train split.

        Runs ``prepare`` first if this run has no ``loaded.jsonl`` yet. Writes
        ``signals/<corpus>.yaml`` and the classifier next to it, and records
        their hashes and the model digests in the manifest.
        """
        cfg = self.config
        convs = self._loaded()
        llm = LLMClient(cfg.models, cfg.seed, cfg.cache_dir)
        embedder = Embedder(cfg.embeddings, cfg.cache_dir)
        manifest = self._read_json("manifest.json")
        manifest["models"] = llm.describe()

        signals_dir = os.path.join(self.run_dir, "signals")
        result = {}
        for name in sorted(cfg.use_corpora):
            train = [c for c in convs if c.corpus == name and c.context.metadata["split"] == "train"]
            result[name] = discover(train, name, cfg, llm, embedder, signals_dir)
            manifest["corpora"][name]["signals_sha256"] = {
                file: file_sha256(os.path.join(signals_dir, file))
                for file in sorted(os.listdir(signals_dir))
                if file.startswith(f"{name}.")
            }
        manifest["model_requests"] = llm.stats
        self._write_json("manifest.json", manifest)
        return result

    def reconstruct(self) -> dict[str, dict]:
        """Build each corpus's tool catalog from its reconstruction conversations.

        Runs ``discover`` first if this run has no signals yet. The cascade
        flags the agent turns that follow a tool call, and the catalog is
        built from those. Writes ``catalog/<corpus>.json`` and records its
        hash in the manifest.
        """
        cfg = self.config
        signals_dir = os.path.join(self.run_dir, "signals")
        if not os.path.isdir(signals_dir):
            self.discover()
        convs = self._loaded()
        llm = LLMClient(cfg.models, cfg.seed, cfg.cache_dir)
        embedder = Embedder(cfg.embeddings, cfg.cache_dir)
        manifest = self._read_json("manifest.json")

        os.makedirs(os.path.join(self.run_dir, "catalog"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "prompt"), exist_ok=True)
        result = {}
        for name in sorted(cfg.use_corpora):
            ids = set(manifest["corpora"][name]["splits"]["reconstruction"])
            chosen = [c for c in convs if c.id in ids]
            placed = load_cascade(name, cfg, llm, embedder, signals_dir).place(chosen)
            flagged = {cid: [i for i, d in turns.items() if d["call"]] for cid, turns in placed.items()}
            result[name] = build_catalog(
                chosen, flagged, name, cfg.for_corpus("catalog", name), llm, embedder, cfg.injection.evidence_turns, cfg.seed
            )
            self._write_json(os.path.join("catalog", f"{name}.json"), result[name])
            manifest["corpora"][name]["catalog_sha256"] = file_sha256(
                os.path.join(self.run_dir, "catalog", f"{name}.json")
            )
            prompt = build_prompt(chosen, result[name], name, cfg.for_corpus("prompt", name), llm, embedder)
            self._write_json(os.path.join("prompt", f"{name}.json"), prompt)
            manifest["corpora"][name]["prompt_sha256"] = file_sha256(
                os.path.join(self.run_dir, "prompt", f"{name}.json")
            )
        manifest["model_requests"] = llm.stats
        self._write_json("manifest.json", manifest)
        return result

    def inject(self) -> tuple[list[Conversation], list[dict]]:
        """Put inferred tool calls into the conversations of the export slice.

        Runs ``reconstruct`` first if this run has no catalog yet. Writes
        ``injected.jsonl`` and starts ``drop_report.jsonl`` with one line per
        flagged turn that got no call.
        """
        cfg = self.config
        if not os.path.isdir(os.path.join(self.run_dir, "prompt")):
            self.reconstruct()
        convs = self._loaded()
        llm = LLMClient(cfg.models, cfg.seed, cfg.cache_dir)
        embedder = Embedder(cfg.embeddings, cfg.cache_dir)
        manifest = self._read_json("manifest.json")

        injected, drops = [], []
        for name in sorted(cfg.use_corpora):
            ids = set(manifest["corpora"][name]["splits"]["slice"])
            chosen = [c for c in convs if c.id in ids]
            cascade = load_cascade(name, cfg, llm, embedder, os.path.join(self.run_dir, "signals"))
            flagged = {cid: [i for i, d in turns.items() if d["call"]] for cid, turns in cascade.place(chosen).items()}
            catalog = self._read_json(os.path.join("catalog", f"{name}.json"))
            done, dropped = inject(chosen, flagged, catalog, cfg.injection, llm)
            # after the tool calls, so load_workflow comes first on its turn
            dropped += load_workflows(done, self._read_json(os.path.join("prompt", f"{name}.json")), llm)
            injected += done
            drops += dropped
        write_jsonl(os.path.join(self.run_dir, "injected.jsonl"), injected)
        with open(os.path.join(self.run_dir, "drop_report.jsonl"), "w", encoding="utf-8") as f:
            for drop in drops:
                f.write(json.dumps(drop) + "\n")
        manifest["model_requests"] = llm.stats
        self._write_json("manifest.json", manifest)
        return injected, drops

    def run(self) -> str:
        """Run every stage and write the training data.

        Injects, then sanitizes, then exports. The stages before injection
        are built if this run does not have them yet. Writes
        ``sanitized.jsonl``, the ``export`` folder, ``summary.txt`` and the
        whole ``drop_report.jsonl``. Returns the summary.
        """
        cfg = self.config
        convs, drops = self.inject()
        llm = LLMClient(cfg.models, cfg.seed, cfg.cache_dir)
        names = sorted(cfg.use_corpora)
        catalogs = {name: self._read_json(os.path.join("catalog", f"{name}.json")) for name in names}
        prompts = {name: self._read_json(os.path.join("prompt", f"{name}.json")) for name in names}
        slice_sizes = Counter(c.corpus for c in convs)

        ctx = {
            "llm": llm,
            "embedder": Embedder(cfg.embeddings, cfg.cache_dir),
            "catalogs": catalogs,
            "prompts": prompts,
        }
        for spec in cfg.sanitizers:
            sanitizer = registry.build("sanitizer", spec)
            if sanitizer.get_tag("scope") == "dataset":
                convs = sanitizer.apply_all(convs, ctx)
                continue
            kept = []
            for conv, out in zip(convs, llm.map(lambda c: sanitizer.apply(c, ctx), convs), strict=True):
                if isinstance(out, Drop):
                    stage = sanitizer.get_tag("short_name")
                    drops.append({"stage": stage, "conv": conv.id, "reason": out.reason})
                else:
                    kept.append(out)
            convs = kept
        write_jsonl(os.path.join(self.run_dir, "sanitized.jsonl"), convs)

        examples, too_long = export(
            convs, prompts, catalogs, cfg.export, cfg.seed, os.path.join(self.run_dir, "export")
        )
        drops += too_long
        with open(os.path.join(self.run_dir, "drop_report.jsonl"), "w", encoding="utf-8") as f:
            for drop in drops:
                f.write(json.dumps(drop) + "\n")
        summary = summarize(dict(slice_sizes), examples, drops, cfg.export.summary_examples)
        with open(os.path.join(self.run_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(summary)
        manifest = self._read_json("manifest.json")
        manifest["export_sha256"] = file_sha256(os.path.join(self.run_dir, "export", "combined.jsonl"))
        self._write_json("manifest.json", manifest)
        return summary

    def _loaded(self) -> list[Conversation]:
        path = os.path.join(self.run_dir, "loaded.jsonl")
        return read_jsonl(path) if os.path.exists(path) else self.prepare()

    def _read_json(self, name: str):
        with open(os.path.join(self.run_dir, name), encoding="utf-8") as f:
            return json.load(f)

    def _write_json(self, name: str, data) -> None:
        with open(os.path.join(self.run_dir, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
