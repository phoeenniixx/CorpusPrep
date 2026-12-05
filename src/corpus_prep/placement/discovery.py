"""Signal discovery: learns one corpus's placement signals from its train split."""

import os

import numpy as np
import yaml

from corpus_prep.config import Config
from corpus_prep.placement.cascade import PlacementCascade, build_sources, turn_text
from corpus_prep.placement.classifier import PlacementClassifier
from corpus_prep.placement.label_model import dawid_skene, vote
from corpus_prep.placement.mining import mine, templatize
from corpus_prep.placement.sources.base import NO, YES
from corpus_prep.schema import Conversation


def discover(train: list[Conversation], corpus: str, cfg: Config, llm, embedder, out_dir: str) -> dict:
    """Build and freeze the placement signals of one corpus.

    1. Every source except the mined patterns votes on every train agent turn.
       The labelling model votes on its sample.
    2. The label model combines those votes into a first label per turn.
    3. Patterns are mined against the first labels.
    4. The label model runs again with the mined patterns as one more source.
    5. Each source's votes are scored against the final labels. A source
       precise enough may decide turns alone in the cascade.
    6. The classifier trains on the final labels, unless train is too small.

    Writes ``<corpus>.yaml`` and ``<corpus>.classifier.json`` to ``out_dir``
    and returns the content of the YAML file.
    """
    pc = cfg.for_corpus("placement", corpus)
    train = sorted(train, key=lambda c: c.id)
    turns = [(conv, i) for conv in train for i, t in enumerate(conv.turns) if t.role == "agent"]
    sources = build_sources(pc, llm, cfg.seed, patterns=None)
    if "model_labeller" in sources:
        sources["model_labeller"].fit(train)

    def combine(names):
        votes = np.array([[sources[n].vote(conv, i) for n in names] for conv, i in turns])
        if pc.label_model.method == "vote":
            return votes, vote(votes, pc.label_model.no_weight), None, None
        label, prior, confusion = dawid_skene(votes, pc.label_model.max_iter, pc.label_model.tol)
        return votes, label, prior, confusion

    patterns = {"positive": [], "negative": []}
    if "mined_patterns" in sources:
        first = [n for n in sources if n != "mined_patterns"]
        _, first_label, _, _ = combine(first)
        mined = [(templatize(conv.turns[i]), q, conv.id) for (conv, i), q in zip(turns, first_label, strict=True)]
        patterns = mine(mined, pc.mining, cfg.seed)
        sources = build_sources(pc, llm, cfg.seed, patterns)
        if "model_labeller" in sources:
            sources["model_labeller"].fit(train)  # answered from the cache

    names = list(sources)
    votes, label, prior, confusion = combine(names)
    truth = label >= 0.5

    source_stats = {}
    for s, name in enumerate(names):
        source_stats[name] = {}
        for side, answer in (("yes", YES), ("no", NO)):
            cast = votes[:, s] == answer
            n = int(cast.sum())
            precision = float((truth[cast] == bool(answer)).mean()) if n else 0.0
            source_stats[name][side] = {
                "votes": n,
                "precision": round(precision, 3),
                "decides": bool(
                    n >= pc.min_source_votes
                    and precision >= pc.min_source_precision
                    and not sources[name].get_tag("uses_model")
                ),
            }

    signals = {
        "corpus": corpus,
        "train_conversations": len(train),
        "agent_turns": len(turns),
        "share_needing_call": round(float(truth.mean()), 3),
        "label_model": {"method": pc.label_model.method},
        "sources": source_stats,
        "patterns": patterns,
        "classifier": None,
    }
    if confusion is not None:
        signals["label_model"]["prior"] = round(prior, 3)
        signals["label_model"]["says_yes"] = {
            # how often each source says yes on turns with a call and on turns without
            name: {"with_call": round(float(confusion[s, 1, 2]), 3), "without_call": round(float(confusion[s, 0, 2]), 3)}
            for s, name in enumerate(names)
        }
    if "model_labeller" in sources:
        labeller = sources["model_labeller"]
        signals["labelling_model"] = {"labelled": len(labeller.labels_), "failed": labeller.failed_}

    os.makedirs(out_dir, exist_ok=True)
    if len(turns) >= pc.classifier.min_train_turns:
        X = embedder.embed([turn_text(conv, i) for conv, i in turns])
        classifier = PlacementClassifier.fit(X, label, pc.classifier.C, cfg.seed)
        if classifier is not None:
            scores = classifier.score(X)
            low, high = pc.classifier.band
            classifier.save(os.path.join(out_dir, f"{corpus}.classifier.json"))
            signals["classifier"] = {
                "file": f"{corpus}.classifier.json",
                "train_turns": len(turns),
                "train_agreement": round(float(((scores >= 0.5) == truth).mean()), 3),
                "share_in_band": round(float(((scores > low) & (scores < high)).mean()), 3),
            }
    else:
        signals["classifier_skipped"] = (
            f"{len(turns)} train agent turns, under the minimum of {pc.classifier.min_train_turns}"
        )

    with open(os.path.join(out_dir, f"{corpus}.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(signals, f, sort_keys=False, width=120)
    return signals


def load_cascade(corpus: str, cfg: Config, llm, embedder, signals_dir: str):
    """Rebuild the cascade of one corpus from its frozen signals."""
    with open(os.path.join(signals_dir, f"{corpus}.yaml"), encoding="utf-8") as f:
        signals = yaml.safe_load(f)
    classifier = None
    if signals["classifier"]:
        classifier = PlacementClassifier.load(os.path.join(signals_dir, signals["classifier"]["file"]))
    pc = cfg.for_corpus("placement", corpus)
    sources = build_sources(pc, llm, cfg.seed, signals["patterns"])
    return PlacementCascade(signals, sources, classifier, embedder, llm, pc)
