"""The ``corpus-prep`` command."""

import argparse
import json
import os
import time
from collections import Counter

from corpus_prep.config import load_config
from corpus_prep.llm import TOTALS
from corpus_prep.pipeline import Pipeline


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="corpus-prep")
    parser.add_argument("command", choices=["prepare", "discover", "reconstruct", "inject", "run"])
    parser.add_argument("--config", help="a YAML file with the keys to change from the defaults")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value"
    )
    parser.add_argument("--run-id", help="run directory name, default the config hash")
    args = parser.parse_args(argv)
    started = time.monotonic()

    pipeline = Pipeline(load_config(args.config, args.set), run_id=args.run_id)
    if args.command == "prepare":
        convs = pipeline.prepare()
        with open(os.path.join(pipeline.run_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        for name, corpus in manifest["corpora"].items():
            sizes = ", ".join(f"{split} {len(ids)}" for split, ids in corpus["splits"].items())
            print(f"{name}: {sizes}")
        counts = Counter(e.type for c in convs for t in c.turns for e in t.entities)
        print("entities: " + ", ".join(f"{t} {n}" for t, n in counts.most_common()))
    if args.command == "discover":
        for name, signals in pipeline.discover().items():
            print(
                f"{name}: {signals['agent_turns']} train agent turns, "
                f"{signals['share_needing_call']:.0%} labelled as needing a call"
            )
            for source, stats in signals["sources"].items():
                cells = [
                    f"{side} {s['votes']} at {s['precision']:.2f}{' (decides)' if s['decides'] else ''}"
                    for side, s in stats.items()
                ]
                print(f"  {source:18s} " + ", ".join(cells))
            n = {side: len(p) for side, p in signals["patterns"].items()}
            print(f"  patterns: {n['positive']} positive, {n['negative']} negative")
            print(f"  classifier: {signals['classifier'] or signals.get('classifier_skipped')}")
    if args.command == "reconstruct":
        for name, catalog in pipeline.reconstruct().items():
            print(
                f"{name}: {catalog['flagged_turns']} flagged turns, {catalog['failed']} not described, "
                f"{len(catalog['tools'])} tools, {len(catalog['dropped'])} dropped"
            )
            for tool in catalog["tools"]:
                args_ = ", ".join(f"{n}{'' if a['required'] else '?'}" for n, a in tool["arguments"].items())
                print(f"  {tool['name']}({args_}) -> {', '.join(tool['result'])}  [{len(tool['support'])} conversations]")
    if args.command == "inject":
        convs, drops = pipeline.inject()
        for corpus in sorted({c.corpus for c in convs}):
            calls = [call for c in convs if c.corpus == corpus for t in c.turns for call in t.tool_calls]
            n_convs = sum(c.corpus == corpus for c in convs)
            bare = sum(set(call.result) == {"success"} for call in calls)
            print(
                f"{corpus}: {len(calls)} calls in {n_convs} conversations, "
                f"{bare} of them return nothing but success"
            )
            for tool, n in Counter(call.name for call in calls).most_common():
                print(f"  {n:4d} {tool}")
        for reason, n in Counter(d["reason"].split(":")[0] for d in drops).most_common():
            print(f"  no call, {reason}: {n}")
    if args.command == "run":
        print(pipeline.run())
    sent = TOTALS["requests"] - TOTALS["cache_hits"]
    print(
        f"took {(time.monotonic() - started) / 60:.1f} min. {TOTALS['requests']} model requests, "
        f"{TOTALS['cache_hits']} from the cache, {TOTALS['model_seconds'] / max(sent, 1):.1f} s per request sent"
    )
    print(f"wrote {pipeline.run_dir}")


if __name__ == "__main__":
    main()
