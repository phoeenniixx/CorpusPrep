"""Print the results of one run as Markdown.

    python scripts/report.py runs/<run_id>

In a notebook, render it with

    from IPython.display import Markdown
    out = !python scripts/report.py runs/<run_id>
    Markdown("\\n".join(out))

Per corpus it shows the tools, the goals, how the injected calls spread over
the tools, and one exported conversation. A corpus whose conversations carry
recorded actions (``reference.actions`` with a ``turn_idx``) also gets a
placement score against them. The pipeline itself never reads those actions.
"""

import json
import os
import sys
from collections import Counter


def placement(convs):
    """Compare the turns that got a call with the turns that follow a recorded action.

    An action belongs to the first agent turn at or after its source turn.
    "Within one turn" also accepts the agent turn before or after.
    """
    calls = at_action = near_action = actions = with_call = near_call = 0
    for c in convs:
        agent = [i for i, t in enumerate(c["turns"]) if t["role"] == "agent"]
        acted = set()
        for a in (c.get("reference") or {}).get("actions", []):
            i = next((i for i in agent if max(c["turns"][i]["meta"].get("src", [-1])) >= a["turn_idx"]), None)
            if i is not None:
                acted.add(i)
        called = {i for i in agent if any(k["name"] != "load_workflow" for k in c["turns"][i]["tool_calls"])}

        def near(i, others):
            p = agent.index(i)
            return any(agent[q] in others for q in (p - 1, p, p + 1) if 0 <= q < len(agent))

        calls += len(called)
        at_action += len(called & acted)
        near_action += sum(near(i, acted) for i in called)
        actions += len(acted)
        with_call += len(called & acted)
        near_call += sum(near(i, called) for i in acted)
    return calls, at_action, near_action, actions, with_call, near_call


def main(run_dir):
    with open(os.path.join(run_dir, "sanitized.jsonl"), encoding="utf-8") as f:
        convs = [json.loads(line) for line in f]
    with open(os.path.join(run_dir, "drop_report.jsonl"), encoding="utf-8") as f:
        drops = [json.loads(line) for line in f]
    corpus_of = {c["id"]: c["corpus"] for c in convs}

    for corpus in sorted({c["corpus"] for c in convs}):
        mine = [c for c in convs if c["corpus"] == corpus]
        with open(os.path.join(run_dir, "catalog", f"{corpus}.json"), encoding="utf-8") as f:
            catalog = json.load(f)
        with open(os.path.join(run_dir, "prompt", f"{corpus}.json"), encoding="utf-8") as f:
            prompt = json.load(f)
        calls = [k for c in mine for t in c["turns"] for k in t["tool_calls"] if k["name"] != "load_workflow"]
        used = Counter(k["name"] for k in calls)

        print(f"## {corpus}\n")
        print(f"- conversations exported: {len(mine)}")
        print(f"- tool calls: {len(calls)}, {len(calls) / max(len(mine), 1):.1f} per conversation")
        only_success = sum(set(k["result"]) == {"success"} for k in calls)
        print(f"- calls that return nothing but success: {only_success / max(len(calls), 1):.0%}")
        print(f"- flagged turns described for the catalog: {catalog['described']}, failed: {catalog['failed']}\n")

        print("### Tools\n")
        print("| Tool | Conversations | Injected calls | Arguments | Result fields |")
        print("|---|---|---|---|---|")
        for t in catalog["tools"]:
            arguments = ", ".join(a if s.get("required") else f"{a}?" for a, s in t["arguments"].items())
            result = ", ".join(f for f in t["result"] if f != "success") or "none"
            print(f"| `{t['name']}` | {len(t['support'])} | {used[t['name']]} | {arguments} | {result} |")
        print("\nAn argument with `?` is optional. Conversations are those the catalog was built from.\n")

        print("### Goals\n")
        print("| Goal | Conversations | Description |")
        print("|---|---|---|")
        for g in prompt["goals"]:
            print(f"| `{g['name']}` | {len(g.get('support', []))} | {g.get('description') or ''} |")
        print()

        if any((c.get("reference") or {}).get("actions") for c in mine):
            n_calls, at, near_a, n_actions, with_call, near_c = placement(mine)
            print("### Placement against the recorded actions\n")
            print("| | Same turn | Within one turn |")
            print("|---|---|---|")
            print(f"| Turns with a call that follow an action ({n_calls}) | {at / max(n_calls, 1):.0%} | {near_a / max(n_calls, 1):.0%} |")
            print(f"| Action turns that got a call ({n_actions}) | {with_call / max(n_actions, 1):.0%} | {near_c / max(n_actions, 1):.0%} |")
            print()

        reasons = Counter(d["reason"] for d in drops if corpus_of.get(d.get("conv")) == corpus)
        if reasons:
            print("### Flagged turns without a call, and drops\n")
            for reason, n in reasons.most_common(8):
                print(f"- {n}: {reason}")
            print()

        print("### One exported conversation\n")
        print("```")
        for t in mine[0]["turns"]:
            for k in t["tool_calls"]:
                shown = json.dumps(k["result"])
                print(f"CALL   {k['name']}({json.dumps(k['args'])})")
                print(f"RESULT {shown if len(shown) <= 160 else shown[:160] + ' ...'}")
            print(f"{t['role'].upper():6} {t['text']}")
        print("```\n")


if __name__ == "__main__":
    main(sys.argv[1])
