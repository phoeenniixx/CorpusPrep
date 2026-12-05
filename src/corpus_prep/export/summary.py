"""The run summary, written to ``summary.txt``."""

import json
from collections import Counter


def summarize(slice_sizes: dict[str, int], examples: list[dict], drops: list[dict], n_examples: int) -> str:
    """Return the run summary as text.

    Per corpus it has the conversations exported and dropped, tool calls
    per conversation, the share of calls that return only ``success``, the
    share of conversations with a loaded workflow and the share of agent
    messages not trained on. Then the drop reasons with counts, and the
    first ``n_examples`` examples written out.
    """
    lines = []
    for corpus, size in sorted(slice_sizes.items()):
        mine = [e for e in examples if e["meta"]["corpus"] == corpus]
        whole = len({e["meta"]["id"] for e in mine})
        # skip calls that a split piece repeats as context
        made = [m for e in mine for m in e["messages"] if m.get("tool_calls") and m["meta"].get("loss") is not False]
        calls = [m["tool_calls"][0]["function"] for m in made]
        loaded = {
            e["meta"]["id"]
            for e in mine
            for m in e["messages"]
            if m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "load_workflow"
        }
        results = [
            json.loads(m["content"]) or {}
            for e in mine
            for k, m in enumerate(e["messages"])
            if m["role"] == "tool" and e["messages"][k - 1]["meta"].get("loss") is not False
        ]
        bare = sum(set(r) == {"success"} for r in results)
        tool_calls = [c for c in calls if c["name"] != "load_workflow"]
        spoken = [m for e in mine for m in e["messages"] if m["role"] == "assistant" and "content" in m]
        untrained = sum(m.get("meta", {}).get("loss") is False for m in spoken)
        lines += [
            f"{corpus}",
            f"  conversations: {whole} exported of {size} in the slice, {_share(size - whole, size)} dropped",
            f"  examples: {len(mine)}, of which {len(mine) - whole} are further pieces of a split conversation",
            f"  tool calls: {len(tool_calls)}, {len(tool_calls) / max(whole, 1):.1f} per conversation",
            f"  workflow loaded: {_share(len(loaded), whole)} of conversations",
            f"  tool calls that return nothing but success: {_share(bare, len(tool_calls))}",
            f"  agent messages not trained on: {_share(untrained, len(spoken))}",
        ]
        lines += [f"  {n:5d} {name}" for name, n in Counter(c["name"] for c in tool_calls).most_common()]
    lines.append("drops and missing calls")
    reasons = Counter((d["stage"], d["reason"].split(":")[0].split(", and")[0]) for d in drops)
    lines += [f"  {n:5d} {stage}: {reason}" for (stage, reason), n in reasons.most_common()] or ["  none"]
    for example in examples[:n_examples]:
        lines += ["", f"--- {example['meta']['id']} ({example['meta']['split']}, goal {example['meta']['goal']})"]
        for m in example["messages"][1:]:
            if m.get("tool_calls"):
                function = m["tool_calls"][0]["function"]
                lines.append(f"  CALL   {function['name']}({function['arguments']})")
            elif m["role"] == "tool":
                lines.append(f"  RESULT {m['content'][:200]}")
            else:
                lines.append(f"  {m['role'].upper():9s} {m['content']}")
    return "\n".join(lines) + "\n"


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "n/a"
