"""Tool call injection: puts one inferred tool call before each flagged agent turn."""

import json
import re

from corpus_prep.config import InjectionConfig
from corpus_prep.evidence import stated, values_in, window
from corpus_prep.injection.results import fill_result
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.schema import Conversation, ToolCall

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}


def inject(
    convs: list[Conversation], flagged: dict[str, list[int]], catalog: dict, cfg: InjectionConfig, llm
) -> tuple[list[Conversation], list[dict]]:
    """Attach a tool call to the flagged agent turns of each conversation.

    A call is built in steps, and in each one the model only picks from a
    closed list.

    1. The tool, from the catalog or "none". A tool with a result field
       that agents state after ``offer_fill`` of its calls is on offer only
       if the agent's next turns state a value for one of its fields. Any
       other tool is always on offer, and so is every tool after a failure
       phrase.
    2. Each argument, from the values of its type said earlier. An ``enum``
       argument takes a catalog value that was said. One value fills one
       argument.
    3. The result, see ``fill_result``.
    4. A call that returns only ``success`` and either sends nothing or
       repeats an earlier call of the conversation is not made. If the
       customer gave a new value since the last call, that tool comes off
       the offer and the model picks again from the rest.

    The call lands in ``tool_calls`` of the agent turn it comes before, with
    ``inferred`` set. ``turn.meta["result_sources"]`` says where each result
    value came from.

    Returns the conversations and one record per flagged turn that got no
    call, with the reason.
    """
    tools = {tool["name"]: tool for tool in catalog["tools"]}
    todo = sorted(convs, key=lambda c: c.id)

    def inject_one(conv):
        drops = []
        turns = sorted(flagged.get(conv.id, []))
        for k, i in enumerate(turns):
            until = turns[k + 1] if k + 1 < len(turns) else len(conv.turns)
            try:
                reason = _inject_turn(llm, conv, i, until, tools, cfg) if tools else "the catalog has no tools"
            except LLMError as exc:
                reason = f"model request failed: {exc}"
            if reason:
                drops.append({"stage": "injection", "conv": conv.id, "turn": i, "reason": reason})
        return drops

    drops = [d for per_conv in llm.map(inject_one, todo) for d in per_conv]
    return todo, drops


def _inject_turn(llm, conv: Conversation, i: int, until: int, tools: dict, cfg: InjectionConfig) -> str | None:
    """Build the call before agent turn ``i``. Returns why not, if no call was made."""
    history = "\n".join(
        f"{_SPEAKER.get(t.role, t.speaker.upper())}: {t.text}" for t in conv.turns[max(0, i - cfg.context_turns) : i]
    ) or "(the conversation starts here)"
    turn = conv.turns[i]

    # a failed call returns no values, so the result-field filter is skipped after a failure phrase
    said_next = " ".join(conv.turns[j].text for j in window(conv, i, until, cfg.evidence_turns))
    if not any(re.search(p, said_next, re.IGNORECASE) for p in cfg.failure_phrases):
        tools = {
            name: tool
            for name, tool in tools.items()
            if all(spec.get("filled", 1.0) < cfg.offer_fill for field, spec in tool["result"].items() if field != "success")
            or any(
                stated(conv, i, until, spec, cfg.evidence_turns)
                for field, spec in tool["result"].items()
                if field != "success"
            )
        }
    if not tools:
        return "no tool fits what the agent says next"

    made = {(c.name, json.dumps(c.args, sort_keys=True)) for t in conv.turns[:i] for c in t.tool_calls}
    skipped = None
    while tools:
        reason, name, args = _choose(llm, conv, i, tools, history, cfg)
        if reason:
            return skipped if skipped and name is None else reason
        tool = tools[name]
        result, sources = fill_result(llm, conv, i, until, tool, cfg.evidence_turns, cfg.failure_phrases)
        bare = set(result) == {"success"} and result["success"]
        if bare and tool["arguments"] and not args:
            skipped = "no value was said for any argument of the tool"
        elif bare and (name, json.dumps(args, sort_keys=True)) in made:
            skipped = "an earlier call already covers this turn"
        else:
            turn.tool_calls.append(ToolCall(name, args, result, inferred=True))
            turn.meta["result_sources"] = sources
            return None
        # pick again only if the customer gave a new value since the last call
        last = max((j for j in range(i) if conv.turns[j].tool_calls), default=0)
        before = {(e.type, e.normalized) for t in conv.turns[:last] for e in t.entities}
        new = any(
            (e.type, e.normalized) not in before for t in conv.turns[last:i] if t.role == "user" for e in t.entities
        )
        if not new:
            return skipped
        tools = {n: t for n, t in tools.items() if n != name}
    return skipped


def _choose(llm, conv: Conversation, i: int, tools: dict, history: str, cfg: InjectionConfig) -> tuple:
    """Pick a tool and its arguments for the call before turn ``i``.

    Returns ``(reason, name, args)``. ``reason`` is set when no call can be
    built, and ``name`` is then the tool whose arguments failed, if any.
    """
    turn = conv.turns[i]
    listing = "\n".join(
        f"- {t['name']}({', '.join(t['arguments'])}): {t['description']}" for t in tools.values()
    )
    prompt = load_prompt("choose_tool.txt").format(history=history, turn=turn.text, tools=listing)
    schema = {
        "type": "object",
        "properties": {"tool": {"type": "string", "enum": [*tools, "none"]}},
        "required": ["tool"],
    }
    name = llm.choose(prompt, schema, ("tool",))["tool"]
    if name == "none":
        return "no tool fits", None, {}
    tool = tools[name]

    # values said so far, latest mention last
    said = {}
    for earlier in conv.turns[:i]:
        for e in earlier.entities:
            said.pop((e.type, e.normalized), None)
            said[(e.type, e.normalized)] = e.raw
    earlier_text = " ".join(t.text for t in conv.turns[:i])
    args, choices = {}, {}
    for arg, spec in tool["arguments"].items():
        if spec["type"] == "enum":
            values = values_in(spec["values"], earlier_text)
        else:
            values = [raw for (type_, _), raw in said.items() if type_ == spec["type"]]
        if not values and spec["required"]:
            return f"no {spec['type']} value was said for the required argument {arg}", name, {}
        if len(values) == 1 and spec["required"]:
            args[arg] = values[0]
        elif values:
            choices[arg] = values if spec["required"] else [*values, "none"]

    if choices:
        prompt = load_prompt("choose_arguments.txt").format(
            name=name,
            description=tool["description"],
            history=history,
            turn=turn.text,
            arguments="\n".join(f"- {arg}: one of {', '.join(values)}" for arg, values in choices.items()),
        )
        properties = {arg: {"type": "string", "enum": values} for arg, values in choices.items()}
        schema = {"type": "object", "properties": properties, "required": list(properties)}
        answer = llm.choose(prompt, schema, tuple(properties), need_majority=False)
        args.update({arg: answer[arg] for arg in choices if answer[arg] != "none"})
    # catalog argument order, and a value goes to the first argument of its type only
    used, ordered = set(), {}
    for arg, spec in tool["arguments"].items():
        if arg in args and (spec["type"], args[arg]) not in used:
            used.add((spec["type"], args[arg]))
            ordered[arg] = args[arg]
    missing = [arg for arg, spec in tool["arguments"].items() if spec["required"] and arg not in ordered]
    if missing:
        type_ = tool["arguments"][missing[0]]["type"]
        return f"no second {type_} value was said for the required argument {missing[0]}", name, {}
    return None, name, ordered
