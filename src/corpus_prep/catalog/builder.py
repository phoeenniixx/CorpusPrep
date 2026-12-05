"""Tool catalog reconstruction: learns one corpus's tools from train conversations."""

import random
import re
from collections import Counter, defaultdict

from corpus_prep import registry
from corpus_prep.config import CatalogConfig
from corpus_prep.embeddings import merge_similar
from corpus_prep.evidence import stated
from corpus_prep.embeddings import unit as _unit
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.schema import Conversation

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}


def build_catalog(
    convs: list[Conversation],
    flagged: dict[str, list[int]],
    corpus: str,
    cfg: CatalogConfig,
    llm,
    embedder,
    evidence_turns: int = 3,
    seed: int = 0,
) -> dict:
    """Build the tool catalog of one corpus.

    1. The model describes each flagged agent turn, see ``describe``.
    2. A label that only names its type is replaced, see ``_specify``.
       Field labels of one type are merged by similarity over the corpus.
       Object words for the same kind of record are merged, see
       ``merge_objects``.
    3. Descriptions with the same operation and object form one tool. A
       tool in too few conversations is dropped.
    4. Shared inputs become arguments and shared outputs become result
       fields. A result field stays only if agents state a value for it
       after ``min_result_fill`` of the calls. That share is kept as
       ``filled``.
    5. Stability. A tool must reach the support threshold in
       ``min_stability`` of ``resamples`` bootstrap samples.
    6. The model names each tool. Tools with the same name are merged.
    7. The catalog steps named in ``cfg.steps`` run in order on the tool
       list, see ``catalog/steps``.

    Parameters
    ----------
    convs : list of Conversation
        Train conversations with entities tagged.
    flagged : dict
        Conversation id -> indices of the agent turns that follow a tool call.
    evidence_turns : int
        Agent turns after a call that are read for stated result values.
    seed : int
        Seeds the bootstrap samples.

    Returns
    -------
    dict
        ``tools`` is the catalog. ``merges`` and ``dropped`` log the rest.
    """
    by_id = {c.id: c for c in convs}
    todo = sorted((c for c in convs if flagged.get(c.id)), key=lambda c: c.id)

    found = Counter()  # (operation, object) -> calls described as it so far
    latest = {}  # the same kinds as keys, the one used last at the end
    picks = Counter()  # (the model's words, the entry it picked, their cosine, whether the entry was used) -> turns

    def describe_all(conv, found, latest):
        """Describe one conversation's flagged turns. Returns the answers, the kinds used and the picks."""
        found, latest = found.copy(), dict(latest)  # this conversation's own view, the caller's is shared
        answers, kinds, picks, since = [], [], [], 0
        for i in sorted(flagged[conv.id]):
            # the most common kinds, then the latest of the others. A tie goes to the kind seen first.
            known = [kind for kind, _ in found.most_common(max(cfg.known_kinds - cfg.recent_kinds, 0))]
            known += [kind for kind in reversed(latest) if kind not in known][: cfg.known_kinds - len(known)]
            try:
                d = describe(llm, conv, i, cfg, since, known)
                kind = d.pop("kind")
                if kind and kind != (d["operation"], d["object"]):
                    # the model's own words must be close to the entry it picked
                    said, entry = (" ".join(k).replace("_", " ") for k in ((d["operation"], d["object"]), kind))
                    a, b = _unit(embedder.embed([said, entry]))
                    used = float(a @ b) >= cfg.kind_similarity
                    picks.append((said, entry, round(float(a @ b), 3), used))
                    if used:
                        d["operation"], d["object"] = kind
                kind = (cfg.same_operations.get(d["operation"], d["operation"]), d["object"])
                kinds.append(kind)
                found[kind] += 1
                latest[kind] = latest.pop(kind, None)  # moves it to the end
                answers.append(d)
            except LLMError:
                answers.append(None)
            since = i
        return answers, kinds, picks

    # The conversations of one batch run side by side. Each sees the kinds of
    # the batches before it and its own, so the result does not depend on timing.
    described = []
    batch = cfg.describe_batch if cfg.known_kinds else len(todo)
    for start in range(0, len(todo), max(batch, 1)):
        for answers, kinds, new_picks in llm.map(lambda c: describe_all(c, found, latest), todo[start : start + batch]):
            described += answers
            picks.update(new_picks)
            for kind in kinds:
                found[kind] += 1
                latest[kind] = latest.pop(kind, None)
    failed = described.count(None)
    described = [d for d in described if d is not None]
    _specify(described)

    labels = defaultdict(Counter)
    for d in described:
        for type_, label, _ in d["inputs"] + d["outputs"]:
            labels[type_][label] += 1
    same_label = {t: merge_similar(counts, embedder, cfg.label_similarity) for t, counts in labels.items()}
    for d in described:
        for key in ("inputs", "outputs"):
            d[key] = [(t, same_label[t][label], value) for t, label, value in d[key]]
    same_object, merges = merge_objects(described, cfg, embedder)
    groups = defaultdict(list)
    for d in described:
        operation = cfg.same_operations.get(d["operation"], d["operation"])
        groups[(operation, same_object[d["object"]])].append(d)

    tools, dropped = [], []
    min_support = max(cfg.min_support, cfg.min_support_share * len(convs))

    def make(operation, obj, examples):
        """Build one unnamed tool from the descriptions of its calls."""
        support = sorted({d["conv"] for d in examples})
        arguments, argument_of = _fields(examples, "inputs", cfg, embedder)
        for spec in arguments.values():
            spec["required"] = spec.pop("share") >= cfg.required_share
        result, unfilled = {}, []
        for field, spec in _fields(examples, "outputs", cfg, embedder)[0].items():
            del spec["share"]
            hits = 0
            for d in examples:
                until = min((j for j in flagged[d["conv"]] if j > d["turn"]), default=len(by_id[d["conv"]].turns))
                hits += bool(stated(by_id[d["conv"]], d["turn"], until, spec, evidence_turns))
            spec["filled"] = round(hits / len(examples), 3)
            if spec["filled"] >= cfg.min_result_fill:
                result[field] = spec
            else:
                unfilled.append(field)
        return (
            {
                "name": None,
                "description": None,
                "_described": examples,  # removed before the catalog is returned
                "operation": operation,
                "object": obj,
                "arguments": arguments,
                "result": {"success": {"type": "bool"}} | result,
                "unfilled_fields": unfilled,
                "support": support,
                "examples": [
                    {
                        "conv": d["conv"],
                        "turn": d["turn"],
                        "inputs": {
                            argument_of[(t, label)]: value for t, label, value in d["inputs"] if (t, label) in argument_of
                        },
                    }
                    for d in examples
                ],
            }
        )

    rng = random.Random(seed)
    ids = sorted(by_id)
    resamples = [set(rng.choices(ids, k=len(ids))) for _ in range(cfg.resamples)]

    # best supported first, so max_tools cuts the rarest
    for (operation, obj), examples in sorted(groups.items(), key=lambda kv: (-_support(kv[1]), kv[0])):
        support = {d["conv"] for d in examples}
        stable = sum(len(support & sample) >= min_support for sample in resamples) / max(len(resamples), 1)
        reason = (
            "low support" if len(support) < min_support
            else "unstable" if resamples and stable < cfg.min_stability
            else "over max_tools" if len(tools) >= cfg.max_tools
            else None
        )
        if reason:
            dropped.append({"operation": operation, "object": obj, "support": len(support), "reason": reason})
        else:
            tools.append(make(operation, obj, examples))

    def name_all(tools):
        for tool, named in zip(tools, llm.map(lambda t: _name(llm, t, by_id), tools), strict=True):
            tool["name"], tool["description"] = named["name"], named["description"]

    def join(tool, others, by):
        """Rebuild ``tool`` from its own calls plus those of ``others``, keeping its name."""
        for other in others:
            merges.append({"object": f"{other['operation']} {other['object']}", "merged_into": tool["name"], "by": by})
        described = [d for t in (tool, *others) for d in t["_described"]]
        return make(tool["operation"], tool["object"], described) | {
            "name": tool["name"],
            "description": tool["description"],
        }

    # same name means same tool, the best supported group keeps its operation and object
    name_all(tools)
    by_name = defaultdict(list)
    for tool in tools:
        by_name[tool["name"]].append(tool)
    tools = [group[0] if len(group) == 1 else join(group[0], group[1:], "name") for group in by_name.values()]

    ctx = {"llm": llm, "cfg": cfg, "convs": by_id, "join": join, "dropped": dropped}
    for spec in cfg.steps:
        tools = registry.build("catalog_step", spec).apply(tools, ctx)
    for tool in tools:
        del tool["_described"]

    return {
        "corpus": corpus,
        "flagged_turns": sum(len(turns) for turns in flagged.values()),
        "described": len(described),
        "failed": failed,
        "kind_picks": [
            {"said": said, "picked": entry, "similarity": similarity, "used": used, "turns": n}
            for (said, entry, similarity, used), n in picks.most_common()
        ],
        "tools": tools,
        "merges": merges,
        "dropped": dropped,
    }


def describe(llm, conv: Conversation, i: int, cfg: CatalogConfig, since: int = 0, kinds=()) -> dict:
    """Ask the model what the agent did in a system right before turn ``i``.

    - Kinds: ``kinds`` are the (operation, object) pairs found in earlier
      turns. The model gives its own operation and object and then picks
      the entry that says the same, or "new". ``kind`` is that entry or ``None``.
    - Typed values: the model picks inputs from the values said before the
      turn and outputs from the values new in the turn, and labels each.
      Inputs are offered from turn ``since`` on (the call before this one),
      or from the whole conversation if nothing was said since.
    - Quotes: anything else, like the customer's "economy", comes as a label
      plus the exact words. A quote is kept if it's word for word in the
      text, at most four words, and not a typed value. Its type is ``enum``.

    Returns the operation, the object, and ``inputs`` and ``outputs`` as
    lists of ``(semantic type, label, value)``.
    """
    said, recent = {}, {}
    for j, turn in enumerate(conv.turns[:i]):
        for e in turn.entities:
            said.pop((e.type, e.normalized), None)  # the latest mention goes last
            said[(e.type, e.normalized)] = e
            if j >= since:
                recent[(e.type, e.normalized)] = e
    known = {e.raw: e for e in list((recent or said).values())[-cfg.max_candidates :]}
    new = {e.raw: e for e in conv.turns[i].entities if (e.type, e.normalized) not in said}

    quote = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "value": {"type": "string"}},
            "required": ["label", "value"],
        },
    }
    properties = {"operation": {"type": "string", "enum": cfg.operations}, "object": {"type": "string"}}
    values, fields = "", []
    kind_names = [f"{operation.replace('_', ' ')} {obj}" for operation, obj in kinds]
    found = kind = ""
    if kinds:
        # after operation and object, so the model words those before it picks an entry
        properties["kind"] = {"type": "string", "enum": [*kind_names, "new"]}
        found = (
            "\nWhat agents did in the system in earlier transcripts:\n"
            + "\n".join(f"- {name}" for name in kind_names)
            + "\n"
        )
        kind = (
            "- kind: the entry of that list that says the same as your operation and object. "
            'Answer "new" if no entry does.\n'
        )
    if known:
        values += "\nValues said before the agent's next message:\n" + "\n".join(f"- {v}" for v in known) + "\n"
        fields.append(
            "- inputs: the values said before that the agent had to enter into the system for this. "
            'Give each a label of one to three lowercase words saying what kind of value it is, such as "invoice number". '
            "Use an empty list if the agent entered none."
        )
        properties["inputs"] = _picks(list(known))
    earlier = conv.turns[since:i]
    if any(t.role == "user" for t in earlier):
        fields.append(
            "- details: what else the customer said that the agent had to enter into the system for this, "
            "such as a category, a preference or a choice. Give each a label the same way, and as value the "
            "exact one to four words the customer used. Leave out names, numbers, dates and prices. "
            "Use an empty list if there is none."
        )
        properties["details"] = quote
    if new:
        values += "\nNew values in the agent's next message:\n" + "\n".join(f"- {v}" for v in new) + "\n"
        fields.append(
            "- outputs: the new values in the agent's next message that the agent read off the system. "
            "Give each a label the same way. Use an empty list if none came from the system."
        )
        properties["outputs"] = _picks(list(new))
    properties["facts"] = quote

    history = "\n".join(
        f"{_SPEAKER.get(t.role, t.speaker.upper())}: {t.text}" for t in conv.turns[max(0, i - cfg.context_turns) : i]
    )
    prompt = load_prompt("describe_call.txt").format(
        history=history or "(the conversation starts here)",
        turn=conv.turns[i].text,
        values=values,
        found=found,
        kind=kind,
        operations=", ".join(cfg.operations),
        fields="\n".join(fields),
    )
    answer = llm.ask(prompt, {"type": "object", "properties": properties, "required": list(properties)})

    def typed(picks, entities):
        # one label per value, the type name if the label is empty
        first = {p["value"]: p["label"] for p in reversed(picks)}
        return [(entities[v].type, _words(label) or entities[v].type, entities[v].raw) for v, label in first.items()]

    def quoted(quotes, turns):
        text = " ".join(_words(t.text) for t in turns if turns is not earlier or t.role == "user")
        typed_values = [_words(e.raw) for t in turns for e in t.entities]
        kept = {}
        for q in quotes:
            label, value = _words(q["label"]), _words(q["value"])
            if (
                label
                and 0 < len(value.split()) <= 4
                and f" {value} " in f" {text} "
                and not any(value in raw or raw in value for raw in typed_values)
            ):
                kept.setdefault(label, ("enum", label, value))
        return list(kept.values())

    return {
        "conv": conv.id,
        "turn": i,
        "kind": kinds[kind_names.index(answer["kind"])] if answer.get("kind") in kind_names else None,
        "operation": answer["operation"],
        "object": _words(answer["object"]) or "record",
        "inputs": typed(answer.get("inputs", []), known) + quoted(answer.get("details", []), earlier),
        "outputs": typed(answer.get("outputs", []), new) + quoted(answer["facts"], [conv.turns[i]]),
    }


def _specify(described: list[dict]) -> None:
    """Replace labels that only name the type, such as "date" for a date. In place.

    Such a label takes the most frequent specific label of its type in the
    corpus that the call does not have yet, so the second date of a call
    that has a "departure date" becomes the "return date". Inputs and
    outputs are counted apart. With no specific label left it stays.
    """

    def bare(type_, label):
        return set(label.split()) <= set(type_.split("_"))

    for key in ("inputs", "outputs"):
        counts = defaultdict(Counter)
        for d in described:
            for type_, label, _ in d[key]:
                if not bare(type_, label):
                    counts[type_][label] += 1
        ranked = {t: [label for label, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))] for t, c in counts.items()}
        for d in described:
            have = {(type_, label) for type_, label, _ in d[key]}
            for n, (type_, label, value) in enumerate(d[key]):
                new = bare(type_, label) and next((s for s in ranked.get(type_, []) if (type_, s) not in have), None)
                if new:
                    have.add((type_, new))
                    d[key][n] = (type_, new, value)


def merge_objects(described: list[dict], cfg: CatalogConfig, embedder) -> tuple[dict, list]:
    """Map each object word to the word that stands for its kind of record.

    Words go from most to least frequent. A word joins an earlier one when

    - their embeddings are ``merge_similarity`` alike, or
    - their embeddings are ``ask_similarity`` alike and their calls take
      the same inputs. That's the cosine between the two input profiles
      (share of calls that has each input), at ``signature_similarity``.
      "account" and "user" merge this way, since both take a username.

    Returns the mapping and a log of the merges, each with what decided it.
    """
    count, inputs = Counter(d["object"] for d in described), defaultdict(Counter)
    for d in described:
        inputs[d["object"]].update({(type_, label) for type_, label, _ in d["inputs"]})
    names = sorted(count, key=lambda s: (-count[s], s))
    if not names:
        return {}, []
    X = _unit(embedder.embed(names))
    keys = sorted({key for profile in inputs.values() for key in profile})
    P = _unit([[inputs[name][key] / count[name] for key in keys] or [0.0] for name in names])
    leaders, same, merges = [], {}, []
    for k, name in enumerate(names):
        by, match = "embedding", next((j for j in leaders if X[k] @ X[j] >= cfg.merge_similarity), None)
        if match is None:
            by = "inputs"
            match = next(
                (j for j in leaders if X[k] @ X[j] >= cfg.ask_similarity and P[k] @ P[j] >= cfg.signature_similarity),
                None,
            )
        if match is None:
            leaders.append(k)
            same[name] = name
        else:
            same[name] = names[match]
            merges.append({"object": name, "merged_into": names[match], "by": by})
    return same, merges


def _fields(examples: list[dict], key: str, cfg: CatalogConfig, embedder) -> tuple[dict[str, dict], dict]:
    """Return the inputs or outputs that a tool's examples share.

    A field needs at least 2 examples and ``min_field_share`` of them. An
    ``enum`` field carries the values seen at least twice and is dropped
    when none repeats.

    Two labels count as one field when they have the same type, never show
    up in one example and are ``ask_similarity`` alike. So do two labels
    with the same words and different types, under the more common type.

    The second return value maps each ``(type, label)`` to its field name.
    """
    count, together = Counter(), Counter()
    for d in examples:
        present = sorted({(type_, label) for type_, label, _ in d[key]})
        count.update(present)
        together.update((a, b) for a in present for b in present if a != b)
    order = sorted(count, key=lambda f: (-count[f], f))
    X = dict(zip(order, _unit(embedder.embed([label for _, label in order])), strict=True)) if order else {}
    leaders, same = [], {}
    for f in order:
        match = next(
            (g for g in leaders if g[0] == f[0] and not together[(f, g)] and X[f] @ X[g] >= cfg.ask_similarity),
            None,
        )
        same[f] = match or f
        if match is None:
            leaders.append(f)

    seen, values = Counter(), defaultdict(Counter)
    for d in examples:
        merged = [(*same[(type_, label)], value) for type_, label, value in d[key]]
        seen.update({(type_, label) for type_, label, _ in merged})
        for type_, label, value in merged:
            if type_ == "enum":
                values[label][value] += 1
    fields, name_of = {}, {}
    for (type_, label), n in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < 2 or n / len(examples) < cfg.min_field_share:
            continue
        spec = {"type": type_, "share": n / len(examples)}
        if type_ == "enum":
            spec["values"] = [v for v, count in values[label].most_common(cfg.max_enum_values) if count >= 2]
            if not spec["values"]:
                continue
        name = label.replace(" ", "_")
        if name in fields:
            # same label under a rarer type, fold it into the field we already have
            name_of[(type_, label)] = name
            continue
        if name == "success":
            name = f"{name}_{type_}"
        fields[name] = spec
        name_of[(type_, label)] = name
    return fields, {f: name_of[leader] for f, leader in same.items() if leader in name_of}


def _name(llm, tool: dict, by_id: dict[str, Conversation]) -> dict:
    """Ask the model for a tool's name and description.

    Falls back to ``<operation>_<object>`` if the request fails or the name
    has no letters.
    """
    fallback = f"{tool['operation']}_{tool['object'].replace(' ', '_')}"
    prompt = load_prompt("name_tool.txt").format(
        operation=tool["operation"].replace("_", " "),
        object=tool["object"],
        arguments=", ".join(tool["arguments"]) or "nothing",
        result=", ".join(n for n in tool["result"] if n != "success") or "whether it worked",
        examples="\n".join(f"- {by_id[e['conv']].turns[e['turn']].text}" for e in tool["examples"][:3]),
    )
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "description": {"type": "string"}},
        "required": ["name", "description"],
    }
    try:
        answer = llm.ask(prompt, schema)
    except LLMError:
        return {"name": fallback, "description": f"{tool['operation'].replace('_', ' ')} {tool['object']}".capitalize()}
    name = _words(answer["name"]).replace(" ", "_")
    return {"name": name if re.match("[a-z]", name) else fallback, "description": answer["description"].strip()}


def _picks(values: list[str]) -> dict:
    """Return the schema of a list of picked values, each with a label."""
    item = {
        "type": "object",
        "properties": {"value": {"type": "string", "enum": values}, "label": {"type": "string"}},
        "required": ["value", "label"],
    }
    return {"type": "array", "items": item}


def _support(examples: list[dict]) -> int:
    return len({d["conv"] for d in examples})


def _words(text: str) -> str:
    """Return the lowercase words of ``text``, so "Order ID#" becomes "order id"."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
