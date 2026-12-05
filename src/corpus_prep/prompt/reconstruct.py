"""Prompt reconstruction: learns one corpus's goals, steps and policies from train conversations."""

import os
import re
from collections import Counter, defaultdict

from corpus_prep import registry
from corpus_prep.config import PromptConfig
from corpus_prep.embeddings import merge_similar
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.schema import Conversation

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}
_CHANNEL = {
    "speech": "You are on a voice call, so speak in short plain sentences and say numbers the way a person would.",
    "text": "You are in a text chat.",
}
_SCHEMA = {
    "type": "object",
    "properties": {
        "goal_verb": {"type": "string"},  # the enum is set per call from the config
        "goal_object": {"type": "string"},
        "policies": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["goal_verb", "goal_object", "policies"],
}


def build_prompt(
    convs: list[Conversation], catalog: dict, corpus: str, cfg: PromptConfig, llm, embedder
) -> dict:
    """Build the base prompt and one workflow per goal for one corpus.

    1. One model call per conversation gives the goal (a verb from
       ``goal_verbs`` and an object) and the agent's policy sentences.
    2. Goals with the same verb and a similar object are merged. Rare goals
       are dropped.
    3. Steps come from the data, see ``_steps``.
    4. Policy sentences in about the same words are merged. One seen under
       several goals goes in the base prompt, otherwise in its goal's
       workflow.
    5. The prompt steps named in ``cfg.steps`` run in order on the goals and
       policies, see ``prompt/steps``.
    6. The templates are filled in, and the model may reword the step lines.

    Parameters
    ----------
    convs : list of Conversation
        The conversations the catalog was built from, with entities tagged.
    catalog : dict
        The frozen catalog. Its ``examples`` say which turn used which tool.

    Returns
    -------
    dict
        ``base_prompt`` and ``goals``, each goal with its ``workflow`` text,
        plus logs of what was dropped.
    """
    convs = sorted(convs, key=lambda c: c.id)
    verbs = cfg.goal_verbs
    schema = {**_SCHEMA, "properties": {**_SCHEMA["properties"], "goal_verb": {"type": "string", "enum": verbs}}}

    def extract(conv):
        transcript = "\n".join(f"{_SPEAKER.get(t.role, t.speaker.upper())}: {t.text}" for t in conv.turns)
        prompt = load_prompt("extract_goal_policies.txt").format(transcript=transcript, verbs=", ".join(verbs))
        try:
            return llm.choose(prompt, schema, ("goal_verb", "goal_object"))
        except LLMError:
            return None

    answers = {conv.id: a for conv, a in zip(convs, llm.map(extract, convs), strict=True) if a is not None}

    objects = defaultdict(Counter)
    for a in answers.values():
        objects[a["goal_verb"]][_words(a["goal_object"]) or "request"] += 1
    same = {verb: merge_similar(counts, embedder, cfg.goal_similarity) for verb, counts in objects.items()}
    goal_of = {
        cid: (a["goal_verb"], same[a["goal_verb"]][_words(a["goal_object"]) or "request"])
        for cid, a in answers.items()
    }
    members = defaultdict(list)
    for cid, goal in goal_of.items():
        members[goal].append(cid)
    kept = {goal: ids for goal, ids in members.items() if len(ids) >= cfg.min_goal_support}

    # A policy quote counts only if it's word for word in an agent turn,
    # long enough and not a question.
    by_id = {c.id: c for c in convs}
    stated = defaultdict(set)
    for cid, a in answers.items():
        agent_words = " ".join(_words(t.text) for t in by_id[cid].turns if t.role == "agent")
        for quote in a["policies"]:
            quote, plain = " ".join(quote.split()), _words(quote)
            if len(plain.split()) >= cfg.min_quote_words and f" {plain} " in f" {agent_words} " and "?" not in quote:
                stated[quote].add(cid)
    same_policy = merge_similar({q: len(ids) for q, ids in stated.items()}, embedder, cfg.policy_similarity)
    variants = defaultdict(dict)
    for quote, ids in stated.items():
        variants[same_policy[quote]][quote] = ids
    base_policies, goal_policies, conflicts = [], defaultdict(list), []
    for leader, quotes in sorted(variants.items()):
        # "within 30 days" and "within 90 days" land in one group. The most
        # common number needs policy_majority, or the policy is left out.
        by_numbers = defaultdict(set)
        for quote, ids in quotes.items():
            by_numbers[_numbers(quote)] |= ids
        numbered = {numbers: ids for numbers, ids in by_numbers.items() if numbers}
        agreeing = quotes
        if numbered:
            numbers, backers = max(numbered.items(), key=lambda kv: (len(kv[1]), kv[0]))
            if len(backers) / len(set().union(*numbered.values())) < cfg.policy_majority:
                conflicts.append({"policy": leader, "numbers": sorted(" ".join(n) for n in numbered)})
                continue
            # a wording without a number agrees with any number
            agreeing = {q: ids for q, ids in quotes.items() if _numbers(q) in ((), numbers)}
        # prefer a wording that has the number
        text = max(agreeing, key=lambda q: (bool(_numbers(q)), len(agreeing[q]), q))
        support = sorted(set().union(*agreeing.values()))
        goals = sorted({goal_of[cid] for cid in support if goal_of[cid] in kept})
        if len(support) < cfg.min_policy_support or not goals:
            continue
        policy = {"text": text, "support": support}
        if len(goals) > 1:
            base_policies.append(policy)
        else:
            goal_policies[goals[0]].append(policy)

    tool_at = {(e["conv"], e["turn"]): tool["name"] for tool in catalog["tools"] for e in tool["examples"]}
    asked_as = {
        (e["conv"], str(value).lower()): arg
        for tool in catalog["tools"]
        for e in tool["examples"]
        for arg, value in e.get("inputs", {}).items()
    }
    type_of = {arg: spec["type"] for tool in catalog["tools"] for arg, spec in tool.get("arguments", {}).items()}
    # tool -> [(result field, True if agents usually say it after the call)]
    told = {
        tool["name"]: [
            (field.replace("_", " "), spec.get("filled", 1.0) >= cfg.tell_share)
            for field, spec in tool.get("result", {}).items()
            if field != "success"
        ]
        for tool in catalog["tools"]
    }
    goals = []
    for (verb, obj), ids in sorted(kept.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        goals.append(
            {
                "name": f"{verb}_{obj.replace(' ', '_')}",
                "verb": verb,
                "object": obj,
                "support": sorted(ids),
                "steps": _steps([by_id[cid] for cid in ids], tool_at, asked_as, type_of, cfg),
                "policies": goal_policies[(verb, obj)],
            }
        )

    state = {"goals": goals, "base_policies": base_policies, "dropped_policies": []}
    ctx = {
        "llm": llm,
        "embedder": embedder,
        "cfg": cfg,
        "convs": by_id,
        "steps_of": lambda ids: _steps([by_id[cid] for cid in ids], tool_at, asked_as, type_of, cfg),
    }
    for spec in cfg.steps:
        registry.build("prompt_step", spec).apply(state, ctx)
    goals, base_policies = state["goals"], state["base_policies"]

    # steps most goals open or close with move to the base prompt
    opening, closing = _shared(goals, cfg.shared_step_share), []
    for goal in goals:
        goal["steps"] = [s for s in goal["steps"] if (s["do"], s["what"]) not in opening]
    closing = _shared([{"steps": g["steps"][::-1]} for g in goals], cfg.shared_step_share)[::-1]
    for goal in goals:
        goal["steps"] = [s for s in goal["steps"] if (s["do"], s["what"]) not in closing]

    def lines(steps):
        out = []
        for s in steps:
            out.append(_say(s) + ("" if s["required"] else " (if needed)"))
            fields = told.get(s["what"], []) if s["do"] == "call" else []
            always = ", ".join(f for f, usual in fields if usual)
            sometimes = ", ".join(f for f, usual in fields if not usual)
            if always:
                out.append(f"Tell the customer the {always} it returns.")
            if sometimes and always:
                out.append(f"Mention the {sometimes} only if the customer asks or needs it for the next step.")
            elif sometimes:
                # no field stands out, so none is held back
                out.append(f"Tell the customer what it returns that answers their request, such as the {sometimes}.")
        return out

    def smooth(goal):
        """Return the goal's step lines, reworded by the model if nothing got lost."""
        plain = lines(goal["steps"])
        goal["smoothed"] = False
        if not cfg.smooth or not plain:
            return plain
        prompt = load_prompt("smooth_steps.txt").format(
            goal=f"{goal['verb']} {goal['object']}", steps="\n".join(f"{n}. {line}" for n, line in enumerate(plain, 1))
        )
        schema = {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": {"type": "string"}}},
            "required": ["steps"],
        }
        try:
            new = [" ".join(s.split()) for s in llm.ask(prompt, schema)["steps"]]
        except LLMError:
            return plain
        # the rewording must keep the step count, every tool name, asked or told value, and number
        must = [s["what"] for s in goal["steps"] if s["do"] == "call"]
        must += [_label(w) for s in goal["steps"] if s["do"] == "ask_for" for w in (s["what"], s.get("or")) if w]
        must += [f for s in goal["steps"] if s["do"] == "call" for f, _ in told.get(s["what"], [])]
        must += _numbers(" ".join(plain))
        text = " ".join(new).lower()
        if len(new) != len(plain) or not all(new) or any(m.lower() not in text for m in must):
            return plain
        goal["smoothed"] = True
        return new

    step_lines = dict(zip([g["name"] for g in goals], llm.map(smooth, goals), strict=True))
    dropped_policies = []
    for goal in goals:
        goal["workflow"] = _fit(
            lambda policies, goal=goal: _template("workflow.txt").format(
                goal=f"{goal['verb']} {goal['object']}",
                steps="\n".join(f"{n}. {line}" for n, line in enumerate(step_lines[goal["name"]], 1))
                or "No fixed steps. Use the tools as the customer's need requires.",
                policies="\n".join(f"- {p['text']}" for p in policies) or "- None beyond the rules for every goal.",
            ),
            goal["policies"],
            cfg.max_chars,
            dropped_policies,
        )

    modality = convs[0].modality if convs else "text"
    as_steps = [{"do": do, "what": what, "required": True} for do, what in opening]
    base_prompt = _fit(
        lambda policies: _template("base.txt").format(
            channel=_CHANNEL.get(modality, _CHANNEL["text"]),
            opening="".join(f"- {line}\n" for line in lines(as_steps)),
            closing="".join(
                f"- {line}\n" for line in lines([{"do": do, "what": what, "required": True} for do, what in closing])
            ),
            goals="\n".join(
                f"- {g['name']}: {g.get('description') or f'the customer wants to {g['verb']} {g['object']}'}"
                for g in goals
            )
            or "- None.",
            policies="\n".join(f"- {p['text']}" for p in policies) or "- None.",
        ),
        base_policies,
        cfg.max_chars,
        dropped_policies,
    )
    return {
        "corpus": corpus,
        "conversations": len(convs),
        "failed": len(convs) - len(answers),
        "base_prompt": base_prompt,
        "base_policies": base_policies,
        "opening_steps": [list(s) for s in opening],
        "closing_steps": [list(s) for s in closing],
        "goals": goals,
        "policy_conflicts": conflicts,
        "policies_cut_for_length": dropped_policies,
        "policies_dropped_by_steps": state["dropped_policies"],
        "dropped_goals": [
            {"goal": f"{verb} {obj}", "support": len(ids)}
            for (verb, obj), ids in sorted(members.items())
            if (verb, obj) not in kept
        ],
    }


def _steps(convs: list[Conversation], tool_at: dict, asked_as: dict, type_of: dict, cfg: PromptConfig) -> list[dict]:
    """Return the steps the conversations of one goal share, in their usual order.

    - ``ask_for``: a customer turn gives a value of a type in ``ask_types``.
      It sits where the value is first given. Its name is the argument a
      tool took the value as (``asked_as``), or the type if no tool took it.
      A value of a type in ``vague_types`` that no tool took is no step,
      since "ask for the date" does not say which date. A type-named step
      is dropped when a named step of that type is kept.
    - ``call``: an agent turn the catalog tied to a tool (``tool_at``). It
      sits at the tool's last call in the conversation.

    A step is kept at ``min_step_share`` of the conversations and required
    at ``required_share``. A step goes before another when it comes first
    in most conversations that have both. Two ask steps that rarely share a
    conversation (``branch_overlap``) become one step with the rarer one
    under ``or``.
    """
    seen, place, firsts = Counter(), defaultdict(float), []
    for conv in convs:
        first = {}
        for i, turn in enumerate(conv.turns):
            if turn.role == "user":
                for e in turn.entities:
                    if e.type in cfg.ask_types:
                        what = asked_as.get((conv.id, e.raw.lower()))
                        if what or e.type not in cfg.vague_types:
                            first.setdefault(("ask_for", what or e.type), i)
            if (conv.id, i) in tool_at:
                first[("call", tool_at[(conv.id, i)])] = i  # overwrites, so the last call wins
        for step, i in first.items():
            seen[step] += 1
            place[step] += i / len(conv.turns)
        firsts.append(first)
    steps = []
    for step, n in seen.items():
        share = n / len(convs)
        if share >= cfg.min_step_share:
            steps.append((place[step] / n, step, share))
    # drop "ask for the id" once "ask for the order id" is a step
    named = {type_of[what] for _, (do, what), _ in steps if do == "ask_for" and what in type_of}
    steps = [s for s in steps if not (s[1][0] == "ask_for" and s[1][1] in named and s[1][1] not in type_of)]

    # order by pairwise wins, average position breaks ties
    kept = [step for _, step, _ in steps]
    wins = Counter()
    for a in kept:
        for b in kept:
            both = [(f[a], f[b]) for f in firsts if a in f and b in f]
            if a != b and sum(x < y for x, y in both) > sum(y < x for x, y in both):
                wins[a] += 1
    steps.sort(key=lambda s: (-wins[s[1]], s[0], s[1]))

    # pair up ask steps that rarely co-occur, most common first so it's the main one
    out, fallback_of, paired = [], {}, set()
    asks = sorted((s for _, s, _ in steps if s[0] == "ask_for"), key=lambda s: (-seen[s], s))
    for step in asks:
        for other in asks:
            if step in paired or other in paired or other == step:
                continue
            either = sum(step in f or other in f for f in firsts)
            both = sum(step in f and other in f for f in firsts)
            if both <= cfg.branch_overlap * either:
                fallback_of[other] = step
                paired |= {step, other}
    for _, (do, what), share in steps:
        if (do, what) in fallback_of:
            continue
        step = {"do": do, "what": what, "required": share >= cfg.required_share, "share": round(share, 3)}
        alternatives = [other[1] for other, main in fallback_of.items() if main == (do, what)]
        if alternatives:
            step["or"] = alternatives[0]
            # share of conversations that have either of the two
            together = sum((do, what) in f or ("ask_for", alternatives[0]) in f for f in firsts) / len(convs)
            step["required"], step["share"] = together >= cfg.required_share, round(together, 3)
        out.append(step)
    return out


def _shared(goals: list[dict], share: float) -> list[tuple]:
    """Return the steps that at least ``share`` of the goals start with, in order.

    Grows one step at a time, taking the step most goals have next, and
    stops when too few goals agree. A single goal shares nothing.
    """
    found = []
    while len(goals) > 1:
        nxt = Counter()
        for goal in goals:
            rest = [(s["do"], s["what"]) for s in goal["steps"] if (s["do"], s["what"]) not in found]
            if rest:
                nxt[rest[0]] += 1
        if not nxt:
            break
        step, n = max(nxt.items(), key=lambda kv: (kv[1], kv[0]))
        if n / len(goals) < share:
            break
        found.append(step)
    return found


def _fit(render, policies: list[dict], max_chars: int, dropped: list) -> str:
    """Render a prompt text, dropping its least supported policies until it fits.

    ``policies`` is cut in place and each policy cut is added to ``dropped``.
    """
    policies.sort(key=lambda p: (-len(p["support"]), p["text"]))
    while len(render(policies)) > max_chars and policies:
        dropped.append(policies.pop()["text"])
    return render(policies)


def _numbers(text: str) -> tuple:
    return tuple(re.findall(r"\d+(?:\.\d+)?", text))


def _say(step: dict) -> str:
    if step["do"] == "call":
        return f"Call {step['what']}."
    said = f"Ask for the customer's {_label(step['what'])}."
    if step.get("or"):
        said += f" If they cannot give it, ask for their {_label(step['or'])}."
    return said


def _label(what: str) -> str:
    return what.removeprefix("person_").replace("_", " ")


def _template(name: str) -> str:
    with open(os.path.join(os.path.dirname(__file__), "templates", name), encoding="utf-8") as f:
        return f.read()


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
