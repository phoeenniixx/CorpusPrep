"""Tool results, recovered from what the agent says after the call."""

import re

from corpus_prep.evidence import stated, window
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.schema import Conversation


def fill_result(
    llm, conv: Conversation, i: int, until: int, tool: dict, evidence_turns: int, failure_phrases
) -> tuple[dict, dict]:
    """Fill the result of a call placed before agent turn ``i``.

    The evidence is the agent turns after the call, see ``evidence.window``.

    - ``success`` is false when a failure phrase shows up in the evidence.
    - Any other field takes a value the agent states for it, see
      ``evidence.stated``. With several candidates the model picks one.
    - A field with no stated value is left out. No nulls.

    Returns the result and, per field, its source. That's ``"behaviour"``
    for ``success`` and a turn index for the rest.
    """
    turns = window(conv, i, until, evidence_turns)
    text = " ".join(conv.turns[j].text for j in turns)

    result, sources, open_fields = {}, {}, {}
    for name, spec in tool["result"].items():
        if name == "success":
            result[name] = not any(re.search(p, text, re.IGNORECASE) for p in failure_phrases)
            sources[name] = "behaviour"
            continue
        found = stated(conv, i, until, spec, evidence_turns)
        if len(found) == 1:
            [(result[name], sources[name])] = found.items()
        elif found:
            open_fields[name] = found

    if open_fields:
        prompt = load_prompt("result_field.txt").format(
            name=tool["name"],
            description=tool["description"],
            window="\n".join(f"AGENT: {conv.turns[j].text}" for j in turns),
            fields="\n".join(f"- {name}: one of {', '.join(found)}" for name, found in open_fields.items()),
        )
        properties = {name: {"type": "string", "enum": [*found, "none"]} for name, found in open_fields.items()}
        try:
            answer = llm.ask(prompt, {"type": "object", "properties": properties, "required": list(properties)})
        except LLMError:
            answer = {}
        for name, found in open_fields.items():
            if answer.get(name) in found:
                result[name], sources[name] = answer[name], found[answer[name]]
    return {name: result[name] for name in tool["result"] if name in result}, sources
