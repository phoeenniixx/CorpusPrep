"""Reads tool results off what the agent says after a call.

The catalog uses it to measure how often a result field can be filled, and
injection uses it to fill the field.
"""

import re

from corpus_prep.schema import Conversation


def values_in(values: list[str], text: str) -> list[str]:
    """Return the ``values`` found in ``text`` as whole words, in the order given."""
    words = f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "
    return [v for v in values if f" {v} " in words]


def window(conv: Conversation, i: int, until: int, evidence_turns: int) -> list[int]:
    """Return the agent turns that are evidence for a call placed before turn ``i``.

    That's the agent turns from ``i`` up to ``until`` (the next call), and
    at most ``evidence_turns`` of them.
    """
    return [j for j in range(i, min(until, len(conv.turns))) if conv.turns[j].role == "agent"][:evidence_turns]


def stated(conv: Conversation, i: int, until: int, spec: dict, evidence_turns: int) -> dict[str, int]:
    """Return the values the agent states for one result field, each with its turn.

    An ``enum`` field takes the catalog values found in the evidence. Any
    other field takes the values of its type that nobody said before turn
    ``i``.
    """
    said = {e.normalized for turn in conv.turns[:i] for e in turn.entities}
    found = {}
    for j in window(conv, i, until, evidence_turns):
        if spec["type"] == "enum":
            for value in values_in(spec["values"], conv.turns[j].text):
                found.setdefault(value, j)
        for e in conv.turns[j].entities:
            if e.type == spec["type"] and e.normalized not in said:
                found.setdefault(e.raw, j)
    return found
