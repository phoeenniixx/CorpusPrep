"""The one placement question the generator answers about an agent turn.

The labelling model and the last step of the cascade send the same request,
so a turn labelled during discovery is a cache hit in the cascade.

The model picks what kind of message the turn is from ``KINDS``, and code
turns the kind into yes, no or no opinion. A direct yes/no question gets
too many yeses from a small model.
"""

from corpus_prep.llm import LLMClient, load_prompt
from corpus_prep.schema import Conversation

#: what an agent message does, in the order the prompt lists them
KINDS = [
    "greeting_or_closing",
    "acknowledges",
    "asks_customer",
    "explains_rule",
    "announces_lookup",
    "reports_system_info",
    "reports_action_done",
]
#: the kinds that mean the agent used a system right before the message
SYSTEM_KINDS = {"reports_system_info", "reports_action_done"}
#: the kinds that mean it did not. The other kinds say nothing either way.
NO_SYSTEM_KINDS = {"greeting_or_closing"}

#: Only ``kind`` is read. The first field is a warm-up question. Without it
#: a small model picks one of the last two kinds for nearly every turn.
SCHEMA = {
    "type": "object",
    "properties": {
        "customer_gave_identifier": {"type": "boolean"},
        "kind": {"type": "string", "enum": KINDS},
    },
    "required": ["customer_gave_identifier", "kind"],
}

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}


def render_history(conv: Conversation, upto: int, context_turns: int) -> str:
    """Return the last ``context_turns`` turns before turn ``upto``, one per line."""
    lines = []
    for turn in conv.turns[max(0, upto - context_turns) : upto]:
        speaker = _SPEAKER.get(turn.role, turn.speaker.upper())
        lines.append(f"{speaker}: {turn.text}")
    return "\n".join(lines) or "(the conversation starts here)"


def message_kind(llm: LLMClient, conv: Conversation, i: int, context_turns: int) -> str:
    """Ask the generator which of ``KINDS`` agent turn ``i`` is."""
    prompt = load_prompt("placement_question.txt").format(
        history=render_history(conv, i, context_turns), turn=conv.turns[i].text
    )
    return llm.choose(prompt, SCHEMA, ("kind",))["kind"]
