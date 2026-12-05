from corpus_prep.cleaners.base import Cleaner
from corpus_prep.schema import Drop


class DropEmptyTurns(Cleaner):
    """Removes turns with no text and no tool call."""

    _tags = {"short_name": "drop_empty_turns"}

    def apply(self, conv, ctx=None):
        conv.turns = [t for t in conv.turns if t.text.strip() or t.tool_calls]
        if not conv.turns:
            return Drop("no turns left after dropping empty turns")
        return conv
