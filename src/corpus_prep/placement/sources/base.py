"""Base class for label sources."""

from skbase.base import BaseObject

from corpus_prep.schema import Conversation

YES, NO, ABSTAIN = 1, 0, -1


class LabelSource(BaseObject):
    """One imperfect voter on whether an agent turn needs a tool call before it.

    A source answers ``YES``, ``NO`` or ``ABSTAIN`` for one agent turn. It
    reads the conversation text and entities only, never ``conv.reference``.

    The ``uses_model`` tag marks a source whose votes come from the generator.
    Such a source votes on train turns during discovery and is left out of
    the cascade's first step.
    """

    _tags = {"object_type": "label_source", "short_name": None, "uses_model": False}

    def vote(self, conv: Conversation, i: int) -> int:
        """Vote on agent turn ``i`` of ``conv``."""
        raise NotImplementedError


def said_before(conv: Conversation, i: int) -> tuple[set[str], str]:
    """Return what was said before turn ``i``.

    The first item is the normalized entity values and the second is the
    lowercased text. Both are needed, because a value can be said earlier
    without having been tagged as an entity there.
    """
    values = {e.normalized for turn in conv.turns[:i] for e in turn.entities}
    text = " ".join(turn.text for turn in conv.turns[:i]).lower()
    return values, text
