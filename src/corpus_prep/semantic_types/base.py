"""Base class for semantic types."""

import re

from num2words import num2words
from skbase.base import BaseObject

_DIGITS = "zero one two three four five six seven eight nine".split()

#: Words that label a form field. A customer who types "Username: bob" or
#: "Order ID" is naming the field, so these words are never part of a value.
LABEL_WORDS = frozenset(
    "name username user email mail address phone number order account id zip code "
    "pin date purchase password".split()
)


def spell_out(s: str) -> str:
    """Read a string one character at a time, as people read an id aloud."""
    return " ".join(_DIGITS[int(c)] if c.isdigit() else c for c in s if c.isalnum())


def words(n) -> str:
    """Spell a number in words."""
    return num2words(n)


class SemanticType(BaseObject):
    """The kind of value an entity holds, such as ``money`` or ``phone``.

    A subclass sets ``pattern`` or overrides ``find``, and overrides
    ``normalize`` and ``speak`` where the defaults do not fit.

    The ``priority`` tag settles overlaps between types. When two types match
    overlapping text, the lower number wins.
    """

    _tags = {"object_type": "semantic_type", "short_name": None, "priority": 50}

    #: regex for values of this type. A group named ``v`` marks the value
    #: inside a longer match. ``None`` means the type is never found in text.
    pattern: re.Pattern | None = None

    def find(self, text: str) -> list[tuple[int, int]]:
        """Return the ``(start, end)`` span of every value of this type in ``text``."""
        if self.pattern is None:
            return []
        group = "v" if "v" in self.pattern.groupindex else 0
        return [m.span(group) for m in self.pattern.finditer(text)]

    def find_in_reply(self, text: str, question: str) -> list[tuple[int, int]]:
        """Return spans in ``text`` that are values of this type only because
        ``text`` answers ``question``, the agent turn just before it.

        The default finds nothing. A type overrides it when the question
        tells it what the reply holds, as "what is your name?" does.
        """
        return []

    def normalize(self, raw: str) -> str:
        """Return the comparable form of a value."""
        return " ".join(raw.lower().split())

    def equal(self, a: str, b: str) -> bool:
        """Say whether two raw values are the same value."""
        return self.normalize(a) == self.normalize(b)

    def speak(self, raw: str) -> str:
        """Return the value as it is read aloud."""
        return raw
