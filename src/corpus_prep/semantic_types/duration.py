import re

from corpus_prep.semantic_types.base import SemanticType, words

_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "thirty": 30,
    "sixty": 60, "ninety": 90,
}  # fmt: skip
_UNIT = r"(?:second|minute|hour|day|week|month|year)"


class Duration(SemanticType):
    """A length of time such as ``90 days`` or ``an hour``."""

    _tags = {"short_name": "duration", "priority": 30}

    pattern = re.compile(rf"\b(?:\d+|{'|'.join(_WORDS)})\s+{_UNIT}s?\b", re.IGNORECASE)

    def _parse(self, raw):
        count, unit = raw.lower().split()
        n = int(count) if count.isdigit() else _WORDS[count]
        return n, unit.rstrip("s")

    def normalize(self, raw):
        n, unit = self._parse(raw)
        return f"{n} {unit}"

    def speak(self, raw):
        n, unit = self._parse(raw)
        return f"{words(n)} {unit}{'' if n == 1 else 's'}"
