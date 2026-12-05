import re

from corpus_prep.semantic_types.base import _DIGITS, SemanticType


class Email(SemanticType):
    """An email address."""

    _tags = {"short_name": "email", "priority": 10}

    pattern = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

    def speak(self, raw):
        spoken = raw.replace("@", " at ").replace(".", " dot ")
        spoken = re.sub(r"\d", lambda m: f" {_DIGITS[int(m.group())]} ", spoken)
        return " ".join(spoken.split())
