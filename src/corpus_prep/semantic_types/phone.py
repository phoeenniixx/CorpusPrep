import re

from corpus_prep.semantic_types.base import SemanticType, spell_out


class Phone(SemanticType):
    """A 10-digit phone number written with brackets or separators."""

    _tags = {"short_name": "phone", "priority": 20}

    pattern = re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]?\d{4}(?!\d)")

    def normalize(self, raw):
        return re.sub(r"\D", "", raw)

    def speak(self, raw):
        d = self.normalize(raw)
        return ", ".join(spell_out(part) for part in (d[:3], d[3:6], d[6:]) if part)
