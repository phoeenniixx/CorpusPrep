import re

from corpus_prep.semantic_types.base import SemanticType, words


class Number(SemanticType):
    """A plain number or a percentage that no other type claimed."""

    _tags = {"short_name": "number", "priority": 90}

    pattern = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:%|(?![\w]))")

    def normalize(self, raw):
        return raw.replace(",", "").strip()

    def speak(self, raw):
        value = self.normalize(raw)
        percent = value.endswith("%")
        value = value.rstrip("%")
        spoken = words(float(value) if "." in value else int(value))
        return spoken + (" percent" if percent else "")
