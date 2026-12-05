import re

from corpus_prep.semantic_types.base import SemanticType, spell_out

_SUFFIX = (
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|drive|dr|lane|ln|way|court|ct"
    r"|circle|place|pl)"
)


class Address(SemanticType):
    """A street address such as ``6821 1st Ave``."""

    _tags = {"short_name": "address", "priority": 15}

    pattern = re.compile(rf"\b\d{{1,5}}\s+(?:[A-Za-z0-9]+\s+){{1,3}}{_SUFFIX}\b", re.IGNORECASE)

    def speak(self, raw):
        number, rest = raw.split(maxsplit=1)
        return f"{spell_out(number)} {rest}"
