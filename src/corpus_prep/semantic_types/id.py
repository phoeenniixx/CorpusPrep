import re

from corpus_prep.semantic_types.base import SemanticType, spell_out


class Id(SemanticType):
    """An identifier such as an order id or a username.

    Found in three ways.

    - A token of 4 or more characters that mixes letters and digits, such as
      ``jwu1``. Ordinals such as ``22nd`` are left out.
    - A number of 5 or more digits. A bare 10-digit number is an id and not
      a phone number.
    - The token after a label, as in "Username: cminh". This is the only
      rule that finds an id with no digit.
    """

    _tags = {"short_name": "id", "priority": 60}

    pattern = re.compile(
        r"(?i:user ?name|account id|order id|booking reference|confirmation number)"
        r"\s*(?:is|:)\s*(?P<v>[A-Za-z0-9_-]{3,})"
        r"|\b(?!\d+(?:st|nd|rd|th)\b)(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{4,}\b"
        r"|\b\d{5,}\b"
    )

    def find(self, text):
        return [m.span("v") if m.group("v") else m.span() for m in self.pattern.finditer(text)]

    def speak(self, raw):
        return spell_out(raw)
