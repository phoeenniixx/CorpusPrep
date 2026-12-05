import re

from corpus_prep.semantic_types.base import SemanticType, words


class Money(SemanticType):
    """An amount in dollars, such as ``$54`` or ``54 dollars``."""

    _tags = {"short_name": "money", "priority": 20}

    pattern = re.compile(
        # a comma only inside the number, so "$50, sent" ends at the 0
        r"\$\s?\d+(?:,\d{3})*(?:\.\d{1,2})?(?!\d)"
        r"|\b\d+(?:,\d{3})*(?:\.\d{1,2})?\s?(?:dollars?|bucks|usd)\b",
        re.IGNORECASE,
    )

    def _cents(self, raw) -> int:
        number = re.search(r"\d[\d,]*(?:\.\d+)?", raw).group().replace(",", "")
        return round(float(number) * 100)

    def normalize(self, raw):
        return f"{self._cents(raw) / 100:.2f}"

    def speak(self, raw):
        dollars, cents = divmod(self._cents(raw), 100)
        spoken = f"{words(dollars)} dollar{'' if dollars == 1 else 's'}"
        if cents:
            spoken += f" and {words(cents)} cent{'' if cents == 1 else 's'}"
        return spoken
