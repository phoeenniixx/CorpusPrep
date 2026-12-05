import re

from num2words import num2words

from corpus_prep.semantic_types.base import SemanticType

_MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+\d{4})?"


_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_RELATIVE = (
    rf"(?:today|tomorrow|tonight|yesterday|(?:(?:next|this|last)\s+)?{_WEEKDAY}"
    r"|(?:next|this|last)\s+(?:week|month|year))"
)
# "may" alone is left out because it is nearly always the verb
_LONE_MONTH = "|".join(m for m in _MONTHS if m != "may")


class Date(SemanticType):
    """A calendar date, a relative day or a month.

    Reads ``March 20th``, ``20th of March``, ``November 6, 2019``,
    ``2019-11-06`` and ``11/06/2019``. A slash date is read month first.
    Also reads relative days such as ``tomorrow`` and ``next Friday``, and a
    month on its own such as ``November``. Those two forms are compared as
    written, since the day the conversation took place is unknown.
    """

    _tags = {"short_name": "date", "priority": 25}

    pattern = re.compile(
        rf"\b{_MONTH}\.?\s+{_DAY}{_YEAR}(?!\d)"
        rf"|\b{_DAY}\s+(?:of\s+)?{_MONTH}\b{_YEAR}(?!\d)"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
        rf"|\b{_RELATIVE}\b"
        rf"|\b(?:{_LONE_MONTH})\b",
        re.IGNORECASE,
    )

    def _parse(self, raw):
        """Return ``(year or None, month, day)``."""
        if m := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", raw):
            return int(m[1]), int(m[2]), int(m[3])
        if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", raw):
            year = int(m[3]) if m[3] else None
            if year is not None and year < 100:
                year += 2000
            return year, int(m[1]), int(m[2])
        name = re.search(_MONTH, raw, re.IGNORECASE).group().lower()[:3]
        month = next(i for i, full in enumerate(_MONTHS, 1) if full.startswith(name))
        year = re.search(r"\d{4}", raw)
        day = re.search(r"(?<!\d)\d{1,2}(?!\d)", raw)
        return (int(year.group()) if year else None), month, int(day.group())

    def normalize(self, raw):
        if not re.search(r"\d", raw):  # a relative day or a lone month
            return " ".join(raw.lower().split())
        year, month, day = self._parse(raw.strip())
        return f"{year:04d}-{month:02d}-{day:02d}" if year else f"--{month:02d}-{day:02d}"

    def speak(self, raw):
        if not re.search(r"\d", raw):
            return raw
        year, month, day = self._parse(raw.strip())
        spoken = f"{_MONTHS[month - 1].capitalize()} {num2words(day, to='ordinal')}"
        if year:
            spoken += f", {num2words(year, to='year')}"
        return spoken
