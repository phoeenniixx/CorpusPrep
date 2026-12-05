import re

from corpus_prep.semantic_types.base import SemanticType, words


class Time(SemanticType):
    """A clock time such as ``5 pm`` or ``17:30``, or a part of the day such as ``morning``."""

    _tags = {"short_name": "time", "priority": 25}

    pattern = re.compile(
        r"\b\d{1,2}(?::\d{2})?\s?(?:a\.m\.|p\.m\.|am\b|pm\b)|\b\d{1,2}:\d{2}\b"
        r"|\b(?:morning|afternoon|evening|night|noon|midnight)\b",
        re.IGNORECASE,
    )

    def _parse(self, raw):
        """Return ``(hour, minute, "am", "pm" or None)`` as written."""
        m = re.match(r"(\d{1,2})(?::(\d{2}))?\s?([ap])?", raw.strip(), re.IGNORECASE)
        half = m[3].lower() + "m" if m[3] else None
        return int(m[1]), int(m[2] or 0), half

    def normalize(self, raw):
        """Return 24-hour ``HH:MM``, or the part of the day in lowercase.

        A clock time with no am or pm is kept as written.
        """
        if not raw.strip()[0].isdigit():
            return raw.strip().lower()
        hour, minute, half = self._parse(raw)
        if half == "pm" and hour < 12:
            hour += 12
        if half == "am" and hour == 12:
            hour = 0
        return f"{hour:02d}:{minute:02d}"

    def speak(self, raw):
        if not raw.strip()[0].isdigit():
            return raw
        hour, minute, half = self._parse(raw)
        parts = [words(hour)]
        if minute:
            parts.append(("oh " if minute < 10 else "") + words(minute))
        if half:
            parts.append(" ".join(half))
        return " ".join(parts)
