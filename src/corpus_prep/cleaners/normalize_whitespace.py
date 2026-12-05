import unicodedata

from corpus_prep.cleaners.base import Cleaner


class NormalizeWhitespace(Cleaner):
    """Applies Unicode NFKC and collapses runs of whitespace to one space."""

    _tags = {"short_name": "normalize_whitespace"}

    def apply(self, conv, ctx=None):
        for turn in conv.turns:
            turn.text = " ".join(unicodedata.normalize("NFKC", turn.text).split())
        return conv
