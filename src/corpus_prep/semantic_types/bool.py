from corpus_prep.semantic_types.base import SemanticType

_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


class Bool(SemanticType):
    """A yes or no value, such as the ``found`` field of a tool result.

    Never found in text. It types tool arguments and result fields.
    """

    _tags = {"short_name": "bool"}

    def normalize(self, raw):
        value = str(raw).strip().lower()
        if value in _TRUE:
            return "true"
        if value in _FALSE:
            return "false"
        raise ValueError(f"not a bool value: {raw!r}")

    def speak(self, raw):
        return "yes" if self.normalize(raw) == "true" else "no"
