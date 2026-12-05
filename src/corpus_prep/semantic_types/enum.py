from corpus_prep.semantic_types.base import SemanticType


class Enum(SemanticType):
    """One of a closed set of values, such as a membership level.

    The set differs per tool field, so this type is never found in text. It
    types tool arguments and result fields.
    """

    _tags = {"short_name": "enum"}
