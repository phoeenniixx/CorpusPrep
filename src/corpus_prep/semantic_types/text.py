import re

from corpus_prep.semantic_types._ner import named_entities
from corpus_prep.semantic_types.base import LABEL_WORDS, SemanticType


class Text(SemanticType):
    """A named thing no other type covers, such as a city, an airline or a brand.

    Found with spaCy's named entity recognizer. A match made only of field
    labels, such as "Order ID", is left out.

    Parameters
    ----------
    labels : tuple of str
        The spaCy entity labels that count as a named thing. ``PERSON`` is in
        the list so that a first name alone, which ``person_name`` leaves
        out, is still found.
    """

    _tags = {"short_name": "text", "priority": 80}

    def __init__(
        self,
        labels=("GPE", "LOC", "ORG", "FAC", "PRODUCT", "NORP", "EVENT", "WORK_OF_ART", "PERSON"),
    ):
        self.labels = labels
        super().__init__()

    def find(self, text):
        spans = []
        for s, e, label in named_entities(text):
            words = re.findall(r"[a-z]+", text[s:e].lower())
            if label in self.labels and not all(w in LABEL_WORDS for w in words):
                spans.append((s, e))
        return spans
