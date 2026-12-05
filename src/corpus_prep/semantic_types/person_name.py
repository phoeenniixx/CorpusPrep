import re

from corpus_prep.semantic_types._ner import named_entities, stop_words
from corpus_prep.semantic_types.base import LABEL_WORDS, SemanticType

_NAME = r"[A-Z][a-z]+(?: [A-Z][a-z]+){1,2}"
_FILLER = (
    r"(?:yes|yeah|yep|sure|ok|okay|hi|hello|hey|thanks|thank you|it's|its|it is"
    r"|this is|i'm|i am)"
)


class PersonName(SemanticType):
    """A person's full name, of two or more words.

    Found in four ways.

    - spaCy's named entity recognizer labels it as a person.
    - It follows a cue such as "my name is".
    - It is a whole sentence of two or three capitalized words.
    - It is the reply to a question that asks for a name. This is the only
      rule that finds a lowercase name spaCy misses, such as "crystal minh".

    A one-word match is left out. spaCy labels many single words as a person
    that are not, such as "bronze", and a first name alone identifies nobody.
    """

    _tags = {"short_name": "person_name", "priority": 30}

    pattern = re.compile(
        rf"(?i:my name is|name is|name:)\s+(?P<v>{_NAME})"
        rf"|(?:^|(?<=[.!?]\s))(?P<whole>{_NAME})(?=[.!?]?$|[.!?]\s)"
    )

    _leading_filler = re.compile(rf"(?:{_FILLER}[,.!]?\s+)*", re.IGNORECASE)
    _asks_for_name = re.compile(r"(?<!user )\bname\b", re.IGNORECASE)
    _reply = re.compile(rf"^(?:{_FILLER}[,.!]?\s+)*(?P<v>[a-z]+(?: [a-z]+){{1,2}})$", re.IGNORECASE)

    def find(self, text):
        spans = []
        for s, e, label in named_entities(text):
            if label == "PERSON":
                # spaCy sometimes takes a leading "yes" into a lowercase name
                s += self._leading_filler.match(text[s:e]).end()
                spans.append((s, e))
        for m in self.pattern.finditer(text):
            spans.append(m.span("v") if m.group("v") else m.span("whole"))
        return [span for span in (self._trim(text, s, e) for s, e in spans) if span]

    def find_in_reply(self, text, question):
        if not self._asks_for_name.search(question):
            return []
        asked = set(re.findall(r"[a-z]+", question.lower()))
        spans, pos = [], 0
        # each sentence of the reply is checked on its own
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            start = text.index(sentence, pos)
            pos = start + len(sentence)
            m = self._reply.match(sentence.rstrip(".!?"))
            if not m:
                continue
            tokens = [w.lower() for w in m.group("v").split()]
            # a word of the question is a field label echoed back, not a name
            if any(w in stop_words() or w in asked or w in LABEL_WORDS for w in tokens):
                continue
            spans.append((start + m.start("v"), start + m.end("v")))
        return spans

    @staticmethod
    def _trim(text, start, end):
        """Cut a field label off the end of a match, as in "Chloe Zhang Phone".

        Returns ``None`` when fewer than two words are left.
        """
        tokens = list(re.finditer(r"[A-Za-z']+", text[start:end]))
        while tokens and tokens[-1].group().lower() in LABEL_WORDS:
            tokens.pop()
        if len(tokens) < 2:
            return None
        return start + tokens[0].start(), start + tokens[-1].end()
