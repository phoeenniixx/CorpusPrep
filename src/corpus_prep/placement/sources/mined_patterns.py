from corpus_prep.placement.mining import templatize
from corpus_prep.placement.sources.base import ABSTAIN, NO, YES, LabelSource


class MinedPatterns(LabelSource):
    """Votes from the word sequences discovery mined for one corpus.

    A pattern is matched against the turn after its entities are replaced by
    their types, so ``i have a <TIME> flight`` matches any time.

    Parameters
    ----------
    positive : list of str
        Patterns of turns that need a tool call. Any match votes yes.
    negative : list of str
        Patterns of turns that need none. A match votes no, unless a
        positive pattern matched too.
    """

    _tags = {"short_name": "mined_patterns"}

    def __init__(self, positive=(), negative=()):
        self.positive = positive
        self.negative = negative
        super().__init__()

    def vote(self, conv, i):
        text = f" {' '.join(templatize(conv.turns[i]))} "
        if any(f" {p} " in text for p in self.positive):
            return YES
        if any(f" {p} " in text for p in self.negative):
            return NO
        return ABSTAIN
