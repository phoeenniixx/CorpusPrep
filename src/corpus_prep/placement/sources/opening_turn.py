from corpus_prep.placement.sources.base import ABSTAIN, NO, LabelSource


class OpeningTurn(LabelSource):
    """Votes no on an agent turn that comes before the customer has said anything.

    The agent has nothing to look up until the customer speaks.
    """

    _tags = {"short_name": "opening_turn"}

    def vote(self, conv, i):
        if any(turn.role == "user" for turn in conv.turns[:i]):
            return ABSTAIN
        return NO
