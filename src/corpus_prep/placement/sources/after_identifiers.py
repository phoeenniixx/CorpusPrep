from corpus_prep.placement.sources.base import ABSTAIN, YES, LabelSource, said_before


class AfterIdentifiers(LabelSource):
    """Votes yes on the agent turn right after the customer first gives an identifier.

    A human agent who receives a name or an order number enters it into a
    system before going on, even when the next message does not say so.

    Parameters
    ----------
    types : list of str
        The semantic types that count as identifiers.
    """

    _tags = {"short_name": "after_identifiers"}

    def __init__(self, types=("id", "email", "phone", "person_name", "address")):
        self.types = types
        super().__init__()

    def vote(self, conv, i):
        if i == 0 or conv.turns[i - 1].role != "user":
            return ABSTAIN
        values, text = said_before(conv, i - 1)
        for entity in conv.turns[i - 1].entities:
            if entity.type not in self.types:
                continue
            if entity.normalized not in values and entity.raw.lower() not in text:
                return YES
        return ABSTAIN
