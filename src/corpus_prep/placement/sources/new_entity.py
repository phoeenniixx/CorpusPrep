from corpus_prep.placement.sources.base import ABSTAIN, YES, LabelSource, said_before


class NewEntity(LabelSource):
    """Votes yes when the agent states a value that nobody said earlier.

    A price, date or id that first shows up in an agent turn most likely
    came off the agent's screen. A date or time with no digit, like "today"
    or "afternoon", doesn't count.

    Parameters
    ----------
    types : list of str
        The semantic types that count. The default skips durations ("90
        days" is usually a policy) and free text (the company name is new in
        most conversations).
    """

    _tags = {"short_name": "new_entity"}

    def __init__(
        self,
        types=("money", "date", "time", "id", "address", "phone", "email", "person_name"),
    ):
        self.types = types
        super().__init__()

    def vote(self, conv, i):
        values, text = said_before(conv, i)
        for entity in conv.turns[i].entities:
            if entity.type not in self.types:
                continue
            if entity.type in ("date", "time") and not any(ch.isdigit() for ch in entity.normalized):
                continue
            if entity.normalized not in values and entity.raw.lower() not in text:
                return YES
        return ABSTAIN
