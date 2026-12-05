import re

from corpus_prep.placement.sources.base import ABSTAIN, NO, YES, LabelSource


class SeedPhrases(LabelSource):
    """Votes from phrasings common to support work in general.

    The three lists hold regular expressions, matched without regard to case.

    Parameters
    ----------
    result : list of str
        The agent reports what a system showed or did. Votes yes.
    wait : list of str
        The agent says a lookup is starting, as in "let me check". The lookup
        happens after that message, so the vote is yes on the next agent turn.
    no_system : list of str
        The agent greets, asks or closes. Each expression is matched against
        one sentence. Votes no when every sentence of the turn matches or
        has at most three words, unless ``result`` or ``wait`` voted yes.
    """

    _tags = {"short_name": "seed_phrases"}

    def __init__(self, result=(), wait=(), no_system=()):
        self.result = result
        self.wait = wait
        self.no_system = no_system
        super().__init__()
        self._result = [re.compile(p, re.IGNORECASE) for p in result]
        self._wait = [re.compile(p, re.IGNORECASE) for p in wait]
        self._no = [re.compile(p, re.IGNORECASE) for p in no_system]

    def vote(self, conv, i):
        text = conv.turns[i].text
        if any(p.search(text) for p in self._result):
            return YES
        earlier_agent = [t for t in conv.turns[:i] if t.role == "agent"]
        if earlier_agent and any(p.search(earlier_agent[-1].text) for p in self._wait):
            return YES
        # "Your refund is on its way. Anything else?" closes too, but the
        # closing says nothing about the sentence before it. So the vote is
        # no only when the whole turn greets, asks or closes.
        sentences = [s for s in re.split(r"(?<=[.?!])\s+", text) if s]
        matched = [any(p.search(s) for p in self._no) for s in sentences]
        if any(matched) and all(m or len(s.split()) <= 3 for m, s in zip(matched, sentences, strict=True)):
            return NO
        return ABSTAIN
