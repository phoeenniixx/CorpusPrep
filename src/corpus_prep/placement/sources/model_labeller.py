import random

from corpus_prep.llm import LLMError
from corpus_prep.placement.question import NO_SYSTEM_KINDS, SYSTEM_KINDS, message_kind
from corpus_prep.placement.sources.base import ABSTAIN, NO, YES, LabelSource


class ModelLabeller(LabelSource):
    """Votes with the generator's answer on a sample of train agent turns.

    ``fit`` draws the sample and asks the placement question once per turn.
    The vote is yes when the model says the turn reports system information
    or a finished action, and no when it says greeting or closing. Any other
    kind is an abstain, and so is a turn outside the sample or one whose
    request failed. It is the only source that reads a turn in its
    conversation.

    Parameters
    ----------
    llm : LLMClient
    sample : int
        How many agent turns to label.
    context_turns : int
        Earlier turns shown with each question.
    seed : int

    Attributes
    ----------
    labels_ : dict
        ``(conversation id, turn index) -> kind`` for every labelled turn.
    failed_ : int
        Requests that got no usable answer.
    """

    _tags = {"short_name": "model_labeller", "uses_model": True}

    def __init__(self, llm=None, sample=1500, context_turns=6, seed=42):
        self.llm = llm
        self.sample = sample
        self.context_turns = context_turns
        self.seed = seed
        super().__init__()
        self.labels_ = {}
        self.failed_ = 0

    def fit(self, convs):
        turns = sorted(
            (conv.id, i) for conv in convs for i, t in enumerate(conv.turns) if t.role == "agent"
        )
        rng = random.Random(f"{self.seed}:model_labeller")
        chosen = set(rng.sample(turns, min(self.sample, len(turns))))

        def label(conv):
            answers = {}
            for i in range(len(conv.turns)):
                if (conv.id, i) in chosen:
                    try:
                        answers[(conv.id, i)] = message_kind(self.llm, conv, i, self.context_turns)
                    except LLMError:
                        answers[(conv.id, i)] = None
            return answers

        todo = sorted((c for c in convs if any(cid == c.id for cid, _ in chosen)), key=lambda c: c.id)
        self.labels_, self.failed_ = {}, 0
        for answers in self.llm.map(label, todo):
            for key, answer in answers.items():
                if answer is None:
                    self.failed_ += 1
                else:
                    self.labels_[key] = answer
        return self

    def vote(self, conv, i):
        kind = self.labels_.get((conv.id, i))
        if kind in SYSTEM_KINDS:
            return YES
        return NO if kind in NO_SYSTEM_KINDS else ABSTAIN
