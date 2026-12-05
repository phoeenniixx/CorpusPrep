"""The placement decision for a turn: cheap checks first, the generator last."""

from corpus_prep import registry
from corpus_prep.config import PlacementConfig
from corpus_prep.llm import LLMError
from corpus_prep.placement.question import NO_SYSTEM_KINDS, SYSTEM_KINDS, message_kind
from corpus_prep.placement.sources.base import ABSTAIN, NO, YES, LabelSource
from corpus_prep.schema import Conversation


def turn_text(conv: Conversation, i: int) -> str:
    """Return what the classifier reads for agent turn ``i``.

    The customer turn right before it is included, because whether the agent
    used a system often shows in what the customer had just said.
    """
    before = conv.turns[i - 1] if i > 0 else None
    said = before.text if before is not None and before.role == "user" else ""
    return f"customer: {said}\nagent: {conv.turns[i].text}"


def build_sources(cfg: PlacementConfig, llm, seed: int, patterns: dict | None) -> dict[str, LabelSource]:
    """Create the label sources named in the config, keyed by short name.

    The labelling model gets the model client and its sample size, and the
    mined patterns get the patterns found by discovery, if any yet.
    """
    sources = {}
    for spec in cfg.sources:
        name = spec if isinstance(spec, str) else next(iter(spec))
        extra = {}
        if name == "model_labeller":
            extra = {"llm": llm, "sample": cfg.label_sample, "context_turns": cfg.context_turns, "seed": seed}
        if name == "mined_patterns":
            extra = {
                side: [p["pattern"] for p in (patterns or {}).get(side, [])]
                for side in ("positive", "negative")
            }
        sources[name] = registry.build("label_source", spec, **extra)
    return sources


class PlacementCascade:
    """Decides, for every agent turn, whether a tool call goes before it.

    Each turn goes through three steps and stops at the first that decides.

    1. Sources that discovery found precise enough vote. If all that vote
       agree, that is the decision.
    2. The classifier scores the turn. A score outside the uncertainty band
       decides.
    3. The generator says what kind of message the turn is. A kind that
       reports system information or a finished action means a call, and a
       greeting or closing means none. Any other kind says nothing either
       way, so the classifier's side of 0.5 decides.

    Parameters
    ----------
    signals : dict
        The frozen signals of one corpus, as written by discovery.
    sources : dict of LabelSource
    classifier : PlacementClassifier or None
        ``None`` when the corpus was too small to train one. Every turn the
        sources leave undecided then goes to the generator.
    embedder : Embedder
    llm : LLMClient
    cfg : PlacementConfig
    """

    def __init__(self, signals, sources, classifier, embedder, llm, cfg: PlacementConfig):
        self.sources = {
            name: source
            for name, source in sources.items()
            if not source.get_tag("uses_model") and name in signals["sources"]
        }
        self.decides = {
            name: {YES: stats["yes"]["decides"], NO: stats["no"]["decides"]}
            for name, stats in signals["sources"].items()
        }
        self.classifier = classifier
        self.embedder = embedder
        self.llm = llm
        self.cfg = cfg

    def place(self, convs: list[Conversation]) -> dict[str, dict[int, dict]]:
        """Return ``{conversation id: {turn index: {"call": bool, "by": step}}}``.

        ``by`` is ``sources``, ``classifier`` or ``generator``. It is
        ``classifier_fallback`` when the generator's request failed and the
        classifier's score was used, and ``failed`` when there was no
        classifier either. A failed turn gets no call.
        """
        decisions = {conv.id: {} for conv in convs}
        open_turns = []
        for conv in convs:
            for i, turn in enumerate(conv.turns):
                if turn.role != "agent":
                    continue
                call = self._by_sources(conv, i)
                if call is None:
                    open_turns.append((conv, i))
                else:
                    decisions[conv.id][i] = {"call": call, "by": "sources"}

        scores = {}
        if self.classifier is not None and open_turns:
            X = self.embedder.embed([turn_text(conv, i) for conv, i in open_turns])
            low, high = self.cfg.classifier.band
            still_open = []
            for (conv, i), score in zip(open_turns, self.classifier.score(X), strict=True):
                scores[(conv.id, i)] = float(score)
                if low < score < high:
                    still_open.append((conv, i))
                else:
                    decisions[conv.id][i] = {"call": bool(score >= high), "by": "classifier"}
            open_turns = still_open

        by_conv: dict[str, list[int]] = {}
        for conv, i in open_turns:
            by_conv.setdefault(conv.id, []).append(i)

        def ask(conv):
            answers = {}
            for i in by_conv[conv.id]:
                score = scores.get((conv.id, i))
                try:
                    kind = message_kind(self.llm, conv, i, self.cfg.context_turns)
                except LLMError:
                    kind = None
                if kind in SYSTEM_KINDS or kind in NO_SYSTEM_KINDS:
                    answers[i] = {"call": kind in SYSTEM_KINDS, "by": "generator"}
                elif score is not None:
                    # the request failed, or the kind says nothing either way
                    answers[i] = {"call": score >= 0.5, "by": "classifier_fallback"}
                else:
                    answers[i] = {"call": False, "by": "failed" if kind is None else "generator"}
            return answers

        todo = [conv for conv in convs if conv.id in by_conv]
        for conv, answers in zip(todo, self.llm.map(ask, todo), strict=True):
            decisions[conv.id].update(answers)
        return decisions

    def _by_sources(self, conv, i):
        votes = set()
        for name, source in self.sources.items():
            vote = source.vote(conv, i)
            if vote != ABSTAIN and self.decides[name][vote]:
                votes.add(vote)
        return bool(votes.pop()) if len(votes) == 1 else None
