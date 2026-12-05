"""Base class for datasets."""

from skbase.base import BaseObject

from corpus_prep.cleaners.drop_empty_turns import DropEmptyTurns
from corpus_prep.cleaners.merge_same_speaker import MergeSameSpeaker
from corpus_prep.cleaners.normalize_whitespace import NormalizeWhitespace
from corpus_prep.schema import ROLES, Conversation, Drop


class BaseDataset(BaseObject):
    """Loads one corpus as ``Conversation`` objects.

    A subclass writes ``_read_raw`` and ``_to_conversation`` and sets the
    ``roles`` map. ``_to_conversation`` must move every annotation out of the
    turn text and into ``conv.reference``.

    Parameters
    ----------
    path : str
        Where the raw file is.
    cleaners : list of Cleaner, optional
        Pre-cleaners, applied in order. The default normalizes whitespace,
        drops empty turns and merges back-to-back turns of one speaker.
    use_cases : list of str, optional
        Keep only conversations whose ``use_case_field`` metadata value is in
        this list. The default keeps all.
    max_failed_share : float
        ``load`` raises when more than this share of conversations fail
        ``validate``.

    Attributes
    ----------
    load_report_ : dict
        Set by ``load``. Counts of conversations read, filtered out and
        loaded, plus the dropped and failed ids with their reasons.
    """

    _tags = {
        "object_type": "dataset",
        "short_name": None,
        "modality": "text",
        # the metadata field that use_cases filters on
        "use_case_field": None,
    }

    #: raw speaker label -> role. An unlisted label fails ``validate``.
    roles: dict[str, str] = {}

    def __init__(self, path, cleaners=None, use_cases=None, max_failed_share=0.05):
        self.path = path
        self.cleaners = cleaners
        self.use_cases = use_cases
        self.max_failed_share = max_failed_share
        super().__init__()

    def _read_raw(self):
        """Yield one raw record per conversation."""
        raise NotImplementedError

    def _to_conversation(self, raw) -> Conversation:
        """Build a ``Conversation`` from one raw record.

        Reference ``turn_idx`` values count positions in the turn list this
        method returns. ``load`` moves them when cleaners change the list.
        """
        raise NotImplementedError

    def load(self) -> list[Conversation]:
        cleaners = self.cleaners
        if cleaners is None:
            cleaners = [NormalizeWhitespace(), DropEmptyTurns(), MergeSameSpeaker()]
        field = self.get_tag("use_case_field")
        report = {"read": 0, "filtered_out": 0, "loaded": 0, "dropped": {}, "failed": {}}
        seen, convs = set(), []

        for raw in self._read_raw():
            conv = self._to_conversation(raw)
            report["read"] += 1
            if self.use_cases and conv.context.metadata.get(field) not in self.use_cases:
                report["filtered_out"] += 1
                continue

            n_raw = len(conv.turns)
            for i, turn in enumerate(conv.turns):
                turn.meta["src"] = [i]
            conv_id = conv.id
            for cleaner in cleaners:
                conv = cleaner.apply(conv)
                if isinstance(conv, Drop):
                    break
            if isinstance(conv, Drop):
                report["dropped"][conv_id] = conv.reason
                continue
            _move_reference(conv, n_raw)

            problems = self.validate(conv)
            if conv.id in seen:
                problems.append("duplicate id")
            if problems:
                report["failed"][conv.id] = problems
                continue
            seen.add(conv.id)
            convs.append(conv)

        report["loaded"] = len(convs)
        self.load_report_ = report
        checked = len(convs) + len(report["failed"])
        if checked and len(report["failed"]) / checked > self.max_failed_share:
            sample = dict(list(report["failed"].items())[:3])
            raise ValueError(
                f"{len(report['failed'])} of {checked} conversations failed validate(), "
                f"over the limit of {self.max_failed_share:.0%}. First failures: {sample}"
            )
        return convs

    def validate(self, conv: Conversation) -> list[str]:
        """Return the problems found in one conversation, empty when it is valid."""
        problems = []
        for i, turn in enumerate(conv.turns):
            if turn.role not in ROLES:
                problems.append(f"turn {i}: unmapped speaker label {turn.speaker!r}")
            if not turn.text.strip() and not turn.tool_calls:
                problems.append(f"turn {i}: empty text")
        n = len(conv.turns)
        for ann in conv.reference.actions + conv.reference.slots:
            # an action may sit after the last turn, so n itself is allowed
            if not 0 <= ann.turn_idx <= n:
                problems.append(f"reference to missing turn {ann.turn_idx}")
        return problems


def _move_reference(conv: Conversation, n_raw: int) -> None:
    """Point reference annotations at the turn positions left after cleaning."""
    new_of = {i: j for j, turn in enumerate(conv.turns) for i in turn.meta["src"]}

    def move(i):
        # a raw turn that a cleaner removed maps to the next surviving turn
        while i < n_raw and i not in new_of:
            i += 1
        return new_of.get(i, len(conv.turns))

    for ann in conv.reference.actions + conv.reference.slots:
        ann.turn_idx = move(ann.turn_idx)
