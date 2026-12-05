import gzip
import json
import os

from corpus_prep.datasets.base import BaseDataset
from corpus_prep.schema import Context, Conversation, Turn


class GenericDataset(BaseDataset):
    """Loads any corpus of transcripts from JSON or JSONL, set up from the config.

    The file is a JSON list of conversations, a JSON object whose values are
    such lists (one per split, say), or JSONL with one conversation per
    line. A ``.gz`` file is unzipped first. A conversation is an object with
    a list of turns, and a turn is an object with a speaker and a text.

    Key parameters take a dotted path, so ``turns="dialogue.messages"``
    reads ``record["dialogue"]["messages"]``.

    For annotations that must stay out of the turn text, or a file shape
    this doesn't cover, subclass ``BaseDataset`` instead.

    Parameters
    ----------
    roles : dict
        Raw speaker label -> ``agent``, ``user``, ``tool`` or ``context``.
    turns, speaker, text : str
        Keys of the turn list in a conversation, and of the speaker and the
        text in a turn.
    id : str, optional
        Key of the conversation id. The default numbers the conversations
        in file order. Ids get the file name as a prefix, like ``bank:17``.
    metadata : list of str
        Conversation keys copied to the metadata, for ``use_cases`` and for
        ``split.stratify_by``.
    use_case_field : str, optional
        The metadata field that ``use_cases`` filters on.
    modality : str
        ``text`` or ``speech``.

    Examples
    --------
    A corpus entry in the config::

        corpora:
          bank:
            dataset:
              generic:
                roles: {rep: agent, caller: user}
                turns: messages
                speaker: from
                text: body
                metadata: [topic]
                use_case_field: topic
            path: data/raw/bank.jsonl
            use_cases: [card_lost]
    """

    _tags = {"short_name": "generic"}

    def __init__(
        self,
        path,
        roles,
        turns="turns",
        speaker="speaker",
        text="text",
        id=None,
        metadata=(),
        use_case_field=None,
        modality="text",
        cleaners=None,
        use_cases=None,
        max_failed_share=0.05,
    ):
        self.roles = roles
        self.turns = turns
        self.speaker = speaker
        self.text = text
        self.id = id
        self.metadata = metadata
        self.use_case_field = use_case_field
        self.modality = modality
        super().__init__(path, cleaners=cleaners, use_cases=use_cases, max_failed_share=max_failed_share)
        self.set_tags(use_case_field=use_case_field, modality=modality)

    def _read_raw(self):
        opener = gzip.open if self.path.endswith(".gz") else open
        with opener(self.path, "rt", encoding="utf-8") as f:
            if self.path.removesuffix(".gz").endswith(".jsonl"):
                records = [json.loads(line) for line in f if line.strip()]
            else:
                data = json.load(f)
                records = data if isinstance(data, list) else [r for key in sorted(data) for r in data[key]]
        for n, record in enumerate(records):
            yield n, record

    def _to_conversation(self, raw):
        n, record = raw
        turns = [
            Turn(role=self.roles.get(str(_at(t, self.speaker))), speaker=str(_at(t, self.speaker)), text=str(_at(t, self.text) or ""))
            for t in _at(record, self.turns) or []
        ]
        stem = os.path.basename(self.path).split(".")[0]
        return Conversation(
            id=f"{stem}:{_at(record, self.id) if self.id else n}",
            corpus="generic",  # the pipeline sets the config's corpus name
            modality=self.modality,
            turns=turns,
            context=Context(metadata={key: _at(record, key) for key in self.metadata}),
        )


def _at(record: dict, path: str):
    """Return ``record[a][b]`` for the path ``"a.b"``, or ``None`` if a key is missing."""
    for key in path.split("."):
        record = record.get(key) if isinstance(record, dict) else None
    return record
