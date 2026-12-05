import gzip
import json

from corpus_prep.datasets.base import BaseDataset
from corpus_prep.schema import Context, Conversation, RefAction, Reference, Turn


class ABCDDataset(BaseDataset):
    """ABCD v1.1, typed retail support chat.

    The raw transcript has ``action`` lines between the turns that record what
    the human agent did in the system. They are removed from the turns and
    stored as ``RefAction`` entries. The customer scenario goes to
    ``reference.extra``. Only its ``flow`` and ``subflow`` are copied to the
    metadata, for use-case selection and the split.
    """

    _tags = {"short_name": "abcd", "modality": "text", "use_case_field": "flow"}

    roles = {"agent": "agent", "customer": "user"}

    def _read_raw(self):
        with gzip.open(self.path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        for split in sorted(data):
            for record in data[split]:
                yield {**record, "native_split": split}

    def _to_conversation(self, raw):
        turns, actions = [], []
        # "original" holds the text as typed and "delexed" the action annotations
        for (speaker, text), delexed in zip(raw["original"], raw["delexed"], strict=True):
            if speaker == "action":
                _, _, name, values, _ = delexed["targets"]
                actions.append(RefAction(turn_idx=len(turns), name=name, values=values))
            else:
                turns.append(Turn(role=self.roles.get(speaker), speaker=speaker, text=text))
        scenario = raw["scenario"]
        return Conversation(
            id=f"abcd:{raw['convo_id']}",
            corpus="abcd",
            modality=self.get_tag("modality"),
            turns=turns,
            context=Context(
                metadata={
                    "flow": scenario["flow"],
                    "subflow": scenario["subflow"],
                    "native_split": raw["native_split"],
                }
            ),
            reference=Reference(actions=actions, extra={"scenario": scenario}),
        )
