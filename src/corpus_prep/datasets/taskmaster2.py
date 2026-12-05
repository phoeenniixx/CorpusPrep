import json

from corpus_prep.datasets.base import BaseDataset
from corpus_prep.schema import Context, Conversation, Reference, RefSlot, Turn


class Taskmaster2Dataset(BaseDataset):
    """Taskmaster-2 flights, spoken-style flight booking.

    The slot labels on each message are stored as ``RefSlot`` entries. The
    turn text carries no annotation.
    """

    _tags = {
        "short_name": "taskmaster2",
        "modality": "speech",
        "use_case_field": "instruction_id",
    }

    roles = {"ASSISTANT": "agent", "USER": "user"}

    def _read_raw(self):
        with open(self.path, encoding="utf-8") as f:
            yield from json.load(f)

    def _to_conversation(self, raw):
        turns, slots = [], []
        for i, utt in enumerate(raw["utterances"]):
            speaker = utt["speaker"]
            turns.append(Turn(role=self.roles.get(speaker), speaker=speaker, text=utt["text"]))
            for seg in utt.get("segments", []):
                for ann in seg["annotations"]:
                    slots.append(
                        RefSlot(
                            turn_idx=i,
                            name=ann["name"],
                            value=seg["text"],
                            span=(seg["start_index"], seg["end_index"]),
                        )
                    )
        return Conversation(
            id=f"taskmaster2:{raw['conversation_id']}",
            corpus="taskmaster2",
            modality=self.get_tag("modality"),
            turns=turns,
            context=Context(metadata={"instruction_id": raw["instruction_id"]}),
            reference=Reference(slots=slots),
        )
