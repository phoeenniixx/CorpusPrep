"""The data classes every stage passes along."""

import json
from dataclasses import asdict, dataclass, field

ROLES = ("user", "agent", "tool", "context")


@dataclass
class Entity:
    """One value found in a turn."""

    type: str
    raw: str
    normalized: str


@dataclass
class ToolCall:
    name: str
    args: dict
    result: dict | None = None
    inferred: bool = True


@dataclass
class Turn:
    role: str
    speaker: str
    text: str
    #: the tool calls made right before this turn's text, in order
    tool_calls: list[ToolCall] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class RefAction:
    """A system action the human agent took, placed before turn ``turn_idx``."""

    turn_idx: int
    name: str
    values: list[str]


@dataclass
class RefSlot:
    """A labelled span. ``span`` is relative to the raw message, before any merge."""

    turn_idx: int
    name: str
    value: str
    span: tuple[int, int]


@dataclass
class Reference:
    """Scoring annotations. No reconstruction or injection step reads them."""

    actions: list[RefAction] = field(default_factory=list)
    slots: list[RefSlot] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


@dataclass
class Context:
    """Per-conversation metadata. ``extras`` holds unmapped raw fields."""

    metadata: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


@dataclass
class Conversation:
    id: str
    corpus: str
    modality: str
    turns: list[Turn]
    context: Context = field(default_factory=Context)
    reference: Reference = field(default_factory=Reference)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        turns = [
            Turn(
                **{
                    **t,
                    "tool_calls": [ToolCall(**call) for call in t["tool_calls"]],
                    "entities": [Entity(**e) for e in t["entities"]],
                }
            )
            for t in d["turns"]
        ]
        ref = d["reference"]
        reference = Reference(
            actions=[RefAction(**a) for a in ref["actions"]],
            slots=[RefSlot(**{**s, "span": tuple(s["span"])}) for s in ref["slots"]],
            extra=ref["extra"],
        )
        return cls(
            id=d["id"],
            corpus=d["corpus"],
            modality=d["modality"],
            turns=turns,
            context=Context(**d["context"]),
            reference=reference,
        )


def write_jsonl(path: str, convs: list[Conversation]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for conv in convs:
            f.write(json.dumps(conv.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[Conversation]:
    with open(path, encoding="utf-8") as f:
        return [Conversation.from_dict(json.loads(line)) for line in f]


@dataclass
class Drop:
    """Returned by a cleaner or sanitizer that drops a conversation."""

    reason: str
