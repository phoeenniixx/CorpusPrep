"""Entity extraction: tags the values in each turn with a semantic type."""

from corpus_prep import registry
from corpus_prep.schema import Conversation, Entity
from corpus_prep.semantic_types import _ner
from corpus_prep.semantic_types.base import SemanticType


def default_types() -> list[SemanticType]:
    """Return one instance of every registered semantic type."""
    return [cls() for _, cls in sorted(registry.all_of("semantic_type").items())]


def extract(text: str, types: list[SemanticType], question: str | None = None) -> list[Entity]:
    """Return the entities in ``text``, in the order they appear.

    Where two types match overlapping text, the type with the lower
    ``priority`` tag wins, and the longer match wins between equal priorities.

    ``question`` is the agent turn that ``text`` replies to, if any. Types
    use it to find values that only the question identifies.
    """
    candidates = []
    for t in types:
        priority = t.get_tag("priority")
        spans = t.find(text)
        if question:
            spans = spans + t.find_in_reply(text, question)
        for start, end in set(spans):
            candidates.append((priority, start - end, start, end, t))
    candidates.sort(key=lambda c: c[:4])

    taken: list[tuple[int, int, SemanticType]] = []
    for _, _, start, end, t in candidates:
        if all(end <= s or start >= e for s, e, _ in taken):
            taken.append((start, end, t))

    entities = []
    for start, end, t in sorted(taken, key=lambda x: x[0]):
        raw = text[start:end]
        entities.append(Entity(t.get_tag("short_name"), raw, t.normalize(raw)))
    return entities


def tag_all(convs: list[Conversation], types: list[SemanticType]) -> list[Conversation]:
    """Tag every conversation. Faster than calling ``tag`` on each one,
    because the named entity model sees all the turns in batches first."""
    _ner.preload(turn.text for conv in convs for turn in conv.turns)
    return [tag(conv, types) for conv in convs]


def tag(conv: Conversation, types: list[SemanticType]) -> Conversation:
    """Set ``turn.entities`` on every turn of ``conv``."""
    prev = None
    for turn in conv.turns:
        replies = turn.role == "user" and prev is not None and prev.role == "agent"
        turn.entities = extract(turn.text, types, question=prev.text if replies else None)
        prev = turn
    return conv
