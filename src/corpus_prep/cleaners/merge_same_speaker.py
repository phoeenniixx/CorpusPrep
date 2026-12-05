from corpus_prep.cleaners.base import Cleaner
from corpus_prep.schema import Turn


class MergeSameSpeaker(Cleaner):
    """Merges back-to-back turns from the same speaker into one turn.

    Each message a speaker sent on its own is a separate thought, so the
    boundary between two messages is kept as a sentence boundary. A message
    that ends without punctuation gets ``boundary`` added before the next one
    is joined. "Joseph Banter" followed by "Order ID: 9596115130" becomes
    "Joseph Banter. Order ID: 9596115130".

    Parameters
    ----------
    boundary : str
        Punctuation added to a message that ends without any. An empty string
        joins messages with a space only.
    """

    _tags = {"short_name": "merge_same_speaker"}

    def __init__(self, boundary="."):
        self.boundary = boundary
        super().__init__()

    def apply(self, conv, ctx=None):
        merged: list[Turn] = []
        for turn in conv.turns:
            prev = merged[-1] if merged else None
            if (
                prev is not None
                and prev.speaker == turn.speaker
                and prev.role == turn.role
                and not prev.tool_calls
                and not turn.tool_calls
            ):
                head = prev.text.rstrip()
                if head and head[-1].isalnum():
                    head += self.boundary
                prev.text = f"{head} {turn.text.lstrip()}".strip()
                prev.entities = prev.entities + turn.entities
                prev.meta["src"] = prev.meta.get("src", []) + turn.meta.get("src", [])
            else:
                merged.append(turn)
        conv.turns = merged
        return conv
