"""Base class for pre-cleaners."""

from skbase.base import BaseObject

from corpus_prep.schema import Conversation, Drop


class Cleaner(BaseObject):
    """Fixes the structure of one conversation at load time.

    A cleaner knows nothing about any corpus and never reads
    ``conv.reference``. Each turn carries ``meta["src"]``, the positions of the
    raw turns it came from. A cleaner that merges or drops turns must keep
    that list correct, because the dataset uses it to move reference
    annotations to the new positions.
    """

    _tags = {"object_type": "cleaner", "short_name": None}

    def apply(self, conv: Conversation, ctx=None) -> Conversation | Drop:
        """Return the changed conversation, or a ``Drop`` with the reason."""
        raise NotImplementedError
