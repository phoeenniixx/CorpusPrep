"""Base class for sanitizers."""

from skbase.base import BaseObject

from corpus_prep.schema import Conversation, Drop


class Sanitizer(BaseObject):
    """Checks or rewrites agent turns after injection.

    The ``scope`` tag picks the entry point. A ``turn`` or ``conversation``
    sanitizer gets one conversation through ``apply``. A ``dataset``
    sanitizer gets all of them through ``apply_all``.

    ``ctx`` is a dict with ``llm``, ``embedder``, and ``catalogs`` and
    ``prompts`` (the catalog and prompt of each corpus, by name).
    """

    _tags = {"object_type": "sanitizer", "short_name": None, "uses_model": False, "scope": "conversation"}

    def apply(self, conv: Conversation, ctx=None) -> Conversation | Drop:
        """Return the changed conversation, or a ``Drop`` with the reason."""
        raise NotImplementedError

    def apply_all(self, convs: list[Conversation], ctx=None) -> list[Conversation]:
        """Return the changed conversations. Only ``dataset`` sanitizers have it."""
        raise NotImplementedError
