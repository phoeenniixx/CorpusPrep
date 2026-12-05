"""Base class for prompt runtimes."""

from skbase.base import BaseObject

from corpus_prep.schema import Conversation


class PromptRuntime(BaseObject):
    """Turns a conversation, its prompt and its tool catalog into model input.

    Subclass it to add another prompt format, and pick it with
    ``export.runtime`` in the config.
    """

    _tags = {"object_type": "runtime", "short_name": None}

    def render(self, conv: Conversation, prompt: dict, catalog: dict) -> dict:
        """Return one training example for ``conv``."""
        raise NotImplementedError
