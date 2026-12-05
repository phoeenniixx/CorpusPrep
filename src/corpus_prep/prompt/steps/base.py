"""Base class for prompt steps."""

from skbase.base import BaseObject


class PromptStep(BaseObject):
    """Changes the goals and policies of one corpus before the prompt text is written.

    The steps named in ``prompt.steps`` run in order. ``state`` is a dict
    that a step changes in place.

    - ``goals``: the goals, best supported first, each with ``name``,
      ``verb``, ``object``, ``support``, ``steps`` and ``policies``.
    - ``base_policies``: the policies for every goal. A policy is a dict
      with ``text`` and ``support``.
    - ``dropped_policies``: a log of ``{"policy": text, "reason": why}``.

    ``ctx`` is a dict with ``llm``, ``embedder``, ``cfg`` (the prompt
    config), ``convs`` (the conversations by id) and ``steps_of(ids)``,
    which derives the steps of a goal from its conversation ids.
    """

    _tags = {"object_type": "prompt_step", "short_name": None, "uses_model": False}

    def apply(self, state: dict, ctx: dict) -> None:
        raise NotImplementedError
