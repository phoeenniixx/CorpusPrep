"""Base class for catalog steps."""

from skbase.base import BaseObject


class CatalogStep(BaseObject):
    """Changes the tool list of one corpus after the tools are named.

    The steps named in ``catalog.steps`` run in order. ``ctx`` is a dict with

    - ``llm`` and ``cfg`` (the catalog config),
    - ``convs``: the reconstruction conversations by id,
    - ``join(tool, others, by)``: rebuilds ``tool`` from its own calls plus
      those of ``others`` and logs the merges,
    - ``dropped``: the log a step adds to when it removes a tool.
    """

    _tags = {"object_type": "catalog_step", "short_name": None, "uses_model": False}

    def apply(self, tools: list[dict], ctx: dict) -> list[dict]:
        """Return the tool list after this step."""
        raise NotImplementedError
