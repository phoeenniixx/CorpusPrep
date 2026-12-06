from corpus_prep.catalog.steps.base import CatalogStep


class MergeOverlap(CatalogStep):
    """Folds a tool into a much larger one that has nearly all of its fields.

    A tool's fields are its arguments and its result fields, without
    ``success``. Tools go from most to least supported. A tool joins the
    first kept tool for which both hold.

    - ``min_overlap`` of its fields are fields of the kept tool.
    - It is in at most ``max_size`` times as many conversations.

    A tool with fewer than ``min_fields`` fields stays, since one shared
    email argument says little.

    Parameters
    ----------
    min_overlap : float
    max_size : float
    min_fields : int
    """

    _tags = {"short_name": "merge_overlap"}

    def __init__(self, min_overlap=0.9, max_size=0.5, min_fields=3):
        self.min_overlap = min_overlap
        self.max_size = max_size
        self.min_fields = min_fields
        super().__init__()

    def apply(self, tools, ctx):
        def fields(tool):
            return set(tool["arguments"]) | {f"-> {f}" for f in tool["result"] if f != "success"}

        kept = []  # (tool, the tools that join it)
        for tool in sorted(tools, key=lambda t: -len(t["support"])):
            own = fields(tool)
            lead = next(
                (
                    joining
                    for other, joining in kept
                    if len(own) >= self.min_fields
                    and len(own & fields(other)) >= self.min_overlap * len(own)
                    and len(tool["support"]) <= self.max_size * len(other["support"])
                ),
                None,
            )
            if lead is None:
                kept.append((tool, []))
            else:
                lead.append(tool)
        merged = {id(tool): ctx["join"](tool, joining, "overlap") for tool, joining in kept if joining}
        gone = {id(t) for _, joining in kept for t in joining}
        return [merged.get(id(t), t) for t in tools if id(t) not in gone]
