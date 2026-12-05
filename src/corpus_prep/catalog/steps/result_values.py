import re

from corpus_prep.catalog.steps.base import CatalogStep


class ResultValues(CatalogStep):
    """Keeps a value of an ``enum`` result field only if agents say it mostly after that tool.

    The values of such a field are words agents said after a call. Words
    like "okay" are said everywhere, and words like "booked" mostly after
    one tool. For each value the step takes the share of the tool's call
    turns that hold it and the share of the other agent turns that do. The
    value stays when the first is at least ``min_lift`` times the second.
    A field with no value left is removed.

    Parameters
    ----------
    min_lift : float
    """

    _tags = {"short_name": "result_values"}

    def __init__(self, min_lift=5.0):
        self.min_lift = min_lift
        super().__init__()

    def apply(self, tools, ctx):
        said = {
            (conv.id, i): " " + " ".join(re.findall(r"[a-z0-9]+", turn.text.lower())) + " "
            for conv in ctx["convs"].values()
            for i, turn in enumerate(conv.turns)
            if turn.role == "agent"
        }
        for tool in tools:
            calls = {(e["conv"], e["turn"]) for e in tool["examples"]}
            others = len(said) - len(calls)
            for field, spec in list(tool["result"].items()):
                if spec["type"] != "enum":
                    continue
                for value in list(spec["values"]):
                    after = sum(f" {value} " in said[at] for at in calls) / len(calls)
                    elsewhere = sum(f" {value} " in text for at, text in said.items() if at not in calls) / max(others, 1)
                    if after < self.min_lift * elsewhere:
                        spec["values"].remove(value)
                        tool.setdefault("removed_result_values", {}).setdefault(field, []).append(value)
                if not spec["values"]:
                    del tool["result"][field]
                    tool["unfilled_fields"].append(field)
        return tools
