from collections import Counter

from corpus_prep.catalog.steps.base import CatalogStep
from corpus_prep.llm import LLMError, load_prompt

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}


class PickBack(CatalogStep):
    """Keeps a tool only if the model can pick it back from the finished catalog.

    The model sees some turns of each tool and picks a tool for each. A tool
    mostly taken for another one joins it. One that is placed nowhere is
    dropped, unless it is in ``keep_share`` of the conversations. Then it
    stays with ``picked_back`` set to false.

    Parameters
    ----------
    examples : int
        Turns per tool the model picks a tool for.
    min_share : float
        Share of those picks that must agree on one tool.
    keep_share : float
        A tool in this share of the conversations is never dropped.
    """

    _tags = {"short_name": "pick_back", "uses_model": True}

    def __init__(self, examples=6, min_share=0.5, keep_share=0.1):
        self.examples = examples
        self.min_share = min_share
        self.keep_share = keep_share
        super().__init__()

    def apply(self, tools, ctx):
        if len(tools) < 2:
            return tools
        llm, convs = ctx["llm"], ctx["convs"]
        listing = "\n".join(f"- {t['name']}({', '.join(t['arguments'])}): {t['description']}" for t in tools)
        schema = {
            "type": "object",
            "properties": {"tool": {"type": "string", "enum": [*[t["name"] for t in tools], "none"]}},
            "required": ["tool"],
        }

        def pick(tool):
            picks = Counter()
            for e in tool["examples"][: self.examples]:
                conv = convs[e["conv"]]
                history = "\n".join(
                    f"{_SPEAKER.get(t.role, t.speaker.upper())}: {t.text}"
                    for t in conv.turns[max(0, e["turn"] - ctx["cfg"].context_turns) : e["turn"]]
                ) or "(the conversation starts here)"
                prompt = load_prompt("choose_tool.txt").format(
                    history=history, turn=conv.turns[e["turn"]].text, tools=listing
                )
                try:
                    picks[llm.choose(prompt, schema, ("tool",))["tool"]] += 1
                except LLMError:
                    picks[tool["name"]] += 1  # a failed request counts for the tool
            [(name, n)] = picks.most_common(1)
            return name if n / sum(picks.values()) >= self.min_share else "none"

        picked = dict(zip([t["name"] for t in tools], llm.map(pick, tools), strict=True))
        own = {name for name, pick_ in picked.items() if pick_ == name}
        kept = []
        for tool in tools:
            if tool["name"] in own:
                kept.append(tool)
            elif picked[tool["name"]] in own:
                continue  # joins the tool it was taken for
            elif len(tool["support"]) >= self.keep_share * len(convs):
                tool["picked_back"] = False
                kept.append(tool)
            else:
                ctx["dropped"].append(
                    {
                        "operation": tool["operation"],
                        "object": tool["object"],
                        "support": len(tool["support"]),
                        "reason": "not picked back",
                    }
                )
        out = []
        for tool in kept:
            joining = [t for t in tools if t["name"] not in own and picked[t["name"]] == tool["name"]]
            # the best supported of them gives the name
            lead = max([tool, *joining], key=lambda t: len(t["support"]))
            rest = [t for t in (tool, *joining) if t is not lead]
            out.append(ctx["join"](lead, rest, "pick_back") if rest else lead)
        return out
