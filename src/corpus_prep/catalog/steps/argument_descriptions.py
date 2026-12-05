import re

from corpus_prep.catalog.steps.base import CatalogStep
from corpus_prep.llm import LLMError, load_prompt


class ArgumentDescriptions(CatalogStep):
    """Has the model write a one-line description for each argument of a tool.

    One request per tool. The model sees each argument's type and a few of
    its values. A description that is empty, over ``max_words``, or holds
    a digit or one of those values is not used. The export then describes
    the argument by its type.

    Parameters
    ----------
    examples : int
        Values of an argument shown to the model.
    max_words : int
    """

    _tags = {"short_name": "argument_descriptions", "uses_model": True}

    def __init__(self, examples=3, max_words=20):
        self.examples = examples
        self.max_words = max_words
        super().__init__()

    def apply(self, tools, ctx):
        llm = ctx["llm"]

        def describe(tool):
            if not tool["arguments"]:
                return {}
            lines = []
            for arg, spec in tool["arguments"].items():
                values = list(dict.fromkeys(e["inputs"][arg] for e in tool["examples"] if arg in e["inputs"]))
                shown = ", ".join(f'"{v}"' for v in values[: self.examples]) or "none seen"
                lines.append(f"- {arg} ({spec['type'].replace('_', ' ')}), for example {shown}")
            prompt = load_prompt("describe_arguments.txt").format(
                name=tool["name"], description=tool["description"], arguments="\n".join(lines)
            )
            properties = {arg: {"type": "string"} for arg in tool["arguments"]}
            try:
                return llm.ask(prompt, {"type": "object", "properties": properties, "required": list(properties)})
            except LLMError:
                return {}

        for tool, answer in zip(tools, llm.map(describe, tools), strict=True):
            for arg, spec in tool["arguments"].items():
                text = " ".join(str(answer.get(arg, "")).split())
                values = {str(e["inputs"][arg]).lower() for e in tool["examples"] if arg in e["inputs"]}
                copied = spec["type"] != "enum" and (any(v in text.lower() for v in values) or re.search(r"\d", text))
                if 0 < len(text.split()) <= self.max_words and not copied:
                    spec["description"] = text
        return tools
