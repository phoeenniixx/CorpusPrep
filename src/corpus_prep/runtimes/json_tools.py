import json

from corpus_prep.runtimes.base import PromptRuntime


class JsonTools(PromptRuntime):
    """Renders a conversation as OpenAI-style chat messages with JSON tool schemas.

    - The base prompt is the system message.
    - Each tool call is an assistant message of its own, followed by a
      ``tool`` message with the result. ``load_workflow`` is a tool like the
      others, so a loaded workflow arrives as a ``tool`` message.
    - The agent's words follow as an assistant message with ``content``.
    - A ``context`` turn becomes a ``user`` message that starts with its
      speaker label.

    An assistant message carries ``meta.inferred`` when its call was inferred
    and ``meta.loss: false`` when it is context only and not trained on.
    """

    _tags = {"short_name": "json_tools"}

    def render(self, conv, prompt, catalog):
        messages = [{"role": "system", "content": prompt["base_prompt"]}]
        calls = 0
        for turn in conv.turns:
            if turn.role == "user":
                messages.append({"role": "user", "content": turn.text})
                continue
            if turn.role != "agent":
                messages.append({"role": "user", "content": f"{turn.speaker}: {turn.text}"})
                continue
            for call in turn.tool_calls:
                calls += 1
                function = {"name": call.name, "arguments": json.dumps(call.args, ensure_ascii=False)}
                messages.append(
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": f"call_{calls}", "type": "function", "function": function}],
                        "meta": {"inferred": call.inferred},
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call_{calls}",
                        "content": json.dumps(call.result, ensure_ascii=False),
                        "meta": {"inferred": call.inferred},
                    }
                )
            message = {"role": "assistant", "content": turn.text}
            if turn.meta.get("loss") is False:
                message["meta"] = {"loss": False}
            messages.append(message)
        return {
            "meta": {
                "corpus": conv.corpus,
                "id": conv.id,
                "split": conv.context.metadata.get("split"),
                "goal": conv.context.metadata.get("goal", "unknown"),
            },
            "tools": self.tools(prompt, catalog),
            "messages": messages,
        }

    def tools(self, prompt: dict, catalog: dict) -> list[dict]:
        """Return the JSON schemas of ``load_workflow`` and the catalog's tools."""

        def schema(name, description, arguments):
            properties = {}
            for arg, spec in arguments.items():
                fallback = f"{arg.replace('_', ' ')}, a value of type {spec['type'].replace('_', ' ')}"
                properties[arg] = {"type": "string", "description": spec.get("description") or fallback}
                if spec.get("values"):
                    properties[arg]["enum"] = spec["values"]
            parameters = {
                "type": "object",
                "properties": properties,
                "required": [a for a, spec in arguments.items() if spec.get("required")],
            }
            return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}

        goals = [g["name"] for g in prompt["goals"]]
        out = []
        if goals:
            arguments = {"goal": {"type": "goal", "values": goals, "required": True}}
            out.append(schema("load_workflow", "Load the steps and rules for the customer's goal.", arguments))
        return out + [schema(t["name"], t.get("description", ""), t["arguments"]) for t in catalog["tools"]]
