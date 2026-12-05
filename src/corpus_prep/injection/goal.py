"""Goal detection: finds each conversation's goal and where the agent loads its workflow."""

from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.schema import Conversation, ToolCall

_SPEAKER = {"agent": "AGENT", "user": "CUSTOMER", "tool": "SYSTEM"}


def load_workflows(convs: list[Conversation], prompt: dict, llm) -> list[dict]:
    """Put a ``load_workflow`` call into each conversation whose goal is known.

    One model call per conversation picks the goal from the corpus's goal
    list, or "none", and the customer turn that makes it clear. The call
    goes first on the next agent turn, with the workflow as its result.

    The goal is also saved in ``context.metadata["goal"]``, "unknown" if
    none fits. Returns one record per conversation that got no call, with
    the reason.
    """
    workflows = {goal["name"]: goal["workflow"] for goal in prompt["goals"]}
    listing = "\n".join(
        f"- {g['name']}: {g.get('description') or f'the customer wants to {g['verb']} {g['object']}'}"
        for g in prompt["goals"]
    )

    def detect(conv):
        conv.context.metadata["goal"] = "unknown"
        customer = [i for i, t in enumerate(conv.turns) if t.role == "user"]
        if not workflows or not customer:
            return "no goal list" if not workflows else "no customer turn"
        number = {i: str(n) for n, i in enumerate(customer, 1)}
        transcript = "\n".join(
            f"{_SPEAKER.get(t.role, t.speaker.upper())}{' ' + number[i] if i in number else ''}: {t.text}"
            for i, t in enumerate(conv.turns)
        )
        schema = {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "enum": [*workflows, "none"]},
                "turn": {"type": "string", "enum": list(number.values())},
            },
            "required": ["goal", "turn"],
        }
        try:
            prompt = load_prompt("detect_goal.txt").format(transcript=transcript, goals=listing)
            answer = llm.choose(prompt, schema, ("goal", "turn"))
        except LLMError as exc:
            return f"model request failed: {exc}"
        if answer["goal"] == "none":
            return "no goal fits"
        conv.context.metadata["goal"] = answer["goal"]
        clear_at = customer[int(answer["turn"]) - 1]
        after = next((i for i in range(clear_at + 1, len(conv.turns)) if conv.turns[i].role == "agent"), None)
        if after is None:
            return "no agent turn after the goal became clear"
        call = ToolCall("load_workflow", {"goal": answer["goal"]}, {"workflow": workflows[answer["goal"]]})
        conv.turns[after].tool_calls.insert(0, call)
        return None

    todo = sorted(convs, key=lambda c: c.id)
    return [
        {"stage": "goal_detection", "conv": conv.id, "reason": reason}
        for conv, reason in zip(todo, llm.map(detect, todo), strict=True)
        if reason
    ]
