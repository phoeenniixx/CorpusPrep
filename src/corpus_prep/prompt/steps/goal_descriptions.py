import re

from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.prompt.steps.base import PromptStep


class GoalDescriptions(PromptStep):
    """Has the model write the one-line description of each goal.

    One request per goal. The model sees how a few customers with that goal
    opened. The sentence is used if it starts with "The customer", has no
    digit and is at most ``max_words`` long. Otherwise the base prompt
    describes the goal by its verb and object.

    Parameters
    ----------
    examples : int
        Conversations of the goal whose opening the model sees.
    max_words : int
    """

    _tags = {"short_name": "goal_descriptions", "uses_model": True}

    def __init__(self, examples=3, max_words=25):
        self.examples = examples
        self.max_words = max_words
        super().__init__()

    def apply(self, state, ctx):
        llm, convs = ctx["llm"], ctx["convs"]
        schema = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}

        def describe(goal):
            openings = [
                " ".join(t.text for t in convs[cid].turns if t.role == "user")[:300]
                for cid in goal["support"][: self.examples]
            ]
            prompt = load_prompt("describe_goal.txt").format(
                goal=f"{goal['verb']} {goal['object']}", openings="\n".join(f"- {o}" for o in openings)
            )
            try:
                return " ".join(llm.ask(prompt, schema)["description"].split())
            except LLMError:
                return ""

        for goal, text in zip(state["goals"], llm.map(describe, state["goals"]), strict=True):
            fits = 0 < len(text.split()) <= self.max_words and not re.search(r"\d", text)
            if fits and text.lower().startswith("the customer"):
                goal["description"] = text
