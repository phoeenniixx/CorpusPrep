from corpus_prep.embeddings import unit
from corpus_prep.prompt.steps.base import PromptStep


class MergeGoals(PromptStep):
    """Merges goals that call the same tools and mean about the same.

    Goals go from most to least supported. A goal joins an earlier one when
    both call the same set of tools and their "verb object" names are
    ``similarity`` alike by embedding. The earlier goal keeps its name,
    takes the other's conversations and policies, and gets its steps
    derived again. A goal that calls no tool is never merged.

    Parameters
    ----------
    similarity : float
        Lowest embedding cosine between the two goal names.
    """

    _tags = {"short_name": "merge_goals"}

    def __init__(self, similarity=0.6):
        self.similarity = similarity
        super().__init__()

    def apply(self, state, ctx):
        goals = state["goals"]
        if len(goals) < 2:
            return
        X = unit(ctx["embedder"].embed([f"{g['verb']} {g['object']}" for g in goals]))

        # read once, since a merge changes the leader's steps
        calls = [{s["what"] for s in g["steps"] if s["do"] == "call"} for g in goals]
        leaders = []
        for k, goal in enumerate(goals):
            match = next(
                (j for j in leaders if calls[k] and calls[j] == calls[k] and X[k] @ X[j] >= self.similarity),
                None,
            )
            if match is None:
                leaders.append(k)
                continue
            into = goals[match]
            into["support"] = sorted({*into["support"], *goal["support"]})
            into["steps"] = ctx["steps_of"](into["support"])
            texts = {p["text"] for p in into["policies"]}
            into["policies"] += [p for p in goal["policies"] if p["text"] not in texts]
            into.setdefault("merged", []).append(goal["name"])
        state["goals"] = sorted((goals[k] for k in leaders), key=lambda g: (-len(g["support"]), g["name"]))
