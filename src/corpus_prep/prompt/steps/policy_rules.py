import re

from corpus_prep.embeddings import unit
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.prompt.steps.base import PromptStep

_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["company_rule", "about_this_customer", "other"]},
        "rule": {"type": "string"},
    },
    "required": ["kind", "rule"],
}


class PolicyRules(PromptStep):
    """Turns each policy quote into a rule about customers in general, or drops it.

    One request per policy. The model says whether the agent's sentence
    states a company rule and, if so, writes the rule in the third person.
    The rule replaces the quote when it has no "I", "we" or "you", has the
    same numbers and is ``min_similarity`` alike by embedding. The quote
    stays under ``quote``. A sentence that is no rule, or whose rule fails
    a check, is dropped and logged. A failed request keeps the quote.

    Parameters
    ----------
    min_similarity : float
        Lowest embedding cosine between the quote and the rule.
    """

    _tags = {"short_name": "policy_rules", "uses_model": True}

    def __init__(self, min_similarity=0.7):
        self.min_similarity = min_similarity
        super().__init__()

    def apply(self, state, ctx):
        llm = ctx["llm"]
        lists = [state["base_policies"], *[g["policies"] for g in state["goals"]]]
        policies = [p for policies in lists for p in policies]

        def restate(policy):
            try:
                return llm.ask(load_prompt("restate_policy.txt").format(quote=policy["text"]), _SCHEMA)
            except LLMError:
                return None

        answers = llm.map(restate, policies)
        rules = [" ".join(a["rule"].split()) if a else "" for a in answers]
        X = unit(ctx["embedder"].embed([p["text"] for p in policies] + [r or "none" for r in rules])) if policies else []
        gone = {}
        for k, (policy, answer, rule) in enumerate(zip(policies, answers, rules, strict=True)):
            if answer is None:
                continue
            reason = (
                "not a company rule" if answer["kind"] != "company_rule"
                else "the rule is empty" if not rule
                else "the rule speaks as the agent" if re.search(r"\b(?:i|we|you|your)\b", rule, re.IGNORECASE)
                else "the rule changed a number" if _numbers(rule) != _numbers(policy["text"])
                else "the rule strayed from the quote" if X[k] @ X[len(policies) + k] < self.min_similarity
                else None
            )
            if reason:
                gone[id(policy)] = reason
                state["dropped_policies"].append({"policy": policy["text"], "reason": reason})
            else:
                policy["quote"], policy["text"] = policy["text"], rule
        for policies in lists:
            policies[:] = [p for p in policies if id(p) not in gone]


def _numbers(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))
