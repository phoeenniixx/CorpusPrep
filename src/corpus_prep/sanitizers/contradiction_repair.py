import re
from difflib import SequenceMatcher
from functools import cache

from corpus_prep import entities
from corpus_prep.embeddings import unit
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.sanitizers.base import Sanitizer
from corpus_prep.schema import Drop

_TEXT = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
_YES_NO = {"type": "object", "properties": {"disagrees": {"type": "boolean"}}, "required": ["disagrees"]}


@cache
def _types() -> dict:
    return {t.get_tag("short_name"): t for t in entities.default_types()}


def _numbers(text: str) -> set:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


class ContradictionRepair(Sanitizer):
    """Makes an agent turn agree with its tool results and its goal's policies.

    **Tool results.** A turn contradicts a result field of its call when it
    states values of the field's type and none equals the field's value,
    like "$50" against ``amount: 54``. With one such value in the turn, the
    result's value is swapped in. Otherwise the turn gets one model rewrite.

    **Policies.** Needs ``prompts`` and ``embedder`` in ``ctx``. A sentence
    is checked against a policy when both have numbers, they share none and
    their embeddings are ``policy_similarity`` alike. The model says whether
    they disagree, and a turn that does gets one model rewrite.

    **Drift guard.** A rewrite is kept only when the turn then agrees and
    is still close to the human's words: at least ``min_similarity`` by
    ``difflib`` ratio for the wording, and at least
    ``min_embedding_similarity`` by embedding cosine for the meaning, when
    ``ctx`` has an embedder. Otherwise the conversation is dropped.

    Parameters
    ----------
    types : list of str
        Semantic types that are compared with tool results.
    min_similarity, min_embedding_similarity : float
    policy_similarity : float
    """

    _tags = {"short_name": "contradiction_repair", "uses_model": True, "scope": "conversation"}

    def __init__(
        self,
        types=("money", "date", "time", "id", "phone", "email"),
        min_similarity=0.6,
        min_embedding_similarity=0.8,
        policy_similarity=0.75,
    ):
        self.types = types
        self.min_similarity = min_similarity
        self.min_embedding_similarity = min_embedding_similarity
        self.policy_similarity = policy_similarity
        super().__init__()

    def apply(self, conv, ctx=None):
        tools = {t["name"]: t for t in ctx["catalogs"][conv.corpus]["tools"]}
        policies = self._policies(conv, ctx)
        for i, turn in enumerate(conv.turns):
            if turn.role != "agent":
                continue
            fields = [
                (name, tools[call.name]["result"][name]["type"], str(value))
                for call in turn.tool_calls
                if call.name in tools
                for name, value in (call.result or {}).items()
                if value is not None and tools[call.name]["result"][name]["type"] in self.types
            ]
            for name, type_, value in self._conflicts(turn, fields):
                same = [e for e in turn.entities if e.type == type_]
                if len(same) == 1:
                    turn.text = turn.text.replace(same[0].raw, value, 1)
                    turn.entities = entities.extract(turn.text, list(_types().values()))
                    turn.meta.setdefault("repaired", []).append(name)
            left = self._conflicts(turn, fields)
            if left:
                facts = "\n".join(f"- {name}: {value}" for name, _, value in left)
                failed = self._rewrite(turn, facts, ctx, lambda: not self._conflicts(turn, fields))
                if failed:
                    return Drop(f"turn {i} states another {left[0][1]} than the result field {left[0][0]}, and {failed}")
                turn.meta.setdefault("repaired", []).extend(name for name, _, _ in left)

            for policy in self._broken_policies(turn, policies, ctx):
                failed = self._rewrite(turn, f"- company rule: {policy}", ctx, lambda p=policy: _numbers(p) <= _numbers(turn.text))
                if failed:
                    return Drop(f"turn {i} disagrees with the policy {policy!r}, and {failed}")
                turn.meta.setdefault("repaired", []).append("policy")
        return conv

    def _conflicts(self, turn, fields) -> list[tuple]:
        """Return the ``(field, type, value)`` the turn states another value for."""
        out = []
        for name, type_, value in fields:
            same = [e for e in turn.entities if e.type == type_]
            try:
                agrees = any(_types()[type_].equal(e.raw, value) for e in same)
            except Exception:  # the result value does not parse as its type, so nothing to compare
                continue
            if same and not agrees:
                out.append((name, type_, value))
        return out

    def _policies(self, conv, ctx) -> list[str]:
        """Return the policies with a number in them that hold for the conversation's goal."""
        prompt = ctx.get("prompts", {}).get(conv.corpus)
        if not prompt or not ctx.get("embedder"):
            return []
        goal = conv.context.metadata.get("goal")
        found = list(prompt["base_policies"])
        found += [p for g in prompt["goals"] if g["name"] == goal for p in g["policies"]]
        return [p["text"] for p in found if _numbers(p["text"])]

    def _broken_policies(self, turn, policies, ctx) -> list[str]:
        """Return the policies a sentence of the turn disagrees with, as the model judges it."""
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", turn.text) if _numbers(s)]
        pairs = [(s, p) for s in sentences for p in policies if not _numbers(s) & _numbers(p)]
        if not pairs:
            return []
        X = unit(ctx["embedder"].embed([s for s, _ in pairs] + [p for _, p in pairs]))
        broken = []
        for k, (sentence, policy) in enumerate(pairs):
            if X[k] @ X[len(pairs) + k] < self.policy_similarity or policy in broken:
                continue
            prompt = load_prompt("check_contradiction.txt").format(policy=policy, sentence=sentence)
            try:
                if ctx["llm"].ask(prompt, _YES_NO)["disagrees"]:
                    broken.append(policy)
            except LLMError:
                pass  # no answer, so the turn passes
        return broken

    def _rewrite(self, turn, facts: str, ctx, agrees) -> str | None:
        """Rewrite the turn to state ``facts``. Returns why the rewrite was not kept, if it was not."""
        try:
            new = ctx["llm"].ask(load_prompt("rewrite_turn.txt").format(text=turn.text, facts=facts), _TEXT)["text"]
        except LLMError as exc:
            return f"the rewrite request failed: {exc}"
        old_text, old_entities = turn.text, turn.entities
        turn.text, turn.entities = new, entities.extract(new, list(_types().values()))
        if not new.strip() or not agrees():
            failed = "the rewrite did not fix it"
        elif SequenceMatcher(None, old_text.lower(), new.lower()).ratio() < self.min_similarity:
            failed = "the rewrite drifted in wording"
        elif ctx.get("embedder") and self._cosine(ctx, old_text, new) < self.min_embedding_similarity:
            failed = "the rewrite drifted in meaning"
        else:
            return None
        turn.text, turn.entities = old_text, old_entities
        return failed

    def _cosine(self, ctx, a: str, b: str) -> float:
        X = unit(ctx["embedder"].embed([a, b]))
        return X[0] @ X[1]
