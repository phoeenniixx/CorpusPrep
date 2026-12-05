import re
from collections import Counter, defaultdict

from corpus_prep.embeddings import merge_similar
from corpus_prep.sanitizers.base import Sanitizer


class RepetitionCap(Sanitizer):
    """Caps how often one stock phrasing is trained on.

    Agent turns of a corpus are grouped when they match after entities
    become placeholders, so "Thanks, Joe" and "Thanks, Ann" are one group.
    With an embedder in ``ctx``, groups at least ``similarity`` alike by
    cosine are joined too.

    A group may hold ``max_share`` of the corpus's agent turns, and at
    least ``min_keep``. Turns over the cap get ``meta["loss"] = False``, so
    they stay as context and aren't trained on.

    Never capped:

    - a turn with a tool call
    - any turn of a conversation with a rare signature, which is its goal
      plus the tools whose calls failed

    Parameters
    ----------
    max_share : float
    min_keep : int
    similarity : float
        Embedding cosine at which two groups are one.
    rare_signature : int
        A signature seen in at most this many conversations of its corpus is rare.
    """

    _tags = {"short_name": "repetition_cap", "uses_model": False, "scope": "dataset"}

    def __init__(self, max_share=0.02, min_keep=5, similarity=0.9, rare_signature=2):
        self.max_share = max_share
        self.min_keep = min_keep
        self.similarity = similarity
        self.rare_signature = rare_signature
        super().__init__()

    def apply_all(self, convs, ctx=None):
        def signature(conv):
            failed = sorted({c.name for t in conv.turns for c in t.tool_calls if c.result and c.result.get("success") is False})
            return conv.corpus, conv.context.metadata.get("goal"), tuple(failed)

        def key(turn):
            text = turn.meta.get("written", turn.text)
            for e in turn.entities:
                text = text.replace(e.raw, f"<{e.type}>", 1)
            return " ".join(re.findall(r"[a-z0-9<>_]+", text.lower()))

        signatures = Counter(signature(c) for c in convs)
        total = Counter(c.corpus for c in convs for t in c.turns if t.role == "agent")
        wordings = defaultdict(Counter)
        for conv in convs:
            wordings[conv.corpus].update(key(t) for t in conv.turns if t.role == "agent")
        embedder = (ctx or {}).get("embedder")
        group = {
            corpus: merge_similar(counts, embedder, self.similarity) if embedder else {k: k for k in counts}
            for corpus, counts in wordings.items()
        }

        seen = Counter()
        for conv in sorted(convs, key=lambda c: c.id):
            cap = max(self.min_keep, int(self.max_share * total[conv.corpus]))
            rare = signatures[signature(conv)] <= self.rare_signature
            for turn in conv.turns:
                if turn.role != "agent":
                    continue
                wording = (conv.corpus, group[conv.corpus][key(turn)])
                seen[wording] += 1
                if seen[wording] > cap and not turn.tool_calls and not rare:
                    turn.meta["loss"] = False
        return convs
