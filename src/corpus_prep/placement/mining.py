"""Pattern mining: word sequences that mark turns with or without a tool call."""

import random
import re
from collections import Counter

from corpus_prep.config import MiningConfig
from corpus_prep.schema import Turn

_TOKEN = re.compile(r"<[A-Z_]+>|[a-z0-9']+")


def templatize(turn: Turn) -> list[str]:
    """Return the turn as lowercase words, with each entity replaced by its type.

    "I have a 5 pm flight for $337" becomes
    ``i have a <TIME> flight for <MONEY>``, so one pattern covers every time
    and every price.
    """
    text, parts, pos = turn.text, [], 0
    for entity in turn.entities:
        at = text.find(entity.raw, pos)
        if at < 0:
            continue
        parts += [text[pos:at].lower(), f" <{entity.type.upper()}> "]
        pos = at + len(entity.raw)
    parts.append(text[pos:].lower())
    return _TOKEN.findall("".join(parts))


def ngrams(tokens: list[str], lo: int, hi: int) -> set[str]:
    return {
        " ".join(tokens[i : i + n])
        for n in range(lo, hi + 1)
        for i in range(len(tokens) - n + 1)
    }


def mine(turns: list[tuple[list[str], float, str]], cfg: MiningConfig, seed: int) -> dict:
    """Find the word sequences that separate likely positive from likely negative turns.

    Parameters
    ----------
    turns : list of (tokens, label, conversation id)
        One entry per train agent turn. ``label`` is the combined label so
        far, between 0 and 1.
    cfg : MiningConfig
    seed : int

    Returns
    -------
    dict
        ``positive`` and ``negative``, each a list of
        ``{"pattern", "support", "precision"}`` with the widest support first.
        Support is the number of train conversations that have the pattern
        on its side.
    """
    items = []
    for tokens, label, conv_id in turns:
        side = "positive" if label >= cfg.likely_positive else None
        side = "negative" if label <= cfg.likely_negative else side
        if side:
            items.append((ngrams(tokens, cfg.ngram_min, cfg.ngram_max), side, conv_id))
    conv_ids = sorted({conv_id for _, _, conv_id in items})
    min_support = max(cfg.min_support, cfg.min_support_share * len(conv_ids))

    def select(weight: Counter) -> dict[str, dict[str, tuple[int, float]]]:
        """Return the patterns that pass on a weighted sample of conversations."""
        count = {"positive": Counter(), "negative": Counter()}
        convs = {"positive": {}, "negative": {}}
        for grams, side, conv_id in items:
            if not weight[conv_id]:
                continue
            for gram in grams:
                count[side][gram] += weight[conv_id]
                convs[side].setdefault(gram, set()).add(conv_id)
        chosen = {"positive": {}, "negative": {}}
        for side, other in (("positive", "negative"), ("negative", "positive")):
            for gram, n in count[side].items():
                precision = n / (n + count[other][gram])
                support = len(convs[side][gram])
                if precision >= cfg.min_precision and support >= min_support:
                    chosen[side][gram] = (support, precision)
        return chosen

    full = select(Counter(conv_ids))
    rng = random.Random(f"{seed}:mining")
    times_chosen = {"positive": Counter(), "negative": Counter()}
    for _ in range(cfg.resamples):
        resample = select(Counter(rng.choices(conv_ids, k=len(conv_ids))))
        for side in times_chosen:
            times_chosen[side].update(resample[side].keys())

    result = {}
    for side in ("positive", "negative"):
        stable = [
            (gram, support, precision)
            for gram, (support, precision) in full[side].items()
            if times_chosen[side][gram] >= cfg.min_stability * cfg.resamples
        ]
        # widest support first, then the shorter and the alphabetically first
        stable.sort(key=lambda p: (-p[1], len(p[0]), p[0]))
        kept: list[tuple[str, int, float]] = []
        for gram, support, precision in stable:
            # a kept pattern inside this one already matches every turn this one matches
            if any(f" {k} " in f" {gram} " for k, _, _ in kept):
                continue
            kept.append((gram, support, precision))
            if len(kept) == cfg.max_patterns:
                break
        result[side] = [
            {"pattern": g, "support": s, "precision": round(p, 3)} for g, s, p in kept
        ]
    return result
