"""Train, dev and held-out splits, fixed before any prompt exists."""

import hashlib
import random
import statistics

from corpus_prep.config import SplitConfig
from corpus_prep.schema import Conversation

# In a corpus with no splits of its own, dev and held-out are drawn first and
# train takes from what is left.
_ORDER = ("dev", "held_out", "train")


def split_corpus(
    convs: list[Conversation], cfg: SplitConfig, corpus: str, seed: int
) -> dict[str, list[str]]:
    """Assign conversations of one corpus to splits and return the ids per split.

    The result has ``train``, ``dev`` and ``held_out``, which never overlap.
    It also has two subsets. ``reconstruction`` is the part of train that
    catalog and prompt reconstruction read. ``slice`` is the export slice,
    made of ``slice_train`` train conversations plus all of dev and held-out.

    The random generator is seeded from ``seed`` and the corpus name, so
    adding or reordering corpora never changes another corpus's split.
    """
    rng = random.Random(f"{seed}:{corpus}")
    strata = _strata(convs, cfg.stratify_by)
    caps = cfg.caps.model_dump()
    splits: dict[str, list[str]] = {}

    if cfg.native:
        for name in _ORDER:
            pool = [c.id for c in convs if c.context.metadata.get("native_split") == cfg.native[name]]
            splits[name] = _take(pool, strata, caps[name], rng)
    else:
        fractions = cfg.fractions.model_dump()
        left = [c.id for c in convs]
        for name in _ORDER:
            n = min(caps[name], int(fractions[name] * len(convs)))
            splits[name] = _take(left, strata, n, rng)
            taken = set(splits[name])
            left = [i for i in left if i not in taken]

    splits["reconstruction"] = _take(splits["train"], strata, cfg.reconstruction, rng)
    slice_train = _take(splits["train"], strata, cfg.slice_train, rng)
    splits["slice"] = sorted(slice_train + splits["dev"] + splits["held_out"])
    return splits


def _strata(convs, stratify_by) -> dict[str, str]:
    """Return the group each conversation is balanced in, by conversation id."""
    if stratify_by == "none":
        return {c.id: "" for c in convs}
    if stratify_by == "length_quartiles":
        lengths = [len(c.turns) for c in convs]
        cuts = statistics.quantiles(lengths, n=4) if len(set(lengths)) > 1 else []
        return {c.id: f"q{sum(len(c.turns) > cut for cut in cuts)}" for c in convs}
    strata = {}
    for c in convs:
        missing = [f for f in stratify_by if f not in c.context.metadata]
        if missing:
            raise KeyError(f"{c.id} has no metadata field {missing[0]!r} to stratify by")
        strata[c.id] = "|".join(str(c.context.metadata[f]) for f in stratify_by)
    return strata


def _take(pool: list[str], strata: dict[str, str], n: int, rng: random.Random) -> list[str]:
    """Draw ``n`` ids from ``pool``, each group in proportion to its size."""
    n = min(n, len(pool))
    groups: dict[str, list[str]] = {}
    for conv_id in sorted(pool):
        groups.setdefault(strata[conv_id], []).append(conv_id)

    # largest remainder: each group gets the whole part of its share, and the
    # seats left over go to the groups with the largest fractional parts
    shares = {key: n * len(ids) / len(pool) for key, ids in groups.items()} if pool else {}
    quota = {key: int(share) for key, share in shares.items()}
    by_remainder = sorted(shares, key=lambda key: (quota[key] - shares[key], key))
    for key in by_remainder[: n - sum(quota.values())]:
        quota[key] += 1

    taken = []
    for key in sorted(groups):
        ids = groups[key]
        rng.shuffle(ids)
        taken.extend(ids[: quota[key]])
    return sorted(taken)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
