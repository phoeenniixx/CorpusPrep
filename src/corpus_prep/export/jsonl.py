"""Export: writes the training examples as JSONL."""

import json
import os
import random
from functools import cache

from corpus_prep import registry
from corpus_prep.config import ExportConfig
from corpus_prep.schema import Conversation


def export(
    convs: list[Conversation], prompts: dict, catalogs: dict, cfg: ExportConfig, seed: int, out_dir: str
) -> tuple[list[dict], list[dict]]:
    """Render every conversation and write the export files.

    One example is one whole conversation. An example over ``max_tokens`` is
    split into pieces, see ``split``, and dropped only when that fails.
    ``combined.jsonl`` holds all corpora shuffled under ``seed``,
    and ``<corpus>.jsonl`` holds one corpus in id order.

    Parameters
    ----------
    prompts, catalogs : dict
        The frozen prompt and catalog of each corpus, by corpus name.

    Returns
    -------
    examples : list of dict
        The exported examples, in the order of ``combined.jsonl``.
    drops : list of dict
        One record per example that was too long.
    """
    runtime = registry.build("runtime", cfg.runtime)
    examples, drops = [], []
    for conv in sorted(convs, key=lambda c: c.id):
        example = runtime.render(conv, prompts[conv.corpus], catalogs[conv.corpus])
        tokens = count_tokens(example, cfg)
        pieces = [example] if tokens <= cfg.max_tokens else split(example, cfg)
        if pieces is None:
            reason = f"{tokens} tokens, over the limit of {cfg.max_tokens}, and it cannot be split"
            drops.append({"stage": "export", "conv": conv.id, "reason": reason})
        else:
            examples += pieces

    os.makedirs(out_dir, exist_ok=True)
    for corpus in sorted(catalogs):
        _write(os.path.join(out_dir, f"{corpus}.jsonl"), [e for e in examples if e["meta"]["corpus"] == corpus])
    random.Random(seed).shuffle(examples)
    _write(os.path.join(out_dir, "combined.jsonl"), examples)
    return examples, drops


def split(example: dict, cfg: ExportConfig) -> list[dict] | None:
    """Split an example that is over the token limit into pieces that fit.

    - A piece starts at a customer message, so a call stays with its result.
    - A later piece opens with untrained context (``loss: false``). That's
      the ``load_workflow`` call and result if there was one, then the last
      exchanges of the piece before, up to ``split_overlap_turns`` messages.
    - Each assistant message is trained on in exactly one piece.

    Returns ``None`` if a single exchange plus its context is over the limit.
    """
    system, rest = example["messages"][0], example["messages"][1:]
    starts = [k for k, m in enumerate(rest) if m["role"] == "user" and k > 0]
    exchanges = [rest[a:b] for a, b in zip([0, *starts], [*starts, len(rest)], strict=True)]

    def context_only(messages):
        return [{**m, "meta": {**m.get("meta", {}), "loss": False}} if m["role"] == "assistant" else m for m in messages]

    def fits(context, body):
        return count_tokens({**example, "messages": [system, *context, *body]}, cfg) <= cfg.max_tokens

    def flat(some):
        return [m for exchange in some for m in exchange]

    pieces, context, start, k = [], [], 0, 0  # the current piece is exchanges[start:k]
    while k < len(exchanges):
        if fits(context, flat(exchanges[start : k + 1])):
            k += 1
            continue
        if k == start:
            return None
        pieces.append([system, *context, *flat(exchanges[start:k])])
        # overlap: as many whole exchanges from the end of this piece as fit
        j = k
        while j > start and len(flat(exchanges[j - 1 : k])) <= cfg.split_overlap_turns:
            j -= 1
        before = flat(exchanges[:j])
        loaded = [
            n for n, m in enumerate(before) if any(c["function"]["name"] == "load_workflow" for c in m.get("tool_calls", []))
        ]
        workflow = before[loaded[-1] : loaded[-1] + 2] if loaded else []
        context, start = context_only(workflow + flat(exchanges[j:k])), k
    pieces.append([system, *context, *flat(exchanges[start:])])
    return [
        {**example, "meta": {**example["meta"], "piece": k, "pieces": len(pieces)}, "messages": messages}
        for k, messages in enumerate(pieces, 1)
    ]


def count_tokens(example: dict, cfg: ExportConfig) -> int:
    """Count an example's tokens, tool schemas included.

    Uses the chat template of ``cfg.tokenizer``. With no tokenizer set it
    estimates from the length at ``cfg.chars_per_token``.
    """
    if cfg.tokenizer is None:
        chars = len(json.dumps(example["messages"], ensure_ascii=False)) + len(json.dumps(example["tools"]))
        return int(chars / cfg.chars_per_token)
    messages = []
    for m in example["messages"]:
        m = {k: v for k, v in m.items() if k != "meta"}
        if "tool_calls" in m:  # chat templates take the arguments as a mapping
            m["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in m["tool_calls"]
            ]
        messages.append(m)
    ids = _tokenizer(cfg.tokenizer).apply_chat_template(messages, tools=example["tools"] or None, tokenize=True)
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)


@cache
def _tokenizer(name: str):
    from transformers import AutoTokenizer  # slow import, so only when needed

    return AutoTokenizer.from_pretrained(name)


def _write(path: str, examples: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
