"""Named entity recognition shared by the semantic types that need it."""

from functools import lru_cache

import spacy

MODEL = "en_core_web_sm"

_cache: dict[str, tuple[tuple[int, int, str], ...]] = {}


@lru_cache(maxsize=1)
def _nlp():
    # only the entity recognizer is needed, and the other steps cost time
    return spacy.load(MODEL, exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"])


def _spans(doc):
    return tuple((e.start_char, e.end_char, e.label_) for e in doc.ents)


def preload(texts) -> None:
    """Run the model over many texts in batches and cache the results.

    Calling this first makes ``named_entities`` a lookup. Batches are several
    times faster than one call per text.
    """
    new = sorted({t for t in texts if t not in _cache})
    for text, doc in zip(new, _nlp().pipe(new, batch_size=256), strict=True):
        _cache[text] = _spans(doc)


def named_entities(text: str) -> tuple[tuple[int, int, str], ...]:
    """Return ``(start, end, label)`` for every named entity spaCy finds in ``text``.

    The result is cached, so several semantic types can ask about one turn
    and the model runs once.
    """
    if text not in _cache:
        _cache[text] = _spans(_nlp()(text))
    return _cache[text]


def stop_words() -> set[str]:
    return _nlp().Defaults.stop_words
