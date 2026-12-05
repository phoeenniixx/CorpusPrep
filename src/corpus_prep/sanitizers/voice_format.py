import re
import unicodedata

from corpus_prep import entities
from corpus_prep.llm import LLMError, load_prompt
from corpus_prep.sanitizers.base import Sanitizer
from corpus_prep.semantic_types.base import words

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")
# a web address, and not the part of an email address after the @
_URL = re.compile(r"(?<![@\w])(?:https?://|www\.)\S+|(?<![@\w.])[\w-]+\.(?:com|org|net|io)\b(?:/\S*)?", re.IGNORECASE)


class VoiceFormat(Sanitizer):
    """Rewrites agent turns so a text-to-speech engine can read them.

    1. A turn with a web address, or with more than ``max_words`` words,
       gets one model rewrite. It is kept if the address is gone, the turn
       is short enough and every value of the turn is still there. A turn
       that still fails stays as context with ``meta["loss"] = False``.
    2. Each entity is replaced by its type's spoken form, so "$54" becomes
       "fifty-four dollars" and an id is read character by character.
       Numbers left over become words.
    3. Markdown marks and emoji are removed. Words in capitals are
       lowercased unless they are in ``acronyms``. With ``sentence_case``
       each sentence starts with a capital.

    Steps 2 and 3 are code only. The written turn is kept in
    ``meta["written"]``.

    Parameters
    ----------
    numbers : str
        ``spoken`` turns values into words. ``digits`` leaves them written,
        for an engine that reads digits well on its own.
    acronyms : list of str
        Words that stay in capitals.
    sentence_case : bool
    max_words : int
        Longest turn an agent should say in one go.
    """

    _tags = {"short_name": "voice_format", "uses_model": True, "scope": "turn"}

    def __init__(
        self,
        numbers="spoken",
        acronyms=("ID", "PIN", "OK", "USA", "US", "UK", "TV", "ATM", "UPS", "USPS", "AM", "PM"),
        sentence_case=True,
        max_words=60,
    ):
        self.numbers = numbers
        self.acronyms = acronyms
        self.sentence_case = sentence_case
        self.max_words = max_words
        super().__init__()

    def apply(self, conv, ctx=None):
        types = {t.get_tag("short_name"): t for t in entities.default_types()}
        for turn in conv.turns:
            if turn.role != "agent" or "written" in turn.meta:
                continue
            written = turn.text
            if self._unspeakable(turn.text):
                self._rewrite(turn, ctx, list(types.values()))
            text, pos, out = turn.text, 0, []
            if self.numbers == "spoken":
                for e in turn.entities:
                    at = text.find(e.raw, pos)
                    if at < 0:
                        continue
                    out.append(text[pos:at] + types[e.type].speak(e.raw))
                    pos = at + len(e.raw)
                text = "".join(out) + text[pos:]
                text = _NUMBER.sub(lambda m: words(float(m.group().replace(",", "")) if "." in m.group() else int(m.group().replace(",", ""))), text)
            text = re.sub(r"[*_`#~]+", "", text)
            text = "".join(c for c in text if unicodedata.category(c) not in ("So", "Sk", "Cs"))
            text = re.sub(r"\b[A-Z]{2,}\b", lambda m: m.group() if m.group() in self.acronyms else m.group().lower(), text)
            text = " ".join(text.split())
            if self.sentence_case:
                text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
            if text != written:
                turn.meta["written"], turn.text = written, text
        return conv

    def _unspeakable(self, text: str) -> bool:
        return bool(_URL.search(text)) or len(text.split()) > self.max_words

    def _rewrite(self, turn, ctx, types) -> None:
        """Replace the turn's text with a speakable rewrite, or mark the turn as context only."""
        values = {e.normalized for e in turn.entities if not _URL.search(e.raw)}
        try:
            prompt = load_prompt("rewrite_for_voice.txt").format(text=turn.text, max_words=self.max_words)
            schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
            new = " ".join(ctx["llm"].ask(prompt, schema)["text"].split())
        except (LLMError, TypeError, KeyError):  # no model in ctx counts as a failed request
            new = ""
        found = entities.extract(new, types)
        if new and not self._unspeakable(new) and values <= {e.normalized for e in found}:
            turn.text, turn.entities = new, found
        else:
            turn.meta["loss"] = False
