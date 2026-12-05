"""The run config. ``config/default.yaml`` holds the shipped value of every key."""

import hashlib
import json
import os
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


class _Section(BaseModel):
    # an unknown key is an error, so a typo cannot silently do nothing
    model_config = ConfigDict(extra="forbid")


class SplitFractions(_Section):
    train: float
    dev: float
    held_out: float


class SplitCaps(_Section):
    train: int
    dev: int
    held_out: int


class SplitConfig(_Section):
    #: metadata fields to balance on, or ``length_quartiles``, or ``none``
    stratify_by: list[str] | Literal["length_quartiles", "none"]
    #: split name -> value of the ``native_split`` metadata field. When set,
    #: each split is drawn from the corpus's own split of that name.
    native: dict[Literal["train", "dev", "held_out"], str] | None
    #: share of the corpus per split. Not used when ``native`` is set.
    fractions: SplitFractions
    #: most conversations per split
    caps: SplitCaps
    #: train conversations used for catalog and prompt reconstruction
    reconstruction: int
    #: train conversations in the export slice, next to all of dev and held-out
    slice_train: int


class CorpusConfig(_Section):
    #: short name of the dataset class. ``{name: {param: value}}`` passes arguments.
    dataset: str | dict[str, dict]
    path: str
    use_cases: list[str] | None
    #: cleaner short names in order. ``{name: {param: value}}`` passes arguments.
    cleaners: list[str | dict[str, dict]]
    max_failed_share: float
    split: SplitConfig
    #: keys of the ``placement``, ``catalog`` and ``prompt`` sections that
    #: differ for this corpus. See ``Config.for_corpus``.
    placement: dict = {}
    catalog: dict = {}
    prompt: dict = {}


class ModelsConfig(_Section):
    generator: str
    #: one Ollama server per GPU
    endpoints: list[str]
    temperature: float
    num_ctx: int
    max_output_tokens: int
    think: bool
    timeout_s: float
    #: extra attempts after a failed request
    retries: int
    #: unload the model after this many requests to an endpoint, which frees
    #: the RAM its server builds up. 0 never unloads.
    unload_every: int
    #: how often a closed question is asked. Over 1, the answers are sampled
    #: at ``vote_temperature`` and the most picked one is used. It counts
    #: only if it has ``min_vote_share`` of the answers.
    votes: int
    vote_temperature: float
    min_vote_share: float


class EmbeddingsConfig(_Section):
    model: str
    endpoint: str
    #: text put before every input, as the embedding model's task prefix
    prefix: str
    on_cpu: bool
    batch_size: int
    #: longer inputs are cut to this many characters
    max_chars: int
    timeout_s: float
    retries: int


class MiningConfig(_Section):
    #: shortest and longest word sequence a pattern may be
    ngram_min: int
    ngram_max: int
    #: a turn counts as likely positive at or above this combined label
    likely_positive: float
    #: and as likely negative at or below this one
    likely_negative: float
    #: share of a pattern's turns that must be on its side
    min_precision: float
    #: fewest train conversations a pattern must appear in, as a count and
    #: as a share of train. The larger of the two applies.
    min_support: int
    min_support_share: float
    #: mining reruns on this many resamples of train
    resamples: int
    #: share of the reruns that must select a pattern
    min_stability: float
    #: most patterns kept per side
    max_patterns: int


class LabelModelConfig(_Section):
    method: Literal["vote", "dawid_skene"]
    #: weight of a no vote next to a yes vote's 1, for ``vote``
    no_weight: float
    #: for ``dawid_skene``
    max_iter: int
    tol: float


class ClassifierConfig(_Section):
    #: inverse regularization strength of the logistic regression
    C: float
    #: below this many labelled train turns the classifier is skipped
    min_train_turns: int
    #: scores between these two values go to the generator
    band: tuple[float, float]


class PlacementConfig(_Section):
    #: earlier turns shown to the generator with a placement question
    context_turns: int
    #: label sources. ``{name: {param: value}}`` passes arguments.
    sources: list[str | dict[str, dict]]
    #: train agent turns per corpus that the labelling model labels
    label_sample: int
    #: a source decides a turn on its own in the cascade when its votes agree
    #: with the combined labels at least this often, over at least this many votes
    min_source_precision: float
    min_source_votes: int
    mining: MiningConfig
    label_model: LabelModelConfig
    classifier: ClassifierConfig


class CatalogConfig(_Section):
    #: what an agent can do in a system. The generator picks one per call.
    operations: list[str]
    #: operations counted as another one when tools are formed, such as
    #: ``{search: look_up}``. The generator uses both words for one act.
    same_operations: dict[str, str]
    #: earlier turns shown to the generator with a flagged turn
    context_turns: int
    #: most earlier values offered as inputs, the latest ones
    max_candidates: int
    #: two objects at least this similar by embedding cosine count as the same
    merge_similarity: float
    #: under that mark and at least this similar, two objects are the same
    #: when the inputs of their calls are at least ``signature_similarity``
    #: similar by cosine
    ask_similarity: float
    signature_similarity: float
    #: most values an ``enum`` field keeps, the most frequent ones
    max_enum_values: int
    #: the same for two field labels of one semantic type. Keep it high,
    #: since "order id" and "account id" are close by embedding.
    label_similarity: float
    #: fewest reconstruction conversations a tool must appear in, as a count
    #: and as a share. The larger of the two applies.
    min_support: int
    min_support_share: float
    #: share of a tool's examples that must have a field for it to be kept
    min_field_share: float
    #: share of a tool's calls after which the agent must state a value for a
    #: result field, or the field is dropped
    min_result_fill: float
    #: share of a tool's examples that must have an argument for it to be required
    required_share: float
    max_tools: int
    #: the model describes the flagged turns one after another and sees
    #: the (operation, object) kinds found so far, at most this many. It
    #: picks one of them or gives a new one. With 0 every turn is described
    #: on its own, and the turns run in parallel.
    known_kinds: int
    #: conversations described side by side. Each sees the kinds found in
    #: the batches before it and in its own earlier turns. 1 is strictly
    #: one after another. Set it to the number of model endpoints or more.
    describe_batch: int
    #: how many of those are the kinds used last. The rest are the most
    #: common ones, which come first in the list.
    recent_kinds: int
    #: the model words each call itself and then picks a known kind. The
    #: call takes that kind only when the two are at least this similar by
    #: embedding cosine. Under it the call keeps its own words as a new kind.
    kind_similarity: float
    #: the conversations are resampled this many times, and a tool is kept
    #: if it reaches the support threshold in ``min_stability`` of them.
    #: 0 skips the check.
    resamples: int
    min_stability: float
    #: catalog step short names, run in order on the named tools.
    #: ``{name: {param: value}}`` passes arguments.
    steps: list[str | dict[str, dict]]


class InjectionConfig(_Section):
    #: earlier turns shown to the generator with a flagged turn
    context_turns: int
    #: most agent turns after a call that are read for its result
    evidence_turns: int
    #: a tool with a result field that agents state after at least this
    #: share of its calls is offered for a turn only when the agent states a
    #: result value there. A tool with no such field is always offered.
    offer_fill: float
    #: regular expressions, matched without regard to case. One of them in
    #: the agent's words after a call means the call failed.
    failure_phrases: list[str]


class PromptConfig(_Section):
    #: what a customer can want done. The generator picks one per conversation.
    goal_verbs: list[str]
    #: two goals with one verb are the same when their objects are at least
    #: this similar by embedding cosine
    goal_similarity: float
    #: fewest reconstruction conversations a goal must have
    min_goal_support: int
    #: semantic types whose first mention by the customer counts as a step
    ask_types: list[str]
    #: types whose name does not say what the value is. A value of one of
    #: these is a step only when a tool took it as an argument, and the step
    #: is then named after that argument.
    vague_types: list[str]
    #: share of a goal's conversations that must have a step for it to be kept
    min_step_share: float
    #: at this share a step is required, under it the step is optional
    required_share: float
    #: two ask steps are a step and its fallback when at most this share of
    #: the conversations that have either one have both
    branch_overlap: float
    #: one model call per goal rewords the steps of its workflow. The
    #: rewording is kept only if every tool name, value name and number is
    #: still there.
    smooth: bool
    #: a result field that human agents state after at least this share of a
    #: tool's calls is always told to the customer. A rarer one is told only
    #: when the customer needs it.
    tell_share: float
    #: two policy sentences at least this similar by embedding cosine are the same
    policy_similarity: float
    #: fewest conversations that must state a policy
    min_policy_support: int
    #: fewest words a policy quote must have
    min_quote_words: int
    #: where conversations state one policy with different numbers, the share
    #: of them the most common number needs. Under it the policy is left out.
    policy_majority: float
    #: share of the goals that must open or close with a step for it to move
    #: into the base prompt
    shared_step_share: float
    #: longest base prompt and longest workflow, in characters. The least
    #: supported policies are cut first.
    max_chars: int
    #: prompt step short names, run in order on the goals and policies
    #: before the text is written. ``{name: {param: value}}`` passes arguments.
    steps: list[str | dict[str, dict]]


class ExportConfig(_Section):
    #: short name of the prompt runtime that renders the examples
    runtime: str
    #: an example over this many tokens is split into pieces that fit
    max_tokens: int
    #: most messages of one piece that the next piece repeats as context
    split_overlap_turns: int
    #: Hugging Face name of the target model's tokenizer. Its chat template
    #: gives the exact count. ``None`` estimates from the length instead.
    tokenizer: str | None
    #: characters per token for that estimate. Lower counts more tokens.
    chars_per_token: float
    #: examples written out in the run summary
    summary_examples: int


class Config(_Section):
    seed: int
    cache_dir: str
    runs_dir: str
    #: the corpora this run processes, as keys of ``corpora``
    use_corpora: list[str]
    models: ModelsConfig
    embeddings: EmbeddingsConfig
    placement: PlacementConfig
    catalog: CatalogConfig
    prompt: PromptConfig
    injection: InjectionConfig
    #: sanitizer short names in order. ``{name: {param: value}}`` passes arguments.
    sanitizers: list[str | dict[str, dict]]
    export: ExportConfig
    corpora: dict[str, CorpusConfig]

    @model_validator(mode="after")
    def _corpora_exist(self):
        unknown = [name for name in self.use_corpora if name not in self.corpora]
        if unknown:
            raise ValueError(f"use_corpora names {unknown}, but corpora has {sorted(self.corpora)}")
        for name in self.corpora:
            for section in ("placement", "catalog", "prompt"):
                self.for_corpus(section, name)  # a bad key fails at load
        return self

    def for_corpus(self, section: str, corpus: str):
        """Return ``placement``, ``catalog`` or ``prompt`` as it applies to one corpus.

        The corpus entry's block of that name is merged over the global
        section, the same way a ``--config`` file is merged over the defaults.
        A corpus with no entry gets the global section.
        """
        base = getattr(self, section)
        if corpus not in self.corpora:
            return base
        data = base.model_dump()
        _merge(data, getattr(self.corpora[corpus], section))
        return type(base).model_validate(data)

    def hash(self) -> str:
        """Return a SHA-256 of the whole config, the same for equal configs."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


#: the shipped defaults, at the root of the repository
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "default.yaml")


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    """Build the config from three layers, each overriding the one before.

    1. The shipped defaults in ``config/default.yaml``.
    2. The YAML file at ``path``, if given. It needs only the keys it
       changes. Mappings are merged key by key, so a file that sets
       ``placement.label_sample`` leaves the rest of ``placement`` alone.
       A list or a single value replaces the default whole.
    3. ``overrides``, each written ``key.subkey=value``. The value is read
       as YAML, so ``placement.label_sample=300`` sets a number and
       ``use_corpora=[abcd]`` sets a list.
    """
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if path:
        with open(path, encoding="utf-8") as f:
            _merge(data, yaml.safe_load(f) or {})
    for item in overrides or []:
        dotted, _, value = item.partition("=")
        nested = yaml.safe_load(value)
        for key in reversed(dotted.split(".")):
            nested = {key: nested}
        _merge(data, nested)
    return Config.model_validate(data)


def _merge(base: dict, new: dict) -> None:
    """Write ``new`` into ``base``, going into mappings and replacing everything else."""
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
