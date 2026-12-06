# Corpus prep pipeline: design

Dec 2, 2026 · @tony

## Overview

The pipeline turns transcripts of human support agents into a supervised fine-tuning dataset for a voice agent that calls tools. It reconstructs a system prompt and a tool catalog from the conversations, inserts the tool calls the transcripts never recorded, cleans the agent turns for speech and exports JSONL. Everything runs on local open models of 8B parameters or fewer and is reproducible.

This document describes the design. The values still to set from the first runs are listed at the end.

| Corpus | What it is | Reference data, scoring only |
| --- | --- | --- |
| ABCD | Typed retail support chat, 10,042 conversations, MIT | Annotated agent actions, agent guidelines, the customer scenario |
| Taskmaster-2 flights | Spoken-style flight booking, 2,481 conversations, CC BY 4.0 | Slot labels, no actions |
| Any other corpus | Added with a mapping file or a dataset class | Whatever it ships, or nothing |

A transcript holds only what the two people said. The human agent worked from instructions and used back-office systems, and neither appears in the text. The pipeline works backwards from the conversation to recover both.

Each known corpus ships extra data that the pipeline may use for scoring only.

- ABCD actions: log lines inside the transcript that record what the human agent did in the system, such as pulling up an account.
- ABCD scenario: the role-play card given to the worker who played the customer. It holds the customer's profile, the order and the problem type.
- ABCD guidelines, knowledge base and ontology: the instructions and reference lists the human agents worked from.
- Taskmaster-2 slot labels: marked spans of text, such as a departure city or a fare.

In scope are reconstruction, injection, sanitization, export and evaluation. Training a model on the output is out of scope.

## Key terms

| Term | Meaning |
| --- | --- |
| Corpus | One dataset of conversations from one source, such as ABCD |
| Turn | One message by one speaker |
| Reference data | Annotations and metadata that ship with a corpus. The pipeline scores against them and never reads them as input. |
| Dataset class | The code that reads one corpus's raw files and yields conversations in the central conventions |
| Mapping file | A YAML file per corpus, proposed by `map`. It says where the turns are, which raw speaker label is which role and which field has which semantic type. |
| Corpus file | `corpora/<corpus>.yaml`. It holds what a person decides for one corpus. That covers where the raw files are, which dataset class loads them, how each metadata field may be used, what the split is stratified by and the cleaner and sanitizer lists. |
| `GenericDataset` | The dataset class for a corpus that has no code of its own. The corpus file and the mapping file configure it. |
| Entity | A value found in a turn, such as a name, an order id or an amount |
| Semantic type | The kind of value an entity or field holds, such as `money` or `phone` |
| Tool | An operation on a system the agent uses, such as looking up an account |
| Tool catalog | The list of tools reconstructed for one corpus. Each tool has a name, a description, an argument schema and a result schema. |
| Injection | Adding to a conversation the tool calls the human agent must have made, with their arguments and results |
| Placement | Deciding before which agent turn a tool call goes |
| Signal | A pattern in the text which suggests the agent used a system at that point |
| Goal | What the customer wants, as a short verb and object such as `return_item` |
| Policy | A rule the agent states, with a condition and a consequence, such as no returns after 90 days |
| Workflow | The agent's usual steps for one goal, plus the policies specific to that goal |
| Base prompt | The system prompt the agent starts every call with |
| Pre-cleaner | A step that fixes the structure of a raw conversation at load time |
| Sanitizer | A step that checks or rewrites agent turns after injection |
| Generator | The model that answers every model question inside the pipeline |
| Judge | A model from another family that only scores. Nothing it produces becomes pipeline input. |
| Replay | Giving a model the reconstructed prompt, the tools and the history up to an agent turn, then comparing its next action with what the human did |
| Prompt runtime | The code that formats prompt, history and tools for a model and parses the model's reply |
| Plug-in | A class named in config that the pipeline loads without a code change |
| Frozen file | A per-corpus file that no later step changes once it has passed its checks |
| Manifest | `manifest.json`. It records the splits, the seeds, the config hash, the model digests and the hashes of the raw data and frozen files. |
| End-to-end slice | The conversations that go through injection, sanitization and export in one run |
| `inferred` | The mark on every tool call and result the pipeline added |
| `meta.loss: false` | The mark on an assistant message that stays as context and is not a training target |
| `synthetic` | The mark on a result value the pipeline filled in with no evidence in the conversation |
| `context` turn | A turn by anyone other than the customer and the agent, such as a supervisor. It stays in the history and is never a training target. |
| `extras` | Where raw fields with no agreed mapping are kept. No stage reads them. |
| `validate()` | The load-time check on every conversation. It rejects unmapped speaker labels, duplicate ids, references to missing turns and empty text. |
| Support | The number of train conversations that back a pattern, a tool or a policy |
| Labelling models | Two models that label a sample of train turns as needing a tool call or not. Placement learns from these labels. |
| Label source | One imperfect voter on whether an agent turn needs a tool call, such as a rule, a pattern or a labelling model |
| Label model | The statistical model that combines the votes of all label sources into one label per turn |
| Embedding | A list of numbers for a sentence. Sentences with similar meaning get similar lists. |
| Cascade | The order in which placement is decided for a turn. Cheap checks run first and the generator is asked last. |
| Uncertainty band | The range of classifier scores that counts as undecided |
| Evidence window | The agent turns after a tool call from which the call's result is recovered |
| `load_workflow` | A tool the pipeline adds to every catalog. It returns the workflow for one goal. |
| Drift guard | The limit on how far a rewritten turn may move from what the human agent said |
| Decision signature | A conversation's goal, tool call sequence and result outcomes taken together |
| Split overlap | The turns that two pieces of one long conversation share after it is split for export |
| Reference scorer | Code shipped with a dataset class that scores the pipeline's tool calls against that corpus's own annotations |
| Judge-labelled reference | Tool calls the judge marks on dev and held-out conversations. It stands in for annotations on a corpus that has none. |
| Baseline | Replay with a generic one-line prompt and the same catalog |
| Bootstrap interval | The range a score falls in when the conversations are resampled many times |
| Calibration | An optional step that tunes thresholds per corpus against its judge-labelled dev reference |
| Profile | A named set of config values, such as `smoke` for a quick trial run |
| Resolved config | The final config of one run after every layer is applied |
| Review report | The file listing every automatic check that failed and the fallback taken |
| Load report | The file listing what the dataset class read, skipped and put in `extras` |
| Drop report | The file listing every dropped turn or conversation with its stage and reason |
| Scorecard | The file holding every evaluation score of one run |
| Run summary | A one-screen digest printed at the end of a run on a corpus without annotations |
| Prompt spec | The base prompt and workflows in a form that does not depend on any model's input format |
| Thinking mode | A Qwen3 option where the model writes out its reasoning before it answers |
| Entry point | The standard Python way for an installed package to register a class under a name |

## Design principles

Six rules shape every stage below.

1. **Corpus independence.** A run may see only ABCD, only Taskmaster-2, or a corpus never seen before. No stage depends on any specific corpus. Everything corpus-specific lives in that corpus's dataset class and mapping file, and the core pipeline reads conversation text only. One run may take several corpora. Sizes, thresholds and vocabularies in the core scale with the corpus or come from its mapping file, and none is fixed to the two known corpora. The pipeline assumes English for now, and `map` warns when a corpus does not look English.
2. **Leakage rule.** Reconstruction and injection read conversation text only. ABCD's actions, guidelines, knowledge base, ontology and customer scenario, and Taskmaster-2's slot labels, are scoring references and never pipeline input. The agent gets no call context at the start and learns everything from the conversation, as the human agent did.
3. **Everything is configurable.** No tunable value is hardcoded. Every threshold, limit, list, seed, model name, prompt and template is a config value with a shipped default, so the pipeline can be tuned per model and per corpus.
4. **Four fixed guarantees.** The leakage rule, the `inferred` marking of injected calls, schema validation of tool calls, and the check that every argument value appears earlier in the conversation cannot be switched off. Switching them off produces wrong data, not differently tuned data.
5. **The model proposes, code checks.** Each model step answers a small question with output constrained to a JSON schema. Code validates every answer before the next step, and every claim in the output traces back to evidence in the conversation.
6. **Automatic review, no human gate.** Each per-corpus file the pipeline proposes passes automatic checks and is then frozen. Ordinary failures fall back to a safe default and are logged. Critical failures stop the run. A review report lists every failure for an optional spot check. `map` also prints what it decided, so a wrong role map is visible before the run starts.

## Architecture

The data-flow diagram, with 12 stages and the reference path to evaluation, is a drawing in the online version of this document and does not export to markdown.

Train conversations build the frozen signals, catalog and prompt once per corpus. The end-to-end slice then flows through injection, sanitization and export, and only evaluation reads the reference data. Each corpus keeps its own frozen files, `mappings/`, `signals/` and `catalog/`, and each stage writes JSONL under `runs/<run_id>/`.

The steps run in this order.

| Step | What happens | Reads | Writes |
| --- | --- | --- | --- |
| Map | Code and the model propose how the raw fields map to the conventions | A sample of the raw files | `mappings/<corpus>.yaml` |
| Load and pre-clean | The dataset class converts raw records and moves reference data aside | Raw files, mapping file | Conversations |
| Split | Conversations are assigned to train, dev and held-out | Conversations | `manifest.json` |
| Entity extraction | Values in each turn are tagged with a semantic type | Turns | Entities on each turn |
| Signal discovery | The placement patterns and classifier are learned | Train | `signals/<corpus>.yaml` |
| Catalog reconstruction | Tools are described, grouped and named | Train | `catalog/<corpus>.json` |
| Prompt reconstruction | Goals, steps and policies become the base prompt and workflows | Train, catalog | Prompt files |
| Injection | Tool calls, arguments and results are added | The slice, the frozen files | Conversations with calls |
| Sanitization | Contradictions are repaired, turns are made speakable, repeats are capped | Injected conversations, prompt | Clean conversations, drop report |
| Export | Conversations become training examples | Clean conversations | JSONL files |
| Evaluation | Replay, reference scores and output checks | The export, reference data | Scorecard, review report |

The main classes are these.

| Class | Job |
| --- | --- |
| `BaseDataset` | Loads one corpus. `ABCDDataset`, `Taskmaster2Dataset` and `GenericDataset` extend it. |
| `SchemaMapper` | Proposes the mapping file from a sample of raw records |
| `SignalDiscovery` | Proposes the signals file from train |
| `LabelSource` | One voter on whether a turn needs a tool call. It answers yes, no or abstain. |
| `LabelModel` | Combines the votes of all sources into one label per turn |
| `PlacementClassifier` | Scores a turn from its embedding, trained on the combined labels |
| `PlacementCascade` | Makes the final placement decision for a turn |
| `CatalogBuilder` | Builds the tool catalog from train |
| `ToolInjector` | Chooses the tool and the arguments and builds the result |
| `Cleaner` and `Sanitizer` | Change or drop a conversation. A sanitizer also declares when it applies. |
| `PromptRuntime` | Renders model input and parses model output. `JsonToolsRuntime` and `XmlTagsRuntime` extend it. |
| `LLMClient` | Sends one request to a model and caches the response |
| `Pipeline` | Holds one or more datasets, the sanitizers and a runtime, and runs the stages |

## Data model and datasets

Each dataset maps its own naming onto one set of central conventions, and the rest of the pipeline sees only those conventions.

### Data classes

Every stage passes the same five classes along.

| Class | Fields | Notes |
| --- | --- | --- |
| `Conversation` | `id`, `corpus`, `modality`, `turns`, `context`, `reference` | One conversation. `reference` holds the scoring annotations. |
| `Turn` | `role`, `speaker`, `text`, `tool_call`, `entities`, `meta` | One message. `tool_call` is set only on a turn that carries a call. |
| `ToolCall` | `name`, `args`, `result`, `inferred` | One tool call with its result |
| `Entity` | `type`, `raw`, `normalized` | One value found in a turn. `raw` is the text as written and `normalized` is the comparable form. |
| `Context` | Entity objects by kind, `extras`, `uses` | The per-conversation metadata. `extras` holds fields with no agreed mapping, and `uses` records what each field may be used for. |

### Conventions

- `Role`: `user`, `agent`, `tool` or `context`. A `context` turn belongs to any other speaker, such as a supervisor or a phone menu. It stays in the history and is never a training target.
- Speaker labels: several raw labels may map to one role, and each turn keeps its raw label in `Turn.speaker`. Some corpora reuse labels with a different meaning in each conversation, as a diarizer does with `spk_0` and `spk_1`. Their mapping sets `roles: infer`. The generator then names the agent's label from the opening turns of each conversation, and code checks that the label exists in that conversation.
- `Modality`: `text` or `speech`. Sanitizers can read it.
- Conversation id: `<corpus>:<native id>`.
- Reference annotations: `RefAction(turn_idx, name, values)` and `RefSlot(turn_idx, name, value, span)`. They live in `Conversation.reference`, which only the evaluator reads.
- Entities found in a turn are stored as `Entity(type, raw, normalized)`. The turn text stays as the human wrote it.

### Semantic types

Corpora name the same thing differently. One calls a field `order_id` and another `booking_ref`. The pipeline therefore never relies on field names. Every field carries a semantic type, and each type points to a registered handler in code. The handler does three jobs for its type.

- Reading aloud: `$54` becomes "fifty-four dollars", and a phone number is read in its usual groups.
- Grounding: deciding whether a value appears earlier in the conversation, so "5 pm" and "5:00 PM" count as the same time.
- Comparing: deciding whether two values are equal during scoring and in the contradiction check.

`bool` covers result fields such as `found` and `valid`, and `duration` covers policies such as "90 days". Field names stay free. The default list is `id`, `person_name`, `email`, `phone`, `money`, `date`, `time`, `duration`, `address`, `enum`, `bool`, `number` and `text`. A corpus file can add types with `semantic_types.add`, naming each handler by import path.

Some values fit no listed type, such as an error code or a device model. The generator picks these as spans from a turn. Code keeps a span only if it is a word-for-word substring of that turn, and stores it with type `text`. A corpus from a new domain therefore still gets argument values.

Entity classes are open ended. `map` proposes the classes a corpus has. `Customer`, `Order` and `Product` are built-in starting points for retail and none is required, so a corpus about network faults can have `Device` and `Ticket` and no `Order`. Each dataset gets a generated class with only the fields it has, so one dataset's `Customer` can hold an id and a name while another's adds phone and address.

### Metadata uses

Metadata is what a raw record says about a conversation as a whole, such as a ticket category or a region. Nobody says it in the conversation. Corpora differ in the metadata they carry. ABCD has its scenario, another corpus may have a ticket category, and many have nothing.

`map` finds the metadata fields by their position in the record, so the user does not have to list them.

1. It finds the turn list, which is the field holding a list of items that each have a speaker and text.
2. It finds the conversation id.
3. Every other field at the record level is a metadata candidate.
4. Each candidate gets a semantic type from the two proposers, checked against the sample values.
5. A candidate that fails the type check, or that the proposers disagree on, goes to `extras`.

With a custom dataset class, the fields the class puts on the conversation are the candidates, and `map` only types them.

The person adding a corpus decides how each metadata field is used, and writes that in the corpus file. The mapping file holds only what `map` can detect, so rerunning `map` never loses a decision a person made. The default for every field is `reference`, so a corpus file that names no uses still works. Every use has a fallback, and a check that needs a missing field reports "not available".

```yaml
# corpora/acme.yaml
metadata:
  resolution: {use: [reference, result_check]}
```

The `metadata` key in the corpus file is optional and need not be complete. `map` combines it with what it finds.

- A field the user lists keeps what the user wrote. `map` never overwrites a use, or a type the user gave.
- A field `map` finds that the user did not list is added to the mapping file with its type and the `reference` use. `map` prints a warning that names it, so the user can decide whether to give it a use.
- A field the user lists that `map` cannot find in the raw records also gets a warning, and every check that needs it reports "not available".

`map` writes only to the mapping file, so the corpus file stays as the user wrote it.

| Use | Effect |
| --- | --- |
| `reference` | Scoring only |
| `entity_truth` | True values for the entity extraction recall check |
| `result_check` | Compared with generated tool results |
| `contradiction_truth` | Builds the contradiction detector test set |

No use shows a field to the agent. A stage reads only fields marked with its use, so a field marked `reference` alone can never reach reconstruction or injection. The split is the one stage with no use of its own. It reads only the field named in `split.stratify_by`, and only to decide which conversation goes in which split.

### Adding a corpus

The user first writes the corpus file, `corpora/<corpus>.yaml`. It needs one key, `path`, which says where the raw files are. Every other key has a default. `--path` on the command line does the same job. When a corpus has no corpus file, `map --path` creates one that holds only `path`, so later commands need no flag. When a corpus file exists, `--path` overrides its `path` for that command and the file is left unchanged. Each step below then writes one file, the automatic checks review it, and it is frozen with its hash in the run manifest.

1. `map` reads `path` and `loader` from the corpus file and writes `mappings/<corpus>.yaml` with the role map, the field map with semantic types, the modality and the type of each metadata field. A rule-based mapper and the model propose it independently, and fields they disagree on go to `extras`. `map` prints the role map and two rendered conversations before the file is frozen. Editing the file afterwards changes its hash, and every file built from the old one is rebuilt.
2. `discover` writes `signals/<corpus>.yaml`, the placement patterns.
3. `reconstruct` writes `catalog/<corpus>.json` and the prompt files.
4. `run` does injection, sanitization, export and evaluation.

### Dataset classes

A dataset class turns one corpus's raw files into `Conversation` objects. Its `load()` method reads the raw records, converts each one, runs the pre-cleaners and validates the result. The rest of the pipeline calls `load()` and knows nothing else about the corpus.

| Class | Use it when | What you write |
| --- | --- | --- |
| `GenericDataset` | The raw files are in a common layout | A corpus file with `path`, or `--path` on the command line |
| A subclass of `BaseDataset` | The raw format needs code to read | `_read_raw()` and `_to_conversation()`, and a corpus file with `path` and `loader` |
| `ABCDDataset`, `Taskmaster2Dataset` | The corpus is one of the two known ones | Nothing, they are built in |

`GenericDataset` exists so that an unseen corpus can be added without writing Python. `map` proposes the mapping file, the user corrects it if needed, and the corpus loads. Adding a corpus is then two commands, with a short corpus file only if a default needs changing, and nobody has to write and debug a class before the first run.

The corpus file says which dataset class loads the corpus, with `loader`. The value is the import path of a subclass, and it defaults to `generic`. `map` cannot guess an import path, so a person sets it. With a subclass, the class's own code finds the turns, the speaker and the text. `map` then proposes only the roles, the modality and the metadata types.

A subclass may also set the roles itself. If `_to_conversation()` returns turns with `role` already set, `map` keeps them and proposes no role map. If it returns turns with only the raw speaker label, `map` proposes the role map as it does for a generic corpus. The role check runs in both cases, so a class that swaps agent and customer is still caught.

A `GenericDataset` loads conversations from the corpus file's `path` and the mapping file, with no code. It reads JSON, JSONL and CSV, a folder with one file per conversation, and plain text. `turns_path` is a dotted path to the turn list inside nested JSON. `line_pattern` is a regular expression that splits a text line such as `Agent: hello` into speaker and text. When `map` cannot parse a file, it prints the structure it found and the mapping keys to set.

The mapping file answers five questions.

- Where the turns are inside a raw file, with `turns_path` or `line_pattern`.
- Which raw field holds the speaker and which holds the text, with `fields`.
- Which raw speaker label is the agent and which is the customer, with `roles`.
- Whether the corpus is typed or spoken, with `modality`.
- Which semantic type each per-conversation metadata field has, with `metadata`.

Where the raw files are, which class loads them and what each metadata field may be used for are a person's decisions. They are set in the corpus file and not here.

The corpus file keys that affect mapping and loading are these. Only `path` is required.

```yaml
# corpora/globex.yaml
path: data/raw/globex/
loader: "my_pkg.datasets:GlobexDataset"   # default generic
modality: text                            # overrides what map detects
metadata:
  resolution: {use: [reference, result_check]}
semantic_types:
  add: ["my_pkg.types:SerialNumber"]      # a handler for a type the default list lacks
map:
  sample_size: <set from the first runs>  # raw records map reads
  type_check_min_share: 0.9               # share of sample values that must fit a field's type
  on_non_english: warn                    # or stop
validate:
  max_failed_share: 0.05                  # above this the run stops
```

The two mapping files below are for a nested JSON file and a folder of plain text transcripts. Acme is a made-up corpus used for the examples in this document.

```yaml
# Nested JSON. Each record is a ticket, and its turns sit under ticket.messages.
conversation_id: ticket.id
turns_path: ticket.messages
fields: {speaker: sender, text: body}
roles: {rep: agent, caller: user, supervisor: context}
modality: speech
```

```yaml
# Plain text. One file per call, one line per turn, such as "Agent: hello".
line_pattern: '^(?P<speaker>\w+): (?P<text>.*)$'
roles: {Agent: agent, Customer: user}
modality: speech
```

A raw field that the mapping does not cover goes to `extras`. The pipeline does not read `extras`, and the load report lists them.

A corpus with an unusual raw format subclasses `BaseDataset` and overrides two methods. `_read_raw()` yields one raw record per conversation. `_to_conversation(raw)` builds the `Conversation`, and it must move every annotation out of the turn text and into `reference`. A subclass may also name a reference scorer, which is the code that scores the pipeline's tool calls against that corpus's own annotations. Scoring code tied to one corpus lives with its dataset class and never in the pipeline. ABCD needs this because its actions sit between turns, and Taskmaster-2 because its slots are character spans. `BaseDataset.validate()` rejects speaker labels the mapping does not cover, duplicate ids, references to missing turns and empty text at load time.

`GenericDataset` is not enough in one more case. It maps per-conversation metadata, such as a ticket category, through the mapping file. Annotations that sit inside or between turns need a subclass to move them into `reference`.

### Cleaners and sanitizers are separate classes

No cleaning or sanitizing logic lives inside a dataset class. Each pre-cleaner and each sanitizer is its own class, and it knows nothing about any corpus. A dataset class only reads raw files and maps them to the conventions. You attach the cleaners and sanitizers you want to a corpus, and you can add, remove, reorder or retune them without touching the dataset class.

The same cleaner or sanitizer class can therefore serve every corpus, and a new one works on every corpus as soon as it is written.

There are two ways to attach them. In code, they are passed as arguments.

```python
dataset = GenericDataset(
    path="data/raw/acme.jsonl",
    mapping="mappings/acme.yaml",
    cleaners=[MergeSameSpeaker(), DropEmptyTurns(), NormalizeWhitespace()],
)
pipeline = Pipeline(
    datasets=[dataset],
    sanitizers=[ContradictionRepair(max_rewrites=2), VoiceFormat(numbers="spoken"), RepetitionCap()],
    runtime=JsonToolsRuntime(),
)
```

The sanitizers passed to the pipeline are the list for every corpus in the run. A corpus file changes that list for its own corpus.

In config, they are named per corpus, by short name or by import path.

```yaml
# corpora/acme.yaml
cleaners: [merge_same_speaker, drop_empty_turns, normalize_whitespace]
sanitizers:
  remove: [repetition_cap]
  add: ["acme_pkg.sanitizers:BrandNameCheck"]
```

A dataset class may name a default list, so a corpus works with no setup. That list is only a default. It holds names of the separate classes, and config replaces or changes it.

### Pre-cleaners

Pre-cleaners change structure only, because changing what the human said also changes the target replay scores against. The defaults merge back-to-back turns from the same speaker, drop empty turns, and normalize whitespace and Unicode. Merging never looks at reference annotations. A merge that stopped at an annotation would write its position into the turn structure that placement reads. The dataset class keeps a map from old turn positions to new ones, and the evaluator uses it to place each reference annotation. Split messages are common. They make up 24% of ABCD turns and 13% of Taskmaster-2 turns. Cleaners are plug-ins, so more can be added later.

## Automatic review

Each per-corpus file is proposed by code and a model, so each one is checked before anything is built on it. A failed check usually falls back to a safe default. A failed field goes to `extras`, a failed pattern is dropped, and a failed tool is merged into another or dropped. The run continues and the review report records the reason.

Checks on the mapping file:

- Type check: sample values of each mapped field must match its semantic type in at least 90% of records.
- Two proposers: a rule-based mapper and the model each propose a mapping. A field they disagree on goes to `extras`.
- Role check: at least one label maps to `agent` and one to `user`. The agent label must behave like an agent, for example by greeting and asking for identifiers more often than the other speaker.
- Load check: the dataset loads with the mapping and every conversation passes `validate()`.

Checks on the signals file:

- Precision and support: a pattern needs a precision of at least 0.8 against the combined labels and must appear in a minimum number of train conversations.
- Stability: pattern mining reruns on 5 resamples of train, and a pattern is kept only if at least 80% of the reruns select it.
- Agreement: a pattern proposed by models needs proposals from at least two model families.

Checks on the catalog:

- Stability: the catalog is rebuilt on resamples of train, and a tool is kept only if most rebuilds produce it.
- Overlap: tools with similar descriptions and mostly the same arguments are merged, and the merge is logged.
- Pick-back test: the model gets the train turns a tool was built from and must choose a tool from the catalog. A tool it rarely picks back has an unclear description or duplicates another. That tool is merged or its description is regenerated.
- Argument check: on a train sample, the share of calls whose arguments can be found in the conversation must stay above a minimum.
- Coverage: the report records the share of flagged train turns that some tool explains.

A critical failure stops the run. The defaults are an invalid config, a configured model missing in Ollama, a dataset that fails to load, a failed role check, more than 5% of a corpus's conversations failing `validate()`, an empty goal list and an empty export. All the numbers in this section are config values.

## Models

The generator, the second labelling model and the judge come from three different model families, so the judge stays independent of what it scores. Ollama serves all of them through its OpenAI-compatible API. By default one model is loaded at a time, so the largest model, the 8B judge, sets the memory a run needs.

| Role | Default model | Does |
| --- | --- | --- |
| Generator | `qwen3:4b` | Every model step inside the pipeline |
| Labelling models | `qwen3:4b` and `gemma3:4b` | Label train turns for placement and propose signal phrasings |
| Judge | `llama3.1:8b`, fallback `llama3.2:3b` | On every corpus in a run, even when there is only one, it judges speech match in replay, labels the tool call reference on dev and held-out, rechecks contradictions in the output checks, rates the sampled output and serves as the calibration reference. It never labels anything the pipeline learns from. |
| Embeddings | `nomic-embed-text` on the CPU, option `all-minilm` | The placement classifier, the drift guard and the repetition cap |

Ollama is a program that runs open models on the local machine and serves them over HTTP. The model client is the one place in the pipeline that talks to it.

- Structured outputs: the client sends a JSON schema with each request, and Ollama returns only JSON that fits it. A model step can therefore only answer in the shape the next code check expects.
- Temperature 0 and a fixed seed: the model picks its most likely answer every time, which keeps runs repeatable.
- Cache: every response is stored on disk. A rerun reads the stored response and does not call the model.
- Thinking mode: Qwen3 can write out its reasoning before it answers. This is slower and less repeatable.

The model client forces JSON output with Ollama structured outputs, runs at temperature 0 with a fixed seed by default, and caches every response on disk. Qwen3 thinking mode is off for every step by default and can be switched on per step. It is tested on dev for tool choice and arguments. No model is fine-tuned.

Conversations in an unseen corpus can be far longer than the context window. The client counts the tokens of every prompt before sending it. A history that does not fit is cut to its most recent turns, and a prompt that still does not fit is skipped and logged. No prompt is truncated silently.

### Voting on closed questions

A question whose answer is one entry of a closed list can be asked several times. `models.votes` sets how often, and the default is 1. With more, the answers are sampled at `models.vote_temperature` with seeds counted up from the run seed, and the most picked entry is used. A tie goes to the earliest seed. If the top entry has under `models.min_vote_share` of the answers, the question counts as failed, and the caller drops that call or keeps its default. Placement questions, the pick-back check, goal extraction, goal detection and the tool and argument choices of injection are asked this way. Each sampled answer is cached under its own seed, so a rerun gives the same votes.

### Several GPUs

The model client takes a list of endpoints in `models.endpoints`. The default is one. With two GPUs, one Ollama server runs per GPU, each pinned with `CUDA_VISIBLE_DEVICES` and listening on its own port.

```yaml
models:
  endpoints:
    - http://localhost:11434   # GPU 0
    - http://localhost:11435   # GPU 1
```

- Work is spread across conversations. Different conversations are independent, so each goes to whichever server is free.
- Steps inside one conversation stay in order, because placement, tool, arguments and result each depend on the step before.
- Each server still handles one request at a time. A server that batches several requests can produce slightly different numbers, and separate servers avoid that.
- Results are sorted by id before any later step reads them, and the cache is keyed by the request. Which server answered, and in what order, has no effect on the output.

A run on one GPU needs no change to the config. The expected speedup on two GPUs is about 1.8 times, since some steps are code only or run once per corpus.

## Pipeline stages

Each stage reads and writes JSONL under `runs/<run_id>/`, so any stage can be rerun and inspected on its own.

### Splits

Splits are fixed and written to `manifest.json` before any prompt exists. Each corpus is split on its own with a seed derived from the run seed, default 42, and the corpus name. Adding or reordering corpora never changes another corpus's split.

Split sizes are fractions of the corpus with a cap on each part, so a corpus of any size gets a split. The two rows below are corpus overrides for the known corpora.

| Corpus | Reconstruction train | Dev | Held-out | End-to-end slice |
| --- | --- | --- | --- | --- |
| ABCD | 500, from its train split | 40, from its dev split | 40, from its test split | 120 |
| Taskmaster-2 | 300 | 30 | 30 | 80 |

The end-to-end slice is 40 or 20 train conversations plus all of dev and held-out, 200 in total. By default ABCD is stratified by `flow`, Taskmaster-2 by `instruction_id`, and a corpus with no such label by quartiles of conversation length. Reconstruction uses a larger train split because rare actions are thin. `make-password` occurs 285 times in 8,034 ABCD train conversations.

The user decides what each corpus is stratified by, and that includes ABCD and Taskmaster-2. `split.stratify_by` is set per corpus and overrides the shipped default.

```yaml
# corpora/abcd.yaml
split:
  stratify_by: [flow, subflow]   # one field, or several combined
```

| Value | Effect |
| --- | --- |
| A metadata field | Train, dev and held-out are balanced on that field |
| A list of fields | Balanced on the combination of their values |
| `length_quartiles` | Balanced on quartiles of conversation length |
| `none` | A plain random split under the seed |

Naming a field here is the only way it is used for splitting, so a field is never used for splitting by accident. The split stops with an error if the mapping file has no such field. A combination with too few conversations to balance is merged into an `other` group, and the review report lists it. The chosen value is written to the manifest with the split.

A small corpus changes more than the split. The support, precision and stratification thresholds scale with the number of train conversations. Below a configured size the placement classifier and the refinement loop are skipped, and the review report says which steps were skipped and why.

### Placement

Placement decides before which agent turns a tool call goes. Signal types come from a list in config, and the wording that expresses them is discovered per corpus from its own train split. The default types are an agent stating a fact nobody said, reporting an action as done, waiting on a system, moving on after the customer gives identifiers, and an outcome that depends on hidden state.

No corpus says where its human agents used a system, so there are no labels to learn placement from. The pipeline uses several imperfect sources and combines them. Each source is a cheap guess, and they are wrong in different ways.

Four kinds of source vote yes, no or abstain on each train agent turn.

- Structural rules registered in code and switched on in config, such as an entity in the agent turn that appears in no earlier turn.
- Seed phrases for support work in general, kept in a config file. They are optional, and a corpus file switches them off for a corpus outside support work.
- Patterns mined per corpus, with entities replaced by placeholders such as "I have a `<TIME>` flight for `<MONEY>`".
- The two labelling models on a sample of train turns. A phrasing they propose is kept only if it passes a precision threshold.

Mined patterns are word sequences and templates ranked by how much more often they occur in likely positive turns than in likely negative ones.

The votes are combined in two steps.

1. A Dawid-Skene label model turns the votes into one label per turn. It estimates how often each source is right from how the sources agree and disagree with each other, and it weights each vote by that estimate. It needs no ground truth. It assumes the sources are independent, so mined patterns and the structural rule they came from count as one source. A plain weighted vote is a config option.
2. A logistic regression classifier over sentence embeddings trains on those labels and is frozen. An embedding is a list of numbers that places sentences with similar meaning close together. The classifier therefore scores turns that no pattern matched, including turns in conversations it never saw.

At runtime a cascade decides each turn, cheapest check first.

1. High-precision sources agree, and that decides.
2. The classifier score is confidently high or low, and that decides.
3. The score falls in the uncertainty band, default 0.3 to 0.7. The generator then answers one yes or no question about the turn.

The report shows the share of placements each step decided. It also shows placement scores on dev with each source removed in turn.

The generator's question reads only the conversation, so it works on every corpus. When a corpus is too small for the label model and classifier, every turn the high-precision sources leave undecided goes to the generator.

### Tool catalog reconstruction

The catalog is the set of tools the trained agent will be able to call. Each entry has a name, a description, an argument schema and a result schema. Every field in both schemas has a semantic type. The entry below is an example of the shape, and the real names are learned from train.

```json
{"name": "pull_up_account",
 "description": "Look up a customer's account by name.",
 "arguments": {"customer_name": {"type": "person_name", "required": true}},
 "result": {"found": {"type": "bool"}, "member_level": {"type": "enum"}},
 "support": ["abcd:3592", "abcd:118"]}
```

The catalog is built from train, frozen, and injection may only choose tools from it.

1. The placement cascade finds agent turns where a system must have been used.
2. The model describes each with an `operation` from a verb list, an `object`, `inputs` chosen from extracted entities, and an `output`. The turns are described in order, and the prompt lists the kinds of call found so far by a short name such as "look up flight". The list holds the most common kinds and the ones used last. The model words the call and then picks an entry or "new". The pick counts when the two wordings are close by embedding. Conversations run in small batches, and each sees the kinds of the batches before it, so the result does not depend on which GPU answers first.
3. Code groups descriptions by operation and object, merges near-duplicates by string similarity and embeddings, and logs every merge. An input seen in most of a group's examples becomes a required argument, and the rest are optional. A tool needs support from at least 2 conversations, and the catalog holds at most 30 tools. Over that limit, the most similar low-support tools are merged until it fits.
4. The model writes a snake_case name, a description and a result schema for each group.
5. Code checks coverage, flags overlapping tools and records each tool's supporting conversation ids.
6. Catalog steps run on the named tools, in the order the config lists them. `pick_back` has the model pick a tool for sample turns of each tool and merges or drops a tool it cannot pick back. `merge_overlap` folds a small tool into a much larger one that has nearly all of its arguments and result fields. `result_values` keeps a value of a status field only if agents say it far more often after that tool's calls than elsewhere. `argument_descriptions` has the model write one line per argument.

A corpus where agents rarely use a system can end with an empty catalog. The run then exports the conversations without tools and warns. The review report gives the share of agent turns that placement flagged, so the user can tell a corpus with no tool use from a placement failure.

### Tool call injection

A small model asked to write a whole tool call in one go can invent a tool or an argument value. The pipeline therefore never asks for a whole call. Each call is built in four constrained steps, and each step is checked before the next. In steps 2 and 3 the model picks from a closed list, so it cannot return a tool that is not in the catalog or a value that is not in the conversation.

1. Placement, from the cascade.
2. Tool, chosen from an enum of catalog names.
3. Arguments, from that tool's schema, with values restricted to an enum of entities code extracted from the history.
4. Result, as described below.

Every injected call has `inferred: true`. A call that fails a check is retried or dropped, and the reason is logged.

Not every tool is offered at every flagged turn. A tool with a result field that agents state after at least `injection.offer_fill` of its calls is offered only where the agent states a value for one of its result fields. A tool whose results agents rarely state is always offered. This keeps a lookup from being injected at a turn where the agent only asks the next question.

The tool, the arguments and the goal are closed questions, so they can be put to a vote, see Models.

### Tool results

Results are recovered from what the agent says after the call, because a human agent reads the result off a screen and then says it.

- The evidence window is the agent turns after the call. It ends at the next call of the same tool, the next call of any tool sharing a semantic type, or 3 agent turns.
- Fields that echo an argument are copied from the arguments.
- Values stated inside the window fill fields of the matching semantic type. The model picks between candidates from an enum of extracted values.
- Yes or no and status fields come from how the agent behaves next. Patterns run first, then a narrow model question.
- A list of offered values becomes a list of result items, and "I couldn't find it" becomes a configured error shape.
- A required field with no evidence is `null` by default. Config can leave it out or fill a placeholder marked `synthetic`.
- Two different values for one field count as a contradiction. Values stay consistent within a conversation.
- Each field records its source as an argument, a turn and span, inferred from behaviour, or synthetic.

### Prompt reconstruction

The prompt is built per corpus from its train split, after the catalog is frozen, so it can name real tools. It is assembled from three kinds of evidence.

- Goal: what the customer wants, as a verb from a configured list and an object.
- Steps: what the agent does, in order. Each step is a verb and an object. The verb is one of a configured list, with defaults `ask_for`, `call`, `inform`, `decide` and `close`. The object of `ask_for` is a semantic type, as in `ask_for: order_id`. The object of `call` is a tool in the frozen catalog. The object of `inform` or `decide` is a policy or a tool result field. `close` has no object.
- Policy: a rule the agent states. Each policy has a condition, a consequence, a quote and the index of the turn it came from.

One prompt holding every goal's steps and policies would be long, and most of it would not apply to a given call. The prompt is therefore split in two. The agent gets a base prompt at the start and loads goal-specific instructions during the call. The base prompt holds the role, voice rules from config, tone, the steps that open and close most goals, tool rules, policies seen across several goals, and a one-line list of goals. A pipeline tool, `load_workflow(goal)`, returns one goal's workflow and its specific policies. Injection places a call to it once the customer's problem is clear, and again if the customer raises another issue.

1. The model extracts each train conversation's goal, the agent's steps, and its policy statements with a word-for-word quote. Code checks the quote. Code also checks that each step's object exists as a semantic type, a catalog tool, a policy or a result field, and drops a step that fails. Tone is measured in code.
2. Code merges the extracted goals into one list per corpus. Two goals with the same verb become one when the embeddings of their objects are closer than a configured similarity. The merged goal takes the most frequent wording.
3. Code groups conversations by goal. For each goal it lines up the step sequences of its conversations and keeps the most common order. A step present in most conversations is required and the rest are optional. Code keeps a policy only if enough conversations support it, and it extracts the numbers inside policies. A policy supported under several goals goes in the base prompt, and a policy seen under one goal goes in that goal's workflow.
4. A goal can have branches. When its conversations fall into separate step sequences and each passes the support threshold, each sequence is kept as a branch under a `decide` step. The branch condition is the policy condition or tool result field that separates one branch's conversations from the others. If nothing separates them, the most common sequence stays and the others are dropped.
5. Code moves shared steps to the base prompt. The leading steps that at least a configured share of goals have in common become its opening section, and the trailing steps they have in common become its closing section. These steps are removed from the workflows. The agent's turns before a workflow loads are then covered by the base prompt.
6. Conflicting policies become conditional rules if a condition in the data separates them, else the clear majority wins, else both are dropped.
7. Code fills template files. One template is the tool rules section of the base prompt, which states the rules that injection and the contradiction check already enforce on the data. Call `load_workflow` once the customer's problem is clear, and again if the customer raises another issue. Take every tool argument from earlier in the conversation. Never state a value that disagrees with a tool result. Optional model smoothing is off by default and followed by a check that every policy and number survived.
8. The base prompt and each workflow are capped at a share of the maximum sequence length, and the lowest-support policies go first when over.
   Before the text is written, the prompt steps named in `prompt.steps` run in order on the goals and policies. Each is a plug-in class, like a catalog step.

   - `merge_goals` joins two goals that call the same set of tools and whose names are close by embedding, such as `get_refund` and `check_refund`. The larger goal keeps its name, and the steps are derived again from the conversations of both.
   - `policy_rules` has the model restate each policy quote as one sentence about customers in general. A quote the model does not take for a company rule is dropped. So is a rule that speaks as the agent, changes a number or strays from the quote by embedding.
   - `goal_descriptions` has the model write one sentence per goal that starts with "The customer". The goal list of the base prompt and goal detection use it.

   Two rules keep step names specific. A customer value of a type listed in `prompt.vague_types`, such as `id` or `date`, becomes an "ask for" step only when a tool took it as an argument, and the step is named after that argument. In the catalog, a label that only names its type, such as "date", takes the most frequent specific label of that type that the call does not have yet.

   After a `call` step, the workflow tells the agent which result fields to pass on. A field that human agents state after most calls is always told. A rarer one is told only when the customer asks, unless the tool has no commonly stated field, in which case it is offered as the answer.
9. A refinement loop replays on 20% of train held back. The generator proposes edits from the replay misses. An edit adds a policy, drops a policy, reorders a step or switches a step between required and optional. An added policy must cite a quote, as in step 1. The loop keeps an edit only if it beats the bootstrap noise, and it stops after 3 rounds.

Goal detection scores each goal at every customer turn. The generator picks one goal from the corpus's goal list, or `none`, a configured number of times. Each pick uses its own seed derived from the run seed. A goal's score is the share of picks it got. Above the load band the workflow loads, in the wait band the pipeline checks again at the next customer turn, and at the end an ambiguous goal drops the conversation while an unknown goal keeps the base prompt and is tagged `goal: unknown`. The bands and end actions are config values. `load_workflow` is left out of catalog scoring.

```yaml
goal_detection:
  picks: <set from the first dev run>   # how many times the generator picks a goal per turn
  bands:                     # checked at each customer turn
    load:   {min: <tuned on dev>}   # top goal at or above this, so inject load_workflow here
    wait:   {min: <tuned on dev>}   # between wait and load, so check again at the next customer turn
  at_conversation_end:              # the goal never reached the load band
    ambiguous: drop                 # two goals score close together
    unknown:   base_prompt          # no goal fits
  max_unknown_share: <tuned on dev> # cap on goal: unknown conversations in the export
```

A wrong policy in the prompt would make the contradiction sanitizer change correct human turns. The sanitizer therefore acts only on policies that passed the quote check and the support threshold.

## Sanitization

A sanitizer checks or rewrites agent turns so the data is consistent and can be spoken. Sanitizers and pre-cleaners share one interface, `apply(conv, ctx)`, which returns the changed conversation or a drop with a reason. A sanitizer also declares `applies(conv, ctx)`, for example true only when the conversation has tool calls or an agent turn holds a money value.

Sanitizers work at three scopes. Voice formatting works on one turn. The contradiction check works on one conversation, because a turn is compared with tool results and earlier turns. The repetition cap works on the whole dataset, because it counts phrasings across conversations.

Sanitizers run after injection, because the contradiction checks need the reconstructed prompt and the tool results. Each dataset class declares a default pool and the run config can add, remove or retune sanitizers. Each sanitizer declares `applies(conv, ctx)`, which code computes from observable facts, and every run and skip is logged. No model chooses which sanitizers run.

The default order is a config value.

1. Contradiction repair.
2. Voice formatting and number readout.
3. Contradiction recheck on every rewritten turn.
4. Repetition cap across the dataset.
5. Drop report, with every dropped turn or conversation, its stage and its reason.

### Contradiction check

Code compares typed values first. An agent turn saying "$50" when `result.amount` is 54 is caught without a model, and a single wrong value is fixed by swapping in the tool result's value. Policy contradictions that code cannot compare go to the model as a narrow question and a constrained rewrite. The sanitizer acts only on policies that passed quote grounding and the support threshold. The report shows the share caught by code and by the model.

A contradicting turn gets up to `max_rewrites` rewrites, default 1, each followed by the recheck. If it still fails, the conversation is dropped. A drift guard limits how far a rewrite may move from what the human agent said. It compares each rewrite with the original human turn and never with the previous rewrite, so small changes cannot add up unnoticed. It has two measures. Word similarity from `difflib` catches changed wording. Embedding similarity on the CPU catches changed meaning, so a correct rephrasing with different words still passes. A rewrite must pass both, and either measure can be switched off. A rewrite that drifts too far counts as failed even if the contradiction is gone.

The guard covers contradiction rewrites only. Voice rewrites change the wording a lot by design, so a guard there would reject most of them. They still go through the contradiction recheck.

### Voice fixes

| Problem | Fix |
| --- | --- |
| Numbers, money, times, dates | Converted to words in code with `num2words`. `voice.numbers` defaults to `spoken`, and ids and phone numbers are read the way people say them. |
| Emoji, markdown, all caps | Stripped or lowercased in code, keeping a configured list of acronyms |
| URLs and chat-only phrasing | Model rewrite, such as "I'll email you the details", then the contradiction recheck |
| Turns over the word limit | Model rewrite that shortens them |
| Casing | Sentence case in code, as a config switch |

A turn that still fails the voice check stays as context and is not trained on. Config can drop the conversation instead.

### Repetition cap

Only 59% of ABCD agent turns and 55% of Taskmaster-2 agent turns are distinct, and the 15 most common ABCD agent turns make up 10.7% of them. Repeated turns beyond the cap stay in their conversation as context but are not trained on, so no conversation is broken or dropped. Two turns are grouped if they match after entities become placeholders or if their embeddings are close. No group may exceed a set share of trained agent turns.

A conversation's decision signature is its goal, its tool call sequence and its result outcomes. A rare signature is protected, so the cap never removes training from its turns. Caps apply per corpus by default. Rewriting extra copies into varied wording is an option that is off by default.

## Export

One example is one whole conversation in OpenAI-style JSONL, with `messages` and `tools`. The selected prompt runtime can also write a fully rendered text version.

```json
{"meta": {"corpus": "abcd", "id": "abcd:3592", "split": "train", "goal": "return_item"},
 "tools": [ ... ],
 "messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "Hi, I need to return an item."},
  {"role": "assistant", "content": "Sure, can I get your full name?"},
  {"role": "user", "content": "Crystal Minh"},
  {"role": "assistant", "tool_calls": [{"function": {"name": "pull_up_account", "arguments": {"customer_name": "Crystal Minh"}}}],
   "meta": {"inferred": true}},
  {"role": "tool", "content": "{\"found\": true}", "meta": {"inferred": true}}
 ]}
```

- The model learns from assistant messages only, speech and tool calls including `load_workflow`. An assistant message marked `meta.loss: false` by the repetition cap, the voice check or a split overlap is context only.
- Every processed conversation is exported and tagged with its split, so whoever trains can keep dev and held-out out.
- A `context` turn is exported as a `user` message that starts with its speaker label.
- Token counts are exact. The target model's chat template, tools included, is applied with Hugging Face `transformers`, and the tokenizer defaults to Qwen3's.
- `export.max_tokens` defaults to 8,192 and can be set per corpus. The base prompt and each workflow are capped at a share of it, 10% and 5% by default, and tool schemas get their own cap.
- An example over its limit is split into pieces at turn boundaries. Pieces share the last `export.split.overlap_turns` turns, default 4, trained only in the first piece. A workflow loaded earlier is repeated at the start of the next piece as context. A tool call stays with its result, and a piece starts at a customer turn.

The main output is one combined file with all corpora shuffled together under a fixed seed and tagged with their corpus. Each corpus contributes in proportion to its processed size, an optional per-corpus cap is off by default, and per-corpus files are written alongside for inspection. The training setup must allow the largest per-corpus limit, which the export report states. Dialogue alone is short, about 270 to 350 tokens at the median by a rough estimate, so prompt and tool schemas will make up most of each example.

## Prompt runtimes and plug-ins

A prompt runtime turns a prompt spec, a history and a tool catalog into model input, and parses the output back into an action. Another team's runtime plugs in through config without any change to the pipeline.

```python
class PromptRuntime(ABC):
    def __init__(self, **options): ...
    def render(self, spec: PromptSpec, history: list[Turn], tools: list[ToolSpec]) -> ModelInput: ...
    def parse(self, output: ModelOutput) -> Action: ...

# ModelInput:  chat messages with optional native tool schemas, or one prompt string
# Action:      Speak(text) | CallTool(name, args) | Invalid(reason, raw)
```

|  | `json_tools`, the default | `xml_tags`, a second example |
| --- | --- | --- |
| Tools | JSON schemas through Ollama native tool calling | Plain text in the system prompt |
| Model reply | Native tool calls or text | `<say>...</say>` or `<call name="...">{json}</call>` |
| Loaded workflow | A `role: tool` message | A system message inserted at that point |
| Parsing | Tool calls become `CallTool`, text becomes `Speak`, `<think>` blocks removed | Regex for the tag, JSON checked against the tool schema |

Runtimes are used wherever the model acts as the agent. That covers replay, the prompt and data agreement check, replay in the refinement loop and the optional rendered export. The pipeline's own steps call the model client directly with structured output. An unparseable reply counts as a miss, is logged, and adds to a parse failure rate per runtime. Retries default to 0. A conformance test suite checks any runtime on a fixed history, a set of known replies and a render then parse round trip.

Every plug-in kind loads the same way. That covers datasets, cleaners, sanitizers, structural signal rules, catalog steps, prompt steps, semantic type handlers and runtimes.

The stages themselves have no corpus-specific code. What differs for one corpus goes in its config entry. Next to its dataset, cleaners and split, an entry of `corpora` can hold `placement`, `catalog` and `prompt` blocks with the keys that differ for that corpus, such as its own list of label sources or catalog steps. A block is merged over the global section of the same name. Config names a plug-in by a built-in short name, by an import path such as `their_pkg.module:TheirRuntime`, or by an entry point name from an installed package.

## Evaluation

Evaluation has three layers. Replay checks whether a model given the reconstructed prompt behaves like the human agent, reference scores check tool extraction where a corpus has annotations, and output checks judge the final dataset with no reference at all. Dev is used for tuning and held-out is scored once at the end.

### Replay

- The model gets the prompt, the tools and the history up to each agent turn in dev and held-out, and predicts the next action through the selected runtime. An action is either speech or a tool call.
- Replay runs twice, once with the injected calls in the history and once on the raw history, which separates prompt errors from injection errors.
- Where the human used a tool and then spoke, the tool call is the target first and the speech next.
- The judge sees the last few turns plus both utterances and gives a binary match verdict. A person labels a small sample of dev turns, 30 by default, spread across the stratification groups. Agreement between the judge and that person is reported as accuracy and Cohen's kappa.
- A generic one-line prompt with the same catalog is the baseline.
- A third arm replays with the base prompt and no workflows. Its gap to the full prompt shows what the workflows add.
- Scores are also reported per goal, so a weak workflow is not hidden in the average.
- Every score gets a bootstrap interval over conversations. The conversations are resampled with replacement many times, and the interval is the range the score falls in. Dev and held-out are small, so a score without an interval would look more certain than it is.

Cohen's kappa is agreement corrected for the agreement two labellers would reach by chance. It shows whether the judge can be trusted on the turns nobody labelled by hand.

### Tool extraction

Every corpus gets the judge-labelled reference and the output checks. A hand-labelled set is added when someone provides one, and reference scores when the dataset class supplies a reference scorer. Scores are placement precision and recall, tool name match, argument precision and recall, and result agreement.

| Corpus | References |
| --- | --- |
| ABCD | The annotated actions, which give placement, tool name and argument scores, plus catalog coverage of ABCD action types |
| Taskmaster-2 | A catalog check against slot families, a slot-based reference, 20 to 30 hand-labelled conversations, and the judge-labelled reference checked against the hand labels. Reported in a separate table. |
| Any other corpus | The judge-labelled reference, plus hand labels or a reference scorer when available |

The reconstructed tool names will not match a corpus's own action names, so they are mapped before scoring. ABCD has separate actions such as `search-jeans` and `search-shirt` that the catalog will probably merge into one tool. A one-to-one mapping pairs each tool with one reference action. A many-to-one mapping lets several reference actions share a tool. ABCD actions store values without argument names, so arguments are compared as sets of normalized values.

Tool names are mapped to reference names on train and scored both one-to-one and many-to-one. Placement is scored at the exact position and within one turn. The judge labels reference calls from the whole conversation with several attempts and a majority vote.

### Component checks

Where a corpus's metadata uses allow, three checks score parts of the pipeline. Entity extraction recall measures how many true values the detector finds with the right type. A contradiction detector test set holds turns that disagree with the reference data. Tool result realism compares generated results with the reference data. On ABCD the scenario supplies all three, and Taskmaster-2's slot spans supply entity truth.

### Output checks

These run on the final export of every corpus and are written to a scorecard per run.

- Structure: every call and result matches its schema, every argument appears earlier, and every call comes before the turn that uses it.
- Missed calls: the placement cascade rerun on the final data.
- Remaining contradictions: the contradiction check rerun, with the judge on the model-checked part.
- Prompt and data agreement: replay on the final data itself.
- Voice quality, variety and coverage before and after the cap, faithfulness to the original, and token lengths.
- A sampled quality rating by the judge, checked against a small hand-labelled set.

On ABCD, settings are also calibrated against the annotated actions on dev and compared with judge-based calibration. Similar settings are evidence that judge-based calibration works on corpora without annotations. This is tuning on dev scores, the ordinary use of a dev split. The actions still never enter reconstruction or injection as input.

### Unseen corpora

The shipped defaults must work on a corpus nobody tuned them on.

- Tuning corpus: settings are tuned on ABCD dev only. Taskmaster-2 runs on the shipped defaults, and its scores are reported next to ABCD's.
- Blind corpus: a third corpus runs through `map` and `run` after each build step and is never tuned on. Which corpus this is has not been chosen yet.

A corpus without annotations gets a one-screen run summary at the end of the run. It shows calls per conversation, the drop rate, the share of `goal: unknown`, the share of `null` result fields and three rendered examples. A value outside its configured range is flagged.

## Determinism and reproducibility

A rerun from the cache is exact. A cold rerun is very close but not guaranteed identical, because GPU arithmetic can differ between runs even at temperature 0.

| Source of randomness | Control |
| --- | --- |
| Model sampling | Temperature 0 and a fixed seed by default, one request at a time per server, `num_ctx` fixed |
| Several model servers | Work split by conversation, results sorted by id before use, cache keyed by the request |
| Model weights behind a tag | Model digest and Ollama version recorded in the manifest |
| Qwen3 thinking mode | Off by default. Where on, it uses Qwen's recommended sampling and relies on the cache. |
| Sampling of conversations, label samples, few-shot examples | One seeded generator per purpose, seeds in the manifest |
| Python set and dict order | Sort by id before every iteration, `PYTHONHASHSEED` set |
| Embeddings | CPU, cached and rounded |
| Label model, classifier, clustering | Majority-vote init, fixed `random_state`, stable sorts with fixed tie-breaks |
| Review of per-corpus files | Automatic checks with seeded resamples |
| Data, packages, tokenizer | SHA-256 of raw files, `uv.lock`, tokenizer pinned by hash |

The response cache of a run can be compressed and shipped with its outputs. Anyone with that cache can then repeat the run exactly without calling a model.

### Configuration

Config is YAML validated with `pydantic`, and an unknown key is an error. Layers apply in order, each overriding the last.

1. Shipped defaults.
2. A profile, chosen with `--profile`. A model profile sets context length, thinking mode and temperature, and the `smoke` profile below sets up a quick trial run.
3. A corpus override in `corpora/<corpus>.yaml`, such as its metadata uses, `export.max_tokens` or its sanitizer list.
4. The run config, a YAML file passed with `--config`.
5. Command-line overrides, passed with `--set key=value`.

Settings ship with defaults. Calibration is a switch that tunes the review thresholds, the uncertainty band and the drift limits per corpus against its judge-labelled dev reference. Every run writes its resolved config to the run directory and its hash to the manifest. Model prompts are template files named in config.

A shipped `smoke` profile runs small splits, skips the refinement loop, the baseline and the base prompt arm, and replays once. It prints an estimate of the model calls before it starts. It is the first run on any new corpus.

### Repository

The code is MIT. Raw datasets are not committed, a script downloads them and `data/raw/` is ignored. Exported samples carry a `NOTICE` with Taskmaster-2's CC BY 4.0 attribution.

## Walkthrough: one conversation end to end

ABCD conversation 3592 is a customer returning jeans bought more than 90 days ago. The agent refuses and escalates to a manager. Tool names below are examples of what reconstruction could produce, since the real catalog is learned from train.

```text
agent    | Hi!
agent    | How can I help you?
customer | Hi! I need to return an item, can you help me with that?
agent    | sure, may I have your name please?
customer | Crystal Minh
agent    | thanks, may I ask the reason for the return?
action   | Account has been pulled up for Crystal Minh.
customer | I got the wrong size.
agent    | ok, may I have your username, email address and order ID please?
customer | Username: cminh730
customer | cminh730@email.com
customer | Order ID: 3348917502
action   | Purchase validation in progress ...
agent    | thanks so much! What is your membership level Crystal?
customer | I'm a bronze
agent    | ok, was the purchase made in the last 90 days?
customer | No, I bought it in November.
agent    | ok, unfortunately because it has been more than 90 days we cannot accept the return.
...
agent    | I'd just need your phone number.
customer | (977) 625-2661
action   | Details of (977) 625-2661 have been entered.
action   | The manager has been notified.
...
agent    | OK, I have let my manager know, they will give you a call.
```

1. **Load.** The ABCD dataset class removes the four `action` lines and stores them as `RefAction` entries with their turn positions, for scoring only. The customer scenario goes to `reference`, and its `flow`, `product_defect`, is the field the split is stratified by.
2. **Pre-clean.** The two opening agent turns merge into one, and the three customer turns with username, email and order id merge into one. The four stored actions keep their positions through the position map.
3. **Split.** The conversation is in ABCD's train split. Suppose it is one of the 40 train conversations picked for the end-to-end slice, so it goes through injection, sanitization and export.
4. **Entities.** Code tags `Crystal Minh` as `person_name`, `cminh730` as `id`, the email as `email`, `3348917502` as `id`, `(977) 625-2661` as `phone` and "90 days" as `duration`.
5. **Goal.** After "I need to return an item" the return goal scores in the load band, so `load_workflow(goal="return_item")` is injected before the agent's next turn. Its result carries the return workflow and the 90-day policy.
6. **Placement.** Three signals fire. The customer gives a name and the agent moves on, the customer gives identifiers and the agent moves on, and the agent reports "I have let my manager know" as done.
7. **Tool and arguments.** Each call picks a tool from the frozen catalog and arguments from the extracted entities. For example `pull_up_account(customer_name="Crystal Minh")` and `validate_purchase(username="cminh730", email="cminh730@email.com", order_id="3348917502")`.
8. **Results.** The agent proceeds after each lookup, so `found` and `valid` are `true`. The agent asks the customer about the 90 days, so the purchase date was not on screen and `purchase_date` is `null`. "I have let my manager know" gives the escalation result.
9. **Contradiction check.** The refusal matches the 90-day policy in the loaded workflow, and no stated value disagrees with a result. Nothing is rewritten.
10. **Voice fixes.** "ok, may I have…" becomes "Ok, may I have…". "more than 90 days" becomes "more than ninety days".
11. **Repetition cap.** The greeting falls in a large group and may be marked `meta.loss: false`. The decision signature, a return refused and escalated, is checked for rarity first, and a rare signature keeps all its turns trained.
12. **Export.** One example with the base prompt, the tools, every turn, the injected calls and results marked `inferred`, and `meta` holding corpus, id, split and goal.
13. **Evaluation.** Replay and scoring run on dev and held-out, so this train conversation is exported and not scored. For a dev conversation, replay would run at every agent turn. The injected calls would be compared with stored actions such as `pull-up-account`, `validate-purchase`, `enter-details` and `notify-team` for placement, tool name and argument values.

## Usage vignettes

The six runs below go from the least a user has to do to the most a user can change. `corpus-prep` is the pipeline's command-line tool, and `uv run` starts it inside the project's Python environment. Its subcommands are the four steps in Adding a corpus. Acme is a made-up corpus. The config layers, `--profile`, `--config` and `--set` are described under Configuration.

### 1. Minimal: a built-in corpus with all defaults

```bash
uv run corpus-prep run --corpus abcd
```

`run` builds any missing per-corpus file first, so this one command maps, discovers signals, reconstructs the catalog and prompt, injects, sanitizes, exports and evaluates. Everything uses shipped defaults, and the two built-in corpora ship with their corpus files. The run directory holds the combined JSONL, the scorecard, the review report, the drop report and the resolved config.

### 2. A new corpus with no code

A JSONL file of conversations whose speakers are `rep` and `caller`, plus a ticket category per conversation.

```yaml
# corpora/acme.yaml, written by the user
path: data/raw/acme.jsonl
split:
  stratify_by: ticket_category
```

```bash
uv run corpus-prep map --corpus acme
uv run corpus-prep run --corpus acme --profile smoke
uv run corpus-prep run --corpus acme
```

```yaml
# mappings/acme.yaml, proposed by map
fields: {speaker: speaker, text: text}
roles: {rep: agent, caller: user}
modality: speech
metadata:
  ticket_category: {type: enum}
```

`map` reads `path` from the corpus file and takes a sample of the raw file. It writes the mapping file and prints the role map and two rendered conversations to check. `GenericDataset` loads the file with no code. The second command is a trial run with the `smoke` profile, which uses small splits and skips the slow optional steps. It ends with the run summary, which shows calls per conversation, the drop rate and three rendered examples. If those look right, the third command starts the full run. The corpus file is the user's own and `map` never changes it. Here it tells the split to balance on the ticket category. A user who needs only `path` can skip writing the file and run `map --corpus acme --path data/raw/acme.jsonl`, which creates it. Acme has no annotations, so evaluation uses the judge-labelled reference and the output checks, and the scorecard marks the reference scores as not available.

### 3. A new corpus with its own format and reference data

The raw files record the agent's system actions as lines between the turns. A mapping file cannot move those lines out of the transcript, so this corpus needs a small dataset class.

```python
class AcmeDataset(BaseDataset):
    def _read_raw(self): ...
    def _to_conversation(self, raw): ...   # emits RefAction entries into reference
    reference_scorer = AcmeActionScorer    # scores the pipeline's calls against Acme's actions
```

```yaml
# corpora/acme.yaml
path: data/raw/acme/
loader: "acme_pkg.datasets:AcmeDataset"
```

The corpus file names the class by import path, and the pipeline is unchanged. `map` still runs. It proposes the modality and the metadata types, and it proposes the roles only if the class did not set them. The actions never reach reconstruction or injection, and evaluation adds tool name match and argument precision and recall against them.

### 4. Tuning one corpus and one model

Acme's conversations are long, so its examples need a larger token limit. Its text-to-speech engine reads digits correctly on its own, so numbers stay written as digits. One run also allows a second contradiction rewrite.

```yaml
# corpora/acme.yaml, the corpus override layer
export: {max_tokens: 32768}
voice: {numbers: written}
```

```bash
uv run corpus-prep run --corpus acme --set sanitizers.contradiction_repair.max_rewrites=2
```

Only Acme gets the longer limit and written numbers. The command-line override applies to this run only, and the resolved config in the run directory records all three changes.

### 5. Several corpora in one run

```yaml
# run.yaml
corpora: [abcd, taskmaster2, acme]
export:
  mixing: {max_share: {abcd: 0.5}}
```

```bash
uv run corpus-prep run --config run.yaml
```

Each corpus is split, mapped and reconstructed on its own, and keeps its own catalog and prompt. The combined export shuffles all three with a fixed seed and caps ABCD at half the examples. Per-corpus files are written alongside.

### 6. Maximal: every extension point in use

```yaml
# run.yaml
corpora: [abcd, acme]
models:
  generator: qwen3:4b
  labellers: [qwen3:4b, gemma3:4b]
  judge: llama3.1:8b
calibration: {enabled: true}
thinking: {tool_choice: true, arguments: true}
runtime: {name: other_team_runtime, options: {style: compact}}
sanitizers:
  add: ["acme_pkg.sanitizers:BrandNameCheck"]
repetition_cap: {rewrite_extra_copies: true}
results: {missing_field: synthetic}
evaluation: {hand_labels: data/labels/acme_dev.jsonl}
```

```bash
uv run corpus-prep run --config run.yaml
```

Each line of the file changes one thing. The runtime comes from another team's installed package through an entry point, and a custom sanitizer loads by import path. Calibration tunes the review thresholds, the uncertainty band and the drift limits per corpus against the judge-labelled dev reference. Thinking is on for the tool choice and argument steps, which then rely on the cache for exact reruns. Extra copies of repeated phrasings are rewritten through the drift guard. Missing result fields get placeholders marked `synthetic`. The hand-labelled Acme set adds a reference and a check of the judge. The four fixed guarantees in the design principles stay on in every vignette, because no config key switches them off.

## Build order and open values

The build starts with the parts that need no model, then puts measurement in place before the stages it measures. Step 3 is the first one that needs Ollama.

1. Conventions, `BaseDataset`, `GenericDataset`, the ABCD and Taskmaster-2 datasets and their mapping files, and entity extraction with the span picker.
2. Splits and manifest.
3. Model client, config layering and the plug-in loader.
4. Evaluation harness, with reference-free scores for every corpus and reference scores where annotations exist.
5. Signal discovery and the placement cascade.
6. Catalog reconstruction.
7. Tool call injection and tool results, tuned against ABCD dev.
8. Prompt reconstruction, replay, the judge and the hand-labelled check.
9. Sanitizers, export, runtimes, the end-to-end run and the write-up of the results.

From step 2 on, each step is also run on the blind corpus through `GenericDataset` before the next step starts.

Steps 5 to 7 carry most of the work. These values are set from the first runs.

| Value | Set from |
| --- | --- |
| Drift limits for word and embedding similarity | Rewrite scores on dev |
| How many earlier turns the judge sees, output check thresholds | The first dev run |
| Goal picks per turn, band limits, ambiguity gap, cap on unknown goals, goal merge similarity, share of goals a step needs to count as shared | The first dev run |
| Prompt and workflow budget shares, tool schema cap | Token counts of the first export |
| Split fractions and caps, the corpus size below which steps are skipped | The first runs on the blind corpus |
| How many raw records `map` samples | The first runs on the blind corpus |
| Ranges for the run summary flags | The first dev run |
| Which corpus is the blind corpus | Not chosen yet |
