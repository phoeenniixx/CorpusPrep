# Corpus prep

A pipeline that turns human support transcripts into a supervised fine-tuning dataset for a voice agent that calls tools.

The full design is in [DESIGN.md](DESIGN.md). This file describes the MVP, which is the version in this repository.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with a GPU of 6 GB or more.

```
uv sync
ollama pull qwen3:4b
ollama pull nomic-embed-text
uv run python scripts/download_data.py      # ABCD and Taskmaster-2 flights, about 60 MB
uv run corpus-prep run --run-id first
```

The run writes everything under `runs/first/`.

- `export/combined.jsonl`: the training examples, one conversation per line, in OpenAI chat format with tool calls.
- `export/<corpus>.jsonl`: the same, one file per corpus.
- `summary.txt`: counts per corpus, the reasons calls were left out, and three examples written out.
- `catalog/<corpus>.json` and `prompt/<corpus>.json`: the tools, goals, steps and policies learned from the corpus.
- `drop_report.jsonl`: one line per flagged turn that got no call and per conversation dropped.

Model answers are cached in `cache/`, so a second run with the same config sends nothing to the model. Settings live in `config/default.yaml`. Change them with a file (`--config my.yaml`, only the keys that differ) or one at a time (`--set placement.label_sample=300`).

Each stage also runs alone, and builds the stages before it if they are missing.

```
uv run corpus-prep prepare       # load, clean, split, tag entities
uv run corpus-prep discover      # learn where tool calls go
uv run corpus-prep reconstruct   # build the tool catalog and the prompt
uv run corpus-prep inject        # put tool calls into the conversations
uv run corpus-prep run           # all of it, then sanitize and export
```

Tests run one file at a time, for example `uv run pytest tests/test_injection.py -q`.

To use another corpus, see [Adding a corpus](#adding-a-corpus). To run on Kaggle, see [Running on Kaggle](#running-on-kaggle).

## MVP design

The MVP runs the full path from raw transcripts to exported JSONL on a small part of both corpora. It uses one language model and has no evaluation stage. A full run must finish on two Kaggle T4 GPUs in under 9 hours.

Terms such as placement, catalog and workflow are defined in the key terms table of DESIGN.md.

### Scope

| | ABCD | Taskmaster-2 |
| --- | --- | --- |
| Use cases | The `product_defect` and `account_access` flows | Instruction ids `flight-12` and `flight-6` |
| Conversations available | 863 and 847 in the train split | 474 and 355 |
| Train for signal discovery | Up to 500 | Up to 500 |
| Train for catalog and prompt reconstruction | 100 | 80 |
| Export slice | 100 | 60 |

The two ABCD flows cover returns and refunds, and account recovery. Agents in both flows pull up the account and verify identity, so catalog merging gets tested on tools that two use cases share. The two Taskmaster-2 ids are the largest groups in that corpus.

The flow and the instruction id select which conversations enter the run. No reconstruction or injection step reads them, which is how the split already treats its stratification field.

Signal discovery gets more train conversations than reconstruction because it makes no generator calls. The export slice holds 160 conversations, inside the 100 to 200 the brief asks for.

### Models

| Role | Model | Runs on |
| --- | --- | --- |
| Generator | `qwen3:4b`, thinking off | One Ollama server per T4 |
| Embeddings | `nomic-embed-text` | CPU |

The generator answers every model question in the pipeline, and it is also the one labelling model for placement. The model name is a config value, so `qwen3:8b` is a one-line change if the timing run leaves room.

The embedding model serves the placement classifier only. It is not a language model and produces no text.

Entity extraction also uses spaCy's `en_core_web_sm` on the CPU to find names and proper nouns. It tags about 32,000 turns in under 30 seconds.

The MVP has no judge. In the full design the judge only scores, and the MVP has no evaluation.

### Placement

Placement keeps every label source of the full design and uses one labelling model where the full design has two.

| Part | MVP |
| --- | --- |
| Structural rules in code | Kept |
| Seed phrases from config | Kept |
| Patterns mined per corpus | Kept, with the precision and support thresholds |
| Labelling models | One, the generator. It labels a sample of about 1,500 train agent turns per corpus. |
| Label model | A weighted vote. Dawid-Skene stays in the code as a config option. |
| Logistic regression over embeddings | Kept |
| Cascade | Kept |

The label model is a vote with no fitting. A turn nobody voted on gets no call. A yes vote counts 1 and a no vote counts 0.25, because a no source reads how a turn is worded and an agent often looks something up and then only asks the next question.

Dawid-Skene is not the default. It learns each source's reliability from how often sources vote on the same turn, and these sources rarely do. On ABCD it split the turns into greetings and everything else and labelled 85% of them as needing a call.

The labelling model does not answer yes or no. It says what kind of message the turn is, from a list of seven. Two kinds vote yes, a report of system information and a report of a finished action. A greeting or closing votes no, and the other kinds abstain. Asked the open question, `qwen3:4b` said yes on 63% of ABCD turns where the recorded actions give 37%.

The cascade works as in the full design. Sources that discovery measured as precise decide first, then a confident classifier score. A turn whose score falls in the uncertainty band goes to the generator with the same question the labelling model gets.

The labelling model and that last question are the same model, so the last step repeats the labeller's mistakes. The full design's second labelling model would cover this and is left for later. The agreement check needs proposals from two model families and is left out with it. The resample stability check on mined patterns is code only and stays.

ABCD records the agent's actions, which the pipeline never reads. Scored against them by hand, with 300 labelled turns in place of 1,500, placement gives these numbers.

| | Agent turns | Share flagged | Flagged turns next to a recorded action | Recorded actions with a flagged turn next to them |
| --- | --- | --- | --- | --- |
| Train labels | 3,974 | 40% | 90% | 94% |
| Cascade on dev | 264 | 44% | 79% | 90% |

The recorded actions put a call before 37% of agent turns. Taskmaster-2 has no recorded actions, so its placement is not scored.

### Stages

| Stage | In the MVP | Left for later |
| --- | --- | --- |
| Datasets | `BaseDataset`, the ABCD and Taskmaster-2 classes with roles set in code, the pre-cleaners, `validate()` | `map`, `GenericDataset`, mapping files |
| Splits | A seeded split per corpus and `manifest.json` | Stratification on several fields |
| Entities | One handler per semantic type. Most are a regex. Names and proper nouns come from spaCy's small English model on the CPU. Lowercase category words are not entities. The catalog step learns them per tool. | A model span picker at extraction time |
| Catalog | Describe, group, name and the support threshold. Typed inputs are picked from the values said since the call before and typed outputs from the new values after the call. Category words such as "economy" or "shipped" come as quotes that code checks word for word, and they become `enum` fields that carry the values seen in train. Object words are merged by embedding similarity. A pair the embeddings leave open is merged when its calls take the same inputs. Two verbs that the model uses for one act count as one (`catalog.same_operations`, shipped with search as look up). Two argument labels of one type that no call has together become one argument. A result field is kept only if the agent states a value for it after at least 30% of the tool's calls (`catalog.min_result_fill`), measured with the code that later fills results. Three checks then prune the catalog. A tool must reach the support threshold in half of 20 resamples of the conversations. Tools that the model gives one name are merged. In the pick-back test the model sees three turns of each tool and picks a tool from the catalog, and a tool it takes for another one joins that one, while a tool it places nowhere is dropped. | Merging of tools over the cap |
| Prompt | One model call per conversation gives the goal and the sentences in which the agent states a policy, which code checks word for word. The rest is code. Steps are read off the data, where a customer's first value of a type is an "ask for" step and a turn the catalog tied to a tool is a "call" step. After a call step the workflow says which result fields to tell the customer. A field that human agents usually state is always told, and a rarer one only when the customer needs it. Steps that most goals open or close with move to the base prompt. A policy is a statement that agents of several conversations make in about the same words, and the prompt keeps the agents' wording. One stated with different numbers is kept only when one number has a clear majority. The base prompt and each workflow have a length cap, and the least supported policies are cut first. Steps are ordered pair by pair, so a call comes after the step that asks for its argument. Two ask steps that almost never share a conversation become one step with a fallback. One model call per goal rewords the steps, and code keeps the rewording only if no step, tool name, value or number was lost. | Branches on tool results and policies, and the refinement loop |
| Goal detection | One generator call per conversation, which returns the goal and the customer turn where it becomes clear | Repeated picks and bands |
| Injection | All four constrained steps, with every call marked `inferred`. The model picks the tool from the catalog's names, and each argument and result value from a closed list of values in the conversation. A call sits on the agent turn it comes before, in `turn.tool_calls`. One value fills one argument of its type. A result holds only the fields the agent states a value for after the call, so it never carries `null` or a made-up value. A tool is offered for a turn only if the agent's next words state one of its result fields, or it returns nothing but `success`, or the agent reports a failure. A call that returns only `success` is not made when it would send no arguments or repeat an earlier call of the conversation. The model picks another tool only if the customer gave a new value since the last call. | A model question for calls that failed without a failure phrase |
| Sanitization | Three sanitizers in the order `sanitizers` lists them. Contradiction repair compares an agent turn with the typed result fields of the call before it. One wrong value is swapped, anything else gets one model rewrite that must then agree and pass a `difflib` drift guard, and a turn that still disagrees drops the conversation. Voice formatting is code only and speaks each entity through its semantic type. The repetition cap marks extra copies of a phrasing `loss: false`, never a turn with a tool call. Contradiction repair also checks a sentence against a policy of the conversation's goal when both carry numbers, they share none and their embeddings are close. The model says whether they disagree. Every rewrite must also stay close to the human's turn by embedding cosine. Voice formatting gives a turn with a web address or over 60 words one model rewrite, which must keep every value, and lowercases words in capitals except listed acronyms. The repetition cap joins phrasings that are close by embedding, and never caps a conversation whose goal and failed tools are rare. | Rewriting of extra copies |
| Export | OpenAI-style JSONL with one tool call per assistant message, a token check and the run summary. The token count is exact. The tokenizer named in `export.tokenizer`, by default Qwen3's from Hugging Face, applies its chat template to the messages and the tool schemas. An example over the limit is split at customer messages. A later piece opens with the loaded workflow and the last exchanges of the piece before as context, and every assistant message is trained on in exactly one piece. | Per-corpus token limits |
| Prompt runtime | `json_tools`, for the rendered export | `xml_tags` and replay |
| Config | Defaults in `config/default.yaml`. A file passed with `--config` overrides only the keys it has, and `--set key=value` overrides one value. | Profiles and per-corpus files |
| Evaluation | None | Replay, reference scores, the judge and the output checks |

The four fixed guarantees stay on. They are the leakage rule, the `inferred` mark, schema validation of tool calls and the check that every argument value appears earlier in the conversation.

The repetition cap groups turns that match after entities become placeholders. An example over the token limit is split, and dropped only if one exchange is over the limit on its own, which is logged in the drop report.

The run summary is code only. It prints calls per conversation, the drop rate, the share of tool calls that return nothing but `success` and three rendered examples, which is the only view of output quality the MVP has.

### Time budget

The figures below are estimates and no run has measured them yet.

| Step | Generator calls per conversation | Conversations | Calls |
| --- | --- | --- | --- |
| Placement labelling | One per sampled turn | About 1,500 turns per corpus | About 3,000 |
| Catalog and prompt reconstruction | About 10 | 180 | About 1,800 |
| Injection and sanitization | About 20 | 160 | About 3,200 |

That is about 8,000 calls. At an assumed 2 to 4 seconds per call on a T4, spread over two servers, the run takes 3 to 4 hours.

A smoke run of 10 conversations on Kaggle comes first and measures the real time per call. The slice sizes and the choice between `qwen3:4b` and `qwen3:8b` are set from that number.

On a laptop RTX 4050 one placement question takes about 0.6 seconds, and 300 of them took just under 3 minutes with the model reloads counted.

Ollama's server keeps the state of past prompts in RAM, about 45 MB per request with `qwen3:4b`, and reached 6.3 GB in one early run. The client therefore unloads the model every 25 requests (`models.unload_every`), after the long catalog prompts reached about 5 GB at 50. At 25 the server stayed near 1 GB during injection. The reload takes a few seconds.

The model client caches every response on disk. A Kaggle session that stops early resumes from the cache without repeating calls.

### Running on Kaggle

1. Create a notebook. Set the accelerator to GPU T4 x2 and turn Internet on.
2. Clone and set up. The script installs Ollama, starts one server per GPU, pulls both models, installs the package and downloads the two corpora.

   ```
   !git clone https://github.com/phoeenniixx/CorpusPrep.git /kaggle/working/repo
   %cd /kaggle/working/repo
   !bash scripts/kaggle_setup.sh
   ```

   For a private repository, save a GitHub token as the notebook secret `GH_TOKEN` and clone with it.

   ```
   from kaggle_secrets import UserSecretsClient
   token = UserSecretsClient().get_secret("GH_TOKEN")
   !git clone https://{token}@github.com/phoeenniixx/CorpusPrep.git /kaggle/working/repo
   ```

3. Smoke run, 10 conversations per corpus. Its last lines give the time and the seconds per model request.

   ```
   !uv run corpus-prep run --config config/kaggle_smoke.yaml --run-id smoke
   ```

4. Full run.

   ```
   !uv run corpus-prep run --config config/kaggle.yaml --run-id full
   ```

5. Keep the output. `runs/full/export/` has the JSONL files and `runs/full/summary.txt` the summary. Saving a notebook version keeps everything under `/kaggle/working`.

   ```
   !zip -qr /kaggle/working/full_run.zip runs/full cache
   ```

If the session stops, run step 2 and then step 4 again. With `cache/` still in place, answered requests are not sent again.

### Code layout

The repository has this top level.

```text
pyproject.toml            # dependencies and the corpus-prep command
uv.lock
README.md  DESIGN.md  NOTICE
config/
  default.yaml            # every config value, with the corpora key for paths, use cases and sizes
scripts/
  download_data.py        # fetches ABCD and Taskmaster-2 into data/raw/
  kaggle_setup.sh         # starts one Ollama server per GPU and pulls the models
src/corpus_prep/          # the package, shown below
tests/                    # mirrors src/corpus_prep
data/raw/                 # downloaded, not committed
runs/                     # one directory per run, not committed
cache/                    # model responses and embeddings, not committed
```

The package has this layout. Every directory in it except `prompts/` and `templates/` has an `__init__.py`.

```text
src/corpus_prep/
  cli.py                  # the corpus-prep command
  config.py               # pydantic config, loads config/default.yaml
  pipeline.py             # runs the stages in order
  schema.py               # Conversation, Turn, ToolCall, Entity, Context
  registry.py             # finds plug-in classes by kind and short name with skbase
  llm.py                  # LLMClient with endpoints, JSON schema output and the cache
  embeddings.py           # cached CPU embeddings
  evidence.py             # what the agent states after a call, shared by catalog and injection
  split.py                # splits and manifest
  entities.py             # runs the semantic type handlers over turns
  datasets/
    base.py               # BaseDataset
    abcd.py
    taskmaster2.py
    generic.py            # any JSON or JSONL corpus, set up from config
  cleaners/
    base.py               # Cleaner
    merge_same_speaker.py
    drop_empty_turns.py
    normalize_whitespace.py
  semantic_types/
    base.py               # SemanticType with find, find_in_reply, normalize, equal and speak
    _ner.py               # the spaCy model shared by person_name and text
    id.py  person_name.py  email.py  phone.py  money.py  date.py  time.py
    duration.py  address.py  enum.py  bool.py  number.py  text.py
  placement/
    sources/
      base.py             # LabelSource
      new_entity.py       # the agent states a value nobody said earlier
      after_identifiers.py
      opening_turn.py     # no call before the customer has spoken
      seed_phrases.py
      mined_patterns.py
      model_labeller.py
    mining.py             # pattern mining
    label_model.py        # the weighted vote, and Dawid-Skene as an option
    classifier.py
    cascade.py
    question.py           # the one placement question the generator answers
    discovery.py          # builds and freezes signals/<corpus>.yaml
  catalog/
    builder.py            # describe, group, name
  injection/
    injector.py           # tool choice and arguments
    results.py            # tool results from the evidence window
    goal.py               # goal detection and load_workflow
  prompt/
    reconstruct.py
    templates/            # base prompt and workflow templates
  sanitizers/
    base.py               # Sanitizer
    contradiction_repair.py
    voice_format.py
    repetition_cap.py
  runtimes/
    base.py               # PromptRuntime
    json_tools.py
  export/
    jsonl.py
    summary.py            # run summary and drop report
  prompts/                # one template file per model question
    placement_question.txt   # asked by the labelling model and by the cascade's last step
    describe_call.txt     # operation, object, inputs and output of a flagged turn
    name_tool.txt
    choose_tool.txt
    choose_arguments.txt
    result_field.txt
    extract_goal_policies.txt
    detect_goal.txt
    smooth_steps.txt      # rewords the steps of one workflow
    check_contradiction.txt  # does a sentence disagree with a policy
    rewrite_turn.txt      # the one rewrite of a turn that disagrees with a tool result or a policy
    rewrite_for_voice.txt # the one rewrite of a turn with a web address or too many words
```

`pipeline.py` holds the `Pipeline` class with one method per command. `prepare` loads, pre-cleans, splits and tags entities, and calls no model. `discover` builds the signals file. `reconstruct` builds the catalog and then the prompt files. `inject` places the tool calls and the `load_workflow` calls. `run` builds whatever is missing, then injects, sanitizes and exports, and prints the run summary. `cli.py` maps the `corpus-prep` subcommands to those methods.

A run writes these files.

```text
runs/<run_id>/
  manifest.json           # splits, seeds, config hash, model digests, data hashes
  config.yaml             # the resolved config
  load_report.json        # conversations read, filtered out, dropped and failed per corpus
  loaded.jsonl            # the conversations in a split, after pre-clean and entity extraction
  injected.jsonl
  sanitized.jsonl
  export/
    combined.jsonl
    abcd.jsonl
    taskmaster2.jsonl
  signals/
    <corpus>.yaml         # frozen placement signals, with each source's measured precision
    <corpus>.classifier.json
  catalog/
    <corpus>.json         # frozen tool catalog, with the merges and the dropped tools
  prompt/
    <corpus>.json         # frozen base prompt and one workflow per goal, with what was dropped
  drop_report.jsonl
  summary.txt
```

Four rules hold across the layout.

- Datasets, cleaners, semantic types, label sources, sanitizers and runtimes are the plug-in kinds. Each kind is a package with a `base.py` and one class per file.
- Every plug-in base class extends `BaseObject` from `scikit-base`. Discovery uses tags. `registry.py` calls `skbase.lookup.all_objects` on the package and filters on the `object_type` tag, then picks the class whose `short_name` tag matches the name in config. Adding a class means one new file and no other change.
- A plug-in class takes its settings as explicit `__init__` arguments and stores them unchanged, which `BaseObject` requires. Config values for a class are passed as those arguments.
- Stage packages do not import each other. `pipeline.py` wires them together, and they share only `schema.py`, `config.py`, `registry.py`, `llm.py` and `embeddings.py`.
- Each stage reads and writes JSONL under `runs/<run_id>/`, so a stage can be rerun alone.

Semantic types get one file each, like the other plug-in kinds.

Tags also hold the facts a stage needs about a class without creating it.

| Tag | Set on | Values |
| --- | --- | --- |
| `object_type` | Each base class | `dataset`, `cleaner`, `semantic_type`, `label_source`, `sanitizer` or `runtime` |
| `short_name` | Each class | The name config uses, such as `merge_same_speaker` |
| `uses_model` | Label sources and sanitizers | Whether the class calls the generator |
| `scope` | Sanitizers | `turn`, `conversation` or `dataset` |
| `use_case_field` | Datasets | The metadata field that `use_cases` filters on |
| `priority` | Semantic types | Which type wins when two match overlapping text |
| `modality` | Datasets | `text` or `speech` |

The catalog, injection and prompt stages are not plug-in kinds, so each is a few files split by job.

### Adding a corpus

Nothing after loading knows which corpus it works on. Tools, goals, steps, policies and placement patterns are all learned from the corpus's own train split. A new corpus needs a loader and a config entry.

**Plain transcripts, no code.** The `generic` dataset reads a JSON list, a JSON object of lists, or JSONL, zipped or not. The config says where the turns, speaker and text are. Keys can be dotted paths.

```yaml
# config/bank.yaml
use_corpora: [bank]
corpora:
  bank:
    dataset:
      generic:
        roles: {rep: agent, caller: user}   # raw speaker label -> role
        turns: chat.messages
        speaker: from
        text: body
        id: ref
        metadata: [topic]
        use_case_field: topic
        modality: speech
    path: data/raw/bank.jsonl
    use_cases: [card_lost]
    cleaners: [normalize_whitespace, drop_empty_turns, merge_same_speaker]
    max_failed_share: 0.05
    split:
      stratify_by: [topic]
      native: null
      fractions: {train: 0.8, dev: 0.1, held_out: 0.1}
      caps: {train: 500, dev: 20, held_out: 20}
      reconstruction: 80
      slice_train: 20
```

```
uv run corpus-prep run --config config/bank.yaml
```

**Annotated or oddly shaped files, one class.** Subclass `BaseDataset` in a new file under `datasets/`. Write `_read_raw` and `_to_conversation`, set `roles` and a `short_name` tag, and move every annotation out of the turn text into `conv.reference`. The registry finds the class by its tag, so nothing else needs editing. `abcd.py` is a 50 line example.

A speaker label the config doesn't map fails validation, and the load stops when more than `max_failed_share` of the conversations fail. So a wrong mapping shows up at load time.

### Build order

Steps 1 to 8 are built and tested. Step 9 is still open.

1. Data classes, the two dataset classes, pre-cleaners and entity extraction.
2. Splits and manifest.
3. Model client with the cache and two endpoints, and the config file.
4. Signal discovery and the placement cascade.
5. Catalog reconstruction.
6. Tool call injection and tool results.
7. Prompt reconstruction and goal detection.
8. Sanitizers, export and the run summary.
9. The smoke run on Kaggle, then the full run.
