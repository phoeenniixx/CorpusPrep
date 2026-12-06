# Corpus prep

A pipeline that turns human support transcripts into a supervised fine-tuning dataset for a voice agent that calls tools.

A transcript has what the human agent said and leaves out what they did in their systems. The pipeline infers where a tool call happened, which tools the company has, and what each call sent and returned. It then writes the conversations out as chat examples with those calls in them. The tool list, the goals, the steps and the policies are learned from the transcripts of each corpus. The pipeline is given none of them.

This repository is the MVP. [DESIGN.md](DESIGN.md) has the full design and defines the terms used here.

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

- `export/combined.jsonl`: the training examples, one conversation per line, in OpenAI chat format with tool calls. `export/<corpus>.jsonl` has one corpus each.
- `summary.txt`: counts per corpus, why calls were left out, and three examples written out.
- `catalog/<corpus>.json` and `prompt/<corpus>.json`: the tools, goals, steps and policies learned from the corpus.
- `drop_report.jsonl`: one line per flagged turn that got no call and per conversation dropped.

Model answers are cached in `cache/`, so a rerun with the same config sends nothing to the model.

Settings are in `config/default.yaml`. Override them with a file that holds only the keys that differ (`--config my.yaml`), or one at a time (`--set placement.label_sample=300`).

Each stage also runs alone and builds the stages before it if they are missing.

```
uv run corpus-prep prepare       # load, clean, split, tag entities
uv run corpus-prep discover      # learn where tool calls go
uv run corpus-prep reconstruct   # build the tool catalog and the prompt
uv run corpus-prep inject        # put tool calls into the conversations
uv run corpus-prep run           # all of it, then sanitize and export
```

Tests run one file at a time, for example `uv run pytest tests/test_injection.py -q`.

## How it works

In placement, catalog building and injection the model picks from a closed list that code built from the conversation. It writes text of its own in four places: tool names and descriptions, the wording of workflow steps, and the two sanitizer rewrites. Code checks each of those and falls back or drops the turn when the check fails.

| Stage | What it does |
| --- | --- |
| Load | Reads a corpus into one conversation format and moves annotations out of the turn text. Cleans whitespace, empty turns and back-to-back turns of one speaker. |
| Split | A seeded train, dev and held-out split per corpus, saved in `manifest.json`. |
| Entities | Tags values in each turn by type (id, date, money, name and so on). Mostly regex, with spaCy for names. Each type knows how to compare and how to speak its values. |
| Placement | Decides which agent turns follow a tool call. Several cheap sources vote: structural rules, seed phrases from config, patterns mined from the corpus, and the model on a sample of turns. A classifier trained on the combined votes handles the rest, and the model answers only for turns the classifier is unsure about. |
| Catalog | The model describes each flagged turn as an operation, an object, inputs and outputs. With each turn it sees the short names of the kinds of call found so far and picks one or gives a new one. Code groups the descriptions into tools, merges duplicates, and drops tools that are rare, unstable under resampling, or that the model can't pick back from the finished catalog. |
| Prompt | One model call per conversation gives the customer's goal and the agent's policy sentences. Code derives the steps of each goal from the data, with their order and fallbacks. The result is one base prompt and one workflow per goal. |
| Injection | For each flagged turn the model picks a tool, then arguments from the values said so far. The result is read off what the agent says next, and a field the agent does not state is left out. A `load_workflow` call is added where the customer's goal becomes clear. |
| Sanitize | Fixes agent turns that disagree with a tool result or a policy. Rewrites turns for speech (numbers as words, no URLs). Marks repeats of a stock phrasing beyond a cap as not trained on. |
| Export | Renders OpenAI-style JSONL, counts tokens with the target model's tokenizer, and splits examples that are too long. |

Three rules apply to all stages.

- Annotations that come with a corpus, such as ABCD's recorded agent actions, are used only to score the output. No stage reads them.
- An inferred call is marked `inferred`, and each of its argument values appears earlier in the conversation.
- Runs are seeded, model answers are cached, and embeddings run on the CPU, so a rerun with the cache in place gives the same files. A run without the cache can differ, see Results.
- A closed question to the model can be asked several times, and the most picked answer is used (`models.votes`, 1 by default and 3 on Kaggle).

## Scope of the MVP

| | ABCD | Taskmaster-2 |
| --- | --- | --- |
| Use cases | `product_defect` and `account_access` flows | Instruction ids `flight-12` and `flight-6` |
| Train conversations for placement | Up to 500 | Up to 500 |
| Train conversations for catalog and prompt | 100, and 250 on Kaggle | 80, and 250 on Kaggle |
| Exported conversations | 100 | 60 |

One language model does all the model work, `qwen3:4b` through Ollama with thinking off. `nomic-embed-text` gives the embeddings. Both names are config values.

Left out of the MVP, and described in DESIGN.md:

- Evaluation, meaning replay, reference scores and a judge model. `summary.txt` is the only view of output quality.
- A second labelling model for placement, so the model's own placement mistakes are not cross-checked.
- Branches in workflows on tool results and policy conditions. Only "ask for X, or else Y" is found.
- An `xml_tags` prompt runtime. The export has the `json_tools` format only.

## Results

From the Kaggle run with `config/kaggle.yaml`, which took 3 hours 40 minutes on two T4 GPUs and sent about 27,000 model requests. The notebook with the run and its output is at https://www.kaggle.com/code/arian32/corpusprep. All 160 conversations were exported and none dropped. `scripts/report.py runs/<run_id>` prints these numbers for any run.

| | ABCD | Taskmaster-2 |
| --- | --- | --- |
| Tools found | 8 | 5 |
| Goals found | 7 | 3 |
| Tool calls | 337 (3.4 per conversation) | 230 (3.8 per conversation) |
| Calls on the most used tool | 48%, `look_up_account` | 56%, `check_flight` |
| Calls that return only `success` | 68% | 1% |
| Conversations with a loaded workflow | 100% | 100% |

ABCD records what the human agent did, so the place of its calls can be scored. An action counts for the first agent turn after it.

| | Same turn | Within one agent turn |
| --- | --- | --- |
| Turns with a call that follow a recorded action | 57% | 84% |
| Recorded actions that got a call | 69% | 96% |

The same-turn numbers are low because ABCD often logs an action one turn before or after the agent's message about it. This score checks where a call is placed. It does not check the tool or the arguments. Taskmaster-2 has no such record and is not scored.

### What the notebook reports

The notebook ends with a report on each dataset. In short it says this.

ABCD, customer support chats about returns, refunds and account access:

- 100 conversations were exported with 337 tool calls, 3.4 per conversation.
- The pipeline found 8 tools. `look_up_account` has 163 of the calls. The others check an order, a refund, a membership level or an address, update a refund, create a temporary password and send a reset link.
- It found 7 customer goals. The largest are `return_item`, `get_account` and `change_password`.
- 96% of the actions the human agents took have a call within one agent turn.
- 68% of the calls return only `success`.
- 62 flagged turns got no call. Most had no value for an argument yet, or an earlier call already covered them.

Taskmaster-2, spoken flight booking dialogues:

- 60 conversations were exported with 230 tool calls, 3.8 per conversation.
- The pipeline found 5 tools. `check_flight` has 129 of the calls and `create_booking` 55. The others calculate a price, check a booking and send a confirmation.
- It found 3 customer goals. `book_flight` covers 242 of the 250 conversations.
- 1% of the calls return only `success`. The others carry a departure time, an airline, a price or a status.
- 88 flagged turns got no call. In 74 of them the agent states no result of any tool.

The report also shows one exported conversation per dataset with its calls and results.

Known problems:

- Most ABCD calls return only `success`, because agents there rarely say what the system showed.
- The catalog differs between runs that do not share a cache. The model's answers vary slightly from one GPU session to the next, and each description depends on the kinds found before it. From the same placement, one run gave Taskmaster-2 three tools (`check_flight`, `create_booking`, `calculate_flight_price`) and the run above gave five, with `check_booking` and `send_flight_confirmation` on top.
- 74 flagged Taskmaster-2 turns got no call, because the agent states no result of any tool there.
- Text values are sometimes wrong, such as an airline argument of "United Non-Stop". Status fields can hold words that are not a status, such as "will that work".
- Some goals are one need under two names, such as `get_account` and `get_username`.
- Some kept policies are not company rules. They are sentences that several agents said in the same words.

These numbers are from `qwen3:4b`. A larger model has not been tried. The model name is a config value.

## Adding a corpus

The stages after loading have no corpus-specific code. A new corpus needs a loader and a config entry.

**Plain transcripts.** These need no code. The `generic` dataset reads a JSON list, a JSON object of lists, or JSONL, zipped or not. The config says where the turns, speaker and text are. Keys can be dotted paths.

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

**Annotated files or other formats.** Subclass `BaseDataset` in a new file under `src/corpus_prep/datasets/`. Write `_read_raw` and `_to_conversation`, set `roles` and a `short_name` tag, and move every annotation out of the turn text into `conv.reference`. `abcd.py` is a 50 line example.

Cleaners, semantic types, placement sources, catalog steps, sanitizers and prompt runtimes are added the same way. Each is one class in one file with a `short_name` tag, and the config refers to it by that name.

A corpus entry can also hold `placement`, `catalog` and `prompt` blocks with the keys that differ for that corpus, for example its own list of placement sources or catalog steps. ABCD and Taskmaster-2 have no such block and run on the global values.

## Running on Kaggle

The target is a full run on two T4 GPUs in under 9 hours. The setup script starts one Ollama server per GPU, and the pipeline spreads conversations over both.

1. Create a notebook. Set the accelerator to GPU T4 x2 and turn Internet on.
2. Clone and set up.

   ```
   !git clone https://github.com/phoeenniixx/CorpusPrep.git /kaggle/working/repo
   %cd /kaggle/working/repo
   !bash scripts/kaggle_setup.sh
   ```

3. Smoke run, 10 conversations per corpus. Its last lines give the time taken and the seconds per model request.

   ```
   !uv run corpus-prep run --config config/kaggle_smoke.yaml --run-id smoke
   ```

4. Full run.

   ```
   !uv run corpus-prep run --config config/kaggle.yaml --run-id full
   ```

5. Pack the output. This writes `/kaggle/working/full.tar.gz` with the run, the model answer cache and the Ollama logs. Download it from the notebook's output panel.

   ```
   !bash scripts/kaggle_pack.sh full
   ```

6. Optional. Show the results in the notebook and save them into the run folder. Do this before step 5 to have the report in the archive.

   ```python
   from IPython.display import Markdown
   out = !uv run python scripts/report.py runs/full
   report = "\n".join(out)
   with open("runs/full/report.md", "w") as f:
       f.write(report)
   Markdown(report)
   ```

If the session stops, repeat steps 2 and 4. With `cache/` still in place, answered requests are not sent again.

The full run took 3 hours 40 minutes. The notebook of that run is at https://www.kaggle.com/code/arian32/corpusprep.
