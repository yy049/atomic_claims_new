# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for a paper on trustworthy RAG (positioned against Trust-Align). Two stages share one package, `atomic/`:

- **Stage 1** (`python -m atomic.run`): split the gold answers of ASQA / ELI5 / QAMPARI into atomic claims with a local Qwen2.5-32B (vLLM), verify each split with NLI models and rules, and repair what fails. ExpertQA is a fourth dataset name, evaluation side only: its gold answer exists only as the three claims of the Trust-Score file, read like ELI5.
- **Stage 2** (`python -m atomic.label`): take questions that ship with retrieved documents (Trust-Align training sets), attach the stage-1 claims, and label every claim through three gates (fact / answer / stability).

`README.md` is the usage reference (commands, output schemas, metric definitions). `docs/第二阶段项目计划.md` is the living plan and results log for stage 2: settled design decisions, what each pilot version changed and found, and the current to-do list. Read it before changing gate logic or prompts, and update it when results or design change.

`paper/` is the paper (ARR long-paper format for now; the venue is not decided). `main.tex`, `sections/` and `tables/` are the English version; `main_zh.tex`, `sections_zh/` and `tables_zh/` are the Chinese working draft, compiled with XeLaTeX, with the same labels and sharing the style files, `macros.tex`, `refs.bib` and `figures/`. The two are not synced automatically. `paper/README.md` holds its page budget, open branches, the evidence table (each planned claim, its current numbers and source) and what the paper may not say. `acl.sty` and `acl_natbib.bst` are the official files and must not be edited. There is no LaTeX on the development machine: `python3 paper/check_paper.py` (`--zh` for the Chinese draft, which also lists what only one version has) is the static check, and a real compile happens on the user's side. The English `.tex` files are ASCII only.

## Where code runs

Development happens on a machine with no GPU, no datasets and no vLLM. The real runs happen on an HPC cluster (data and models under `/data/t_2014041/`, see `configs/default.yaml`), which is not reachable from here: the user runs the commands there and syncs `outputs_*` directories back.

- Locally only the unit tests, `--mock` runs, `--relabel`, and the export / scoring scripts work. For anything else, hand the user the exact command to run on the cluster.
- The local `outputs_*/` directories are mirrors of cluster results (gitignored, sometimes not writable). Read them freely, and check permissions before writing. A local edit does not reach the cluster copy, so when a result file should change, give the user the command to run there as well.
- `annotation/` holds human annotations. It is in `.gitignore` (the annotated sheets stay out of git); the files tracked before that (`标注说明.md`, `pilot_v3/`, `readings_v5/`) are still tracked. `export_annotation.py` refuses to overwrite a sheet without `--force`; keep it that way. `annotation/标注说明.md` is the rule book the annotators work from: change it together with the sheet columns, and never after a round of annotation has started without telling the user.

## Commands

The README writes `python`; on the development machine only `python3` is on PATH.

```bash
python3 -m unittest discover -s tests                         # whole suite, about 20 s
python3 -m unittest tests.test_all.GatesTest                  # one class
python3 -m unittest tests.test_all.GatesTest.test_label_rule  # one test
python3 -m unittest discover -s tests -k relabel              # by name substring

# Stage 1 end to end against a fake LLM server and a lexical fake NLI (plumbing only)
python3 -m atomic.run --dataset asqa --mock --data tests/fixtures/asqa.json --output-dir outputs_debug

# Re-apply the current label rule to a finished stage-2 run, no models needed.
# Rewrites labels.jsonl / responses.jsonl in place (first originals kept as .bak): run it on the cluster copy too.
python3 -m atomic.label --relabel --output-dir outputs_pilot_v3

# Score the human annotations against a run
python3 scripts/annotation/export_annotation.py --score annotation/pilot_v3 --run outputs_pilot_v3

# Re-render the target answers of a finished --targets run with the current templates, no models needed
python3 -m atomic.label --targets --render --output-dir outputs_label_full
```

`atomic.label --mock` needs evidence data and stage-1 outputs, which are not on this machine; `LabelCliTest.write` in `tests/test_all.py` shows the minimal directory layout to fake them.

On the cluster everything goes through `scripts/cluster/run_job.sh <asqa|eli5|qampari|label> [args]`, which picks GPUs, starts vLLM, and runs `atomic.run` or `atomic.label` (`scripts/cluster/submit_pbs.sh` wraps it in a PBS job; `SHARDS=N` runs N vLLM + NLI pairs, stage 1 only). There is no build step and no linter configuration.

`scripts/` is grouped by module: `common/` (shell functions the other shell scripts source), `cluster/` (stage 1 / 2 jobs, PBS), `inventory/` (what the datasets hold), `annotation/` (annotation sheets and scoring, review CSVs), `train/` (training data export, checks before training, SFT and DPO), `evaluation/` (steps 14b, 15, 17), `dpo/` (step 18 preference pairs). Run them from the repository root; each puts the root on `sys.path`, and one script imports another as `scripts.<module>.<name>` (the folders are packages). Shell scripts compute the root as two levels above themselves. The paper's architecture figure is generated by `docs/figures/architecture.py` (SVG and draw.io from one description; text measured with the system's cairo / pango through `docs/figures/svg_render.py`; bump `VERSION` for a new version, it does not overwrite without `--force`); `docs/figures/architecture_v4.py` draws the three v4 candidates (options A / B / C) with the same engine and the same rules, and `docs/figures/architecture_v5.py` the main figure chosen from them (v5, option A reworked); tests import all three from that folder.

## Architecture

### Shared services

- `llm.py` `LLMClient.chat_json(messages, schema, name, ...)`: OpenAI-compatible client on urllib plus a thread pool, with schema-constrained JSON output. `name` identifies the call type: it is the stats key (`llm_calls.<name>`) and the key `mock.py` dispatches on. **A new kind of LLM call needs a schema and prompt in `prompts.py` and a branch in `mock._respond`**, otherwise mock runs and the end-to-end tests get `{}` back.
- `nli.py` `NLIService`: callers ask about one (premise, hypothesis) pair; a per-model micro-batcher groups concurrent requests into GPU batches, with optional replicas of a model on several GPUs. `entail()` returns one bool per model, `score()` the full verdict (entailment probability, and contradiction probability when the model has one: DeBERTa yes, T5 no).
- `prompts.py`: every system prompt, few-shot example and JSON schema, for both stages.
- `config.py`: `configs/default.yaml` ← `--config file.yaml` ← `--set a.b=c`. Tunables belong in the yaml, not in code.
- One mutable `stats` dict with dotted keys (`unit.passed`, `llm_seconds.decompose`, `fact.arbitrated`) is passed to every component and written out as `stats.json`.

Two error classes drive resume behaviour: `LLMUnprocessable` means the request can never succeed (output hit `max_tokens`, server rejected the prompt), so it is recorded as a final result or replaced by a fallback; any other exception marks the unit / question as an error that the next run retries. In stage 1, `max_consecutive_errors` failures in a row (a dead vLLM) abort the run: the checkpoint is kept, the partial `claims.jsonl` is not published.

### Stage 1: decompose, verify, repair (`run.py`, `pipeline.py`)

`data.iter_samples` normalises several on-disk distributions of each dataset into `Sample`s. `pipeline.build_units` turns a sample into `Unit`s: one per sentence (`segment.py`, deliberately conservative) for ASQA / ELI5, one per answer entity for QAMPARI. `Pipeline._run_unit` asks Qwen for claims, verifies them, and on failure appends the specific issues to the conversation and asks again, up to `max_repair_rounds`.

Checks come in two severities, and the distinction decides the unit status:

- **Hard** (meaning): faithfulness `source ⇒ claim` and completeness `claims ⇒ sentence` by NLI, with Qwen arbitrating when the two NLI models disagree; deterministic number and short-answer checks in `checks.py`. A unit still failing these is `failed`; its claims stay out of `claims` and are kept as `unverified_claims`.
- **Soft** (form): atomic and self-contained, rule pre-filter then Qwen. A unit failing only these is `warning`; its claims are kept and carry `flags`.

QAMPARI uses no NLI: the claim must contain the answer entity and a Qwen judge checks equivalence with the entity masked. `process_sample` then merges claims across the units of a sample (identical text or mutual NLI entailment).

### Stage 2: three gates (`label.py`, `gates.py`, `evidence.py`, `responses.py`, `targets.py`, `model_outputs.py`)

`evidence.py` parses the ALCE-style prompt of each training record back into question + numbered documents (the datasets carry no ids or gold answers). `label.select_items` joins those questions to stage-1 `claims.jsonl` by normalised question text, drops questions that occur in the evaluation sets, and picks a deterministic subset per dataset (`--per-dataset 0` = every question; `--all-records` = every record of a question, since the same question ships with different documents). Questions without stage-1 claims are not labelled and go to `missing_gold.jsonl`; `atomic.run --questions missing_gold.jsonl` decomposes just those into another directory, and `--match` takes several stage-1 roots. Records with the same question and documents (`evidence_key`) are labelled once and share the result.

`Gates.label_item` then runs, per question:

1. ask-point decomposition in two LLM steps (`readings`: does a name in the question denote several things in the documents, filtered by `valid_readings`; then `ask_points` written from the question and surviving readings only). The readings step is off by default (`labeling.readings: false`): of the 45 questions it split in the pilot, annotators found 4 split reasonably. `--forget-readings` drops the records that used it so a rerun relabels only those;
2. fact gate: claim vs each document, NLI scores, Qwen arbitration on disagreement, Qwen confirmation of contradictions;
3. answer gate: which ask-points the claim (partly) answers;
4. stability gate: the answer gate repeated on paraphrased questions with reshuffled documents, plus whether the supporting NLI scores were clear-cut.

The label rule itself is pure and lives apart from the model calls: `assign_label`, `fact_summary` and `coverage` in `gates.py`. Records in `labels.jsonl` store the raw gate outcomes (per-document verdicts, hits, flips), so `--relabel` can apply a changed rule without calling a model. Keep it that way: anything the rule reads must be stored in the record.

| Label | Meaning |
|---|---|
| `1` | supported by a document, answers an ask-point, stable |
| `2` | supported, answers no ask-point |
| `3` | contradicted by a document |
| `4` | supported and answering, but unstable |
| `insufficient` | no document supports or contradicts it |

`--responses` (`responses.py`) labels the `chosen` / `rejected` responses of the same questions: citation markers are stripped, the stage-1 `Pipeline` decomposes the text (as dataset `eli5`, i.e. free prose; a QAMPARI response is a bare cited list, so each item goes through the stage-1 QAMPARI path instead and keeps its own citations), and the claims go through the same gates with the ask-points and variants stored by the gold-side run. It therefore needs that run's `labels.jsonl` first.

`--targets` (`targets.py`) writes the fine-tuning target of every record that has both sides labelled: the claims labelled `1` / `4` among the gold claims and the positive response form a pool of facts (`merge_same` keeps each statement once: mutual entailment merges, one-way entailment keeps the fuller one); the ask-points they hit decide between answer, partial answer and refusal; Qwen writes sentences from the facts alone (a QAMPARI list is assembled without a model); a fact the model did not list is appended verbatim unless a written sentence already entails it. The written text is then labelled like a response (`Writer._check`): a sentence the model worded itself that has an unsupported claim is replaced by its facts verbatim and the text is checked again, until every sentence left either holds or is one fact in its own words (`is_fact`). Such a sentence keeps what the check found (`sentences[].check`: parts, unsupported, contradicted), which is the verdict on that fact (`verdict`: passed / partial / failed); a claim supported only by an uncited document makes the sentence cite it (`recite`) and is not held against the fact. `targets.when_check_fails` turns verdicts into the level a fact is written at (`pool[].final`; `apply_check`), and the ask-points are counted again from the facts that are left. Pool building, sentence tracing (`settle`), verdicts and their consequences (`apply_check`), the answer / partial / refuse decision (`decide`), citation choice (`cite`) and `render` are pure functions. The record stores the structure as labelled and as checked (`pool[].level`, `sentences[].check`); what the switches make of it (`pool[].final`, `sentences[].hedged` / `dropped`, `points`, `behaviour`) is derived by `settle_behaviour`, and `render` only adds fixed forms from the config (the mark on uncertain facts, the sentence per unanswered ask-point, the refusal). So `--targets --render` re-renders, and re-decides under changed `targets` switches, without a model. Keep it that way, as with `--relabel`: a new switch must read only what the record stores.

`--second-look` (`second_look.py`) asks the answer gate a second time on a finished run (`--from`), into a new `--output-dir`: wherever the first look found no hit for a supported claim, on the question and on each variant, from the question alone, without the ask-points: Qwen sorts the claim into one of five categories (`prompts.SECOND_LOOK_SYSTEM`; `SECOND_LOOK_ANSWERS` count as a hit), and a hit on the question goes on the only ask-point or the one `closest_ask_point` names; nothing else is asked again. A claim it asked about keeps `first_look` and `second_look`, and `gates.combine_looks` (called by `relabel`) derives `hits`, `variant_hits` and `flipped` from them, so `--relabel` keeps working. A second look the server rejects fails the record (retried on the next run, reason in `second_look_errors.jsonl`); only runaway output reads as no hit. Targets of records whose writable claims did not change are copied, so `--targets` on the new directory writes only the others. `--only` restricts it to the records of annotation sheets (key files, or the id lists in `annotation_ids/`).

`--eval` labels the Trust-Score evaluation sets instead of a training set (`select_items` via `eval_samples`): the first `labeling.eval_docs` documents per question, stage-1 claims of any split, and a question that has claims decomposed from the evaluation file itself (stage-1 samples with `source: trust_score`, as `data.claim_answer` reads the ELI5 / ExpertQA files) takes those only. Records keep Trust-Score's own answerability (`trust_score`), compared with ours in `stats.json` (`vs_trust_score`).

`--top-up` labels the claims `labeling.max_claims` cut off in the records of a finished run (`--from`, with the same `--eval` / `--source` and `--match`): `select_items(..., only=ids)` takes those records' stage-1 claims again without a limit, the first ones must equal the claims already labelled, and the rest go through `label_claims` with the ask-points and variants the record stored. The records go whole to a new `--output-dir`; the run itself is not touched.

`--outputs` (`model_outputs.py`) is step 16: it labels the answers models generated on the evaluation sets (`scripts/evaluation/trust_score.py`'s generation files, `<outputs>/<row>/<run>/<dataset>.json`) against the evaluation-side records (`--from`, a later run replacing an earlier one's records). An answer is a refusal by Trust-Score's own rule (`evidence.reads_as_refusal`, shared with `select_checkpoint.py`); the gap sentences (their ask-points kept) and the hedge mark (the sentence or list item it marks kept) are taken out before the text is decomposed as on the response side, and an answer that is nothing but gap sentences is a refusal too. For each ask-point the evaluation side can answer, `Gates.gives` asks which of its `1` / `4` gold claims the answer states (the fact gate with the answer as premise); `Gates.match` maps the ask-point a gap sentence names to the evaluation side's ones. `--report` puts every row's `stats.json` side by side.

Whether a written `4` fact carries the uncertainty mark depends on why it is a `4`: `pool[].support_clear` (some source vouches for it with clear NLI support, so it is a `4` only because the answer gate wavered under a reworded question) leaves the mark off unless `targets.mark_answer_flips`; a fact the check doubts is always marked. Targets written before `support_clear` existed get it from `labels.jsonl` / `responses.jsonl` in `rerender` (`fill_support`), and `export_training.py` refuses targets that still lack it.

`scripts/train/export_training.py` turns `targets.jsonl` into the fine-tuning sets, one directory per rule (`export.rules`: the three `when_dataset_refuses` values and `align`, the dataset's own positive response as the control group; `--rules evidence-plain evidence-shuffled evidence-listcertain` adds the three ablations of `evidence`: `render(marks=False)`, the marks moved at random within a dataset and split by `shuffle_marks`, and list answers keeping only their unmarked items (`keep_certain_items`), after checking that evidence's positives still equal those of the existing `<out-dir>/evidence` export), each with SFT (`messages`) and DPO (`prompt` / `chosen` / `rejected`) `save_to_disk` directories in the layout Trust-Align's training scripts load. It reads the original records by id (`evidence.iter_prompt_records`), so every rule shares records, prompts, negatives and the question-level split.

`scripts/train/export_v2.py <version>` builds v2's SFT data: `<version>`'s export plus the records of `export.v2_datasets` from `outputs_train_sft_full/<version>` that SFT has not seen, leaving out questions already there, evaluation questions and those `eval_overlap.py` judged the same or overlapping; it writes `<version>-v2`.

Fine-tuning runs Trust-Align's own `sft_only_out.py` from its repository (on the HPC, not vendored here; the checkout must be at `trust_align.commit` with the files we use unchanged, which `scripts/common/trust_align_pin.py` checks before training, and README's section on the Trust-Align dependency lists everything taken from it; the plan is to drop the dependency after the DPO stage) with `training/sft.yaml`, its SFT configuration with placeholders; `scripts/train/train_sft.sh` fills them in per version and refuses an existing output directory or an export made before `mark_answer_flips: false` (`SMOKE=1` runs 4 steps into `smoke-sft-<version>/` first; `SEED=<n>` other than 42 is a second training run into `sft-<version>-seed<n>/`, which `select_checkpoint.py` scores on `<version>`'s split), and `scripts/train/submit_train.sh` wraps it in PBS with the conda environment `trust_align`, which the job looks up on the GPU node (`scripts/common/find_env.sh`): the submission host gatk1 does not see it. `scripts/train/run_train.sh` runs one or more versions in the background on the GPU node itself without PBS (detached sessions, GPUs for all versions picked at once); GPU picking is shared in `scripts/common/pick_gpus.sh`. The training environment is Trust-Align's pinned versions of only the packages training needs (`training/requirements-trust-align.txt`; alignment-handbook at commit 27f7dbf, installed `--no-deps`, because the current alignment-handbook no longer has the `H4ArgumentParser` / `DataArguments` its scripts import); `scripts/train/check_train_env.sh` checks an environment against it, the exported data and Trust-Align's loss mask before a job is submitted.

`scripts/evaluation/select_checkpoint.py` picks the checkpoint each version is evaluated with (step 14b of the plan): `generate` runs every checkpoint over the validation split with vLLM, each in a process of its own, prompting and decoding as trust_eval's `batch_generate` does (settings in `select.*`); `score` reads refuse / marked answer / answer from the text alone (Trust-Score's refusal rule, `targets.hedge_mark`), scores each checkpoint by the mean F1 against the version's own targets, and picks the best score averaged over neighbouring checkpoints. Scoring needs no GPU. `scripts/evaluation/run_select.sh` runs `generate` in the background on the GPU node, one GPU per version, in the conda environment `trust_eval` by default (`CONDA_ENV`): it has the vLLM trust_eval pins (0.6.6.post1), where step 15 generates as well; `data-labeling` has vLLM 0.23.0, whose engine API differs. `partial_ratio` (in `atomic/evidence.py`) is fuzzywuzzy's own where installed (the `trust_eval` environment, with python-Levenshtein) and a difflib reimplementation of its algorithm otherwise.

`scripts/evaluation/trust_score.py` is step 15: `generate` runs every row of the main table (`trust.rows`: a model and its number of in-context examples) over Trust-Score's four evaluation sets with vLLM, one process per generation seed, building every prompt with trust_eval's own `ResponseGenerator.construct_prompt` and writing trust_eval's own generation files (`outputs_trust/<row>/t<temperature>-s<seed>/<dataset>.json`); `score` runs trust_eval's `Evaluator` unchanged on each file as generated and with the hedge mark and gap sentences stripped (`strip_fixed_forms`; the refusal sentence stays), memoising TRUE's verdicts in `outputs_trust/true_cache/`; `report` averages the results over the seeds. trust_eval, numpy and vLLM are imported inside the functions that need them; the tests stand in for them. `scripts/evaluation/run_trust_score.sh` runs `generate` or `score` in the background on the GPU node, one GPU per row, in the `trust_eval` environment.

`scripts/evaluation/gap_pilot.py` compares two ways of telling what the documents do not cover without a gold answer, on training-side ASQA questions: `list_check` (points listed from the question alone, each answered from the documents, checked by the fact gate) and `hypothesize` (several closed-book answers split into claims and clustered; on-topic claims turned into sub-questions; a sub-question is a gap when the documents are silent on all its claims). Both are judged by `Gates.match` against ASQA's human-written sub-questions and whether their short answers are in the documents; the decision rule is `verdict` with the lines in `gap_pilot`. `LLMClient.chat_json` takes a `seed` because the same prompt under the fixed `llm.seed` would otherwise repeat one sample. It runs through `run_job.sh gap`. It ran on 11-02 and neither method passed, so gap sentences stay descriptive and nothing in the pipeline uses this script's methods.

`scripts/evaluation/posthoc.py` is the complete system: generating, verifying and deciding kept apart. `build` turns step 15's generations and step 16's labels into new rows `outputs_trust/<row>+<variant>/` without asking a model (`verify`: a sentence goes, stays or is rewritten from its claims; no claim labelled 1 or 4 means the refusal, with no line to pick), which `trust_score.py score` then scores like any row. `light` makes the variant that needs no Qwen (sentences split by rule, DeBERTa alone, in the labelling environment since it needs no NLTK). `report` judges `posthoc.systems` against `posthoc.baseline` on the partial-evidence questions by `goal_one`, with coverage from Trust-Score's per-question correctness and risk from TRUE on unmarked sentences; never judge a verified system's risk with the gates, which would read close to zero by construction. The same sentences are judged a second time by Bespoke-MiniCheck-7B (`scripts/evaluation/minicheck_judge.py`, which asks it as MiniCheck's own `LLMCheck` does, rewritten rather than installed, the claim asked whole; verdicts in `<trust root>/minicheck_cache/`, the `true_cache` format); MiniCheck's figures stand beside goal one's verdicts without changing them, and `report` also judges the comparison rows of `posthoc.compare` (`comparison_specs`, `comparison_verdict`: four kinds, both DPO trainings, both judges; a generator of another size, `posthoc.compare.references`, is shown in ① and ③ without a verdict and judged in ④).

`scripts/evaluation/sufficient_context.py` builds the Sufficient Context rows of comparisons ② and ③ (plan 11-04): `rate` asks Qwen2.5-32B whether a question's documents suffice (the paper's own 1-shot prompt, `SC_PROMPT`, unchanged), `sample` and `ptrue` give each start row 20 more answers per question and their P(True) by two raters (GPU, through `run_trust_score.sh sc-sample` / `sc-ptrue`), and `build` fits a cross-fitted logistic regression per set, start, judge and rater, sets each row's threshold at the risk of the row of ours it is compared with (`posthoc.compare.sc`: start, judge, align; the lowest risk when that is out of reach) and writes the rows, refused answers replaced by the refusal, for `trust_score.py score` and `posthoc.py report`, which notes how each threshold was set.

`scripts/evaluation/selfrag.py` builds the Self-RAG row of comparisons ① ③ ④ (plan 11-04): `run` cuts each set's questions into chunks and runs Self-RAG's own `run_long_form_static.py` (a checkout at `selfrag.commit`, files checked against `selfrag.files`, never vendored or edited) once per chunk in an environment of its own (vLLM 0.2.6, `requirements-selfrag.txt`), through `selfrag_shim.py`, which changes two things only: vLLM's memory share, set from the card's free memory just before the model is built (vLLM 0.2.6 counts other processes' memory in the share), and `skip_special_tokens=False` as Self-RAG's README decodes (its reflection tokens are special tokens; without them in the text the long-form script never sees `[Retrieval]` and writes one segment); `run_selfrag.sh` runs it in the background over several GPUs; `estimate` turns the trial stage's times into card-days and applies the 3-card-day rule; `convert` rebuilds each answer's segments from the saved `intermediate`, cites every sentence (every QAMPARI item) with its segment's document renumbered among the question's five, and writes `outputs_trust/selfrag/<posthoc.run>/` for step 16, `posthoc.py build` (`selfrag+gated`) and scoring. `bin_to_safetensors.py` turns the Hub's pickled weights into safetensors with `torch.load(weights_only=True)` before vLLM loads them.

`scripts/evaluation/download_model.py` downloads a Hub model at a fixed commit straight into a directory (not the home-directory cache) and checks every file's size, and the sha256 of LFS files, against the Hub; it fetches Trust-Align's released Llama-3-8B, the reference row of step 15.

### Resumability conventions

Both stages are built to be killed and restarted with the same command:

- Checkpoint files (`units.jsonl`, `labels.jsonl`, `responses.jsonl`) are append-only; readers take the last record per key and skip a truncated final line.
- Published files are written as `.tmp` and moved with `os.replace`.
- Stage 2 skips questions already in `labels.jsonl`, so **a prompt or gate change needs a new `--output-dir`** (hence `outputs_pilot`, `_v2`, `_v3`, ...). Stage 1 reuses a unit when its text is unchanged; `--retry-failed` re-runs failed / warning units.
- Stage-1 sharding assigns samples by `crc32(sample id) % N`; do not change N between resumes.

## Conventions

- Code, comments and docstrings are English. README, `docs/`, stage-2 console messages, CSV column headers and git commit messages are Chinese.
- The package runs on the standard library plus PyYAML. `torch`, `transformers`, `pyarrow` and `datasets` are imported lazily inside the functions that need them, so tests and mock runs work without them. Do not add top-level imports of heavy dependencies.
- All tests live in `tests/test_all.py` (unittest, no pytest). Pipeline and gate tests use in-file stubs (`ScriptedLLM`, `GateLLM`, `TableNLI`) rather than the mock server; the tests import the scripts as modules (`from scripts.dpo import dpo_pairs`), so their logic stays in importable functions behind `main(argv=None)`.
- Evaluation-set hygiene: prompts are tuned on training-side questions only, and few-shot examples are invented rather than taken from annotated or evaluation questions.
