# Fine-Tuning Fusion (Newton C) on Archetype AI — an end-to-end example

This repository is a hands-on, end-to-end example of **fine-tuning the Archetype AI
fusion model** — internally the **Newton C-series** multimodal model — and measuring
whether the fine-tuned model beats the base model on a video task.

The task is **video action recognition**: given a short clip, name the action. We use
a 10-class subset of [UCF101](https://www.crcv.ucf.edu/data/UCF101.php).

Everything runs in the cloud against the **dev** platform through the API. You don't
need a GPU or the model weights — just an API key.

## The idea

"Fusion" is Archetype's Newton C model (served under the `Newton::`/`newton` namespace).
It reasons over images, video, and text. This example:

1. **Baseline (no training).** Run the **base** C model on the test clips and score it.
2. **Fine-tune.** LoRA-fine-tune the same base model on labeled UCF101 clips.
3. **Compare.** Run the fine-tuned model on the same test clips and compare.

Both the baseline and the fine-tuned run are scored through the **same batch-inference
pipeline**, so the comparison isolates the model, not the harness.

## Two platform surfaces (this is the important part)

Fine-tuning and inference go through **different** APIs on dev:

| Step | API | Endpoint |
|---|---|---|
| **Fine-tune** | Canonical fine-tuning API (OpenAI-style; the Console uses it too) | `POST /v0.6/fine_tuning/jobs` |
| **Inference** (baseline *and* fine-tuned) | JOS batch jobs | `POST /v0.5/batch/jobs`, `pipeline_key: activity-detection` |

> Note the fine-tuning namespace is **`/v0.6/fine_tuning`** (v0.6, underscore) — not the
> older prod `/v0.5/fine-tune/jobs` route. Both are reachable with an `ATAI_API_KEY`.

`atai_ft.py` wraps the fine-tuning API; `jos.py` wraps batch inference.

## Which model? **`newton/c:2.5.1-8b-base`**

This is the one model that is **both fine-tunable and servable** on dev today:

| Model | Fine-tunable (`fine-tuning-newton`) | Servable (`activity-detection`) |
|---|---|---|
| C2.5.1-2b | ✅ | ❌ (inference rejects 2b) |
| **C2.5.1-8b** | ✅ | ✅ |
| C2.6.0-8b / 2.6-30b | ❌ (not in the fine-tune presets) | ✅ |

The canonical create takes `model: "newton"` and does **not** expose a variant knob, so
the `fine-tuning-newton` pipeline uses its default base — `newton/c:2.5.1-8b-base`. The
baseline inference is pinned to the same base, so the before/after is apples-to-apples.

## Pipeline at a glance

| Step | Command | What it does |
|------|---------|--------------|
| 1. Prepare | `python 1_prepare_data/make_dataset.py` | UCF101 clips → `messages` JSONL (frames inline as base64) |
| 2. Upload | `python 2_upload/upload_files.py` | Upload the train/val JSONL; record `file_ids` |
| 3. Fine-tune | `python 3_fine_tune/create_fine_tune_job.py` | LoRA fine-tune via `/v0.6/fine_tuning`; saves `fine_tuned_model` |
| 4. Inference | `python 4_inference/run_inference.py [--baseline] [--open-ended]` | Classify the test set via JOS batch (`activity-detection`). `--baseline` = base model (omit = fine-tuned); `--open-ended` = drop the candidate-label list from the prompt |
| 5. Score | `python 5_evaluate/evaluate_results.py --baseline` \| `--finetuned` \| `--compare` | Accuracy + per-class P/R/F1 (substring match) |
| 6. LLM judge | `python 5_evaluate/llm_judge.py --baseline` \| `--finetuned` | Re-score the **open-ended** predictions with Claude Opus 4.8 (semantic) |
| 7. Summarize | `python 5_evaluate/summarize.py --baseline` \| `--finetuned` | Per-class table: closed-set vs open-ended (LLM-judged) |

Notes:
- **Score only after the inference job reaches `COMPLETED`** — a still-`RUNNING` job
  returns partial/zero outputs.
- **`--baseline` and `--open-ended` are independent toggles.** The four combinations
  produce four runs (closed/open × base/fine-tuned), each with its own job-id and label
  files. Step 5 scores closed-set (substring); steps 6–7 use the open-ended run.
- **`summarize.py` needs both runs for a model** — closed-set (`run_inference --baseline`)
  *and* open-ended (`run_inference --baseline --open-ended`) — then merges them per class.
- **You don't have to wait for both models to score.** Run `--baseline` for the "before"
  as soon as step 4 (baseline) completes; `--finetuned` after the fine-tuned run; `--compare`
  once both exist.

State flows between steps through small files in `dataset/` (`file_ids.json`,
`fine_tuned_model.txt`, `*_job_id.txt`, `eval_labels_*.json`).

## Setup

```bash
cp .env.example .env          # set ATAI_API_KEY (endpoint defaults to dev)
pip install requests opencv-python pillow    # or: uv sync
```

## Getting the data

The raw UCF101 clips are large and **not committed**. Fetch the 10-class subset (~100 MB)
with `1_prepare_data/ucf101_dataset.py` (downloads `sayakpaul/ucf101-subset` from the
Hugging Face Hub), or drop your own `data/UCF101_subset/{train,val,test}/<Class>/*.mp4`.

## Data formats (they differ between the two APIs)

- **Training** (`/v0.6/fine_tuning`) — JSONL of OpenAI `messages`. A clip becomes N
  evenly-sampled frames as `image_url` (inline `data:image/jpeg;base64,...`) plus a text
  question, with the action label as the assistant turn.
- **Inference** (`activity-detection`) — JSONL of `InferenceRecord`
  (`{system, instruction, prompt, inputs: [{type, format, data}]}`). Inputs can be
  `image` frames or a whole `video` (base64); the pipeline samples frames internally
  (`max_video_frames`). Output rows are `{"line_index", "prediction"}`.

## Splits

Uses the **whole** UCF101-subset (10 classes) — not a sub-sample. Conventions
(mirroring the base repo):

- **`train/`** (~30 clips/class) — only used for fine-tune training.
- **`val/`** — used during development to pick the best fine-tune checkpoint.
- **`test/`** (~7 clips/class) — touched once at the end for the headline number
  (base *and* fine-tuned).

How each split maps to a local file and the step that consumes it:

| UCF101 dir | → local file | → used by | Role |
|---|---|---|---|
| `train/` (300 clips) | `dataset/train.jsonl` | step 3 `training_files` | fine-tune training |
| `val/` (30 clips) | `dataset/`**`eval`**`.jsonl` | step 3 `validation_files` | checkpoint selection |
| `test/` (75 clips) | `dataset/`**`eval_infer`**`_baseline.jsonl` | step 4 inference | the headline number |

> ⚠️ "eval" appears in two unrelated filenames: `dataset/eval.jsonl` comes from
> **`val/`** and is the fine-tune's *validation* set (not the test set), while
> `dataset/eval_infer_*.jsonl` comes from **`test/`** and is the final scoring set.

## Evaluation (three modes)

Following the base repo, score the test set three ways:

| Mode | Prompt | Scoring | Command |
|---|---|---|---|
| **Closed-set, strict** | lists the 10 candidate labels | substring match | `run_inference.py [--baseline]` → `evaluate_results.py` |
| **Open-ended, strict** | no labels ("what action?") | substring match | `run_inference.py --open-ended [--baseline]` → `evaluate_results.py` |
| **Open-ended, LLM-judged** | no labels | **Claude Opus 4.8** judges semantic match | …then `llm_judge.py` |

Closed-set is the headline recognition number; the open-ended gap measures how much of
that score is *vocabulary* vs *recognition*. The LLM judge recovers credit for correct
paraphrases the substring matcher misses (e.g. "applying makeup to the eyes" for
`ApplyEyeMakeup`).

## Results

### Baseline (base `newton/c:2.5.1-8b-base`, no fine-tuning)

Held-out test set (75 clips, 10 classes):

| Mode | Baseline | Fine-tuned |
|---|---|---|
| Closed-set, strict (substring) | **70 / 75 = 93.3%** | _(pending — see serving note)_ |
| Open-ended, LLM-judged (Opus 4.8) | **70 / 75 = 93.3%** | _(pending)_ |

Same headline both ways — but **the failures are in different classes**, which is the
interesting part.

**Per-class breakdown (baseline):**

| Class | Closed-set | Open-ended (LLM-judged) | Notes |
|---|---|---|---|
| ApplyEyeMakeup | 6 / 6 (100%) | 6 / 6 (100%) | judge credits "applying eyeshadow/eyeliner" |
| ApplyLipstick | 4 / 4 (100%) | 4 / 4 (100%) | — |
| Archery | 7 / 7 (100%) | 7 / 7 (100%) | — |
| BabyCrawling | 9 / 9 (100%) | 9 / 9 (100%) | judge credits "crawling" |
| BalanceBeam | 4 / 4 (100%) | 2 / 4 (50%) | open-ended confuses beam with "vault" |
| BandMarching | 9 / 9 (100%) | 8 / 9 (89%) | one open-ended answer was "dancing" |
| BaseballPitch | 10 / 10 (100%) | 10 / 10 (100%) | judge credits "pitching" |
| Basketball | 11 / 11 (100%) | 11 / 11 (100%) | — |
| **BasketballDunk** | **1 / 6 (17%)** | **4 / 6 (67%)** | closed-set collapses dunks → "Basketball" |
| BenchPress | 9 / 9 (100%) | 9 / 9 (100%) | judge credits "bench press" |

**The closed-vs-open story.** Closed-set's only systematic failure is `BasketballDunk`
(**1/6**): given the label list, the model picks the more common **Basketball** for dunk
clips. Open-ended *recovers* most of these (**4/6**) — unconstrained, the model freely
says "dunk"/"dunking". So **the label list paradoxically suppresses the finer subclass.**
(Open-ended introduces its own errors instead — `BalanceBeam`→"vault", one
`BandMarching`→"dancing" — which is why both modes net to 93.3%.)

**Fine-tuning target to watch:** `BasketballDunk`. It's the one class the base model
systematically gets wrong closed-set (the granularity/vocabulary gap) — exactly what a
fine-tune on labeled dunk clips should be able to fix. The fine-tuned column above is
pending the serving question below.

## Known open item: serving the fine-tuned model

A completed fine-tune produces a `fine_tuned_model` name (and a `ckp_…` checkpoint). The
`activity-detection` `model_variant` is a **closed enum of base models**, so pointing it
at the fine-tuned model requires the platform to expose that model to inference. Step 4b
passes the `fine_tuned_model` name as the model; if your dev org hasn't wired fine-tuned
models into the batch-inference enum yet, that call is rejected and the "after" number
isn't reproducible until it lands. The training half and the baseline half are fully
working today.

## Notes

- **Dev only.** Endpoints and model availability differ across environments.
- **C2.6 is not fine-tunable** on dev (the `fine-tuning-newton` pipeline accepts only
  C2.5.1 2b/8b). If your video workload needs C2.6, you can serve it but not fine-tune it.
- Large JSONL (inline base64 video) should use the multipart presigned upload; the simple
  `POST /v0.5/files` is fine for the frame-based training splits in this example.
