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

The flow is **baseline-first**: establish the "before" number, fine-tune, then measure
the "after". Inference (step 3/6) and evaluation (step 4/7) reuse the same scripts —
once for the base model, once for the fine-tuned model.

| Step | Command | What it does |
|------|---------|--------------|
| 1. Prepare | `python 1_prepare_data/make_dataset.py` | UCF101 clips → `messages` JSONL (frames inline as base64) |
| 2. Upload | `python 2_upload/upload_files.py` | Upload the train/val JSONL; record `file_ids` |
| 3. Baseline | `python 4_inference/run_inference.py --baseline`<br>`python 4_inference/run_inference.py --baseline --open-ended` | Classify the test set with the **base** C model via JOS batch (`activity-detection`) — the "before". Two runs: closed-set, then open-ended |
| 4. Evaluate baseline | `python 5_evaluate/summarize.py --baseline` (or `evaluate_results.py` / `llm_judge.py` `--baseline`) | Per-class table: closed-set vs open-ended (LLM-judged, Opus 4.8) |
| 5. Fine-tune | `python 3_fine_tune/create_fine_tune_job.py` | LoRA fine-tune via `/v0.6/fine_tuning`; saves `fine_tuned_model` |
| 6. Fine-tuned | `python 4_inference/run_inference.py`<br>`python 4_inference/run_inference.py --open-ended` | Same two runs with the **fine-tuned** model — the "after" |
| 7. Compare | `python 5_evaluate/summarize.py --compare` (closed + open-judged, per class) · or `evaluate_results.py --compare` (closed-set delta only) | Baseline vs fine-tuned |

> The run-order numbers above don't match the directory numbers, by design: there are
> five code modules (`1_prepare_data` … `5_evaluate`) but seven run-steps, because
> inference (`4_inference`) and evaluation (`5_evaluate`) each run twice — before and
> after the fine-tune.

Notes:
- **`--baseline` and `--open-ended` are independent toggles** on `run_inference.py`. The
  four combinations (closed/open × base/fine-tuned) each produce their own job-id and
  label files. Closed-set is scored by substring; open-ended is scored by the LLM judge.
- **Score only after the inference job reaches `COMPLETED`** — a still-`RUNNING` job
  returns partial/zero outputs.
- **`summarize.py` needs both runs for a model** — closed-set *and* open-ended — then
  merges them into one per-class table. `evaluate_results.py` (free, closed-set only) and
  `llm_judge.py` (per-clip reasons) are the standalone variants.
- **`--compare` needs both models scored.** You get the baseline number after step 4,
  long before the fine-tune finishes.

`summarize.py --compare` caveats:
- Needs **all four** jobs `COMPLETED` (baseline + fine-tuned × closed + open).
- It **re-judges both open runs** → ~150 Opus 4.8 calls (~$0.14). It's the one-shot
  before/after view; if you've already eyeballed `summarize --baseline` vs `--finetuned`,
  you don't strictly need it.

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
| Closed-set, strict (substring) | **70 / 75 = 93.3%** | **70 / 75 = 93.3%** |
| Open-ended, LLM-judged (Opus 4.8) | **70 / 75 = 93.3%** | **70 / 75 = 93.3%** |

**Fine-tuning produced no measurable change** — same totals *and* the **same per-class
counts in both modes** (e.g. `BasketballDunk` closed **1/6**, open **4/6** — unchanged).
But the cause is **not** the fine-tune quality: the served checkpoint produces
**byte-identical predictions to base even on its own training clips** (verified — see the
serving note below). So the model isn't actually applying the adapter at inference; this
is a serving/checkpoint open item under platform investigation, **not** evidence about
data scale. The flat numbers below are real but say nothing yet about whether fine-tuning
*would* help — we can't tell until the checkpoint takes effect at serve time. What the
example *does* prove end-to-end: data prep → fine-tune (real checkpoint) → baseline eval
(the 93.3% "before") → the full serving/eval/compare plumbing.

Per-class, baseline → fine-tuned (from `summarize.py --compare`) — every cell is unchanged:

| Class | Closed-set (base → FT) | Open-ended LLM-judged (base → FT) |
|---|---|---|
| ApplyEyeMakeup | 6/6 → 6/6 | 6/6 → 6/6 |
| ApplyLipstick | 4/4 → 4/4 | 4/4 → 4/4 |
| Archery | 7/7 → 7/7 | 7/7 → 7/7 |
| BabyCrawling | 9/9 → 9/9 | 9/9 → 9/9 |
| BalanceBeam | 4/4 → 4/4 | 2/4 → 2/4 |
| BandMarching | 9/9 → 9/9 | 8/9 → 8/9 |
| BaseballPitch | 10/10 → 10/10 | 10/10 → 10/10 |
| Basketball | 11/11 → 11/11 | 11/11 → 11/11 |
| BasketballDunk | 1/6 → 1/6 | 4/6 → 4/6 |
| BenchPress | 9/9 → 9/9 | 9/9 → 9/9 |

```
Closed-set         : base 70/75 (93.3%) → FT 70/75 (93.3%)  Δ +0.0%
Open-ended (judged): base 70/75 (93.3%) → FT 70/75 (93.3%)  Δ +0.0%
```

For the *baseline*, the same headline both ways hides a more interesting structure — the
failures are in **different classes** per mode:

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
fine-tune on labeled dunk clips should be able to fix. Fill the fine-tuned column by
running steps 5–7; serving uses `config.checkpoint_id` (see below).

## Serving the fine-tuned model (how the "after" works)

The fine-tune produces a **checkpoint** (`ckp_…`). To serve it for batch inference, run
the **base** `model_variant` and attach the checkpoint on the **`worker.checkpoint` input
port** — the `activity-detection` worker merges the LoRA adapter onto the base model.
Full request:

```json
POST /v0.5/batch/jobs
{
  "name": "fusion-finetuned-inference",
  "pipeline_type": "batch",
  "pipeline_key": "activity-detection",
  "inputs": {
    "worker.data":       [ { "kind": "file",       "file_id": "fusion_eval_infer_finetuned_c054a1fb.jsonl" } ],
    "worker.checkpoint": [ { "kind": "checkpoint", "checkpoint_id": "ckp_1sxcb0jmgc8y5az5d27zr7tnkg" } ]
  },
  "parameters": {
    "worker": {
      "parallelism": 1,
      "config": {
        "model_variant": "newton/c:2.5.1-8b-base",
        "generation": { "do_sample": false, "max_new_tokens": 64 }
      }
    }
  }
}
```

The **only** difference from a baseline job is the added `worker.checkpoint` input
(`model_variant` stays the base):

```diff
  "inputs": {
    "worker.data":       [ { "kind": "file", "file_id": "..." } ],
+   "worker.checkpoint": [ { "kind": "checkpoint", "checkpoint_id": "ckp_..." } ]
  }
```

`run_inference.py` builds this automatically: with no `--baseline`, it reads
`dataset/checkpoint_id.txt` (written by step 5) and attaches it on `worker.checkpoint`.

**Picking the checkpoint.** A fine-tune may save several checkpoints (one per
`save_steps`), each with `val/` metrics. `create_fine_tune_job.py` keeps the one with the
**lowest `eval_loss`** (what the `val/` split is for) and writes it to
`dataset/checkpoint_id.txt`; override with `run_inference.py --checkpoint <ckp_id>`. (This
demo's run produced a single checkpoint, so there's nothing to choose.)

> **⚠️ On dev today the fine-tuned checkpoint has no observable effect.** The job is
> accepted and runs, but the served model returns **byte-identical predictions to the
> base — even on its own training clips** (`BasketballDunk` training clips the model saw
> 56× are still predicted "Basketball"). So either the LoRA adapter is a no-op or the
> merge isn't taking effect at inference; it's under platform investigation. The serving
> **format above is correct** (per platform guidance) — this is why the "after" numbers
> match the baseline exactly.
>
> Wrong knobs we ruled out along the way: passing the checkpoint *name* as `model_variant`
> (rejected by the base-only enum), and `config.checkpoint_id` (accepted but silently
> ignored — it must be the `worker.checkpoint` **port**). The job's `fine_tuned_model`
> field also stays `None` (the `promote` → `/v0.5/models` path is *Future support*).

> Contributing factor: the worker's fixed `max_steps=1024` over-trained this 300-clip set
> to **~56 epochs** (eval_loss ~1.21). The canonical API exposes `n_epochs` but not
> `max_steps`, so small datasets over-train — worth tuning once serving is confirmed.

## Notes

- **Dev only.** Endpoints and model availability differ across environments.
- **C2.6 is not fine-tunable** on dev (the `fine-tuning-newton` pipeline accepts only
  C2.5.1 2b/8b). If your video workload needs C2.6, you can serve it but not fine-tune it.
- Large JSONL (inline base64 video) should use the multipart presigned upload; the simple
  `POST /v0.5/files` is fine for the frame-based training splits in this example.
