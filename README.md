# Fine-Tuning the Newton C Model on Archetype AI — an end-to-end example

This repository is a hands-on, end-to-end example of **fine-tuning the Archetype AI
Newton C model** — internally the **Newton C-series** multimodal model — and measuring
whether the fine-tuned model beats the base model on a video task.

The task is **video action recognition**: given a short clip, name the action. We use
a 10-class subset of [UCF101](https://www.crcv.ucf.edu/data/UCF101.php).

Everything runs in the cloud against the **Prod** platform through the API. You don't
need a GPU or the model weights — just an API key.

## The idea

Newton C is Archetype's C-series multimodal model (served under the `Newton::`/`newton` namespace).
It reasons over images, video, and text. This example:

1. **Baseline (no training).** Run the **base** C model on the test clips and score it.
2. **Fine-tune.** LoRA-fine-tune the same base model on labeled UCF101 clips.
3. **Compare.** Run the fine-tuned model on the same test clips and compare.

Both the baseline and the fine-tuned run are scored through the **same batch-inference
pipeline**, so the comparison isolates the model, not the harness.

## Two platform surfaces (this is the important part)

Fine-tuning and inference go through **different** APIs:

| Step | API | Endpoint |
|---|---|---|
| **Fine-tune** | Canonical fine-tuning API (OpenAI-style; the Console uses it too) | `POST /fine-tuning/jobs` |
| **Inference** (baseline *and* fine-tuned) | JOS batch jobs | `POST /batch/jobs`, `pipeline_key: activity-detection` |

> Since platform 2.0 all paths are relative to `ATAI_API_ENDPOINT=https://platform.u1.archetypeai.app/api`
> (the old `api.u1.archetypeai.app/v0.5|v0.6` host no longer resolves).

`atai_ft.py` wraps the fine-tuning API; `jos.py` wraps batch inference.

## Which model? **`newton/c:2.5.1-8b-base`**

What can be fine-tuned on **Prod** (`platform.u1.archetypeai.app`) as of **2026-11-23**
(platform 2.0.1). Checked against the batch pipeline registry, the `/models` registry,
and a live fine-tune job:

| Model (`/models` tag) | Fine-tunable (`fine-tuning-newton`) | Servable (`activity-detection`) |
|---|---|---|
| **C 2.5.1-8b** (`newton-c-2-5-1-8b`) | ✅ — the default base | ✅ |
| C 2.5.1-2b (`newton-c-2-5-1-2b`) | ⚠️ pipeline preset exists, but the API offers no way to select it (see below) | ❌ (not in the serving presets) |
| C 2.6-8b (`newton-c-2-6-8b`) / 2.6-30b-a3b | ❌ (not in the fine-tune presets) | ✅ |
| Fusion 1.0 (`newton-fusion-1-0`) | ❌ (no fine-tuning pipeline) | via Direct Query / chat completions, not this pipeline |
| Visual-Audio C 2.5 / 2.6 | ❌ | ✅ |

The only training pipelines on Prod are `fine-tuning-newton` (C 2.5.1) and the two Omega
ones (`fine-tuning-omega`, `knn-fine-tuning-omega`). So **this example covers the 8B model
only**, and Fusion cannot be fine-tuned today.

The canonical create takes `model: "newton"` and does **not** expose a variant knob. The
job response shows `base_model_tag: "newton-c-2-5-1-8b"`, but sending `base_model_tag` on
create is silently ignored (the job still uses 8b). The baseline inference is pinned to
the same base, so the before/after is apples-to-apples.

## Pipeline at a glance

The flow is **baseline-first**: establish the "before" number, fine-tune, then measure
the "after". Inference (step 3/6) and evaluation (step 4/7) reuse the same scripts —
once for the base model, once for the fine-tuned model.

| Step | Command | What it does |
|------|---------|--------------|
| 1. Prepare | `python 1_prepare_data/make_dataset.py` | UCF101 clips → `messages` JSONL (frames inline as base64) |
| 2. Upload | `python 2_upload/upload_files.py` | Upload the train/val JSONL; record `file_ids` |
| 3. Baseline | `python 4_inference/run_inference.py --baseline`<br>`python 4_inference/run_inference.py --baseline --open-ended` | Classify the test set with the **base** C model via JOS batch (`activity-detection`) — the "before". Two runs: closed-set, then open-ended |
| 4. Evaluate baseline | `python 5_evaluate/evaluate_results.py --baseline`<br>`python 5_evaluate/llm_judge.py --baseline`<br>`python 5_evaluate/summarize.py --baseline` | Score the "before": closed-set (substring match, free), then open-ended (LLM-judged, with per-clip reasons), then both in one per-class table. See [Scoring options](#scoring-options) |
| 5. Fine-tune | `python 3_fine_tune/create_fine_tune_job.py` | LoRA fine-tune via `/fine-tuning`; saves the best **checkpoint id** to `dataset/checkpoint_id.txt`. Takes **~3 h** on Prod (2.0 run: 10,460 s, 1,024 steps) |
| 6. Fine-tuned | `python 4_inference/run_inference.py`<br>`python 4_inference/run_inference.py --open-ended` | Same two runs with the **fine-tuned** model — the "after" |
| 7. Compare | `python 5_evaluate/evaluate_results.py --compare`<br>`python 5_evaluate/summarize.py --compare` | Baseline vs fine-tuned: closed-set delta (free), then closed + open-ended per class |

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
- **`--compare` needs both models scored.** You get the baseline number after step 4,
  long before the fine-tune finishes.

### Scoring options

`summarize.py` is all you need. The other two are for a quicker or a deeper look — all
take `--baseline`, `--finetuned`, or (except `llm_judge.py`) `--compare`.

| Script | Scores | Cost | Use it when |
|---|---|---|---|
| `summarize.py` | Closed-set **and** open-ended (LLM-judged), one per-class table | ~75 Claude calls per model | Default — needs both runs (closed + open) for that model |
| `evaluate_results.py` | Closed-set only, with precision / recall / F1 | Free | Quick check right after the closed-set run |
| `llm_judge.py` | Open-ended only, with the judge's reason for every clip | ~75 Claude calls | You want to see *why* a clip was marked right or wrong |

Open-ended answers are free text (e.g. "applying eye makeup"), so they're graded by
a Claude judge rather than substring match. Needs `ANTHROPIC_API_KEY` in `.env` and
`uv sync --extra judge`.

The judge defaults to **Claude Opus 5.5** (`claude-opus-5-5`). To use another model, set
`JUDGE_MODEL` in `.env` or pass `--judge-model` to `llm_judge.py` / `summarize.py`:

```bash
python 5_evaluate/llm_judge.py --baseline --judge-model claude-sonnet-5-5
```

The judge sees the full label set, so a vague answer only counts if it can't be mistaken
for another class: "marching" passes for `BandMarching`, but "playing basketball" fails for
`BasketballDunk` and "applying makeup" fails for `ApplyEyeMakeup` (it fits `ApplyLipstick`
too). Opus 4.8 and Opus 5.5 agree on these borderline cases.

Use a current Claude model (4.6 or newer). Judge both runs of a before/after comparison
with the **same** model and rubric.

`summarize.py --compare` caveats:
- Needs **all four** jobs `COMPLETED` (baseline + fine-tuned × closed + open).
- It **re-judges both open runs** → ~150 judge calls. It's the one-shot
  before/after view; if you've already eyeballed `summarize --baseline` vs `--finetuned`,
  you don't strictly need it.

State flows between steps through small files in `dataset/` (`file_ids.json`,
`checkpoint_id.txt`, `*_job_id.txt`, `eval_labels_*.json`).

## Setup

```bash
cp .env.example .env          # set ATAI_API_KEY (endpoint defaults to Prod)

# Option A — uv (recommended)
uv sync                       # creates .venv and installs dependencies
uv sync --extra judge         # + anthropic, only for the LLM judge (5_evaluate/llm_judge.py, summarize.py)
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Option B — plain venv + pip
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install requests opencv-python pillow
```

With the venv active, run each step as `python <script>` (or skip activation and use
`uv run python <script>`). Leave it with `deactivate`.

If your shell exports `ATAI_API_ENDPOINT` / `ATAI_API_KEY`, they take precedence over
`.env` — run `unset ATAI_API_ENDPOINT ATAI_API_KEY` first.

## Getting the data

The raw UCF101 clips are large and **not committed**. Fetch the 10-class subset (~100 MB)
with `1_prepare_data/ucf101_dataset.py` (downloads `sayakpaul/ucf101-subset` from the
Hugging Face Hub), or drop your own `data/UCF101_subset/{train,val,test}/<Class>/*.mp4`.

## Data formats (they differ between the two APIs)

- **Training** (`/fine-tuning`) — JSONL of OpenAI `messages`. A clip becomes N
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
| **Closed-set, strict** | lists the 10 candidate labels | label match (longest class name in the answer must be the true label) | `run_inference.py [--baseline]` → `evaluate_results.py` |
| **Open-ended, strict** | no labels ("what action?") | substring match | `run_inference.py --open-ended [--baseline]` → `evaluate_results.py` |
| **Open-ended, LLM-judged** | no labels | a **Claude** judge (Opus 5.5 by default) checks semantic match | …then `llm_judge.py` |

Closed-set is the headline recognition number; the open-ended gap measures how much of
that score is *vocabulary* vs *recognition*. The LLM judge recovers credit for correct
paraphrases the substring matcher misses (e.g. "applying makeup to the eyes" for
`ApplyEyeMakeup`).

## Results

### Platform 2.0 run (Prod, 2026-11-23)

Held-out test set (75 clips, 10 classes), base `newton/c:2.5.1-8b-base`, judged by
Claude Opus 5.5 with the label-set rubric:

| Mode | Baseline | Fine-tuned |
|---|---|---|
| Closed-set, strict | 68 / 75 = 90.7% | *pending* |
| Open-ended, LLM-judged (Opus 5.5) | 65 / 75 = 86.7% | *pending* |

Per-class baseline (`summarize.py --baseline`):

| Class | Closed-set | Open-ended (LLM-judged) | Notes |
|---|---|---|---|
| ApplyEyeMakeup | 6 / 6 | 4 / 6 | two "applying makeup" answers also fit ApplyLipstick |
| ApplyLipstick | 4 / 4 | 4 / 4 | — |
| Archery | 7 / 7 | 7 / 7 | — |
| BabyCrawling | 9 / 9 | 9 / 9 | — |
| BalanceBeam | 4 / 4 | 0 / 4 | open-ended answers "vault" on all four clips |
| BandMarching | 9 / 9 | 8 / 9 | one "dancing" |
| BaseballPitch | 10 / 10 | 10 / 10 | — |
| Basketball | 9 / 11 | 10 / 11 | closed-set calls two of them "BasketballDunk"; open-ended one "dunking" |
| **BasketballDunk** | **1 / 6** | **4 / 6** | closed-set collapses dunks → "Basketball" |
| BenchPress | 9 / 9 | 9 / 9 | — |

### Earlier run (June 2026, platform 1.x)

> ⚠️ Not comparable to the 2.0 run. Its closed-set numbers counted a "BasketballDunk"
> answer as correct for a `Basketball` clip (the label is a substring of the answer — fixed
> since), and its open-ended numbers used Claude Opus 4.8 with an earlier, more lenient
> rubric. Kept for the shape of the result: fine-tuning fixes `BasketballDunk`.

| Mode | Baseline | Fine-tuned |
|---|---|---|
| Closed-set, strict (substring) | 70 / 75 = 93.3% | **72 / 75 = 96.0%** (+2) |
| Open-ended, LLM-judged (Opus 4.8) | 70 / 75 = 93.3% | **71 / 75 = 94.7%** (+1) |

The fine-tune learned to emit the dataset's terse class labels and **recovered exactly the
granularity gap we set out to fix** — `BasketballDunk`, which the base model collapses to
"Basketball." Open-ended dunk recognition went **4/6 → 6/6**; closed-set **1/6 → 3/6**. The
cost is a classic fine-tuning **trade-off**: one `BalanceBeam` open-ended clip regressed
(2/4 → 1/4). Net: **+2 closed-set, +1 open-ended-judged** — a real, if modest, win on a
300-clip demo set.

> **Serving must use the `worker.checkpoint` port.** An earlier version of this example
> attached the checkpoint via `config.checkpoint_id`, which the platform **silently
> ignores** — so the "fine-tuned" runs were really base-model runs and showed *zero*
> change. Served correctly via the port (below), the adapter works. If you see a perfectly
> flat before/after, check that you're using the port, not `config.checkpoint_id`.

Full per-class, baseline → fine-tuned (from `summarize.py --compare`):

| Class | Closed-set (base → FT) | Open-ended LLM-judged (base → FT) |
|---|---|---|
| ApplyEyeMakeup | 6/6 → 6/6 | 6/6 → 6/6 |
| ApplyLipstick | 4/4 → 4/4 | 4/4 → 4/4 |
| Archery | 7/7 → 7/7 | 7/7 → 7/7 |
| BabyCrawling | 9/9 → 9/9 | 9/9 → 9/9 |
| BalanceBeam | 4/4 → 4/4 | 2/4 → **1/4** ⬇️ |
| BandMarching | 9/9 → 9/9 | 8/9 → 8/9 |
| BaseballPitch | 10/10 → 10/10 | 10/10 → 10/10 |
| Basketball | 11/11 → 11/11 | 11/11 → 11/11 |
| **BasketballDunk** | **1/6 → 3/6** ⬆️ | **4/6 → 6/6** ⬆️ |
| BenchPress | 9/9 → 9/9 | 9/9 → 9/9 |

```
Closed-set         : base 70/75 (93.3%) → FT 72/75 (96.0%)  Δ +2.7%
Open-ended (judged): base 70/75 (93.3%) → FT 71/75 (94.7%)  Δ +1.3%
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

**The fine-tuning target was `BasketballDunk`** — the one class the base model
systematically gets wrong closed-set (the granularity/vocabulary gap). The fine-tune
recovered exactly that (1/6 → 3/6 closed, 4/6 → 6/6 open), which is the result above.

## Reproducibility

If you run these steps you should see a **similar shape** — not the exact numbers. Treat
the *direction* (fine-tuning fixes `BasketballDunk`, small net lift, one trade-off) as the
result, not the per-clip counts.

- **Deterministic:** data prep (fixed frame sampling on committed clips) and **baseline**
  closed-set inference (`do_sample: false`, greedy) — so the 68/75 closed-set baseline
  should reproduce *as long as the platform's base `newton/c:2.5.1-8b-base` checkpoint and
  the `activity-detection` pipeline are unchanged*. (Open-ended answers moved between the
  June run and the 2.0 run: `BalanceBeam` went from 2/4 to 0/4 "vault".)
- **Variable:** the **fine-tune** produces a different checkpoint each run (8B LoRA + GPU
  non-determinism; `seed` helps but doesn't guarantee bit-exactness), the **eval is tiny**
  (75 clips → a 1–2 clip change is noise), and the **LLM judge** varies ±1–2 clips on
  borderline cases (run it 3× and take the median for stability).
- **Platform drift:** the platform is mutable — pipeline versions, the worker image, the base
  checkpoint, and the worker's fixed `max_steps` can change and move the numbers. (During
  development the `worker.checkpoint` port and `config.checkpoint_id` behavior both shifted.)

So a re-run could land anywhere from no lift to a few clips of gain, with a possibly
different class trading off — expected for a 300-clip demo on a near-saturated eval.

## Serving the fine-tuned model (how the "after" works)

The fine-tune produces a **checkpoint** (`ckp_…`). To serve it for batch inference, run
the **base** `model_variant` and attach the checkpoint on the **`worker.checkpoint` input
port** — the `activity-detection` worker merges the LoRA adapter onto the base model.
Full request:

```json
POST /batch/jobs
{
  "name": "newton-c-finetuned-inference",
  "pipeline_type": "batch",
  "pipeline_key": "activity-detection",
  "inputs": {
    "worker.data":       [ { "kind": "file",       "file_id": "newton_c_eval_infer_finetuned_c054a1fb.jsonl" } ],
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

> **⚠️ Use the `worker.checkpoint` port — not `config.checkpoint_id`.** Two wrong knobs
> we ruled out: passing the checkpoint *name* as `model_variant` (rejected by the base-only
> enum), and `config.checkpoint_id` (**accepted but silently ignored** — runs the base
> model, giving a deceptively flat before/after). Only the `worker.checkpoint` **port**
> actually applies the adapter. Also note the job's `fine_tuned_model` field stays `None`
> (the `promote` → `/models` path is *Future support*), so you reference the `ckp_…`
> id directly.

> Note on training: the worker's fixed `max_steps=1024` ran this 300-clip set to **~56
> epochs** — heavy over-training. June run: eval_loss ~1.21, and it still produced a useful
> adapter (`BasketballDunk` 1/6 → 3/6 closed, 4/6 → 6/6 open). Platform 2.0 run
> (2026-11-23): one checkpoint at step 1024, eval_loss 1.103, 10,460 s (~2 h 54 min). The canonical API exposes `n_epochs`
> but not `max_steps`; with more data, 1024 steps would be a saner schedule.

## Notes

- **Prod.** Endpoints and model availability differ across environments (stage/dev).
- **C2.6 and Fusion are not fine-tunable** (the `fine-tuning-newton` pipeline accepts only
  C2.5.1 2b/8b). If your video workload needs C2.6, you can serve it but not fine-tune it.
- If your shell exports `ATAI_API_ENDPOINT` / `ATAI_API_KEY`, they override `.env`.
- Large JSONL (inline base64 video) should use the multipart presigned upload; the simple
  `POST /files` is fine for the frame-based training splits in this example.
