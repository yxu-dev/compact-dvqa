# Generation and scoring

Evaluate a [trained adapter export](TRAINING.md#evaluate-the-export) or the provided
adapter weights. Run from the repository root in the VLM environment with the base
model, visual encoder, and [prepared evaluation data](DATA.md). Adapter names are
`mi`, `sa`, `fa`, `dparallel-32`,
`dparallel-128`, and `rainbow`; `base` loads no adapter.

For task scores, run generation once for the selected models and configurations,
then run offline scoring. Existing completed responses can be scored directly.
Sharding, functional checks, subset comparisons, and plots are optional.

For a newly trained adapter, set `--assets-dir` to the run's `export` directory,
select its model name, and give it a distinct `--asset-version` label. For example,
the FA export in the training guide uses `/path/to/runs/fa/export` and `fa-run`.
The example below uses the provided SA weights in the downloaded asset bundle.

**Example: evaluate SA with a 32-token canvas and P4.**

```bash
python scripts/generate.py \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --samples /path/to/prepared-data/docvqa_all.jsonl --dataset docvqa \
  --models sa --configs 32-p4 \
  --output-dir /path/to/outputs/docvqa
```

**Alternative comparisons:** replace the model and configuration arguments for the
comparison you want. Seven models at three fixed budgets use
`--models base mi sa fa dparallel-32 dparallel-128 rainbow --configs 32-p4 128-p16 128-p4`.
An adaptive comparison can use `--models sa fa --configs 32-fpd-0.15`.
Choose the selection that answers your comparison question. Each selection defines
one run; the examples do not form a sequence of experiments.

For ChartQA, use `--dataset chartqa` and `chartqa_all.jsonl`. For an optional functional
check, `--limit 1` selects one sample. The optional `--dry-run` reports pending requests
without loading weights or writing outputs. `--models` and `--configs` select
the requested comparison without implicitly expanding it.

## Models and generation settings

Adapters remain unmerged. Asset configurations specify projection names, rank,
scaling, and final training endpoint. The base model runs in BF16; LoRA weights
retain FP32 storage. Generation uses greedy predictions with seed 42 and enables
PyTorch deterministic algorithms in warning mode. The default cuBLAS workspace
configuration is `:4096:8`. Each request records the actual setting. DocVQA adds
the single-word-or-phrase instruction before the common single-line answer
instruction; ChartQA uses the common instruction directly.

All presets in `configs/generation.json` use Elastic caching with gamma 0.9 and
one tracked token per layer. The first forward processes the full visual,
question, and response sequence. Subsequent forwards query remaining MASKs,
newly committed positions, and attention-tracked tokens, reusing cached keys and
values elsewhere. A tracked-attention change triggers full recomputation from
the following layer. Attention is eager and bidirectional.

| Preset | Canvas | Commitment | NFE |
|---|---:|---|---:|
| `32-p4` | 32 | Four positions per forward | 8 |
| `128-p16` | 128 | Sixteen positions per forward | 8 |
| `128-p4` | 128 | Four positions per forward | 32 |
| `32-fpd-0.15` | 32 | Fréchet profile, delta 0.15 | Adaptive |
| `32-fpd-0.30` | 32 | Fréchet profile, delta 0.30 | Adaptive |
| `32-fpd-0.60` | 32 | Fréchet profile, delta 0.60 | Adaptive |
| `32-fpd-0.90` | 32 | Fréchet profile, delta 0.90 | Adaptive |

Fréchet Profile Decoding (FPD) sorts candidate confidence values and selects the
largest prefix satisfying
`max(0, sum(p[:n]) - (n - 1)) - (1 - p[n-1]) > delta`, with a one-position
fallback. FPD selects the positions committed in each forward; Elastic controls
which intermediate states are reused between forwards.
NFE (number of function evaluations) counts language-model forwards per request.
All canvas positions are filled. End-of-sequence (EOS) truncates visible text but does not stop
generation early. Token suppression excludes IDs 126081, 126080, 126346, and
126347; 126348 remains a legal response terminator.

## Shards and request-level recovery

**Optional parallel execution.** The default command processes one shard on one GPU.

Add `--shard-index 0 --num-shards 4` to process every fourth sample starting at
zero. Run indices 0 through 3 on separate GPUs using the same output directory.
Each shard writes `requests-NNN.jsonl`. `CUDA_VISIBLE_DEVICES=1` exposes physical
GPU 1 as the runner's default `cuda:0`. The runner preserves caller device selection.

Run the same command after interruption. Completed newline-terminated records
are retained and skipped, even after a device or repository commit change.
Only the incomplete request is generated again. A partial final line in the
resumed shard is saved as `.interrupted` and removed before append. Each shard has
one active writer. Stop existing workers before changing the shard count; completed requests across all shard files are still skipped.

A request is identified by sample, dataset, model, asset version, full generation
configuration, prompt, seed, and repetition. Hardware and timing batch are recorded
separately from request identity. Keep selected model and data assets unchanged during
an evaluation. The default asset label is `train-v1`. Set `--asset-version` to the
HF asset revision or a distinct label when evaluating another adapter release or
trained export. Intentional additional measurements use `--repeat 1` or a separate output directory.

Each record contains full canvas tokens, raw and visible text, references,
commitment/cache traces, NFE, elapsed time, peak CUDA allocated memory, model
configuration, public source revisions, software versions, GPU model, and attempt
timestamp. Generation does not compute task scores.

## Offline scoring and timing

**Required to obtain quality scores from saved responses.** Run after generation,
or use an existing prediction directory:

```bash
python scripts/evaluate.py --input-dir /path/to/outputs/docvqa
```

This writes `scored/scores.jsonl` and `scored/summary.json` without model loading
or GPU use. Re-run it after more shards finish; saved generation is never replayed.
Incomplete final lines are ignored while scoring.

Answer extraction prefers the last explicit answer cue, then the last short
nonempty line, then a short final sentence. DocVQA reports Average Normalized
Levenshtein Similarity (ANLS) and normalized exact match (EM). ChartQA reports
relaxed accuracy (RA, with 5% numeric tolerance) and EM. ANLS and RA are the
primary task metrics. Whole-answer English-cardinal normalization produces
separate `ra_num` and `em_num` fields, keeping the original scores available.
Units and partial phrases retain their original form.

GPU-synchronized request time includes image preprocessing, visual encoding,
multimodal assembly, language generation, and text decoding. Image file I/O,
model/adapter loading, result serialization, and scoring are outside the timer.
Every generated request is recorded, including those selected with `--limit`.
Per-request seconds are stored as `latency_seconds`; the scoring summary reports
`mean_latency_seconds`. This timing scope is the same on each supported GPU model.

Summaries group requests by model, configuration, seed, repetition, GPU model,
and attempt. Each group reports its completed request count.

## Compare scored runs

**Optional aggregation and plotting.** Use this when comparing multiple scored runs;
`evaluate.py` already produces scores and a summary for an individual run.

```bash
python scripts/summarize_results.py \
  --batch fixed-budget /path/to/docvqa/scored/scores.jsonl /path/to/chartqa/scored/scores.jsonl \
  --batch decoder-study /path/to/decoder-study/scored/scores.jsonl \
  --output-dir /path/to/analysis --plot
```

Give disjoint shards of the same measurement campaign the same batch name.
Give independent timing runs or nested subsets different names. The CSV reports
the request count, mean scores (fractions), mean request latency in seconds,
and mean NFE for GPU generation. It retains the device model, configuration,
asset version, seed, repetition, and contributing attempts. Duplicate sample IDs
within a workpoint raise an error. Use matching sample sets when comparing
quality. The VLM environment includes Matplotlib for plotting. In a separate
analysis environment, install it with `python -m pip install matplotlib==3.9.2`.
CSV export uses the Python standard library.

## Response-canvas analysis

`evaluate.py` also writes an `output_diagnostics` object for each VLM request.
`summarize_results.py` computes the following columns directly from the saved
`token_ids` and visible `text`. Neither command imports the model or uses a GPU.

| Summary column | Definition |
|---|---|
| `mean_visible_token_length` | Mean token count before the first response EOS; the full canvas length when EOS is absent |
| `mean_eos_tokens` | Mean count of response EOS tokens across the whole canvas |
| `mean_rainbow_padding_tokens` | Mean count of the seven designated cyclic-padding tokens across the whole canvas |
| `empty_visible_answer_count` | Number of requests whose saved visible text is blank after whitespace stripping |
| `no_eos_count` | Number of requests with no response EOS in the canvas |

The LLaDA-V response EOS is 126348. Cyclic-padding IDs are 126084 through 126090,
as specified by the Rainbow training target. The padding count includes any
occurrences before EOS and does not assume a contiguous tail. Visible token
length is not the length of the answer extracted by the scorer. Empty output
and missing EOS are independent counts. Classical OCR has no response canvas;
these columns are blank for its rows in a combined CSV.

These are the same scoring and aggregation commands used above, shown together for
canvas analysis on a full set or a chosen subset. If the scored files and summary
already include the diagnostics, no additional run is needed:

```bash
python scripts/evaluate.py --input-dir /path/to/outputs/docvqa
python scripts/summarize_results.py \
  --batch fixed-budget /path/to/outputs/docvqa/scored/scores.jsonl \
  --output-dir /path/to/analysis
```

Re-scoring recomputes quality and output diagnostics from saved responses;
generation latency and NFE remain unchanged. The exported CSV provides the inputs for tables and figures in a chosen analysis directory. Keep the request counts, hardware, and batch labels
alongside each comparison.
