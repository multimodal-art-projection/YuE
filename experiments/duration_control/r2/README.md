# YuE2 duration control, round 2

## Contract recorded 2026-12-24 UTC

The parent is `8c74ecf`. This experiment uses the pinned YuE2-3B and VAE
snapshots in `duration_planner`. All artifacts are rooted at the sibling
`r2/` of the git checkout. It has no dependency on prior adapters or scores.
The panel in `eval_prompts_v2.json` was generated first by `r2_prompts.py`
with seed 831001. QQ provides identifiers, artists, requested tags and
lyrics only. The test split supplies the panel. The train split supplies
native plan requests after validation and test artist exclusions.

* The same streaming state machine drives annotations and incremental prefill.
  Target supervision uses rounded realized seconds in both pools. The matched
  alternative request is preserved separately as `requested_s` for the 12 s gate.
  Quarter-note time is exact across changes of meter. The terminal clock
  stays in the token sequence. The native parser rejects any dangling comment,
  so the before-strip score comparison omits just the terminal clock.
  At expiry a clean forced end takes priority over a dangling outro.
* The first pool reuses the five native gate outputs under the same filters.
  The 640 accepted songs include the 64-song validation split. Connected
  artists and individual lyric templates stay together, including all
  alternatives. The training loader adds no clocks or duration prompt for
  replay rows. Native replay accounts for approximately 15% of training.
* The 196 AR modules use BF16 LoRA and FP32 weighted CE. Each optimizer
  update uses one common denominator across all active tokens and packs.
  The preflight receipt covers independent native forwards on eligible
  songs and bidirectional perturbations. Short rejected examples showed
  a native versus packed BF16 loss gap of 0.0098522. A separate check on
  those examples fixes dense GEMM shapes and compares individual FlashAttention
  calls with packed attention. It leaves production precision unchanged.
* Four symbolic arms use the same tags, lyrics and seeds. Only the clocked
  LoRA prompts have the extra duration field. Main scores exclude paired
  requests. T4 is a separate two-arm semantic screen. Audio and screen
  denominators retain missing, invalid and truncated requests. A failed
  render has an explicit reason and no substitute audio.

## Execution

The gate receipts are `preflight/{text,smoke,parity}.json`. The guarded launch
script admits only the assigned machine and a fresh output tree. The existing
independent GPU watcher supplies the 60 s mean through `preflight/gpu.json`.
The controller waits for each child and checks UUID-specific memory and live
processes before switching backends. The training trace, TensorBoard events,
three epoch adapters and panel reports are under the same output root.
`progress.json` is worker-owned. `status.json` is supervisor-owned and gives
stage ETA in seconds. Stage transitions, release checks and UTC times are
in the status and pipeline log. The intern relay records observations, alerts,
the final comparison tables and the recursive S3 transfer result separately.
Extraction, completion and publication times are unknown until those events.
Round 1 remains independent and retained.
