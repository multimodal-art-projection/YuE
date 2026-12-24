# YuE2 duration-control data preparation

Use the intern selection script with a manifest destination. Transfer that JSON to the dedicated host's data_prep directory. Use deliver_urls.py on intern with a comma-separated list of three-digit part numbers followed by the task SSH command and arguments. It sends GET signatures over stdin to private tmpfs on the assigned host. Never put signed URLs in a shell command or a log. Parts already published are skipped.

The SheetSage2 environment uses the existing Python 3.12 venv plus data_prep/sheet_deps on PYTHONPATH. The additional packages are mir_eval 0.8.2, pretty_midi 0.2.10, mido 1.3.3, scipy 1.13.1, importlib_resources 6.5.2 and decorator 5.3.2. SheetSage2 loads the cached adapter and its pinned MERT parent. The pilot reports and the immutable QQ selection are inputs to the supervisor. Keep them with the data. The plan generator uses the repository's native concurrent vLLM worker with the default full-ABC sampling policy. Only the requested model's symbolic plans are generated. No VAE or audio synthesis runs.

After the pilots, launch.sh starts the single writer in tmux on the assigned machine. Each completed part has an ID-level receipt. Each transcribed item has a raw sheet result and a separate acceptance record. Per-part locks let a launch adopt any pilot streams already in flight. On recovery, check the last error, unique writer, host, remaining credentials, monitor, storage and partial outputs before reusing launch.sh. A restart skips completed records and restreams only unfinished parts. Never remove a completed receipt to force a retry.

Status and GPU samples are published on the node. follow_phase2a.py mirrors the latest state and actionable events to intern for the outer watcher. It exits at terminal state or its 24-hour deadline. Re-signing is only needed for outstanding parts if the transfer is protracted.

Rows contain prompt and abc for the training pair. Duration is derived from the parsed quarter-note count and actual ABC tempo. Budgets aggregate repeated sections. A counter records bars completed at section entry. Source times are used directly for LRC placement in half-open structure intervals. Lines outside all intervals are retained without an invented label and counted. Missing genre tags are omitted. Training dropout removes both prompt and score annotations. Metadata remains available for audit. Co-singers form connected groups across the corpus. Unknown singer IDs stay together in training. Each synthetic language, scene and song-form template belongs to one split. DONE.json includes the observed yield and any missing duration buckets.

## Phase 2B training on real QQ songs

Use the assigned YuE2 environment with the repository's `src` on `PYTHONPATH`.
The scripts default to the experiment directories under `/workspace/yue2-exp`.
`build_qq_dataset.py` reads only valid Phase 2A records in `data_prep/qq`.
It stratifies by the integer `target_s` sent in the prompt. The seed is 20261224.
Validation and test contain whole singer components. All 390 replay rows come
from the 120–300 second training buckets. `tokenize_qq.py` caches the two
validation views and balanced training rows. Test is never tokenized.

`launch_plan.sh` expects the UUID-bound `watch_plan.py` monitor running in
`yue2_plan_monitor` in the run directory. It waits for preparation protection
to stop and starts the single training writer in `yue2_train`. The launcher
refuses existing outputs. Preserve them on recovery.

The trainer uses PyTorch 2.10 variable-length FlashAttention. Each song starts
at position zero. Shifted labels include ABC_START through ABC_END, so the
ABC_START input predicts the first score token. All gradients in an update
use the same active-token denominator. The benchmark measures one cold and
ten warm packed forward/backward calls per mode, resets RNG, and makes no
optimizer updates. Only training decoder blocks use the winning mode.
Validation uses the same eager path as the parity check.

`runs/plan_lora_qq2610_v1/results.json` holds current results. Training throughput
excludes validation and startup. Epoch wall time includes validation and
adapter publication. Both adapter links in `checkpoints/plan_lora_qq2610_v1`
are published only after checking all 392 tensor names, shapes and file size.
The intern-side `follow_plan.py` mirrors progress and TensorBoard, emits
events in `phase2b_train_event.json`, and refreshes the matching pending
receipt on terminal status.
