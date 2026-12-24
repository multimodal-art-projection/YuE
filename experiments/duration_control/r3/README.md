# YuE2 duration control, Round 3

## Contract recorded 2026-12-24 UTC

The parent revision is `07f3ab77e611742a9ccef9a6059b73adbf0b1b76`.
The pinned 3B and VAE snapshots come from `duration_planner.py`. The panel,
baseline measurements, BaseBarGuardV2 and semantic-only T4 screen come from
Round 2. Round 2 adapters are incompatible with the new clock and rank.

The budget is rounded once in quarters. The paired bar tracker expands rests
and accumulates exact fractions. Clocks stop at open ties, including ties
across existing section headers. A standalone closing clock suppresses the
next inline clock. The first decision after a closing clock includes ABC_END.
The offline and incremental paths consume the same native tokens.

The filtered R2 rows and bucket counts are in `preflight/reuse{1,2}.jsonl`
and `preflight/reuse.json`. Duration bins use realized seconds, lower bound
inclusive and upper bound exclusive except 300 s. Four retained R2 scores
above 300 s count separately. All new Pool 1 requests target unfilled bins.
The connected split groups sources, prompts, artists, lyric keys and templates.
The labels use rounded realized time. The original alternative request stays
in `requested_s`. Replay adds 20% of the conditioned training row count.

Each epoch uses 130 windows of whole-song packs. Each window normalizes by
the sum of all active label weights. Rank 32 adapters are saved after each
validation. The closing probe reads held-out terminal zero-clock states.
The unguarded 24-prompt sweep selects one epoch for both 36-prompt arms.
The 12 frozen-pipeline requests and 12 semantic screens use identical IDs.

## Operation

From the remote checkout, run the preflight entry points with the experiment
venv, offline snapshots and CUDA index 0. The order is `check_r3.py text`,
`r3_gen_data.py reuse`, `r3_native.py smoke`, `check_r3.py parity`.
The independent `watch_plan.py` watcher runs in `r3/preflight` with a
relative `status.json` symlink to the controller status and a four-hour limit.
`r3_launch.py` runs on intern after matching commits. Its receipt covers
only launch. The systemd relay is responsible for final transfer and status.

The remote controller accepts `--from pool1|pool2|split|train|eval|audio|done`.
Resume in the same tmux environment with the recorded revision after checking
the old controller and worker have exited. Pool journals preserve completed
attempts. A partial training stage is retained separately and training
restarts at its stage boundary. Completed symbolic batches and renders
can be reused. The supervisor owns status, children own progress and the
relay mirrors them. Generation, verification and publication times are
recorded separately in the output receipts when available.
