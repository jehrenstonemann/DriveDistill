# On-policy trajectory distillation

This extension targets mistakes at states visited by a driving student in closed-loop
CARLA. The student first drives and records observations. During subsequent training,
a frozen SimLingo teacher labels those same observations with speed and route
waypoints. The student learns from teacher disagreement on selected on-policy states
while still learning the original ground-truth objective on an offline dataset. The
teacher is **not** run inside CARLA during data collection.

## Result

The student checkpoint at **optimizer step 2,400** achieved a mean driving score
of **87.0761** across all 220 Bench2Drive routes at traffic-manager seed 42. Its
mean route completion was **99.4798%** and mean infraction penalty was **0.8726**.
All 220 routes produced valid results: 214 finished with status `Completed`, six
ended with `Failed - Agent deviated from the route`, and none failed due to
infrastructure errors. These are observed results for this checkpoint and seed;
they are not a multi-seed performance estimate.

## Requirements and inputs

- Use the repository's CARLA 0.9.15 / Bench2Drive 0.0.3 setup and Python environment.
  Collection and evaluation use Slurm through `start_eval.py`; adapt the partition,
  account, ports, and resource limits for your cluster.
- Supply the initial student checkpoint (the experiment used a DeepSpeed directory
  named `epoch=015.ckpt`) and the frozen SimLingo teacher checkpoint (a directory
  named `epoch=013.ckpt`). The former is not included in this repository. Record their
  source revisions and SHA-256 manifests before running.
- Supply an offline dataset path readable by SimLingo's dataloader. The reported
  checkpoint trained from a shuffled sample drawn across **all ten `part1`
  SquashFS training shards**; it did not traverse every offline sample. `part2`
  was held out and was never a training input. See the upstream
  [dataset instructions](https://github.com/RenzKa/simlingo#dataset-download) and
  [dataset licence](https://github.com/RenzKa/simlingo/blob/main/LICENCE_Dataset)
  before downloading or redistributing data or model parameters.
- `leaderboard/data/bench2drive220.xml` and the 220 per-route XMLs under
  `leaderboard/data/bench2drive_split` define the evaluation routes. The 30 selected
  collection route XMLs are under `data/on_policy_routes/mistake_centered_collection`.

The reported run used 30 collection routes, traffic-manager seeds 1 and 2, and
obtained 59 valid route-seed rollouts: 9,686 frames, 8,329 trainable frames, and
2,379 usable moving frames. The selection recipe is in
`scripts/ncsa/on_policy/collect_mistake_centered.sh`: ten scenario families,
three routes per family,
selection seed 2027, and a fixed excluded-ID list. Keeping the XMLs makes that
selection independent of later route-selector changes.

## Data collection

Activate the SimLingo environment and choose an output root that does not contain
existing rollouts. For example:

```bash
python -u start_eval.py \
  --mode student \
  --out-root "$COLLECTION_RESULTS" \
  --route-path data/on_policy_routes/mistake_centered_collection \
  --checkpoint "$STUDENT_CKPT" \
  --partition "$SLURM_PARTITION" --account "$SLURM_ACCOUNT" \
  --slurm-time 02:00:00 --slurm-mem 40gb \
  --max-parallel-jobs 8 --tries 3 --seeds 1 2 \
  --on-policy-data-root "$MISTAKE_DATA_ROOT" \
  --on-policy-run-id baseline_epoch_015 \
  --on-policy-priority-scale 0.0 \
  --on-policy-recovery-horizon 10 \
  --student-hydra-config simlingo_base_training/config/experiment/distill_custom_timm.yaml

python tools/validate_mistake_dataset.py \
  "$MISTAKE_DATA_ROOT/data/simlingo/on_policy" \
  --min-routes 50 --min-frames 8000 --min-usable-frames 2000 --json
```

Each rollout is stored at
`<root>/data/simlingo/on_policy/<run>_seed_<seed>/rollouts/Town..._route_<id>/`
with `rgb/*.jpg`, `measurements/*.json.gz`, and `results.json.gz`. A measurement
contains the student's waypoint prediction, route context, pose, speed, control, and
`closed_loop_recovery_error`. After the run, the recorder compares each predicted
speed waypoint sequence with later **executed student poses**, expressed in the
original ego frame, over at most ten future frames. This recovery error is a
collection heuristic, not a ground-truth measure of teacher advantage.

The recorder replaces an existing route directory for the same run ID and route.
Use a fresh data root or a distinct run ID to preserve earlier rollouts.

## Training

The step-2,400 training run uses:

| Component | Setting |
|---|---|
| Offline stream | Shuffled draw across all ten `part1` shards; 99% routes train, 1% validation |
| Correction stream | Weighted with replacement to form 5% of each resulting training epoch |
| Eligibility | Recovery error >= 0.5; stopped frames (`speed < 0.1`) get zero weight; balance by route |
| Correction target | Frozen teacher's native speed and route waypoints on the stored student observations |
| Loss | Offline ground-truth loss + 0.2 x mean of speed/route correction losses |
| Gate | Independent per-head mean-L1 student/teacher error >= 0.5, on-policy rows only |
| Optimization | Student waypoint adaptor only (279,040 parameters), LR 1e-7, weight decay 0 |
| Trust region | Project each trainable head tensor to <= 0.5% relative L2 drift from its initial value |

Offline rows are excluded from teacher waypoint correction. On-policy rows are
excluded from the offline ground-truth loss: the student's subsequent failed
execution is not an expert target. Accepted correction errors are divided by the
**full batch size**, so rare accepted rows have correspondingly smaller influence.
The teacher's vision/query feature losses are disabled.

The portable entry point is `scripts/on_policy/train.sh`; it takes checkpoints,
data roots, and output paths from `SIMLINGO_*` environment variables. The exact
Delta launcher `scripts/ncsa/on_policy/train_step_matched_full_part1.sh` mounts all ten `part1`
SquashFS shards as a data-only Apptainer overlay, validates the collected rollouts,
and refuses to reuse an output directory. Its `smoke` mode runs two optimizer
steps and writes a DeepSpeed checkpoint; its `train` mode caps the run at 3,600
optimizer updates and checkpoints every 1,200 updates. The run used a shuffled
prefix from the 993,115 eligible offline samples across all ten shards, with a
5% weighted on-policy correction stream. Batch size was six. The OneCycleLR
scheduler was configured for 43,296 total steps, not compressed into the short
run. The optional `max_steps`, `checkpoint_every_n_train_steps`, and
`model.scheduler_total_steps` settings leave existing training behavior unchanged
when unset. Adapt the launcher's site-specific paths, SquashFS sizes, Slurm
resources, and environment before rerunning it.

Checkpoint selection used
`scripts/ncsa/on_policy/evaluate_step_matched_screen.sh` on the three held-out
route XMLs in `data/on_policy_routes/mistake_centered_screen` at seeds 1-5.
`tools/select_step_matched_checkpoint.py` applied the predeclared highest-mean
driving-score rule and selected step 2,400, which scored **91.4030** on that
15-route-seed screen. The selection summary is stored locally at
`eval_results/Bench2Drive/step_matched_full_part1_screen_selection.json` and is
excluded from Git. `scripts/ncsa/on_policy/evaluate_step_matched_220.sh` evaluated the selected checkpoint
on all 220 routes at seed 42. The screen is a checkpoint-selection mechanism, not
the reported 220-route benchmark.

Only the step-2,400 DeepSpeed directory was retained under
`/projects/bgpb/xhuang10/simlingo_mistake_centered/step_matched_full_part1/train/checkpoints/`.
The smoke checkpoint, other checkpoint snapshots, duplicate `last.ckpt`, and raw
screen outputs were removed as intermediates. Re-running checkpoint selection
requires regenerating its inputs; the JSON selection report preserves aggregate
screen scores but not per-route screen evidence.

## 220-route evaluation

The reported evaluation used the 220 route XMLs under
`leaderboard/data/bench2drive_split`, traffic-manager seed 42, and
`simlingo_base_training/config/experiment/distill_custom_timm.yaml`. To run the
selected checkpoint without any earlier benchmark outputs, use a fresh output
directory and adapt the Slurm settings for your cluster:

```bash
python -u start_eval.py \
  --mode student \
  --out-root "$EVAL_RESULTS" \
  --route-path leaderboard/data/bench2drive_split \
  --checkpoint "$STEP_2400_CKPT" \
  --partition "$SLURM_PARTITION" --account "$SLURM_ACCOUNT" \
  --slurm-time 02:00:00 --slurm-mem 40gb \
  --max-parallel-jobs 9 --tries 3 --seeds 42 \
  --student-hydra-config simlingo_base_training/config/experiment/distill_custom_timm.yaml
```

The Delta launcher `scripts/ncsa/on_policy/evaluate_step_matched_220.sh` records the exact local
`start_eval.py` invocation. The final
per-route outputs are stored locally under
`eval_results/Bench2Drive/step_matched_full_part1_selected_220_seed42/` and are
excluded from Git. Check that all 220 routes have valid results before computing
mean driving score, route completion, or infraction penalty; do not score a CARLA
or infrastructure crash as a driving failure. This run produced the 87.0761 score
reported above, with 214 completed routes and six route deviations.

## Tests and repository artifacts

Run `python -m unittest discover -s tests -v` for the nine focused loss, gate,
trust-region, sampler, and screen-selection tests. The step-2,400 run was preceded
by a GPU smoke test that completed two real optimizer steps and saved a DeepSpeed
checkpoint.

This Git repository contains source code, configs, route definitions, and procedures;
it does **not** contain the large offline corpus, collected rollout images,
checkpoints, local Slurm state, or raw CARLA outputs. For byte-level provenance,
record the Git revision and SHA-256 hashes of those external artifacts alongside the
CARLA, Bench2Drive, PyTorch, CUDA, and dependency versions used for each run.
