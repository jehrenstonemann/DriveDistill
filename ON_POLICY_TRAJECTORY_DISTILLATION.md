# On-policy trajectory distillation (experimental)

This extension targets mistakes at states visited by a driving student in closed-loop
CARLA. The student first drives and records observations. During subsequent training,
a frozen SimLingo teacher labels those same observations with speed and route
waypoints. The student learns from teacher disagreement on selected on-policy states
while still learning the original ground-truth objective on an offline dataset. The
teacher is **not** run inside CARLA during data collection.

This is an experimental method, not a claim of established improvement. In the
ControlLoss-anchor experiment, the on-policy student's driving-score difference from
the original student was +0.7511 on 219 paired Bench2Drive routes (seed 42), with a
paired bootstrap 95% confidence interval of [-1.8486, +3.3265]. One baseline route
was missing after a CARLA crash, so it was excluded rather than scored as zero. A
full-part1-anchor comparison is still in progress; do not infer its outcome from the
ControlLoss result.

## Requirements and inputs

- Use the repository's CARLA 0.9.15 / Bench2Drive 0.0.3 setup and Python environment.
  Collection and evaluation use Slurm through `start_eval.py`; adapt the partition,
  account, ports, and resource limits for your cluster.
- Supply the initial student checkpoint (the experiment used a DeepSpeed directory
  named `epoch=015.ckpt`) and the frozen SimLingo teacher checkpoint (a directory
  named `epoch=013.ckpt`). The former is not included in this repository. Record their
  source revisions and SHA-256 manifests before running.
- Supply an offline dataset path readable by SimLingo's dataloader. The initial
  experiment used a 171-route `ControlLoss` subset, **not** the complete
  dataset. The full-data comparison uses all ten `part1` SquashFS training shards;
  `part2` is held out and is never a training input. See the upstream
  [dataset instructions](https://github.com/RenzKa/simlingo#dataset-download) and
  [dataset licence](https://github.com/RenzKa/simlingo/blob/main/LICENCE_Dataset)
  before downloading or redistributing data or model parameters.
- `leaderboard/data/bench2drive220.xml` and the 220 per-route XMLs under
  `leaderboard/data/bench2drive_split` define the evaluation routes. The 30 selected
  collection route XMLs are under `data/on_policy_routes/mistake_centered_collection`.

The exact experiment used 30 collection routes, traffic-manager seeds 1 and 2, and
obtained 59 valid route-seed rollouts: 9,686 frames, 8,329 trainable frames, and
2,379 usable moving frames. The selection recipe is in
`collect_mistake_centered.sh`: ten scenario families, three routes per family,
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

The checked-in `mistake_centered_native_long_custom_timm` experiment uses:

| Component | Setting |
|---|---|
| Offline stream | Every eligible offline sample once per epoch; 99% routes train, 1% validation |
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

Run the portable entry point **inside an allocated GPU job**, after activating the
Python environment:

```bash
export SIMLINGO_STUDENT_CKPT=/path/to/student/epoch=015.ckpt
export SIMLINGO_TEACHER_CKPT=/path/to/teacher/epoch=013.ckpt
export SIMLINGO_OFFLINE_DATA_PATH=/path/to/offline/root
export SIMLINGO_MISTAKE_DATA_ROOT=/path/to/collected/rollouts/root
export SIMLINGO_RUN_ROOT=/path/to/new/output/run
export SIMLINGO_MAX_EPOCHS=12
bash train_on_policy_distillation.sh
```

The script validates the collected dataset and refuses to reuse an output directory.
Its defaults reproduce the ControlLoss-anchor training configuration when
`SIMLINGO_OFFLINE_DATA_PATH` points at that exact subset. The original run saved an
epoch-zero checkpoint after its first epoch and selected it for the full benchmark;
later epochs were worse on a focused closed-loop screen even though offline
validation loss improved. Do not choose a checkpoint solely from offline loss.

For a full-`part1` offline anchor, point the offline root at the union of all ten
training shards, set `SIMLINGO_MAX_EPOCHS=1`, and otherwise keep the same collection
data and loss settings. A data-only Apptainer/SquashFS overlay was used on Delta to
avoid extracting millions of files; that mount recipe and its local paths are not
required by the model. Allow sufficient GPU wall time: the full epoch contains about
174,230 batches at batch size 6, or roughly 26 hours at the measured 1.9 steps/s,
plus validation/checkpointing. The repository's Delta-specific
`train_offline_anchor_comparison.sh` is a reference launcher; its `#SBATCH` default
matches the 35-hour full-part1 resubmission. Checkpointing in this
experiment occurs at epoch boundaries, so interruption before the first epoch ends
cannot be resumed from an intermediate checkpoint.

## Evaluation and interpretation

Evaluate the original and selected on-policy checkpoints on the same 220-route split
and a predeclared traffic-manager seed. The exact run used seed 42 and
`simlingo_base_training/config/experiment/distill_custom_timm.yaml` for both models.
`evaluate_rt_vla_vs_on_policy_220.sh` records the original Delta invocation; change
its paths, account, and partition for your site. The script
`tools/compare_bench2drive_runs.py` refuses incomplete 220-route inputs and reports
mean driving score, route completion, infraction penalty, paired score delta, and a
seeded 10,000-resample paired bootstrap interval. Audit missing or simulator-crashed
routes separately; never turn an infrastructure failure into a model zero.

For the full-`part1` comparison, evaluate its one-epoch checkpoint with the same 220
routes and seed, then compare it with the existing ControlLoss-anchor epoch-zero
result. `evaluate_full_part1_on_policy_220.sh` contains the exact Delta job chain,
but its absolute paths are site-specific.

The existing ControlLoss-anchor benchmark had 219 valid paired routes because the
original student's route 142 crashed in CARLA. The +0.7511 point estimate is not a
statistically established improvement; it traded fewer vehicle collisions/stalls for
more route/lane and stop-sign errors. Report route completeness and uncertainty with
any aggregate score.

## Tests and repository artifacts

Run `python -m unittest tests.test_mistake_centered -v` for the seven focused loss,
gate, trust-region, and sampler tests. A GPU `fast_dev_run` smoke test also completed
one real optimizer batch and one validation batch with the full data mount before
the full-`part1` experiment was launched.

This Git repository contains source code, configs, route definitions, and procedures;
it does **not** contain the large offline corpus, collected rollout images,
checkpoints, local Slurm state, or raw CARLA outputs. For byte-level provenance,
record the Git revision and SHA-256 hashes of those external artifacts alongside the
CARLA, Bench2Drive, PyTorch, CUDA, and dependency versions used for each run.
