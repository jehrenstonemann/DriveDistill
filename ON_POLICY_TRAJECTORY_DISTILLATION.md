# On-policy action distillation

Collect student-driven CARLA observations, then query the frozen teacher on those
same observations during training. Correction examples are added to the offline
stream. A disagreement gate selects corrections independently per waypoint head;
the correction loss is normalized by the full batch and weighted by **0.2**.
The paper preset uses a 0.5 disagreement threshold and limits relative head drift.

## Collect and validate

Set up evaluation as described in the [README](README.md). Use training routes
held out from benchmark evaluation and a fresh output directory:

```bash
export ROUTE_PATH=/path/to/training-route-xmls
export SIMLINGO_ON_POLICY_DATA_ROOT=/path/to/student-rollouts
export SIMLINGO_ON_POLICY_RUN_ID=collection_001
bash eval.sh
python tools/validate_mistake_dataset.py \
  /path/to/student-rollouts/data/simlingo/on_policy
```

The recorder writes RGB images and measurements in the SimLingo corpus layout.
Use distinct run IDs: the recorder replaces an existing directory for the same
run/route pair. `tools/select_on_policy_routes.py` can make deterministic route
subsets from a combined XML file. Keep training, selection and final evaluation
routes separate.

## Train

```bash
export SIMLINGO_MISTAKE_DATA_ROOT=/path/to/student-rollouts
export SIMLINGO_RUN_ROOT=/path/to/new-correction-run
bash scripts/on_policy/train.sh
```

Also set `SIMLINGO_STUDENT_CKPT`, `SIMLINGO_TEACHER_CKPT`,
`SIMLINGO_OFFLINE_DATA_PATH` and `SIMLINGO_BUCKET_PATH`. The script validates
minimum dataset coverage, initializes from the student checkpoint, and uses
`mistake_centered_native_long_custom_timm`. The teacher follows its native
inference path, while only student waypoint heads train. Defaults are 12 epochs,
learning rate 1e-7, correction weight 0.2 and maximum relative head drift 0.005.
Use `SIMLINGO_MAX_EPOCHS` or `SIMLINGO_CORRECTION_WEIGHT` for explicit experiments.

For step-matched comparisons, evaluate candidate checkpoints on a fixed selection
set and use `tools/select_step_matched_checkpoint.py --help`. The tool requires
three distinct screening routes and rejects simulator failures as valid scores.
The selected checkpoint is the frozen driving input to language distillation.
