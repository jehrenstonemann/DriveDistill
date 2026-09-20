# Workflow scripts

The repository keeps reusable model and evaluation logic in Python modules.
Shell scripts are limited to thin workflow launchers and are organized by
portability.

## Portable workflow

`on_policy/train.sh` validates a collected correction dataset and launches
on-policy trajectory distillation. It has no fixed cluster paths; required
checkpoints and data locations are supplied through the `SIMLINGO_*`
environment variables documented in
`../ON_POLICY_TRAJECTORY_DISTILLATION.md`.

## NCSA reference launchers

`ncsa/on_policy/` contains the exact Delta launch sequence used for the reported
step-2,400 result:

1. `collect_mistake_centered.sh`
2. `train_step_matched_full_part1.sh`
3. `evaluate_step_matched_screen.sh`
4. `evaluate_step_matched_220.sh`

These files intentionally retain NCSA accounts, partitions, storage paths, and
Slurm directives as an auditable experiment record. Adapt those values before
using them on another system. The underlying reusable entry points are
`start_eval.py`, `simlingo_base_training/train_distill.py`, and the programs in
`tools/`.

Superseded ControlLoss/full-epoch comparison launchers and one-off benchmark
wrappers are not retained. Their history remains available in Git; the current
documentation describes only the selected step-2,400 workflow.
