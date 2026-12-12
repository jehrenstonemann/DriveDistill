# DriveDistill

**A Unified Distillation Framework for Real-Time Autonomous Driving with
Vision-Language-Action Models**

DriveDistill transfers driving and language capabilities from large VLA teachers
to compact students. Offline feature and trajectory supervision trains the driving
policy. Student-visited observations support action correction where available,
and student-generated language prefixes support on-policy language distillation.
The commentary model is trained with the driving policy frozen.

[Project website](https://jehrenstonemann.github.io/drivedistill.github.io/)

## Implementations

| Backend | Teacher | Setting | Entry point |
| --- | --- | --- | --- |
| [SimLingo](simlingo/README.md) | SimLingo / InternVL2 | Closed-loop CARLA / Bench2Drive | Offline driving → action correction → language |
| [OmniDrive](omnidrive/README.md) | OmniDrive | Six-camera, open-loop nuScenes | Offline driving → offline language → refreshed on-policy language |

Each backend has its own dependencies, dataset interfaces and checkpoints.
Install separate environments and run commands **from the selected backend
directory**. Both retain the original `simlingo_base_training` package name for
checkpoint compatibility; put only the selected backend on `PYTHONPATH`.

```bash
git clone https://github.com/jehrenstonemann/DriveDistill.git
cd DriveDistill/simlingo    # or: cd DriveDistill/omnidrive
# Follow this backend's README for installation, data, training and evaluation.
```

## Paper settings

These are the provided release presets. Dataset access, frozen teacher assets and
student checkpoints are supplied separately; configuration values alone do not
establish the training provenance of existing checkpoints.

| Distillation coefficient | SimLingo | OmniDrive |
| --- | ---: | ---: |
| Ground-truth driving | 1.0 | 1.0 |
| Visual features | 0.5 | 1.0 |
| Driving queries / scene carriers | 0.5 | 1.0 |
| Teacher waypoints | 1.0 | 1.0 |
| Ego state | — | 1.0 |
| On-policy action correction | 0.2 | — |
| Language cross-entropy | **1.0** | **1.0** |
| Offline language KL | **0.8** | **0.1** |
| On-policy language KL | **1.0** | **0.1** |

Language KL uses temperature 1.0. The SimLingo final language stage combines CE,
offline KL and on-policy KL. OmniDrive uses CE plus offline KL for 12 epochs,
then CE plus on-policy KL for 2 epochs, refreshing teacher-labeled student prefixes
between epochs. Its on-policy KL ramps over the first 10% of the full phase.
Strict OmniDrive training requires all enabled teacher targets, including visual
features and valid generated plans. Missing caches fail explicitly.

Detailed workflows:

- [SimLingo driving, installation and evaluation](simlingo/README.md)
- [SimLingo on-policy action correction](simlingo/ON_POLICY_TRAJECTORY_DISTILLATION.md)
- [SimLingo language distillation](simlingo/LANGUAGE_DISTILLATION.md)
- [OmniDrive caching, training, evaluation and profiling](omnidrive/README.md)

## Validation

From each backend directory, with that backend's environment active:

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

The retained CPU checks cover correction losses and sampling, checkpoint loading,
commentary isolation, sparse KL, strict teacher targets, paper presets and
on-policy refresh/resume behavior. Full training, CARLA scoring and GPU latency
require the corresponding datasets, checkpoints, simulator and hardware.

## License and acknowledgments

See [LICENSE](LICENSE). This framework builds on
[SimLingo](https://github.com/RenzKa/simlingo),
[OmniDrive](https://github.com/NVlabs/OmniDrive), and
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive).
Retained third-party components preserve their licenses and attribution:
[SimLingo notices](simlingo/THIRD_PARTY_NOTICES.md) and
[OmniDrive notices](omnidrive/THIRD_PARTY_NOTICES.md).
External datasets, pretrained backbones and teacher weights retain their own
licenses and access conditions.
