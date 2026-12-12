# Bench2Drive runtime

This directory contains the benchmark runtime used by DriveDistill, derived from
[Thinklab-SJTU/Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive).
The leaderboard evaluator starts CARLA and evaluates the student agent. Official
220 route XMLs are under `leaderboard/data/bench2drive_split/`.

Run the backend's `eval.sh` after installing CARLA 0.9.15 and the backend
requirements. Dataset examples, media, bundled prediction results, duplicate
leaderboards and upstream documentation assets are omitted. Original license
files and source attribution are preserved. See `LICENSE`, `leaderboard/LICENSE`
and `scenario_runner/LICENSE` for the applicable terms.
