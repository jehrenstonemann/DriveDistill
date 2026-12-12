# Portable launchers

- `../eval.sh`: sequential CARLA evaluation or student rollout collection.
- `on_policy/train.sh`: validate collected corrections and train waypoint heads.

Run these inside an environment with the required GPU resources already assigned.
They do not submit jobs or select a cluster account. See the backend README for
training entry points and required data/checkpoint variables.
