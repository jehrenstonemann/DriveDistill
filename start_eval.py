import argparse
import fcntl
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import ujson
from tqdm.autonotebook import tqdm


def slurm_query(command, attempts=5, initial_delay_seconds=2):
    """Pause on Slurm outages; attempts caps backoff, not total retries."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    attempt = 0
    while True:
        attempt += 1
        try:
            return subprocess.check_output(command, timeout=30)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            delay = min(
                initial_delay_seconds * (2 ** min(attempt - 1, attempts - 1, 5)),
                60,
            )
            print(
                f"Slurm query failed (attempt {attempt}, {exc}); "
                f"pausing submissions for {delay}s: {' '.join(command)}",
                flush=True,
            )
            time.sleep(delay)


def get_running_jobs():
    output = slurm_query(
        ["squeue", "--me", "--noheader", "--format=%A"]
    ).decode("utf-8")
    return {line.strip() for line in output.splitlines() if line.strip()}


def get_running_jobs_by_name(expected_names=None):
    """Return relevant active Slurm jobs keyed by their exact job name."""
    output = slurm_query(
        ["squeue", "--me", "--noheader", "--format=%A|%j"]
    ).decode("utf-8")
    jobs_by_name = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        job_id, job_name = line.strip().split("|", maxsplit=1)
        if expected_names is not None and job_name not in expected_names:
            continue
        if job_name in jobs_by_name:
            raise RuntimeError(
                f"Multiple active Slurm jobs have the same name {job_name!r}: "
                f"{jobs_by_name[job_name]} and {job_id}. Refusing an unsafe resume."
            )
        jobs_by_name[job_name] = job_id
    return jobs_by_name


def acquire_launcher_lock(out_root, agent, benchmark, seeds):
    """Prevent concurrent launchers from submitting the same evaluation routes."""
    os.makedirs(out_root, exist_ok=True)
    seed_key = "-".join(str(seed) for seed in seeds)
    lock_path = os.path.join(
        out_root, f".start_eval_{agent}_{benchmark}_{seed_key}.lock"
    )
    lock_file = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_file.seek(0)
        owner = lock_file.read().strip() or "unknown PID"
        lock_file.close()
        raise RuntimeError(
            f"Another launcher already owns {lock_path} ({owner})."
        ) from exc

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"PID {os.getpid()}\n")
    lock_file.flush()
    return lock_file


def set_attempt_paths(job, attempt):
    route_id = job["route_id"]
    base_dir = job["base_dir"]
    job["attempt"] = attempt
    job["log_file"] = os.path.join(
        base_dir, "out", f"{route_id}_attempt_{attempt}_out.log"
    )
    job["err_file"] = os.path.join(
        base_dir, "err", f"{route_id}_attempt_{attempt}_err.log"
    )
    job["job_file"] = os.path.join(
        base_dir, "run", f"eval_{route_id}_attempt_{attempt}.sh"
    )


def get_latest_attempt(job):
    route_id = re.escape(job["route_id"])
    attempt_sources = [
        (
            os.path.join(job["base_dir"], "run"),
            re.compile(rf"^eval_{route_id}_attempt_(\d+)\.sh$"),
        ),
        (
            os.path.join(job["base_dir"], "out"),
            re.compile(rf"^{route_id}_attempt_(\d+)_out\.log$"),
        ),
        (
            os.path.join(job["base_dir"], "err"),
            re.compile(rf"^{route_id}_attempt_(\d+)_err\.log$"),
        ),
    ]
    attempts = []
    for directory, pattern in attempt_sources:
        for filename in os.listdir(directory):
            match = pattern.match(filename)
            if match:
                attempts.append(int(match.group(1)))
    return max(attempts, default=0)


def get_job_ports(job_file):
    with open(job_file, "r", encoding="utf-8") as script_file:
        script = script_file.read()
    world_match = re.search(r"--port=(\d+)", script)
    traffic_match = re.search(r"--traffic-manager-port=(\d+)", script)
    if world_match is None or traffic_match is None:
        raise RuntimeError(f"Could not recover CARLA ports from {job_file}")
    return {int(world_match.group(1)), int(traffic_match.group(1))}


def recover_existing_jobs(job_queue):
    """Recover attempts and active Slurm IDs after restarting the launcher."""
    expected_names = {
        f"{job['cfg'].get('job_name_prefix', job['cfg']['agent'])}_{job['seed']}_"
        f"{job['cfg']['benchmark']}_{job['route_id']}"
        for job in job_queue
    }
    running_by_name = get_running_jobs_by_name(expected_names)
    for job in job_queue:
        attempt = get_latest_attempt(job)
        if attempt > 0:
            set_attempt_paths(job, attempt)
            job["tries"] = max(job["tries"] - attempt, 0)

        job_name = (
            f"{job['cfg'].get('job_name_prefix', job['cfg']['agent'])}_{job['seed']}_"
            f"{job['cfg']['benchmark']}_{job['route_id']}"
        )
        job_id = running_by_name.get(job_name)
        if job_id is None:
            continue
        if attempt == 0:
            raise RuntimeError(
                f"Found active Slurm job {job_id} ({job_name}) but no generated job script."
            )
        job["job_id"] = job_id
        job["ports"] = get_job_ports(job["job_file"])
        print(
            f"Recovered active job {job_id} for route {job['route_id']} "
            f"attempt {attempt}."
        )


def get_max_num_parallel_jobs():
    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            return int(f.read())
    except Exception:
        return 1


def select_partition(route_id, partitions):
    """Deterministically shard routes across partitions without duplication."""
    if not partitions:
        raise ValueError("at least one Slurm partition is required")
    return partitions[int(route_id) % len(partitions)]


def get_active_slurm_dependency(dependency):
    if not dependency or not dependency.startswith("afterok:"):
        return dependency

    job_ids = [job_id for job_id in dependency.split(":")[1:] if job_id]
    states = []
    for job_id in job_ids:
        output = slurm_query(
            ["sacct", "-j", job_id, "-X", "-n", "-o", "State"]
        ).decode("utf-8")
        states.extend(line.strip().split()[0] for line in output.splitlines() if line.strip())

    if states and all(state == "COMPLETED" for state in states):
        return None
    return dependency


def filter_completed(jobs):
    filtered_jobs = []
    running_jobs = get_running_jobs()

    for job in jobs:
        if "job_id" in job and job["job_id"] in running_jobs:
            filtered_jobs.append(job)
            continue

        result_file = job["result_file"]
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    evaluation_data = ujson.load(f)
            except Exception:
                if job["tries"] > 0:
                    filtered_jobs.append(job)
                continue

            progress = evaluation_data['_checkpoint']['progress']
            need_to_resubmit = False
            if len(progress) < 2 or progress[0] < progress[1]:
                need_to_resubmit = True
            else:
                records = evaluation_data['_checkpoint'].get('records', [])
                if not records or len(records) < progress[1]:
                    need_to_resubmit = True
                for record in records:
                    if record['status'] in [
                        "Failed - Agent couldn't be set up",
                        'Failed',
                        'Failed - Simulation crashed',
                        'Failed - Agent crashed',
                    ]:
                        need_to_resubmit = True
                        break

            if need_to_resubmit and job["tries"] > 0:
                filtered_jobs.append(job)
        elif job["tries"] > 0:
            filtered_jobs.append(job)

    return filtered_jobs


def kill_dead_jobs(jobs):
    running_jobs = get_running_jobs()

    for job in jobs:
        if "job_id" in job:
            job_id = job["job_id"]
        elif os.path.exists(job["log_file"]):
            with open(job["log_file"], "r") as f:
                job_id = f.readline().strip().replace("JOB ID ", "")
        else:
            continue

        if job_id not in running_jobs:
            continue

        log = job["log_file"]
        if not os.path.exists(log):
            continue

        # These logs can be very large; crash signatures appear near the end.
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode("utf-8", errors="replace")
        if not tail:
            continue

        if ("Watchdog exception" in tail
                or "Engine crash handling finished; re-raising signal 11" in tail
                or "Stopping the route, the agent has crashed:" in tail):
            print(f"Cancelling crashed route job {job_id}: {log}", flush=True)
            subprocess.run(["scancel", str(job_id)], check=False)


def build_mode_config(mode: str, repo_root: str):
    common = {
        "benchmark": "bench2drive",
        "route_path": os.path.join(repo_root, "debug_routes_one"),
        "seeds": [1],
        "tries": 1,
        "carla_root": "~/software/carla0915",
        "repo_root": repo_root,
        "work_dir": repo_root,
        "team_code": "team_code",
        "agent_config": "not_used",
        "conda_env": "simlingo",
        "extra_env": {},
        "slurm_mem": "40gb",
        "slurm_time": "03:00:00",
        "leaderboard_timeout": 600,
        "cuda_module": "",
    }

    if mode == "simlingo":
        common.update({
            "agent": "simlingo",
            "checkpoint": os.path.join(
                repo_root,
                "simlingo_weights/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt",
            ),
            "agent_file": os.path.join(repo_root, "team_code/agent_simlingo.py"),
        })
    elif mode == "student":
        common.update({
            "agent": "simlingo_student",
            "checkpoint": os.environ.get("SIMLINGO_STUDENT_CKPT"),
            "agent_file": os.path.join(repo_root, "team_code/agent_simlingo_student.py"),
            "extra_env": {
                "SIMLINGO_BASE_HYDRA_CONFIG": os.path.join(
                    repo_root,
                    "simlingo_base_training/config/experiment/distill_custom_timm.yaml",
                )
            },
        })
    elif mode == "orion":
        orion_root = "/u/xhuang10/code/orion"
        common.update({
            "agent": "orion",
            "checkpoint": (
                os.path.join(orion_root, "adzoo/orion/configs/orion_stage3_agent.py")
                + "+"
                + "/projects/bgpk/xhuang10/orion_ckpts/Orion.pth"
            ),
            "agent_file": os.path.join(orion_root, "team_code/orion_b2d_agent.py"),
            "conda_env": "/projects/bgpk/xhuang10/conda_envs/orion",
            "work_dir": repo_root,
            "slurm_mem": "220gb",
            "slurm_time": "03:00:00",
            "leaderboard_timeout": 10800,
            "cuda_module": "cuda/11.8",
            "extra_env": {
                "HF_HOME": "/projects/bgpk/xhuang10/hf_cache_orion",
                "TRANSFORMERS_CACHE": "/projects/bgpk/xhuang10/hf_cache_orion",
                "IS_BENCH2DRIVE": "1",
                "PYTHONPATH": (
                    orion_root + "/team_code:"
                    + orion_root + ":$PYTHONPATH"
                ),
            },
        })
    # elif mode == "lidar":
    #     common.update({
    #         "agent": "simlingdar",
    #         "checkpoint": "/projects/bgpk/ywang147/simlingo_lidar_finetune_checkpoints/training/epoch=009-v1.ckpt/pytorch_model.bin",
    #         "agent_file": os.path.join(repo_root, "team_code/agent_simlingdar.py"),
    #         "extra_env": {
    #             "SIMLINGDAR_HYDRA_CONFIG": "/projects/bgpk/ywang147/simlingo_lidar_finetune_checkpoints/.hydra/config.yaml",
    #         },
    #     })
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return common


def bash_file_bench2drive(job, world_port, tm_port, partition_name, account_name):
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    log_file = job["log_file"]
    err_file = job["err_file"]
    job_file = job["job_file"]

    extra_env_lines = ""
    for key, value in cfg.get("extra_env", {}).items():
        if key == "SIMLINGO_ON_POLICY_RUN_ID":
            value = f"{value}_seed_{seed}"
        extra_env_lines += f"export {key}={value}\n"

    save_path_line = f"export SAVE_PATH={viz_path}/\n"
    record_arg = ""

    cuda_lines = ""
    if cfg.get("cuda_module"):
        cuda_lines = f"""module purge
module load {cfg['cuda_module']}
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
"""

    if cfg.get("save_videos", False):
        record_arg = " \\\n--record=1"

    with open(job_file, 'w', encoding='utf-8') as rsh:
        rsh.write(f'''#!/bin/bash
#SBATCH --job-name={cfg.get("job_name_prefix", cfg["agent"])}_{seed}_{cfg["benchmark"]}_{route_id}
#SBATCH --partition={partition_name}
#SBATCH --account={account_name}
#SBATCH -o {log_file}
#SBATCH -e {err_file}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem={cfg["slurm_mem"]}
#SBATCH --time={job.get("slurm_time", cfg["slurm_time"])}
#SBATCH --gres=gpu:1

echo JOB ID $SLURM_JOB_ID

source ~/.bashrc
conda activate {cfg["conda_env"]}
export PYTHONDONTWRITEBYTECODE=1
{cuda_lines}
cd {cfg["work_dir"]}

export CARLA_ROOT={cfg["carla_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/team_code
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/leaderboard
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/scenario_runner
export SCENARIO_RUNNER_ROOT={cfg["repo_root"]}/Bench2Drive/scenario_runner
export ROUTES={route}
{extra_env_lines}
{save_path_line}
python -u {cfg["repo_root"]}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes={route} \
--repetitions=1 \
--track=SENSORS \
--checkpoint={result_file} \
--timeout={cfg["leaderboard_timeout"]} \
--agent={cfg["agent_file"]} \
--agent-config={cfg["checkpoint"]} \
--traffic-manager-seed={seed} \
--port={world_port} \
--traffic-manager-port={tm_port}{record_arg}
''')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simlingo", "student", "orion"], required=True)
    parser.add_argument(
        "--out-root",
        required=True,
        help="Root directory in which to store evaluation results.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent),
        help="Repository root (defaults to the directory containing this script).",
    )
    parser.add_argument("--route-path", default=None)
    parser.add_argument(
        "--route-ids",
        nargs="+",
        default=None,
        help="Optional route IDs to evaluate, for example --route-ids 007 024.",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional override")
    parser.add_argument(
        "--job-name-prefix",
        default=None,
        help="Optional Slurm job-name prefix for this evaluation series.",
    )
    parser.add_argument(
        "--teacher-vision-only",
        action="store_true",
        help="Run the SimLingo teacher checkpoint without language generation.",
    )
    parser.add_argument("--partition", default="gpuA100x4")
    parser.add_argument(
        "--partitions",
        nargs="+",
        default=None,
        help=(
            "Optional deterministic partition cycle. When provided, route IDs are "
            "sharded across these partitions; --partition remains the single-partition "
            "fallback."
        ),
    )
    parser.add_argument("--account", default="bgpb-delta-gpu")
    parser.add_argument(
        "--slurm-dependency",
        default=None,
        help="Optional Slurm dependency expression, for example afterok:12345.",
    )
    parser.add_argument(
        "--slurm-time",
        default=None,
        help="Slurm wall-time limit for each Bench2Drive route job, for example 00:20:00.",
    )
    parser.add_argument(
        "--route-time-override",
        action="append",
        default=[],
        metavar="ROUTE_ID=TIME",
        help="Override the Slurm wall time for one route; may be repeated.",
    )
    parser.add_argument(
        "--slurm-mem",
        default=None,
        help="Slurm memory request for each Bench2Drive route job, for example 40gb.",
    )
    parser.add_argument("--conda-env", default=None)
    parser.add_argument("--carla-root", default="~/software/carla0915")
    parser.add_argument(
        "--viz-root",
        default=None,
        help="Optional root for visualization artifacts; useful for scratch storage.",
    )
    parser.add_argument("--world-port-start", type=int, default=10000)
    parser.add_argument("--traffic-manager-port-start", type=int, default=30000)
    parser.add_argument("--seeds", nargs='+', type=int, default=[1])
    parser.add_argument("--tries", type=int, default=1)
    parser.add_argument(
        "--max-parallel-jobs",
        type=int,
        default=None,
        help="Maximum jobs managed concurrently; defaults to max_num_jobs.txt.",
    )
    parser.add_argument(
        "--on-policy-data-root",
        default=None,
        help="Dataset root where the student agent records closed-loop rollout states.",
    )
    parser.add_argument(
        "--on-policy-run-id",
        default=None,
        help="Optional name for this rollout collection round.",
    )
    parser.add_argument(
        "--on-policy-priority-scale",
        type=float,
        default=2.0,
        help="Maximum recovery-priority multiplier written by the rollout recorder.",
    )
    parser.add_argument(
        "--on-policy-recovery-horizon",
        type=int,
        default=10,
        help="Number of 5 Hz future samples used for recovery-error scoring.",
    )
    parser.add_argument(
        "--student-hydra-config",
        default=None,
        help="Optional Hydra config passed to the student evaluation agent.",
    )
    parser.add_argument(
        "--language-checkpoint",
        default=None,
        help="Optional Stage-2 language checkpoint; enables commentary without changing the driving policy path.",
    )
    parser.add_argument("--language-max-new-tokens", type=int, default=20)
    parser.add_argument(
        "--language-attention",
        choices=["eager", "sdpa"],
        default="sdpa",
    )
    parser.add_argument(
        "--agent-debug",
        action="store_true",
        help="Enable student overlay images for diagnostic runs.",
    )
    parser.add_argument(
        "--agent-hd-viz",
        action="store_true",
        help="Enable the student's additional 1920x1080 debug camera.",
    )
    parser.add_argument(
        "--save-videos",
        action="store_true",
        help="Enable CARLA recording and visualization saving. Disabled by default for faster score-only evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = build_mode_config(args.mode, args.repo_root)
    cfg["out_root"] = args.out_root
    if args.job_name_prefix is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.job_name_prefix):
            raise ValueError("--job-name-prefix must use letters, numbers, underscores, or hyphens.")
        cfg["job_name_prefix"] = args.job_name_prefix
    partitions = args.partitions if args.partitions is not None else [args.partition]
    if len(set(partitions)) != len(partitions):
        raise ValueError(f"duplicate Slurm partitions are not allowed: {partitions}")
    cfg["partitions"] = partitions
    cfg["account"] = args.account
    if args.conda_env is not None:
        cfg["conda_env"] = args.conda_env
    if args.slurm_time is not None:
        cfg["slurm_time"] = args.slurm_time
    if args.slurm_mem is not None:
        cfg["slurm_mem"] = args.slurm_mem
    cfg["carla_root"] = args.carla_root
    cfg["seeds"] = args.seeds
    cfg["tries"] = args.tries
    cfg["save_videos"] = args.save_videos
    if args.route_path is not None:
        cfg["route_path"] = args.route_path
    if args.checkpoint is not None:
        cfg["checkpoint"] = args.checkpoint
    if not cfg.get("checkpoint"):
        env_hint = "ORION_AGENT_CONFIG" if args.mode == "orion" else "SIMLINGO_STUDENT_CKPT"
        raise ValueError(
            f"No checkpoint configured for --mode {args.mode}. Pass --checkpoint "
            f"or set {env_hint}."
        )
    if args.teacher_vision_only:
        if args.mode != "simlingo":
            raise ValueError("--teacher-vision-only requires --mode simlingo.")
        cfg["agent"] = "simlingo_teacher_vision_only"
        cfg["extra_env"].update({
            "SIMLINGO_TEACHER_VISION_ONLY": "1",
            "SIMLINGO_DEBUG": "0",
        })
    if args.student_hydra_config is not None:
        if args.mode != "student":
            raise ValueError("--student-hydra-config is only valid with --mode student.")
        cfg["extra_env"]["SIMLINGO_BASE_HYDRA_CONFIG"] = args.student_hydra_config
    if args.language_checkpoint is not None:
        if args.mode != "student":
            raise ValueError("--language-checkpoint is only valid with --mode student.")
        if args.language_max_new_tokens < 1:
            raise ValueError("--language-max-new-tokens must be positive.")
        cfg["agent"] = "simlingo_student_language"
        cfg["extra_env"].update(
            {
                "SIMLINGO_LANGUAGE_CKPT": args.language_checkpoint,
                "SIMLINGO_LANGUAGE_MAX_NEW_TOKENS": str(args.language_max_new_tokens),
                "SIMLINGO_LANGUAGE_ATTENTION": args.language_attention,
            }
        )
    if args.on_policy_data_root is not None:
        if args.mode != "student":
            raise ValueError("--on-policy-data-root is only valid with --mode student.")
        cfg["extra_env"].update(
            {
                "SIMLINGO_ON_POLICY_DATA_ROOT": args.on_policy_data_root,
                "SIMLINGO_ON_POLICY_PRIORITY_SCALE": str(args.on_policy_priority_scale),
                "SIMLINGO_ON_POLICY_RECOVERY_HORIZON": str(args.on_policy_recovery_horizon),
            }
        )
        if args.on_policy_run_id is not None:
            cfg["extra_env"]["SIMLINGO_ON_POLICY_RUN_ID"] = args.on_policy_run_id
    if args.agent_debug or args.agent_hd_viz:
        if args.mode != "student":
            raise ValueError("--agent-debug and --agent-hd-viz are only valid with --mode student.")
    if args.agent_hd_viz and not args.agent_debug:
        raise ValueError("--agent-hd-viz requires --agent-debug.")
    if args.mode == "student":
        cfg["extra_env"]["SIMLINGO_DEBUG"] = str(int(args.agent_debug))
        cfg["extra_env"]["SIMLINGO_HD_VIZ"] = str(int(args.agent_hd_viz))
    # Keep this handle alive for the entire launcher process. flock is released
    # automatically if the launcher exits or the node/session disappears.
    _launcher_lock = acquire_launcher_lock(
        cfg["out_root"], cfg["agent"], cfg["benchmark"], cfg["seeds"]
    )

    route_path = cfg["route_path"]
    routes = sorted([x for x in os.listdir(route_path) if x.endswith(".xml")])

    fill_zeros = 3 if cfg["benchmark"] == "bench2drive" else 2
    route_time_overrides = {}
    for override in args.route_time_override:
        try:
            route_id, wall_time = override.split("=", maxsplit=1)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --route-time-override {override!r}; expected ROUTE_ID=TIME."
            ) from exc
        route_id = route_id.zfill(fill_zeros)
        if not re.fullmatch(r"(?:\d+-)?\d{2}:\d{2}:\d{2}", wall_time):
            raise ValueError(
                f"Invalid wall time {wall_time!r} for route {route_id}."
            )
        route_time_overrides[route_id] = wall_time

    if args.route_ids is not None:
        requested_route_ids = {str(route_id).zfill(fill_zeros) for route_id in args.route_ids}
        routes = [
            route
            for route in routes
            if route.split("_")[-1][:-4].zfill(fill_zeros) in requested_route_ids
        ]
        found_route_ids = {
            route.split("_")[-1][:-4].zfill(fill_zeros) for route in routes
        }
        missing_route_ids = sorted(requested_route_ids - found_route_ids)
        if missing_route_ids:
            raise ValueError(
                f"Requested route IDs not found under {route_path}: {missing_route_ids}"
            )

    job_queue = []
    for seed in cfg["seeds"]:
        seed = str(seed)
        base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
        os.makedirs(os.path.join(base_dir, "run"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "res"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "out"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "err"), exist_ok=True)

        for route in routes:
            route_id = route.split("_")[-1][:-4].zfill(fill_zeros)
            route_full = os.path.join(route_path, route)

            if args.viz_root is None:
                viz_base_dir = os.path.join(base_dir, "viz")
            else:
                viz_base_dir = os.path.join(
                    args.viz_root,
                    cfg["agent"],
                    cfg["benchmark"],
                    seed,
                    "viz",
                )
            viz_path = os.path.join(viz_base_dir, route_id)
            os.makedirs(viz_path, exist_ok=True)

            result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
            job = {
                "cfg": cfg,
                "route": route_full,
                "route_id": route_id,
                "seed": seed,
                "viz_path": viz_path,
                "result_file": result_file,
                "log_file": os.path.join(base_dir, "out", f"{route_id}_attempt_0_out.log"),
                "err_file": os.path.join(base_dir, "err", f"{route_id}_attempt_0_err.log"),
                "job_file": os.path.join(base_dir, "run", f"eval_{route_id}_attempt_0.sh"),
                "base_dir": base_dir,
                "attempt": 0,
                "tries": cfg["tries"],
                "partition": select_partition(route_id, cfg["partitions"]),
            }
            if route_id in route_time_overrides:
                job["slurm_time"] = route_time_overrides[route_id]
            job_queue.append(job)

    recover_existing_jobs(job_queue)

    carla_world_ports = set(range(args.world_port_start, args.world_port_start + 5000, 50))
    carla_tm_ports = set(
        range(args.traffic_manager_port_start, args.traffic_manager_port_start + 5000, 50)
    )

    total_jobs = len(job_queue)
    progress = tqdm(total=total_jobs)

    while job_queue:
        kill_dead_jobs(job_queue)
        job_queue = filter_completed(job_queue)
        progress.update(total_jobs - len(job_queue) - progress.n)

        running_jobs = get_running_jobs()
        used_ports = set()
        active_evaluation_jobs = 0
        recent_unseen_jobs = 0
        now = time.time()
        for job in job_queue:
            job_is_running = "job_id" in job and job["job_id"] in running_jobs
            job_is_recent = (
                "submitted_at" in job and now - job["submitted_at"] < 60
            )
            if job_is_running or job_is_recent:
                used_ports.update(job["ports"])
            if job_is_running:
                active_evaluation_jobs += 1
            if job_is_recent and not job_is_running:
                recent_unseen_jobs += 1

        max_num_parallel_jobs = (
            args.max_parallel_jobs
            if args.max_parallel_jobs is not None
            else get_max_num_parallel_jobs()
        )
        if max_num_parallel_jobs < 1:
            raise ValueError("--max-parallel-jobs must be positive.")
        if active_evaluation_jobs + recent_unseen_jobs >= max_num_parallel_jobs:
            time.sleep(5)
            continue

        for job in job_queue:
            if job["tries"] <= 0:
                continue

            if "job_id" in job and job["job_id"] in running_jobs:
                continue
            if "submitted_at" in job and time.time() - job["submitted_at"] < 60:
                continue

            if os.path.exists(job["log_file"]):
                with open(job["log_file"], "r") as f:
                    job_id = f.readline().strip().replace("JOB ID ", "")
                    if job_id in running_jobs:
                        print(f"{job['log_file']} already started.")
                        continue

            world_port = next(iter(carla_world_ports.difference(used_ports)))
            tm_port = next(iter(carla_tm_ports.difference(used_ports)))

            # Keep every retry's logs separate. Reusing a route log leaves old crash
            # signatures visible to kill_dead_jobs(), which can cancel a healthy retry.
            attempt = job["attempt"] + 1
            set_attempt_paths(job, attempt)

            if job["cfg"]["benchmark"].lower() == "bench2drive":
                bash_file_bench2drive(
                    job,
                    world_port,
                    tm_port,
                    job["partition"],
                    args.account,
                )
                job["ports"] = {world_port, tm_port}
            else:
                raise NotImplementedError(f"Benchmark {job['cfg']['benchmark']} not implemented.")

            shutil.rmtree(job["viz_path"], ignore_errors=True)
            os.mkdir(job["viz_path"])
            submit_command = ["sbatch"]
            active_dependency = get_active_slurm_dependency(args.slurm_dependency)
            if active_dependency:
                submit_command.append(f"--dependency={active_dependency}")
            submit_command.append(job["job_file"])
            job_id = subprocess.check_output(submit_command).decode('utf-8').strip().rsplit(' ', maxsplit=1)[-1]

            job["job_id"] = job_id
            job["submitted_at"] = time.time()
            job["tries"] -= 1

            print(f'submit {job["job_file"]}')
            print(f'mode={args.mode}, out_root={args.out_root}')
            print(f'partition={job["partition"]}, route={job["route_id"]}')
            print(len(job_queue))
            break

        time.sleep(10)
    for seed in cfg["seeds"]:
        seed = str(seed)
        base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
        aggregate_bench2drive_results(base_dir)

def aggregate_bench2drive_results(base_dir):
    import glob
    import ujson
    import os
    import numpy as np

    res_dir = os.path.join(base_dir, "res")
    result_files = sorted(glob.glob(os.path.join(res_dir, "*_res.json")))

    all_records = []
    incomplete_files = []
    failed_records = []

    for p in result_files:
        try:
            with open(p, "r") as f:
                data = ujson.load(f)
        except Exception as e:
            incomplete_files.append((p, f"cannot read json: {e}"))
            continue

        ckpt = data.get("_checkpoint", {})
        progress = ckpt.get("progress", None)

        if progress is None or len(progress) < 2 or progress[0] < progress[1]:
            incomplete_files.append((p, f"incomplete progress: {progress}"))

        records = ckpt.get("records", [])
        for r in records:
            all_records.append((p, r))
            status = r.get("status", "")
            if status != "Completed":
                failed_records.append((p, status))

    composed = []
    route = []
    penalty = []

    for p, r in all_records:
        scores = r.get("scores", {})
        if "score_composed" in scores:
            composed.append(float(scores["score_composed"]))
        if "score_route" in scores:
            route.append(float(scores["score_route"]))
        if "score_penalty" in scores:
            penalty.append(float(scores["score_penalty"]))

    print("\n================ Final Bench2Drive Aggregation ================")
    print(f"Result folder: {res_dir}")
    print(f"Result JSON files: {len(result_files)}")
    print(f"Total route records: {len(all_records)}")
    print(f"Incomplete files: {len(incomplete_files)}")
    print(f"Failed/non-completed records: {len(failed_records)}")

    if composed:
        print(f"Final driving score / score_composed: {np.mean(composed):.4f}")
    if route:
        print(f"Mean route completion / score_route: {np.mean(route):.4f}")
    if penalty:
        print(f"Mean infraction penalty / score_penalty: {np.mean(penalty):.4f}")

    if incomplete_files:
        print("\nIncomplete files:")
        for p, reason in incomplete_files[:20]:
            print(f"  {p}: {reason}")

    if failed_records:
        print("\nFailed/non-completed records:")
        for p, status in failed_records[:20]:
            print(f"  {p}: {status}")

    print("===============================================================\n")

if __name__ == "__main__":
    main()
