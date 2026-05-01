import argparse
import os
import shutil
import subprocess
import time

import ujson
from tqdm.autonotebook import tqdm


def get_running_jobs():
    running_jobs = subprocess.check_output('squeue --me', shell=True).decode('utf-8').splitlines()
    running_jobs = set(x.strip().split(" ")[0] for x in running_jobs[1:])
    return running_jobs


def get_max_num_parallel_jobs():
    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            return int(f.read())
    except Exception:
        return 1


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
                for record in evaluation_data['_checkpoint']['records']:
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

        with open(log) as f:
            lines = f.readlines()
        if len(lines) == 0:
            continue

        if any("Watchdog exception" in line for line in lines) or \
            "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines or \
            "\x1b[91mStopping the route, the agent has crashed:\n" in lines:
            subprocess.Popen(f"scancel {job_id}", shell=True)


def build_mode_config(mode: str, repo_root: str):
    common = {
        "benchmark": "bench2drive",
        "route_path": os.path.join(repo_root, "debug_routes_one"),
        "seeds": [1],
        "tries": 1,
        "carla_root": "~/software/carla0915",
        "repo_root": repo_root,
        "team_code": "team_code",
        "agent_config": "not_used",
        "username": "xhuang10",
        "conda_env": "simlingo",
        "extra_env": {},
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
            "checkpoint": "/projects/bgpb/checkpoints/epoch=015.ckpt",
            "agent_file": os.path.join(repo_root, "team_code/agent_simlingo_student.py"),
            "extra_env": {
                "SIMLINGO_BASE_HYDRA_CONFIG": os.path.join(
                    repo_root,
                    "simlingo_base_training/config/experiment/distill_custom_timm.yaml",
                )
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
        extra_env_lines += f"export {key}={value}\n"

    save_path_line = ""
    record_arg = ""

    if cfg.get("save_videos", False):
        save_path_line = f"export SAVE_PATH={viz_path}\n"
        record_arg = " \\\n--record=1"

    with open(job_file, 'w', encoding='utf-8') as rsh:
        rsh.write(f'''#!/bin/bash
#SBATCH --job-name={cfg["agent"]}_{seed}_{cfg["benchmark"]}_{route_id}
#SBATCH --partition={partition_name}
#SBATCH --account={account_name}
#SBATCH -o {log_file}
#SBATCH -e {err_file}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1

echo JOB ID $SLURM_JOB_ID

source ~/.bashrc
conda activate {cfg["conda_env"]}
cd {cfg["repo_root"]}

export CARLA_ROOT={cfg["carla_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/team_code
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/leaderboard
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/scenario_runner
export SCENARIO_RUNNER_ROOT={cfg["repo_root"]}/Bench2Drive/scenario_runner
{extra_env_lines}
{save_path_line}
python -u {cfg["repo_root"]}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes={route} \
--repetitions=1 \
--track=SENSORS \
--checkpoint={result_file} \
--timeout=600 \
--agent={cfg["agent_file"]} \
--agent-config={cfg["checkpoint"]} \
--traffic-manager-seed={seed} \
--port={world_port} \
--traffic-manager-port={tm_port}{record_arg}
''')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simlingo", "student"], required=True)
    parser.add_argument(
        "--out-root",
        required=True,
        help="Root directory to store results, e.g. /u/xhuang10/code/simlingo/eval_results/Bench2Drive",
    )
    parser.add_argument("--repo-root", default="/u/xhuang10/code/simlingo")
    parser.add_argument("--route-path", default=None)
    parser.add_argument("--checkpoint", default=None, help="Optional override")
    parser.add_argument("--partition", default="gpuA100x4")
    parser.add_argument("--account", default="bgpb-delta-gpu")
    parser.add_argument("--conda-env", default="simlingo")
    parser.add_argument("--carla-root", default="~/software/carla0915")
    parser.add_argument("--seeds", nargs='+', type=int, default=[1])
    parser.add_argument("--tries", type=int, default=1)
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
    cfg["partition"] = args.partition
    cfg["account"] = args.account
    cfg["conda_env"] = args.conda_env
    cfg["carla_root"] = args.carla_root
    cfg["seeds"] = args.seeds
    cfg["tries"] = args.tries
    cfg["save_videos"] = args.save_videos
    if args.route_path is not None:
        cfg["route_path"] = args.route_path
    if args.checkpoint is not None:
        cfg["checkpoint"] = args.checkpoint

    route_path = cfg["route_path"]
    routes = sorted([x for x in os.listdir(route_path) if x.endswith(".xml")])

    fill_zeros = 3 if cfg["benchmark"] == "bench2drive" else 2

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

            viz_path = os.path.join(base_dir, "viz", route_id)
            os.makedirs(viz_path, exist_ok=True)

            result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
            log_file = os.path.join(base_dir, "out", f"{route_id}_out.log")
            err_file = os.path.join(base_dir, "err", f"{route_id}_err.log")
            job_file = os.path.join(base_dir, "run", f'eval_{route_id}.sh')

            job = {
                "cfg": cfg,
                "route": route_full,
                "route_id": route_id,
                "seed": seed,
                "viz_path": viz_path,
                "result_file": result_file,
                "log_file": log_file,
                "err_file": err_file,
                "job_file": job_file,
                "tries": cfg["tries"],
            }
            job_queue.append(job)

    carla_world_ports = set(range(10000, 20000, 50))
    carla_tm_ports = set(range(30000, 40000, 50))

    total_jobs = len(job_queue)
    progress = tqdm(total=total_jobs)

    while job_queue:
        kill_dead_jobs(job_queue)
        job_queue = filter_completed(job_queue)
        progress.update(total_jobs - len(job_queue) - progress.n)

        running_jobs = get_running_jobs()
        used_ports = set()
        for job in job_queue:
            if "job_id" in job and job["job_id"] in running_jobs:
                used_ports.update(job["ports"])

        max_num_parallel_jobs = get_max_num_parallel_jobs()
        if len(running_jobs) >= max_num_parallel_jobs:
            time.sleep(5)
            continue

        for job in job_queue:
            if job["tries"] <= 0:
                continue

            if "job_id" in job and job["job_id"] in running_jobs:
                continue

            if os.path.exists(job["log_file"]):
                with open(job["log_file"], "r") as f:
                    job_id = f.readline().strip().replace("JOB ID ", "")
                    if job_id in running_jobs:
                        print(f"{job['log_file']} already started.")
                        continue

            world_port = next(iter(carla_world_ports.difference(used_ports)))
            tm_port = next(iter(carla_tm_ports.difference(used_ports)))

            if job["cfg"]["benchmark"].lower() == "bench2drive":
                bash_file_bench2drive(job, world_port, tm_port, args.partition, args.account)
                job["ports"] = {world_port, tm_port}
            else:
                raise NotImplementedError(f"Benchmark {job['cfg']['benchmark']} not implemented.")

            shutil.rmtree(job["viz_path"], ignore_errors=True)
            os.mkdir(job["viz_path"])
            job_id = subprocess.check_output(
                f'sbatch {job["job_file"]}', shell=True
            ).decode('utf-8').strip().rsplit(' ', maxsplit=1)[-1]

            job["job_id"] = job_id
            job["tries"] -= 1

            print(f'submit {job["job_file"]}')
            print(f'mode={args.mode}, out_root={args.out_root}')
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