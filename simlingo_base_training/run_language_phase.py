"""Bound language subprocess runtime and legacy Teacher shutdown delays."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def stop(child):
    # Own process group only: include data-loader workers, never another job.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def supervise(command, deadline=0, completion_file=None, shutdown_grace=120):
    if deadline and time.time() >= deadline:
        return 75
    marker = Path(completion_file) if completion_file else None
    if marker and marker.exists():
        raise ValueError("completion marker must be fresh")
    completed_at = None
    child = subprocess.Popen(command, start_new_session=True)
    try:
        while True:
            status = child.poll()
            if status is not None:
                if status == 0 and marker and not marker.is_file():
                    raise RuntimeError("cache process exited without a success marker")
                return status if status >= 0 else 128 - status
            if marker and marker.is_file() and completed_at is None:
                json.loads(marker.read_text())
                completed_at = time.monotonic()
            if completed_at is not None and time.monotonic() - completed_at >= shutdown_grace:
                print("Cache work completed; stopping stalled legacy-runtime shutdown", flush=True)
                stop(child)
                return 0
            if deadline and time.time() >= deadline:
                stop(child)
                return 75
            time.sleep(0.1)
    finally:
        if child.poll() is None:
            stop(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--completion-file")
    parser.add_argument("--shutdown-grace", type=float, default=120)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing subprocess command")
    raise SystemExit(supervise(command, args.deadline, args.completion_file, args.shutdown_grace))


if __name__ == "__main__":
    main()
