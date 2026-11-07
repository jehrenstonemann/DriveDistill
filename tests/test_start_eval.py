import subprocess
import tempfile
import unittest
from unittest import mock

import start_eval


class SlurmQueryTest(unittest.TestCase):
    @mock.patch("start_eval.time.sleep")
    @mock.patch("start_eval.subprocess.check_output")
    def test_retries_transient_slurm_failure(self, check_output, sleep):
        check_output.side_effect = [
            subprocess.CalledProcessError(1, ["squeue"]),
            b"123\n",
        ]

        output = start_eval.slurm_query(
            ["squeue", "--me"], attempts=3, initial_delay_seconds=2
        )

        self.assertEqual(output, b"123\n")
        self.assertEqual(check_output.call_count, 2)
        sleep.assert_called_once_with(2)

    @mock.patch("start_eval.time.sleep")
    @mock.patch("start_eval.subprocess.check_output")
    def test_keeps_waiting_after_retry_budget_is_exhausted(self, check_output, sleep):
        error = subprocess.CalledProcessError(1, ["squeue"])
        check_output.side_effect = [error, error, error, b"123\n"]

        output = start_eval.slurm_query(
            ["squeue", "--me"], attempts=3, initial_delay_seconds=2
        )

        self.assertEqual(output, b"123\n")
        self.assertEqual(check_output.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4, 8])


class PartitionSelectionTest(unittest.TestCase):
    def test_single_partition(self):
        self.assertEqual(
            start_eval.select_partition("184", ["gpuA40x4"]),
            "gpuA40x4",
        )

    def test_routes_are_deterministically_sharded(self):
        partitions = ["gpuA40x4", "gpuA100x4"]
        self.assertEqual(start_eval.select_partition("194", partitions), "gpuA40x4")
        self.assertEqual(start_eval.select_partition("195", partitions), "gpuA100x4")

    def test_empty_partition_list_is_rejected(self):
        with self.assertRaises(ValueError):
            start_eval.select_partition("184", [])


class CrashCleanupTest(unittest.TestCase):
    @mock.patch("start_eval.subprocess.run")
    @mock.patch("start_eval.get_running_jobs", return_value={"123"})
    def test_cancels_crashed_route_from_log_tail(self, _running, run):
        with tempfile.NamedTemporaryFile(mode="wb") as log:
            log.write(b"normal output\n" * 10000)
            log.write(b"Engine crash handling finished; re-raising signal 11\n")
            log.flush()
            start_eval.kill_dead_jobs([{"job_id": "123", "log_file": log.name}])

        run.assert_called_once_with(["scancel", "123"], check=False)


if __name__ == "__main__":
    unittest.main()
