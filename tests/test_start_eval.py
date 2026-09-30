import subprocess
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
    def test_raises_after_retry_budget_is_exhausted(self, check_output, sleep):
        error = subprocess.CalledProcessError(1, ["squeue"])
        check_output.side_effect = error

        with self.assertRaises(subprocess.CalledProcessError):
            start_eval.slurm_query(
                ["squeue", "--me"], attempts=3, initial_delay_seconds=2
            )

        self.assertEqual(check_output.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4])


if __name__ == "__main__":
    unittest.main()
