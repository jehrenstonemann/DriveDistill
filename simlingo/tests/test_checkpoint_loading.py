import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from simlingo_base_training.train_distill import _load_initial_weights


class CheckpointLoadingTest(unittest.TestCase):
    def test_lightning_checkpoint_really_initializes_weights(self):
        model = nn.Linear(2, 1)
        state = {"weight": torch.full((1, 2), 3.0), "bias": torch.full((1,), 4.0)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.ckpt"
            torch.save({"state_dict": state, "epoch": 7}, path)
            _load_initial_weights(model, str(path))
        torch.testing.assert_close(model.weight, state["weight"])
        torch.testing.assert_close(model.bias, state["bias"])

    def test_unrelated_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save({"state_dict": {"unrelated": torch.zeros(1)}}, path)
            with self.assertRaisesRegex(ValueError, "no matching"):
                _load_initial_weights(nn.Linear(2, 1), str(path))
