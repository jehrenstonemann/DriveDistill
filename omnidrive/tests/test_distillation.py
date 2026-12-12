import tempfile
import unittest
from pathlib import Path

import hydra
from omegaconf import OmegaConf
import torch
from torch import nn

from simlingo_base_training.config import register_configs
from simlingo_base_training.models.distill_omnidrive import (
    NuScenesLanguageModel, OmniDriveDistillModel,
)
from simlingo_base_training.train_nuscenes_on_policy import run_rounds


class SparseKLTest(unittest.TestCase):
    def test_matches_categorical_kl_with_residual_bucket_and_padding(self):
        logits = torch.tensor([[[0.1, 0.3, -0.2], [1., -2., 0.]]], requires_grad=True)
        teacher = torch.tensor([[[0.2, 0.5, 0.3], [0.2, 0.5, 0.3]]])
        indices = torch.tensor([[[1, 2], [1, 2]]])
        topk = teacher.gather(-1, indices).log()
        other = teacher[..., 0].log()
        mask = torch.tensor([[True, False]])
        topk[:, 1] = -torch.inf
        other[:, 1] = -torch.inf
        actual = NuScenesLanguageModel._sparse_kl(logits, indices, topk, other, mask, 1.)
        expected = (teacher[0, 0] * (teacher[0, 0].log() - logits[0, 0].log_softmax(-1))).sum()
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(logits.grad[:, 1], torch.zeros_like(logits.grad[:, 1]))

    def test_kl_warmup_is_not_restarted_after_prefix_refresh(self):
        scale = NuScenesLanguageModel.kl_warmup_scale
        self.assertEqual(scale(0, 100, 1, 2, 0, .1), .05)
        self.assertEqual(scale(19, 100, 1, 2, 0, .1), 1.)
        self.assertEqual(scale(0, 100, 1, 2, 1, .1), 1.)
        self.assertEqual(scale(0, 100, 1, 2, 0, 0.), 1.)


class StrictTargetsTest(unittest.TestCase):
    def setUp(self):
        self.model = OmniDriveDistillModel.__new__(OmniDriveDistillModel)
        nn.Module.__init__(self.model)
        self.model.strict_teacher_targets = True
        self.model.loss_weights = dict(gt=1., waypoint=1., carrier=1., state=1., vision=1.)
        self.output = {"trajectory": torch.zeros(1, 6, 2)}
        self.batch = {"labels": {"trajectory": torch.zeros(1, 6, 2),
                                 "future_mask": torch.ones(1, 6, dtype=torch.bool)}}

    def test_missing_teacher_fails_in_training(self):
        with self.assertRaisesRegex(ValueError, "require teacher targets"):
            self.model.compute_losses(self.output, self.batch)

    def test_invalid_plan_fails_in_training(self):
        self.batch["teacher"] = {"teacher_trajectory_mask": torch.zeros(1, 6, dtype=torch.bool)}
        with self.assertRaisesRegex(ValueError, "valid six-point"):
            self.model.compute_losses(self.output, self.batch)

    def test_inference_does_not_require_teacher(self):
        self.model.eval()
        losses = self.model.compute_losses(self.output, self.batch)
        self.assertEqual(losses["gt"].item(), 0.)


class PaperPresetTest(unittest.TestCase):
    def test_resolved_paper_presets(self):
        config_dir = str(Path(__file__).resolve().parents[1] / "simlingo_base_training/config")
        with hydra.initialize_config_dir(config_dir=config_dir, version_base="1.1"):
            drive = hydra.compose(config_name="config", overrides=["experiment=distill_omnidrive_nuscenes"])
            for key in ("gt_trajectory_weight", "teacher_trajectory_weight", "carrier_weight", "state_weight", "vision_weight"):
                self.assertEqual(drive.model[key], 1.)
            self.assertTrue(drive.model.strict_teacher_targets)
            self.assertTrue(drive.data_module.teacher_cache_required)
            for experiment, epochs, warmup in (("nuscenes_language", 12, 0.),
                                                ("nuscenes_language_on_policy", 2, .1)):
                cfg = hydra.compose(config_name="config", overrides=["experiment=" + experiment])
                self.assertEqual(cfg.model.language_ce_weight, 1.)
                self.assertEqual(cfg.model.language_kl_weight, .1)
                self.assertEqual(cfg.model.language_kl_temperature, 1.)
                self.assertEqual(cfg.model.language_kl_warmup_fraction, warmup)
                self.assertEqual(cfg.max_epochs, epochs)
                self.assertTrue(cfg.data_module.language_teacher_cache_required)


class PolicyRefreshTest(unittest.TestCase):
    def test_refreshes_two_rounds_and_resumes_without_repeating_phases(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            bootstrap = base / "bootstrap.ckpt"
            bootstrap.write_bytes(b"checkpoint")
            env = dict(REPO_ROOT=str(base), TEACHER_PYTHON="teacher-python", OMNIDRIVE_REPO=str(base),
                       TEACHER_CHECKPOINT="teacher.pth", NUSCENES_ROOT=str(base),
                       NUSCENES_MANIFEST_DIR=str(base), OMNIDRIVE_VQA_ROOT=str(base),
                       NUSCENES_LANGUAGE_TOKENIZER=str(base))
            cfg = OmegaConf.create({"model": {"language_kl_weight": .1}})
            commands = []
            def run(command, **kwargs):
                commands.append(command)
                if "simlingo_base_training.train_nuscenes_language" in command:
                    run_dir = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("hydra.run.dir=")))
                    (run_dir / "checkpoints").mkdir(parents=True)
                    (run_dir / "checkpoints/last.ckpt").write_bytes(b"checkpoint")
                    (run_dir / ".hydra").mkdir()
            root = base / "onpolicy"
            run_rounds(cfg, root, bootstrap, 2, 1, env, run=run)
            trains = [c for c in commands if "simlingo_base_training.train_nuscenes_language" in c]
            self.assertEqual(len(trains), 2)
            self.assertTrue(all("experiment=nuscenes_language_on_policy" in c for c in trains))
            rollouts = [c for c in commands if "--rollout-only" in c]
            self.assertEqual(len(rollouts), 4)
            self.assertNotEqual(rollouts[0][rollouts[0].index("--checkpoint") + 1],
                                rollouts[2][rollouts[2].index("--checkpoint") + 1])
            commands.clear()
            run_rounds(cfg, root, bootstrap, 2, 1, env, run=run)
            self.assertEqual(commands, [])
