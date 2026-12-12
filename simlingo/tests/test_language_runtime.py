import inspect
import os
import tempfile
import unittest
from dataclasses import fields
from unittest import mock

os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(tempfile.gettempdir(), "simlingo-triton-test"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "simlingo-mpl-test"))
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import torch
from torch import nn

from simlingo_base_training.models.language_runtime import driving_and_language_forward
from simlingo_base_training.config import DistillLanguageModelConfig
from simlingo_base_training.models.distill_language import LanguageDistillModel
from simlingo_base_training.models.perceiver import PerceiverResampler
from simlingo_base_training.train_distill_language import (
    LocalSpawnSLURMEnvironment,
    should_enable_lr_monitor,
)
from simlingo_base_training.utils.custom_types import DrivingInput, TrainingOutput
from simlingo_training.dataloader.datamodule import DataModule


class _Vision(nn.Module):
    def forward(self, images, image_sizes=None):
        return images, None


class _DrivingAdaptor:
    @staticmethod
    def get_predictions(features):
        return {"speed_wps": features[:, :1, :2], "route": features[:, -1:, :2]}


class _Adaptors:
    driving = _DrivingAdaptor()

    def __call__(self, driving_input):
        batch = driving_input.camera_images.size(0)
        return {"inputs": torch.full((batch, 2, 4), 3.0)}


class _Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = _Vision()
        self.language_projection = nn.Identity()
        self.adaptors = _Adaptors()

    def get_fixed_input_embeds(self, driving_input, vision_embeds=None):
        return vision_embeds, None

    def forward_model(self, driving_input, adaptor_inputs, vis_emb=None):
        summary = vis_emb.mean(dim=1, keepdim=True)
        return torch.cat([summary, adaptor_inputs[:, :1]], dim=1)

    def forward(self, driving_input):
        vision, _ = self.vision_model(driving_input.camera_images)
        features = self.forward_model(
            driving_input, self.adaptors(driving_input)["inputs"], vision
        )
        predictions = self.adaptors.driving.get_predictions(features)
        return predictions["speed_wps"], predictions["route"]


class _Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.perceiver = lambda vision: torch.full_like(vision[:, :2], 99.0)

    def generate(self, fixed_embeds, adaptor_features, max_new_tokens=20):
        return torch.ones((fixed_embeds.size(0), max_new_tokens), dtype=torch.long)


class LanguageRuntimeTest(unittest.TestCase):
    def test_dataloader_runtime_bounds_prefetch_and_detects_stalls(self):
        data_module = DataModule.__new__(DataModule)
        data_module.num_workers = 2
        environment = {
            "SIMLINGO_DATALOADER_PERSISTENT_WORKERS": "1",
            "SIMLINGO_DATALOADER_PREFETCH_FACTOR": "1",
            "SIMLINGO_DATALOADER_TIMEOUT_SECONDS": "300",
        }
        with mock.patch.dict(os.environ, environment, clear=False):
            kwargs = data_module._dataloader_runtime_kwargs()

        self.assertEqual(kwargs["num_workers"], 2)
        self.assertTrue(kwargs["persistent_workers"])
        self.assertEqual(kwargs["prefetch_factor"], 1)
        self.assertEqual(kwargs["timeout"], 300)

    def test_single_process_dataloader_omits_worker_only_options(self):
        data_module = DataModule.__new__(DataModule)
        data_module.num_workers = 0
        kwargs = data_module._dataloader_runtime_kwargs()
        self.assertEqual(kwargs, {"num_workers": 0, "pin_memory": True})

    def test_slurm_environment_spawns_local_workers_and_tracks_world_size(self):
        slurm_env = {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOB_NAME": "language_train",
            "SLURM_NODEID": "0",
            "SLURM_NTASKS": "1",
        }
        with mock.patch.dict(os.environ, slurm_env, clear=False):
            os.environ.pop("LOCAL_RANK", None)
            environment = LocalSpawnSLURMEnvironment()
            self.assertFalse(environment.creates_processes_externally)
            environment.set_world_size(2)
            environment.set_global_rank(1)
            self.assertEqual(environment.world_size(), 2)
            self.assertEqual(environment.global_rank(), 1)

            os.environ["LOCAL_RANK"] = "1"
            self.assertTrue(environment.creates_processes_externally)
            self.assertEqual(environment.local_rank(), 1)

    def test_lr_monitor_is_disabled_without_logger(self):
        self.assertFalse(should_enable_lr_monitor([]))

    def test_lr_monitor_is_enabled_with_logger(self):
        self.assertTrue(should_enable_lr_monitor([object()]))

    def test_structured_language_config_matches_model_constructor(self):
        config_keys = {
            field.name for field in fields(DistillLanguageModelConfig)
            if field.name != "_target_"
        }
        constructor = inspect.signature(LanguageDistillModel.__init__)
        unsupported = config_keys.difference(constructor.parameters)
        self.assertEqual(unsupported, set())

    def test_on_policy_language_loss_is_additive_to_offline_losses(self):
        model = LanguageDistillModel.__new__(LanguageDistillModel)
        nn.Module.__init__(model)
        model.on_policy_kl = True

        offline = TrainingOutput(
            loss=torch.tensor(2.0),
            loss_averages={"lang_ce": torch.tensor(1.0), "lang_kl": torch.tensor(1.0)},
            loss_values={"lang_ce_loss": torch.tensor([1.0])},
            loss_counts={"lang_ce_loss": torch.tensor([1])},
        )
        on_policy = TrainingOutput(
            loss=torch.tensor(3.0),
            loss_averages={"on_policy_kl": torch.tensor(3.0)},
            loss_values={"on_policy_kl_loss": torch.tensor([3.0])},
            loss_counts={"on_policy_kl_loss": torch.tensor([1])},
        )
        model._teacher_forcing_forward_loss = lambda _batch: offline
        model._on_policy_forward_loss = lambda _batch: on_policy

        output = model.forward_loss(None)

        torch.testing.assert_close(output.loss, torch.tensor(5.0))
        self.assertEqual(
            set(output.loss_averages),
            {"lang_ce", "lang_kl", "on_policy_kl"},
        )
        self.assertIn("lang_ce_loss", output.loss_values)
        self.assertIn("on_policy_kl_loss", output.loss_values)

    def test_perceiver_preserves_batch_query_and_channel_shapes(self):
        model = PerceiverResampler(dim=16, num_queries=7, num_layers=2)
        output = model(torch.randn(3, 11, 16))
        self.assertEqual(output.shape, (3, 7, 16))

    def test_commentary_path_does_not_change_driving_predictions(self):
        student = _Student()
        driving_input = DrivingInput(
            camera_images=torch.arange(32, dtype=torch.float32).view(1, 8, 4),
            image_sizes=None,
            camera_intrinsics=torch.eye(3).view(1, 1, 3, 3),
            camera_extrinsics=torch.eye(4).view(1, 1, 4, 4),
            vehicle_speed=torch.zeros(1, 1),
            map_route=torch.zeros(1, 2, 2),
            target_point=torch.zeros(1, 2),
        )
        expected_speed, expected_route = student(driving_input)
        speed, route, tokens = driving_and_language_forward(
            student, _Language(), driving_input, max_new_tokens=5
        )
        torch.testing.assert_close(speed, expected_speed)
        torch.testing.assert_close(route, expected_route)
        self.assertEqual(tokens.shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
