import unittest
from collections import Counter

import torch

from simlingo_base_training.models.mistake_centered import (
    mistake_centered_waypoint_loss,
    per_sample_waypoint_l1,
    project_to_relative_l2_trust_region_,
    teacher_correction_required,
)
from simlingo_training.dataloader.mistake_sampler import OfflinePlusCorrectionSampler


class MistakeCenteredLossTest(unittest.TestCase):
    def test_waypoint_alignment_requires_exact_shape(self):
        student = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]])
        teacher = torch.tensor([[[0.0, 0.0], [2.0, 4.0]]])

        error = per_sample_waypoint_l1(student, teacher, "speed_wps")

        self.assertTrue(torch.allclose(error, torch.tensor([0.75])))
        with self.assertRaisesRegex(ValueError, "target shape mismatch"):
            per_sample_waypoint_l1(student, teacher[:, :1], "speed_wps")

    def test_head_gates_are_independent(self):
        on_policy = torch.tensor([True, True])
        speed = mistake_centered_waypoint_loss(
            torch.tensor([0.2, 0.8]), on_policy, mistake_threshold=0.5
        )
        route = mistake_centered_waypoint_loss(
            torch.tensor([1.2, 0.1]), on_policy, mistake_threshold=0.5
        )

        self.assertEqual(speed.accepted.tolist(), [False, True])
        self.assertEqual(route.accepted.tolist(), [True, False])

    def test_projects_head_drift_to_relative_trust_region(self):
        anchor = torch.tensor([3.0, 4.0])
        parameter = torch.tensor([6.0, 8.0])

        project_to_relative_l2_trust_region_(parameter, anchor, 0.1)

        relative_drift = (parameter - anchor).norm() / anchor.norm()
        self.assertTrue(torch.isclose(relative_drift, torch.tensor(0.1)))

    def test_skips_teacher_only_for_batches_without_corrections(self):
        offline_batch = torch.tensor([False, False])
        mixed_batch = torch.tensor([False, True])

        self.assertFalse(teacher_correction_required(0.2, True, offline_batch))
        self.assertTrue(teacher_correction_required(0.2, True, mixed_batch))
        self.assertTrue(teacher_correction_required(0.2, False, offline_batch))
        self.assertFalse(teacher_correction_required(0.0, False, None))

    def test_gates_and_normalizes_corrections_by_full_batch(self):
        errors = torch.tensor([0.2, 0.8, 1.2, 2.0], requires_grad=True)
        on_policy = torch.tensor([True, True, False, True])

        result = mistake_centered_waypoint_loss(
            errors,
            on_policy,
            mistake_threshold=0.5,
            normalize_by_batch=True,
        )

        self.assertEqual(result.accepted.tolist(), [False, True, False, True])
        self.assertTrue(torch.isclose(result.loss, torch.tensor(0.7)))
        result.loss.backward()
        self.assertTrue(
            torch.allclose(errors.grad, torch.tensor([0.0, 0.25, 0.0, 0.25]))
        )

    def test_rejects_all_offline_examples(self):
        result = mistake_centered_waypoint_loss(
            torch.tensor([1.0, 2.0]),
            torch.tensor([False, False]),
            mistake_threshold=0.5,
        )

        self.assertEqual(result.accepted.tolist(), [False, False])
        self.assertEqual(result.loss.item(), 0.0)


class OfflinePlusCorrectionSamplerTest(unittest.TestCase):
    def test_preserves_offline_epoch_and_adds_weighted_corrections(self):
        sampler = OfflinePlusCorrectionSampler(
            weights=[1, 1, 1, 1, 1, 0, 1, 3],
            is_on_policy=[False, False, False, False, False, True, True, True],
            correction_fraction=0.25,
            generator=torch.Generator().manual_seed(7),
        )

        indices = list(sampler)
        counts = Counter(indices)
        self.assertEqual(len(indices), 7)
        self.assertEqual(sorted(index for index in indices if index < 5), list(range(5)))
        self.assertEqual(counts[5], 0)
        self.assertEqual(counts[6] + counts[7], 2)


if __name__ == "__main__":
    unittest.main()
