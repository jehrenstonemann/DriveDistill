import math
from typing import Iterator, Optional, Sequence

import torch
from torch.utils.data import Sampler


class OfflinePlusCorrectionSampler(Sampler[int]):
    """Visit every offline sample once and interleave weighted correction samples."""

    def __init__(
        self,
        weights: Sequence[float],
        is_on_policy: Sequence[bool],
        correction_fraction: float,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        if not 0.0 < correction_fraction < 1.0:
            raise ValueError("correction_fraction must be between 0 and 1.")

        weights_tensor = torch.as_tensor(weights, dtype=torch.double)
        on_policy_tensor = torch.as_tensor(is_on_policy, dtype=torch.bool)
        if weights_tensor.ndim != 1 or on_policy_tensor.ndim != 1:
            raise ValueError("weights and is_on_policy must be one-dimensional.")
        if weights_tensor.numel() != on_policy_tensor.numel():
            raise ValueError("weights and is_on_policy must have equal length.")

        self.offline_indices = torch.nonzero(~on_policy_tensor, as_tuple=False).flatten()
        correction_mask = on_policy_tensor & (weights_tensor > 0)
        self.correction_indices = torch.nonzero(correction_mask, as_tuple=False).flatten()
        self.correction_weights = weights_tensor[self.correction_indices]
        if self.offline_indices.numel() == 0:
            raise ValueError("At least one offline sample is required.")
        if self.correction_indices.numel() == 0:
            raise ValueError("At least one positive-weight correction sample is required.")

        self.num_corrections = math.ceil(
            self.offline_indices.numel() * correction_fraction / (1.0 - correction_fraction)
        )
        self.generator = generator

    def __iter__(self) -> Iterator[int]:
        offline_order = self.offline_indices[
            torch.randperm(self.offline_indices.numel(), generator=self.generator)
        ]
        sampled_offsets = torch.multinomial(
            self.correction_weights,
            self.num_corrections,
            replacement=True,
            generator=self.generator,
        )
        corrections = self.correction_indices[sampled_offsets]
        indices = torch.cat((offline_order, corrections))
        order = torch.randperm(indices.numel(), generator=self.generator)
        return iter(indices[order].tolist())

    def __len__(self) -> int:
        return self.offline_indices.numel() + self.num_corrections
