from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn


class CustomVisionTower(nn.Module):
    def __init__(self, timm_model: str, llm_dim: int = 512, target_tokens: Tuple[int, int] = (12, 24), freeze: bool = False):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("timm is required for CustomVisionTower. Please install timm in your environment.") from e

        base_vit = timm.create_model(
            timm_model,
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.vision_model = base_vit
        self.patch_size = self.vision_model.patch_embed.patch_size[0]
        self.vision_dim = self.vision_model.num_features
        self.target_h, self.target_w = target_tokens
        self.projector = nn.Linear(self.vision_dim, llm_dim)
        pretrained_cfg = getattr(self.vision_model, "pretrained_cfg", {}) or {}
        mean = pretrained_cfg.get("mean", (0.485, 0.456, 0.406))
        std = pretrained_cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer(
            "pixel_mean",
            torch.tensor(mean).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(std).view(1, 3, 1, 1),
            persistent=False,
        )

        if freeze:
            for p in self.vision_model.parameters():
                p.requires_grad = False

    def pad_to_patch_size(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], expected uint8 [0,255] or float [0,1]
        # Cast to the dtype of the model weights to stay consistent with mixed-precision training.
        param_dtype = self.projector.weight.dtype
        x = x.to(dtype=param_dtype)
        if x.max() > 1.0:
            x = x / 255.0
        x = (
            x - self.pixel_mean.to(device=x.device, dtype=x.dtype)
        ) / self.pixel_std.to(device=x.device, dtype=x.dtype)
        x = self.pad_to_patch_size(x)
        h, w = x.shape[-2:]
        grid_h, grid_w = h // self.patch_size, w // self.patch_size

        features = self.vision_model.forward_features(x)
        if features.dim() == 3:
            prefix_tokens = int(getattr(self.vision_model, "num_prefix_tokens", 0))
            if prefix_tokens:
                features = features[:, prefix_tokens:, :]
        elif features.dim() == 4:
            if features.size(1) == self.vision_dim:
                # [B, C, H', W']
                features = features.flatten(2).transpose(1, 2)
            elif features.size(-1) == self.vision_dim:
                # [B, H', W', C]
                features = features.flatten(1, 2)
            else:
                raise ValueError(
                    f"cannot identify timm feature layout {tuple(features.shape)}"
                )
        else:
            raise ValueError(f"unexpected timm feature shape {tuple(features.shape)}")

        bsz, num_tokens, channels = features.shape
        expected_tokens = grid_h * grid_w
        if num_tokens != expected_tokens:
            raise ValueError(
                f"timm returned {num_tokens} patch tokens but input implies "
                f"{grid_h}x{grid_w}={expected_tokens}"
            )

        feat_map = features.transpose(1, 2).view(bsz, channels, grid_h, grid_w)
        compressed_map = F.adaptive_avg_pool2d(feat_map, (self.target_h, self.target_w))
        return compressed_map.flatten(2).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.forward_native(x))


class CustomTimmEncoderModel(nn.Module):
    """
    Adapter for simlingo_base encoder interface.
    Input from datamodule (non-llavanext path): [B, T, N, C, H, W]
    Output: [B, tokens, embed_dim], plus metadata tuple.
    """

    def __init__(
        self,
        variant: str,
        embed_dim: int,
        freeze: bool = False,
        downsample_feature_grid_factor: int = 2,
        use_global_img: bool = False,
        target_h: int = 12,
        target_w: int = 24,
        num_cameras: int = 1,
        num_frames: int = 1,
    ):
        super().__init__()
        del downsample_feature_grid_factor, use_global_img
        self.num_cameras = num_cameras
        self.num_frames = num_frames
        self.token_size = embed_dim

        self.vision_tower = CustomVisionTower(
            timm_model=variant,
            llm_dim=embed_dim,
            target_tokens=(target_h, target_w),
            freeze=freeze,
        )
        self.target_h = target_h
        self.target_w = target_w
        self.temporal_encoding = nn.Parameter(0.02 * torch.randn(1, self.num_frames, 1, 1, embed_dim))
        self.camera_encoding = nn.Parameter(0.02 * torch.randn(1, 1, self.num_cameras, 1, embed_dim))

    @staticmethod
    def _resize_encoding(encoding: torch.Tensor, size: int, axis: int) -> torch.Tensor:
        """Interpolate old one-camera checkpoints to the runtime view count."""
        if encoding.size(axis) == size:
            return encoding
        moved = encoding.movedim(axis, -2)
        shape = moved.shape
        flat = moved.reshape(-1, shape[-2], shape[-1]).transpose(1, 2)
        flat = F.interpolate(flat, size=size, mode="linear", align_corners=False)
        moved = flat.transpose(1, 2).reshape(*shape[:-2], size, shape[-1])
        return moved.movedim(-2, axis)

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_sizes=None,
        use_temporal_encoding: bool = True,
        use_positional_encoding: bool = True,
        use_camera_encoding: bool = True,
    ):
        del image_sizes, use_positional_encoding
        # [B, T, N, C, H, W]
        bsz, num_frames, num_cams, channels, height, width = pixel_values.shape
        projected, _ = self.forward_grid(
            pixel_values,
            use_temporal_encoding=use_temporal_encoding,
            use_camera_encoding=use_camera_encoding,
        )
        embeds = projected.reshape(bsz, -1, projected.size(-1))
        return embeds, (num_frames, projected.size(3), projected.size(4))

    def forward_grid(
        self,
        pixel_values: torch.Tensor,
        use_temporal_encoding: bool = False,
        use_camera_encoding: bool = False,
    ):
        """Return projected and native pooled grids as ``[B,T,N,P,C]``.

        Distillation uses the projected 256-D grid as carrier memory and the
        native timm grid for optional current-frame vision feature matching.
        Camera/time embeddings are normally added by the calibrated student,
        after its ego-frame positional encoding has been constructed.
        """
        bsz, num_frames, num_cams, channels, height, width = pixel_values.shape
        flat = pixel_values.reshape(bsz * num_frames * num_cams, channels, height, width)
        # Keep input dtype aligned with vision tower weights to avoid bf16/fp32 mismatch at eval.
        tower_dtype = self.vision_tower.projector.weight.dtype
        flat = flat.to(dtype=tower_dtype)
        native = self.vision_tower.forward_native(flat)
        vis_tokens = self.vision_tower.projector(native)
        input_sequence = vis_tokens.view(
            bsz, num_frames, num_cams, vis_tokens.size(1), vis_tokens.size(2)
        )
        native_sequence = native.view(
            bsz, num_frames, num_cams, native.size(1), native.size(2)
        )

        if use_temporal_encoding:
            temporal_encoding = self._resize_encoding(self.temporal_encoding, num_frames, axis=1)
            input_sequence = input_sequence + temporal_encoding
        if use_camera_encoding:
            camera_encoding = self._resize_encoding(self.camera_encoding, num_cams, axis=2)
            input_sequence = input_sequence + camera_encoding

        return input_sequence, native_sequence
