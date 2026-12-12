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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], expected uint8 [0,255] or float [0,1]
        # Cast to the dtype of the model weights to stay consistent with mixed-precision training.
        param_dtype = self.projector.weight.dtype
        x = x.to(dtype=param_dtype)
        if x.max() > 1.0:
            x = x / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device)
        x = (x - mean[None, :, None, None]) / std[None, :, None, None]
        x = self.pad_to_patch_size(x)
        h, w = x.shape[-2:]
        grid_h, grid_w = h // self.patch_size, w // self.patch_size

        features = self.vision_model.forward_features(x)
        # timm ViT often returns [B, N+1, C] where first token is cls.
        if features.dim() == 3 and features.size(1) > 1:
            features = features[:, 1:, :]
        elif features.dim() == 4:
            # [B, C, H', W'] -> [B, N, C]
            features = features.flatten(2).transpose(1, 2)

        bsz, num_tokens, channels = features.shape
        expected_tokens = grid_h * grid_w
        if num_tokens != expected_tokens and features.dim() == 3:
            side = int(num_tokens**0.5)
            if side * side == num_tokens:
                grid_h = side
                grid_w = side

        feat_map = features.transpose(1, 2).view(bsz, channels, grid_h, grid_w)
        compressed_map = F.adaptive_avg_pool2d(feat_map, (self.target_h, self.target_w))
        final_vis_features = compressed_map.flatten(2).transpose(1, 2)
        return self.projector(final_vis_features)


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
    ):
        super().__init__()
        del downsample_feature_grid_factor, use_global_img
        self.num_cameras = 1
        self.num_frames = 1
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
        flat = pixel_values.reshape(bsz * num_frames * num_cams, channels, height, width)
        # Keep input dtype aligned with vision tower weights to avoid bf16/fp32 mismatch at eval.
        tower_dtype = self.vision_tower.projector.weight.dtype
        flat = flat.to(dtype=tower_dtype)
        vis_tokens = self.vision_tower(flat)  # [B*T*N, tokens, embed]
        input_sequence = vis_tokens.view(bsz, num_frames, num_cams, vis_tokens.size(1), vis_tokens.size(2))

        if use_temporal_encoding:
            input_sequence = input_sequence + self.temporal_encoding
        if use_camera_encoding:
            input_sequence = input_sequence + self.camera_encoding

        embeds = input_sequence.view(bsz, -1, vis_tokens.size(2))
        _, _, _, n_tokens, channels = input_sequence.shape
        return embeds, (num_frames, n_tokens, channels)
