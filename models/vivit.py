import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VivitModel

from .boundary import BoundaryModule
from .temporal import TemporalModule


class ViViT(nn.Module):
    def __init__(
        self,
        temporal_size=32,
        max_duration=10,
        freeze=False,
    ):
        super().__init__()
        self.backbone = VivitModel.from_pretrained("google/vivit-b-16x2-kinetics400")
        if hasattr(self.backbone, "pooler") and self.backbone.pooler is not None:
            print(">>> Freeze unused backbone pooler")
            for p in self.backbone.pooler.parameters():
                p.requires_grad = False

        self.tubelet_size, self.patch_size, _ = (
            self.backbone.config.tubelet_size
        )  # [2, 16, 16]
        self.num_frames = self.backbone.config.num_frames  # 32
        self.image_size = self.backbone.config.image_size  # 224

        self.T = self.num_frames // self.tubelet_size  # 16
        self.H = self.W = self.image_size // self.patch_size  # 14

        self.temporal_size = temporal_size

        self.freeze = freeze
        if freeze:
            print(">>> Freeze backbone")
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.projection = nn.Sequential(
            nn.Conv1d(768, 256, kernel_size=1, stride=1),
            nn.LeakyReLU(),
        )

        self.frame_logits = nn.Conv1d(256, 1, kernel_size=1, stride=1)

        self.temporal = TemporalModule(temporal_size, 256)
        self.boundary = BoundaryModule(256 + 1, temporal_size, max_duration)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x):
        # (B, T, C, H, W) -> [B, N, D] N = 3137, D = 768
        # cls_token = x[:, 0, :]
        # patch_tokens = x[:, 1:, :]
        if self.freeze:
            with torch.no_grad():
                x = self.backbone(x).last_hidden_state[:, 1:, :]
        else:
            x = self.backbone(x).last_hidden_state[:, 1:, :]

        B, _, D = x.shape
        x = x.view(B, self.T, self.H * self.W, D)
        x = x.mean(dim=2)  # (B, T / 2, D)
        x = x.permute(0, 2, 1)  # (B, D, T / 2)
        x = self.projection(x)  # (B, 256, T / 2)

        x = F.interpolate(
            x, size=self.temporal_size, mode="linear", align_corners=False
        )  # (B, 256, T)

        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, T]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
