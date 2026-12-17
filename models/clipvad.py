import torch
import torch.nn as nn
import clip

from .boundary import BoundaryModule
from .temporal import TemporalModule


class CLIP(nn.Module):
    def __init__(
        self,
        temporal_size=100,
        max_duration=30,
        freeze=False,
    ):
        super().__init__()
        self.backbone, _ = clip.load("ViT-B/16", device="cpu", jit=False)

        for name, param in self.backbone.named_parameters():
            if not name.startswith("visual."):
                param.requires_grad = False

        self.freeze = freeze
        if freeze:
            print(">>> Freeze CLIP visual backbone")
            for param in self.backbone.visual.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.projection = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=1, stride=1),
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
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        # (B * T, C, H, W) -> [B * T, D]  D = 512
        if self.freeze:
            with torch.no_grad():
                features = self.backbone.encode_image(x)
        else:
            features = self.backbone.encode_image(x)
        x = features.view(B, T, -1)  # (B, T, D)
        x = x.permute(0, 2, 1)  # (B, D, T)
        x = self.projection(x)

        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, 100]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
