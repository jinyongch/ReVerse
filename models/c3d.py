import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from .boundary import BoundaryModule
from .temporal import TemporalModule


class C3D(nn.Module):
    def __init__(
        self,
        temporal_size=100,
        max_duration=30,
    ):
        super().__init__()
        # [B, C, T, H, W]
        self.block1 = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((1, 3, 3)),  # [T, H, W] -> [T, H/3, W/3]
        )

        self.block2 = nn.Sequential(
            nn.Conv3d(64, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv3d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((1, 2, 2)),
        )

        self.block3 = nn.Sequential(
            nn.Conv3d(96, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((1, 2, 2)),
        )

        self.block4 = nn.Sequential(
            nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((1, 2, 2)),
            Rearrange("b c t h w -> b (c h w) t"),
            nn.Conv1d(128 * 4, 256, kernel_size=1, stride=1),
            nn.LeakyReLU(),
        )

        self.frame_logits = nn.Conv1d(256, 1, kernel_size=1, stride=1)

        self.temporal = TemporalModule(temporal_size, 256)
        self.boundary = BoundaryModule(256 + 1, temporal_size, max_duration)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)  # [4, 128, 32, 8, 8]
        x = self.block4(x)  # [B, 256, 100]

        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, 100]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
