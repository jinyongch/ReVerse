import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VideoMAEModel

from .boundary import BoundaryModule
from .temporal import TemporalModule


class VideoMAE(nn.Module):
    def __init__(self, temporal_size=16, max_duration=10, freeze=False):
        super().__init__()

        self.temporal_size = temporal_size
        self.backbone = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base")
        self.num_frames = self.backbone.config.num_frames
        self.tubelet_size = self.backbone.config.tubelet_size
        self.image_size = self.backbone.config.image_size
        self.patch_size = self.backbone.config.patch_size

        self.T = self.num_frames // self.tubelet_size
        self.H = self.W = self.image_size // self.patch_size

        self.freeze = freeze
        if freeze:
            print(">>> Freeze backbone")
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.projection = nn.Sequential(
            nn.Conv1d(768, 256, kernel_size=1, stride=1), nn.LeakyReLU()
        )
        self.temporal_refine = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1), nn.LeakyReLU()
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
        if x.size(1) != self.num_frames:
            indices = torch.linspace(
                0, x.size(1) - 1, self.num_frames, device=x.device
            ).long()
            x = x.index_select(1, indices)
        if self.freeze:
            with torch.no_grad():
                x = self.backbone(x).last_hidden_state
        else:
            x = self.backbone(x).last_hidden_state

        B, _, D = x.shape
        x = x.view(B, self.T, self.H * self.W, D)  # [B, 8, 14 * 14, D]
        x = x.mean(dim=2)  # (B, self.T, D)
        x = x.permute(0, 2, 1)  # (B, D, self.T)
        x = self.projection(x)  # (B, 256, self.T)

        x = F.interpolate(
            x, size=self.temporal_size, mode="linear", align_corners=False
        )
        x = self.temporal_refine(x)
        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, T]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
