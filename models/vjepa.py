import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .boundary import BoundaryModule
from .temporal import TemporalModule


class VJEPA2(nn.Module):
    def __init__(
        self,
        temporal_size=32,
        max_duration=10,
        crop_size=128,
        freeze=False,
    ):
        super().__init__()
        self.temporal_size = temporal_size

        gpu_name = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if "3090" in gpu_name else torch.float32
        self.backbone = AutoModel.from_pretrained(
            "facebook/vjepa2-vitl-fpc64-256", dtype=dtype, attn_implementation="sdpa"
        )
        for param in self.backbone.predictor.parameters():
            param.requires_grad = False

        self.tubelet_size = self.backbone.config.tubelet_size  # 2
        # self.image_size = self.backbone.config.image_size  # 256
        self.image_size = crop_size  # 128
        self.patch_size = self.backbone.config.patch_size  # 16
        self.hidden_size = self.backbone.config.hidden_size  # 1024

        self.T = self.temporal_size // self.tubelet_size  # 16
        self.H = self.W = self.image_size // self.patch_size  # 16

        self.freeze = freeze
        if freeze:
            print(">>> Freeze backbone")
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.projection = nn.Sequential(
            nn.Conv1d(self.hidden_size, 256, kernel_size=1), nn.LeakyReLU()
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
        # (B, T, C, H, W) -> [B, N, D] N = 4096 D = 1024
        if self.freeze:
            with torch.no_grad():
                x = self.backbone(x).last_hidden_state
        else:
            x = self.backbone(x).last_hidden_state

        B, _, _ = x.shape
        x = x.view(B, self.T, self.H * self.W, self.hidden_size)
        x = x.mean(dim=2)  # (B, self.T, D)
        x = x.permute(0, 2, 1)  # (B, D, self.T)
        x = self.projection(x)  # (B, 256, self.T)

        x = F.interpolate(
            x, size=self.temporal_size, mode="linear", align_corners=False
        )
        x = self.temporal_refine(x)  # [B, 256, T]

        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, T]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
