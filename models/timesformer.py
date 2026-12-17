import torch
import torch.nn as nn
from transformers import TimesformerModel

from .boundary import BoundaryModule
from .temporal import TemporalModule


class TimeSformer(nn.Module):
    def __init__(
        self,
        temporal_size=100,
        max_duration=30,
        freeze=False,
    ):
        super().__init__()
        self.backbone = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400"
        )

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
        B, T, _, _, _ = x.shape
        # (B, T, C, H, W) -> [B, N, D] D=768
        # cls_token = x[:, 0, :]
        # patch_tokens = x[:, 1:, :]
        if self.freeze:
            with torch.no_grad():
                x = self.backbone(x).last_hidden_state[:, 1:, :]
        else:
            x = self.backbone(x).last_hidden_state[:, 1:, :]

        _, _, D = x.shape
        x = x.view(B, T, -1, D)
        x = x.mean(dim=2)  # (B, T, D)
        x = x.permute(0, 2, 1)  # (B, D, T)
        x = self.projection(x)

        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, 100]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
