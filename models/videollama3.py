import torch
import torch.nn as nn
from transformers import AutoModel

from .boundary import BoundaryModule
from .temporal import TemporalModule


class NaViT(nn.Module):
    def __init__(self, temporal_size=32, max_duration=10, freeze=False, crop_size=98):
        super().__init__()
        self.T = temporal_size
        self.grid_size = crop_size // 14

        gpu_name = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if "3090" in gpu_name else torch.float16

        self.backbone = AutoModel.from_pretrained(
            "DAMO-NLP-SG/VL3-SigLIP-NaViT",
            revision="d7dded4d0bf07092c453579b3e324d4fa16105a3",
            trust_remote_code=True,
            dtype=dtype,
        )
        self.register_buffer(
            "grid_sizes",
            torch.tensor([[1, self.grid_size, self.grid_size]], dtype=torch.long),
            persistent=False,
        )

        self.freeze = freeze
        if freeze:
            print(">>> Freeze backbone")
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.projection = nn.Sequential(
            nn.Conv1d(1152, 256, kernel_size=1, stride=1), nn.LeakyReLU()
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
        batch_size = x.size(0)
        grids = self.grid_sizes.expand(batch_size * self.T, -1)
        merge_sizes = grids.new_ones(batch_size * self.T)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            x = self.backbone(
                pixel_values=x.flatten(0, 1).to(dtype=self.backbone.dtype),
                grid_sizes=grids,
                merge_sizes=merge_sizes,
            )

        x = x.reshape(batch_size, self.T, self.grid_size**2, -1).mean(dim=2)
        x = self.projection(x.transpose(1, 2).to(dtype=self.projection[0].weight.dtype))
        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, T]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
