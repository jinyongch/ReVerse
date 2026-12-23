import torch
import torch.nn as nn
import torch.nn.functional as F

from .boundary import BoundaryModule
from .temporal import TemporalModule


class QwenVL(nn.Module):
    def __init__(
        self,
        temporal_size=32,
        max_duration=10,
        name="Qwen3-VL-2B",
        crop_size=112,
        freeze=False,
    ):
        super().__init__()

        gpu_name = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if "3090" in gpu_name else torch.float32

        print(f">>> Load {name} Model")
        if name == "Qwen3-VL-2B":
            from transformers import Qwen3VLForConditionalGeneration

            full_model = Qwen3VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen3-VL-2B-Instruct", torch_dtype=dtype
            )
        elif name == "Qwen2.5-VL-3B":
            from transformers import Qwen2_5_VLForConditionalGeneration

            full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2.5-VL-3B-Instruct", torch_dtype=dtype
            )
        elif name == "Qwen2.5-VL-7B":
            from transformers import Qwen2_5_VLForConditionalGeneration

            full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=dtype
            )
        elif name == "Qwen2-VL-2B":
            from transformers import Qwen2VLForConditionalGeneration

            full_model = Qwen2VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2-VL-2B-Instruct", torch_dtype=dtype
            )
        else:
            raise ValueError(f"Unsupported model: {name}")

        config = full_model.config.vision_config
        self.patch_size = config.patch_size
        self.spatial_merge_size = config.spatial_merge_size
        self.temporal_patch_size = config.temporal_patch_size
        self.hidden_size = config.embed_dim if name == "Qwen2-VL-2B" else config.hidden_size

        self.backbone = full_model.model.visual
        del full_model.model.language_model
        del full_model.lm_head
        torch.cuda.empty_cache()

        self.temporal_size = temporal_size
        print(f">>> Temporal size: {self.temporal_size}")
        if self.temporal_size <= 0 or self.temporal_size % self.temporal_patch_size:
            raise ValueError(f"{name} requires a temporal size divisible by {self.temporal_patch_size}")
        self.grid_t = self.temporal_size // self.temporal_patch_size

        self.image_size = crop_size
        print(f">>> Image size: {self.image_size}")
        merge_patch_size = self.patch_size * self.spatial_merge_size
        if self.image_size <= 0 or self.image_size % merge_patch_size:
            raise ValueError(f"{name} requires a crop size divisible by {merge_patch_size}")
        self.grid_h = self.grid_w = self.image_size // self.patch_size

        self.register_buffer(
            "grid_thw",
            torch.tensor([[self.grid_t, self.grid_h, self.grid_w]], dtype=torch.long),
            persistent=False,
        )

        self.freeze = freeze
        if freeze:
            print(">>> Freeze backbone")
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        # TraceLoc uses the encoder tokens before the language-model mergers.
        self.backbone.merger.requires_grad_(False)
        if hasattr(self.backbone, "deepstack_merger_list"):
            self.backbone.deepstack_merger_list.requires_grad_(False)

        self.projection = nn.Sequential(
            nn.Conv1d(self.hidden_size, 256, kernel_size=1, stride=1), nn.LeakyReLU()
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
        batch_size, _, channels, _, _ = x.shape
        merge = self.spatial_merge_size
        patch = self.patch_size
        tubelet = self.temporal_patch_size
        # Pack spatial merge groups contiguously and flatten each C x T x H x W patch.
        x = x.reshape(
            batch_size, self.grid_t, tubelet, channels,
            self.grid_h // merge, merge, patch, self.grid_w // merge, merge, patch,
        )
        patches = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(
            -1, channels * tubelet * patch**2
        )
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            tokens = self.backbone(
                patches, grid_thw=self.grid_thw.expand(batch_size, -1)
            ).last_hidden_state

        x = tokens.reshape(batch_size, self.grid_t, self.grid_h * self.grid_w, -1)
        x = x.mean(dim=2).transpose(1, 2)
        x = self.projection(x.to(dtype=self.projection[0].weight.dtype))

        x = F.interpolate(
            x, size=self.temporal_size, mode="linear", align_corners=False
        )
        x = self.temporal_refine(x)
        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)

        frame_logits = self.frame_logits(x)  # [B, 1, T]
        bm_map = self.boundary(torch.cat([x, frame_logits], dim=1))

        return bm_map, frame_logits
