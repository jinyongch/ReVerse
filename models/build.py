from datasets import VideoTransform, VLMVideoTransform

QWEN_BACKBONES = {
    "QwenVL": "Qwen3-VL-2B",
    "Qwen3-VL-2B": "Qwen3-VL-2B",
    "Qwen2.5-VL-3B": "Qwen2.5-VL-3B",
    "Qwen2.5-VL-7B": "Qwen2.5-VL-7B",
    "Qwen2-VL-2B": "Qwen2-VL-2B",
}

BACKBONE_CROP_SIZES = {
    "ViViT": 224,
    "CLIP": 224,
    "C3D": 96,
    "TimeSformer": 224,
    "VJEPA2": 256,
    "VideoMAE": 224,
    "VideoLLaMA3": 98,
    "QwenVL": 128,
    "Qwen3-VL-2B": 128,
    "Qwen2.5-VL-3B": 112,
    "Qwen2.5-VL-7B": 112,
    "Qwen2-VL-2B": 112,
}


def build_model(backbone, *, temporal_size=32, max_duration=10, crop_size=None, freeze=False):
    if backbone not in BACKBONE_CROP_SIZES:
        raise ValueError(f"Unsupported TraceLoc backbone: {backbone}")
    if crop_size is None:
        crop_size = BACKBONE_CROP_SIZES[backbone]

    if backbone == "C3D":
        from .c3d import C3D

        return C3D(temporal_size, max_duration), None

    if backbone == "ViViT":
        from .vivit import ViViT

        model = ViViT(temporal_size, max_duration, freeze=freeze)
        transform = VideoTransform(
            crop_size, crop_size, image_mean=[0.5] * 3, image_std=[0.5] * 3
        )
    elif backbone == "CLIP":
        from .clipvad import CLIP

        model = CLIP(temporal_size, max_duration, freeze=freeze)
        transform = VideoTransform(
            crop_size,
            crop_size,
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711],
        )
    elif backbone == "TimeSformer":
        from .timesformer import TimeSformer

        model = TimeSformer(temporal_size, max_duration, freeze=freeze)
        transform = VideoTransform(crop_size, crop_size)
    elif backbone == "VJEPA2":
        from .vjepa import VJEPA2

        model = VJEPA2(temporal_size, max_duration, crop_size=crop_size, freeze=freeze)
        transform = VideoTransform(292 if crop_size == 256 else crop_size, crop_size)
    elif backbone == "VideoMAE":
        from .videomae import VideoMAE

        if crop_size != BACKBONE_CROP_SIZES[backbone]:
            raise ValueError("VideoMAE requires --crop_size 224")
        model = VideoMAE(temporal_size, max_duration, freeze=freeze)
        transform = VideoTransform(crop_size, crop_size)
    elif backbone == "VideoLLaMA3":
        from .videollama3 import NaViT

        if crop_size <= 0 or crop_size % 14:
            raise ValueError("VideoLLaMA3 requires a positive crop size divisible by 14")
        model = NaViT(temporal_size, max_duration, crop_size=crop_size, freeze=freeze)
        transform = VLMVideoTransform(crop_size, crop_size, spatial_merge_size=1)
    else:
        from .qwenvl import QwenVL

        model = QwenVL(
            temporal_size,
            max_duration,
            name=QWEN_BACKBONES[backbone],
            crop_size=crop_size,
            freeze=freeze,
        )
        transform = VideoTransform(crop_size, crop_size, [0.5] * 3, [0.5] * 3)

    return model, transform
