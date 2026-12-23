import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader
from torch.utils.data import Dataset


class REVERSE(Dataset):
    def __init__(
        self,
        split="train",
        temporal_size=100,
        max_duration=30,
        transform=None,
        crop_size=96,
        dataset="REVERSE",
        **kwargs,
    ):

        self.split = split
        self.temporal_size = temporal_size
        self.max_duration = max_duration
        self.transform = transform
        self.crop_size = crop_size

        self.data_root = f"data/{dataset}"
        self.annotation_file = f"{self.data_root}/{split}_metadata.json"

        self.cache_dir = f"{self.data_root}/label_{max_duration}_{temporal_size}"
        os.makedirs(self.cache_dir, exist_ok=True)

        self.samples = []
        self._load_annotations()

    def _load_annotations(self):
        with open(self.annotation_file, "r") as f:
            data = json.load(f)

        for item in data:
            if item["split"] == self.split:
                self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def _iou(self, s1, e1, s2, e2):
        inter = max(0, min(e1, e2) - max(s1, s2))
        union = (e1 - s1) + (e2 - s2) - inter
        return inter / union if union > 0 else 0

    def _build_bm_label(self, num_frames, segments, fps):
        temporal_gap = 1 / self.temporal_size
        video_duration = num_frames / fps

        gt_segments = []
        for s, e in segments:
            s = max(min(1, s / video_duration), 0)
            e = max(min(1, e / video_duration), 0)
            gt_segments.append((s, e))

        bm_label = torch.zeros(self.max_duration, self.temporal_size)

        for start in range(self.temporal_size):
            for duration in range(self.max_duration):
                end = start + duration
                if end >= self.temporal_size:
                    break

                anchor_s = start * temporal_gap
                anchor_e = (end + 1) * temporal_gap

                ious = [self._iou(anchor_s, anchor_e, gs, ge) for gs, ge in gt_segments]

                bm_label[duration, start] = max(ious) if len(ious) > 0 else 0

        return bm_label

    def _build_frame_label(self, num_frames, segments, fps):
        frame_label = torch.zeros(num_frames)

        for s, e in segments:
            s = int(s * fps)
            e = int(e * fps)

            s = max(0, min(s, num_frames - 1))
            e = max(0, min(e, num_frames - 1))

            frame_label[s:e] = 1

        frame_label = frame_label[None, None]
        frame_label = F.interpolate(
            frame_label,
            size=self.temporal_size,
            mode="linear",
            align_corners=False,
        )[0, 0]

        return frame_label

    def _get_cache_path(self, file):
        name = file.replace("/", "_").replace(".mp4", ".npz")
        return os.path.join(self.cache_dir, name)

    def __getitem__(self, idx):
        item = self.samples[idx]

        video_name = item["file"]
        video_path = os.path.join(self.data_root, self.split, video_name)
        num_frames = item["video_frames"]
        fps = item["fps"]
        segments = item["fake_segments"]
        cache_path = self._get_cache_path(video_name)

        vr = VideoReader(video_path)
        frame_indices = torch.linspace(0, len(vr) - 1, self.temporal_size).long()
        video_sampled = vr.get_batch(frame_indices.tolist())
        video = torch.from_numpy(video_sampled.asnumpy())  # [T, H, W, C]

        if self.transform is not None:
            video = self.transform(video)
        else:
            # [T, H, W, C] -> [C, T, H, W]
            video = video.permute(3, 0, 1, 2).float() / 255.0
            video = F.interpolate(
                video,
                size=(self.crop_size, self.crop_size),
                mode="bilinear",
                align_corners=False,
            )

        video_label = 1 if len(segments) > 0 else 0

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            bm_label = torch.from_numpy(data["bm"])
            frame_label = torch.from_numpy(data["frame"])
        else:
            bm_label = self._build_bm_label(num_frames, segments, fps)
            frame_label = self._build_frame_label(num_frames, segments, fps)

            np.savez(
                cache_path,
                bm=bm_label.numpy(),
                frame=frame_label.numpy(),
            )

        return video, bm_label, frame_label, video_label, video_name, num_frames, fps
