import torch
import torch.nn.functional as F
from torchvision import transforms


class VideoTransform:
    def __init__(
        self,
        shortest_edge=224,
        crop_size=224,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    ):
        self.shortest_edge = shortest_edge
        self.crop_size = crop_size

        self.mean = torch.tensor(image_mean).view(1, 3, 1, 1)
        self.std = torch.tensor(image_std).view(1, 3, 1, 1)

        self.rescale_factor = 1.0 / 255.0

    def __call__(self, video):
        # channels_last -> channels_first
        # [T, H, W, C] -> [T, C, H, W]
        video = video.permute(0, 3, 1, 2).float()

        # rescale
        video = video * self.rescale_factor

        # resize shortest edge
        _, _, h, w = video.shape
        if h < w:
            new_h = self.shortest_edge
            new_w = int(round(w * self.shortest_edge / h))
        else:
            new_w = self.shortest_edge
            new_h = int(round(h * self.shortest_edge / w))

        video = F.interpolate(
            video,
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        )

        # center crop
        top = (new_h - self.crop_size) // 2
        left = (new_w - self.crop_size) // 2
        video = video[:, :, top : top + self.crop_size, left : left + self.crop_size]

        # normalize
        video = (video - self.mean) / self.std

        return video


class VLMVideoTransform(VideoTransform):
    def __init__(
        self,
        shortest_edge=98,
        crop_size=98,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=1,
    ):
        super().__init__(shortest_edge, crop_size, image_mean, image_std)

        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size

    def __call__(self, video):
        video = super().__call__(video)
        T, C, H, W = video.shape

        assert H % self.patch_size == 0 and W % self.patch_size == 0

        grid_h = H // self.patch_size
        grid_w = W // self.patch_size

        assert T % self.temporal_patch_size == 0
        assert grid_h % self.spatial_merge_size == 0
        assert grid_w % self.spatial_merge_size == 0

        x = video.reshape(
            T,  # T
            C,  # C
            grid_h, self.patch_size,  # H
            grid_w, self.patch_size,  # W
        )

        x = x.permute(0, 2, 4, 1, 3, 5)

        pixel_values = x.reshape(
            T * grid_h * grid_w, self.patch_size * self.patch_size * C
        )

        return pixel_values


def get_mean_std(model_name):
    if model_name == "CLIP":
        clip_mean = [0.48145466, 0.4578275, 0.40821073]
        clip_std = [0.26862954, 0.26130258, 0.27577711]
        return clip_mean, clip_std
    else:
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        return imagenet_mean, imagenet_std


def build_transforms(model_name):
    mean, std = get_mean_std(model_name)
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return train_transform, test_transform
