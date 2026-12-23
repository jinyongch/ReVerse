import clip
import torch.nn as nn


class CLIP(nn.Module):
    def __init__(self, num_classes=1, dropout=0.5, freeze=True):
        super().__init__()
        clip_model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
        self.backbone = clip_model
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.backbone.encode_image(x).float()
        logits = self.classifier(features)
        return logits
    