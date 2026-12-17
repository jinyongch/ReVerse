import torch.nn as nn
from torch.nn import BCEWithLogitsLoss, MSELoss


class BMNLoss(nn.Module):
    """
    Combined loss for BM-Map based temporal detection.
    frame_loss: BCEWithLogitsLoss on per-frame foreground scores.
    bm_loss:    MSELoss on the boundary-matching confidence map.
    """

    def __init__(self):
        super().__init__()
        self.frame_criterion = BCEWithLogitsLoss()
        self.bm_criterion = MSELoss()

    def forward(self, outputs, targets):
        """
        Args:
            outputs: tuple (bm_map, frame_logits)
                bm_map:       [B, max_duration, T]
                frame_logits: [B, T]
            targets: tuple (bm_label, frame_label)
                bm_label:    [B, max_duration, T]
                frame_label: [B, T]
        Returns:
            total loss (scalar), loss_dict (for logging)
        """
        bm_map, frame_logits = outputs
        bm_label, frame_label = targets

        frame_loss = self.frame_criterion(frame_logits, frame_label)
        bm_loss = self.bm_criterion(bm_map, bm_label)
        total = frame_loss + bm_loss

        return total, {
            "loss_frame": frame_loss.item(),
            "loss_bm": bm_loss.item(),
        }
