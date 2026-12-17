import torch
import torch.nn as nn

from .modules import GatedConv


class BoundaryModule(nn.Module):
    """Predict the dense start-duration proposal map for TraceLoc."""

    def __init__(self, in_channels, temporal_size, max_duration):
        super().__init__()
        hidden = 256

        self.temporal_size = temporal_size
        self.max_duration = max_duration

        self.input_proj = nn.Conv1d(in_channels, hidden, kernel_size=1)

        self.encoder = nn.Sequential(
            GatedConv(hidden, kernel_size=7, num_levels=4, hidden_dim=hidden),
            nn.LayerNorm(hidden),
            GatedConv(hidden, kernel_size=7, num_levels=4, hidden_dim=hidden),
            nn.LayerNorm(hidden),
        )

        self.bm_conv = nn.Conv1d(hidden, max_duration, kernel_size=1)

    def forward(self, x):
        x = self.input_proj(x)  # [4, 256, 32]

        x = x.permute(0, 2, 1)  # [4, 32, 256]
        x = self.encoder[0](x)
        x = self.encoder[1](x)
        x = self.encoder[2](x)
        x = self.encoder[3](x)
        x = x.permute(0, 2, 1)

        bm_map = self.bm_conv(x).sigmoid()

        mask = self._get_mask(self.temporal_size, self.max_duration, x.device)
        bm_map = bm_map * mask

        return bm_map

    @staticmethod
    def _get_mask(temporal_size, max_duration, device):
        d = torch.arange(max_duration, device=device).unsqueeze(1)
        t = torch.arange(temporal_size, device=device).unsqueeze(0)
        valid = (t + d) < temporal_size
        return valid.float().unsqueeze(0)
