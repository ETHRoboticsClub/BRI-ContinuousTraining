import math

import layertrace as lt
import torch
import torch.nn.functional as F
from torch import nn

from .probing import frames_channels_first, spatial_metrics


class SpatialConv(nn.Module):
    """EMG (B, channels, T) at fs -> features (B, d_model, T // r) at label_fs: an envelope of the EMG.

        [causal Conv1d channels -> filters]  ->  |x|  ->  mean over the last `window` samples, every r samples
        ->  log1p  ->  [1x1 projection filters -> d_model]

    learned=True: the conv learns `filters` spatial (x short temporal) filters before rectifying (default d_model).
    learned=False: no conv, the envelope of each input channel (filters = channels), then the projection.
    window: samples averaged for each output frame (default r: only that frame's own samples). A longer window slides:
    a frame still comes out every r samples (10 ms), it also averages the window - r samples before (smoother, with
    a lag of about window / 2).
    The projection is only there when filters != d_model.
    """

    def __init__(
        self,
        channels: int = 8,
        d_model: int = 64,
        kernel_size: int = 5,
        r: int = 2,
        learned: bool = True,
        filters: int | None = None,
        window: int | None = None,
    ):
        super().__init__()
        filters = (filters or d_model) if learned else channels
        self.kernel_size = kernel_size if learned else 1
        self.r = r
        self.window = window or r
        if self.window < r:
            raise ValueError(f"window ({self.window}) must be at least r ({r})")
        self.conv = nn.Conv1d(channels, filters, kernel_size) if learned else None
        self.pool = nn.AvgPool1d(self.window, stride=r)
        self.project = nn.Conv1d(filters, d_model, 1) if filters != d_model else None

    @property
    def history(self) -> int:
        """EMG samples one output frame depends on, rounded up to whole frames: the input buffer when streaming."""
        return math.ceil((self.kernel_size - 1 + self.window) / self.r) * self.r

    @lt.probe(*spatial_metrics(), name="spatial", reduce=frames_channels_first)
    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        # causal: zeros before the first sample, enough for the conv taps and the first envelope window. Padding the
        # input (not each stage) makes the start identical to streaming a buffer that begins with silence.
        x = F.pad(emg, (self.kernel_size - 1 + self.window - self.r, 0))
        if self.conv is not None:
            x = self.conv(x)
        x = self.pool(x.abs())  # (B, filters, T // r)
        x = torch.log1p(x)  # compresses the large dynamic range of EMG power
        return self.project(x) if self.project is not None else x
