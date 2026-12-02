import layertrace as lt
import torch
import torch.nn.functional as F
from torch import nn

from .probing import block_metrics, output_metrics
from .s5 import S5
from .spatial import SpatialConv

JOINTS = 22


class S5Block(nn.Module):
    """Pre-norm residual block: x + Dropout(GLU(Linear(Dropout(GELU(S5(LayerNorm(x))))))).

    The S5 layer mixes over time, all the features through one shared state; the linear + GLU layer mixes the features
    at each step.
    """

    def __init__(
        self, d_model: int, d_state: int, s5_blocks: int, dropout: float, dt_min: float, dt_max: float
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S5(d_model, d_state, s5_blocks, dt_min, dt_max)
        self.mix = nn.Linear(d_model, 2 * d_model)  # GLU halves it back to d_model
        self.dropout = nn.Dropout(dropout)

    @lt.probe(*block_metrics(), name="block", reduce="tokens")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, L, d_model) -> (B, L, d_model)."""
        z = self.ssm(self.norm(x).transpose(1, 2)).transpose(1, 2)  # the SSM runs over the last (time) dimension
        z = self.dropout(F.gelu(z))
        z = F.glu(self.mix(z), dim=-1)
        return x + self.dropout(z)


class Model(nn.Module):
    """EMG (B, channels, r * L) at fs -> joints (B, L, 22) at label_fs, causal: frame k only uses EMG up to its end.

    spatial   SpatialConv: learned spatial filters, rectified, averaged into an envelope every r samples, log
    blocks    n_blocks S5Block: temporal dynamics (muscle activation integrated over ~0.1-10 s)
    head      LayerNorm + Linear -> 22 joints (0 ~ open, 1 ~ closed); everything before it: features()
    """

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 128,  # the S5 state shared by all features: d_state / 2 complex modes
        dropout: float = 0.1,
        dt_min: float = 0.005,
        dt_max: float = 0.1,
        channels: int = 8,
        kernel_size: int = 21,
        r: int = 20,  # EMG samples per label frame: fs // label_fs (meta.json)
        learned_spatial: bool = True,  # False: a fixed envelope per channel, then a learned projection
        spatial_filters: int | None = None,  # learned spatial filters (default d_model)
        envelope_window: int | None = None,  # EMG samples averaged per frame (default r)
        n_blocks: int = 1,  # S5 blocks stacked
        s5_blocks: int = 4,  # HiPPO-N blocks of the S5 init (d_state must split into them, of an even size)
    ) -> None:
        super().__init__()
        self.spatial = SpatialConv(
            channels, d_model, kernel_size, r, learned_spatial, spatial_filters, envelope_window
        )
        self.blocks = nn.Sequential(
            *(S5Block(d_model, d_state, s5_blocks, dropout, dt_min, dt_max) for _ in range(n_blocks))
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, JOINTS)

    def features(self, emg: torch.Tensor) -> torch.Tensor:
        """emg (B, channels, T) -> (B, T // r, d_model): everything but the joint head (what pretraining trains)."""
        x = self.spatial(emg).transpose(1, 2)  # (B, L, d_model)
        x = self.blocks(x)  # the S5 blocks, in order
        return self.norm(x)

    @lt.probe(*output_metrics(), name="output", reduce="tokens")
    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        """emg (B, channels, T) -> joints (B, T // r, 22)."""
        return self.head(self.features(emg))

