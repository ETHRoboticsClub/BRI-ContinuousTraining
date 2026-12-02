import math

import layertrace as lt
import torch
from torch import nn

from .probing import frames_channels_first, ssm_metrics

KERNEL_CHUNK = 4096  # time steps per piece when building a long kernel (bounds memory on whole recordings)


def hippo_n(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues (size,) and eigenvectors (size, size) of HiPPO-N, the normal part of HiPPO-LegS (S5's init).

    HiPPO-N = -1/2 I + a skew-symmetric matrix, so its eigenvalues are -1/2 + i w, in conjugate pairs; sorted by w."""
    p = torch.sqrt(1 + 2 * torch.arange(size, dtype=torch.float64))
    legs = -(torch.tril(p[:, None] * p[None, :]) - torch.diag(torch.arange(size, dtype=torch.float64)))
    q = torch.sqrt(torch.arange(size, dtype=torch.float64) + 0.5)
    normal = legs + q[:, None] * q[None, :]  # diagonal -1/2, the rest skew-symmetric
    w, V = torch.linalg.eigh(-1j * normal.to(torch.complex128))  # -i S is Hermitian: real w, unitary V
    return -0.5 + 1j * w, V


class S5(nn.Module):
    """Simplified state-space layer (S5, Smith et al. 2023): one linear SSM shared by all features.

    One complex state x of `state_size / 2` modes for the whole layer, at every step k

        x[k] = A_bar * x[k - 1] + B_bar @ u[k]          y[k] = 2 * Re(C @ x[k]) + D * u[k]

    - A (Lambda) is diagonal; B (modes, channels) and C (channels, modes) are dense, so every mode is driven by every
      feature and every feature reads every mode.
    - Init: Lambda and the eigenvectors V of HiPPO-N, `blocks` copies on the diagonal (block size state_size / blocks);
      B = V^-1 B0, C = C0 V with B0, C0 random. Real parts -1/2 (as S4D-Lin), imaginary parts spread like HiPPO's.
    - dt: a learned step size per mode, between dt_min and dt_max at the start.
    - Zero-order hold: A_bar = exp(dt * Lambda), B_bar = (A_bar - 1) / Lambda * B.
    - Only one mode of each complex-conjugate pair is stored, hence the factor 2 and a real output.

    Training: x is a convolution of B_bar @ u with A_bar ** l, one kernel per mode (the modes are independent once
    B_bar has mixed the input), applied over the whole sequence at once with an FFT; then C reads the modes out. `step` runs the recurrence
    one sample at a time, as a streaming runner would; the two give the same output.
    """

    def __init__(
        self, channels: int, state_size: int = 128, blocks: int = 4, dt_min: float = 0.005, dt_max: float = 0.1
    ) -> None:
        super().__init__()
        if state_size % blocks or (state_size // blocks) % 2:
            raise ValueError(f"state_size ({state_size}) must split into {blocks} blocks of an even size")
        block = state_size // blocks
        Lambda, V = hippo_n(block)
        Lambda, V = Lambda[block // 2 :], V[:, block // 2 :]  # the modes with w > 0: one of each conjugate pair
        Lambda = Lambda.repeat(blocks)  # (modes,)
        V = torch.block_diag(*[V] * blocks)  # (state_size, modes)
        B0 = torch.randn(state_size, channels, dtype=torch.float64) / math.sqrt(channels)  # LeCun normal
        C0 = torch.randn(channels, state_size, dtype=torch.complex128) * math.sqrt(0.5)
        B = V.conj().T @ B0.to(torch.complex128)  # (modes, channels)
        C = C0 @ V  # (channels, modes)

        modes = state_size // 2
        log_dt = torch.rand(modes) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)  # (modes,)
        self.log_A_real = nn.Parameter(torch.log(-Lambda.real).float())  # A real = -exp(.) < 0: always stable
        self.A_imag = nn.Parameter(Lambda.imag.float())
        self.B = nn.Parameter(torch.view_as_real(B.to(torch.complex64)).contiguous())  # (modes, channels, 2)
        self.C = nn.Parameter(torch.view_as_real(C.to(torch.complex64)).contiguous())  # (channels, modes, 2)
        self.D = nn.Parameter(torch.randn(channels))

    def dynamics_parameters(self) -> list[nn.Parameter]:
        """dt, A and B: trained with a lower learning rate and no weight decay (as in the S5 paper; see
        src/training/trainer.py)."""
        return [self.log_dt, self.log_A_real, self.A_imag, self.B]

    def discretize(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """dt * Lambda (modes,), B_bar (modes, channels) and C (channels, modes), complex."""
        dt = torch.exp(self.log_dt)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        B_bar = ((torch.exp(dt * A) - 1) / A).unsqueeze(-1) * torch.view_as_complex(self.B)
        return dt * A, B_bar, torch.view_as_complex(self.C)

    def kernel(self, length: int) -> torch.Tensor:
        """A_bar ** l for every mode, (modes, length) complex."""
        dtA, _, _ = self.discretize()
        pieces = []
        for start in range(0, length, KERNEL_CHUNK):
            steps = torch.arange(start, min(start + KERNEL_CHUNK, length), device=dtA.device)
            pieces.append(torch.exp(dtA.unsqueeze(-1) * steps))
        return torch.cat(pieces, dim=-1)

    @lt.probe(*ssm_metrics(), name="ssm", reduce=frames_channels_first)
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u (B, channels, L) -> y (B, channels, L), causal. Always in fp32, also under autocast (complex FFT)."""
        with torch.autocast(u.device.type, enabled=False):
            u = u.float()
            length = u.shape[-1]
            n_fft = 2 * length  # zero padding: a linear (not circular) convolution
            _, B_bar, C = self.discretize()
            v = torch.einsum("nh,bhl->bnl", B_bar, u.to(B_bar.dtype))  # each mode's input, (B, modes, L)
            K = self.kernel(length)
            x = torch.fft.ifft(torch.fft.fft(v, n=n_fft) * torch.fft.fft(K, n=n_fft), n=n_fft)[..., :length]
            y = 2 * torch.einsum("hn,bnl->bhl", C, x).real
            return y + self.D.unsqueeze(-1) * u

    def initial_state(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, self.log_dt.shape[0], dtype=torch.cfloat, device=self.log_dt.device)

    def step(self, u: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One time step: u (B, channels), state (B, modes) -> y (B, channels), new state."""
        dtA, B_bar, C = self.discretize()
        state = torch.exp(dtA) * state + u.to(B_bar.dtype) @ B_bar.T
        y = 2 * (state @ C.T).real + self.D * u
        return y, state
