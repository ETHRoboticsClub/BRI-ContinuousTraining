import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.network.model import Model
from src.training.trainer import augment, autocast, device_of


class Pretrainer(nn.Module):
    """Self-supervised pretraining: from a corrupted EMG window (channels and time spans zeroed, gain and noise),
    predict the clean envelope of every channel now and a little ahead (horizons, in frames). The S5 memory learns how
    muscle activity evolves, the spatial filters how the channels relate (a zeroed electrode is rebuilt from its
    neighbours), the corruption what to ignore.

    The model's features() (spatial front-end and S5 blocks) and a head d_model -> channels x horizons, thrown away
    after pretraining."""

    def __init__(self, model: Model, channels: int, horizons: list[int]):
        super().__init__()
        self.model, self.horizons = model, horizons
        self.head = nn.Linear(model.head.in_features, channels * len(horizons))

    @property
    def spatial(self):  # make_optimizer gives the front-end its own learning rate
        return self.model.spatial

    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        """emg (B, channels, T) -> predicted envelopes (B, horizons, channels, T // r)."""
        out = self.head(self.model.features(emg))  # (B, L, channels * horizons)
        b, length, _ = out.shape
        return out.reshape(b, length, len(self.horizons), -1).permute(0, 2, 3, 1)


def envelope(emg: torch.Tensor, r: int, window: int) -> torch.Tensor:
    """(B, channels, T) -> (B, channels, T // r): log1p of the mean |EMG| over the last `window` samples, every r
    samples (causal, like the model's front-end)."""
    x = F.pad(emg.abs(), (window - r, 0))
    return torch.log1p(F.avg_pool1d(x, window, stride=r))


def corrupt(emg: torch.Tensor, r: int, channels: int, spans: int, span_frames: tuple[int, int], rng) -> torch.Tensor:
    """Per window: up to `channels` channels zeroed (at least one when > 0), and `spans` time spans of span_frames
    frames zeroed on every channel. The masks are drawn on the CPU and applied in one go on emg's device."""
    b, c, t = emg.shape
    keep_channel, keep_time = np.ones((b, c), np.float32), np.ones((b, t), np.float32)
    for i in range(b):
        if channels:
            keep_channel[i, rng.choice(c, rng.integers(1, channels + 1), replace=False)] = 0
        for _ in range(spans):
            length = rng.integers(span_frames[0], span_frames[1] + 1) * r
            start = rng.integers(0, max(1, t - length))
            keep_time[i, start : start + length] = 0
    keep_channel = torch.from_numpy(keep_channel).to(emg.device, non_blocking=True)
    keep_time = torch.from_numpy(keep_time).to(emg.device, non_blocking=True)
    return emg * keep_channel.unsqueeze(-1) * keep_time.unsqueeze(1)


def pretrain_loss(prediction: torch.Tensor, target: torch.Tensor, horizons: list[int], burn_in: int) -> torch.Tensor:
    """MSE of every horizon h: the prediction at frame k against the target at k + h, from burn_in on. Frames whose
    target is exactly 0 are left out: the padding in front of a recording shorter than the window, and virtual
    channels no electrode covers (nothing to learn there; real EMG is never exactly 0)."""
    total, count = prediction.new_zeros(()), prediction.new_zeros(())
    for i, h in enumerate(horizons):
        p = prediction[:, i, :, burn_in : prediction.shape[-1] - h].float()
        t = target[:, :, burn_in + h :]
        mask = t > 0
        total = total + (((p - t) ** 2) * mask).sum()
        count = count + mask.sum()
    return total / count.clamp(min=1)


def make_batch(emg: torch.Tensor, r: int, window: int, settings: dict, rng, train: bool):
    """(corrupted input, clean envelope target). settings: augmentation, corruption (channels, spans, span_frames).
    Rotation turns input and target alike (a turned band); gain and noise only the input. Validation: the same
    corruption, no augmentation."""
    augmentation = settings.get("augmentation") or {}
    if train and augmentation.get("rotation"):
        emg = augment(emg, rotation=augmentation["rotation"])
    target = envelope(emg, r, window)
    if train:
        emg = augment(emg, gain=augmentation.get("gain", 0), noise=augmentation.get("noise", 0))
    c = settings["corruption"]
    return corrupt(emg, r, c["channels"], c["spans"], c["span_frames"], rng), target


def pretrain_epoch(model: Pretrainer, batches, optimizer, schedule, r: int, window: int, burn_in: int, settings: dict,
                   rng, on_step=None, clip: float = 1.0, amp: bool = False) -> float:
    """amp: bf16 mixed precision (CUDA only)."""
    model.train()
    device = device_of(model)
    losses = []
    for emg, _ in batches:
        x, target = make_batch(emg.to(device, non_blocking=True), r, window, settings, rng, train=True)
        with autocast(device, amp):
            prediction = model(x)
        loss = pretrain_loss(prediction, target, model.horizons, burn_in)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if on_step:
            on_step(losses[-1])
    return float(np.mean(losses))


@torch.no_grad()
def pretrain_validate(model: Pretrainer, batches, r: int, window: int, burn_in: int, settings: dict, seed: int):
    """The loss on fixed windows with a fixed corruption (the same every epoch)."""
    model.eval()
    device = device_of(model)
    rng = np.random.default_rng(seed)
    losses = []
    for emg, _ in batches:
        x, target = make_batch(emg.to(device, non_blocking=True), r, window, settings, rng, train=False)
        losses.append(pretrain_loss(model(x), target, model.horizons, burn_in).item())
    return float(np.mean(losses))
