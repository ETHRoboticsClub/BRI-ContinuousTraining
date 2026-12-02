"""Loss, metrics, optimizer, the training loop and checkpoints."""

import math
from pathlib import Path

import numpy as np
import torch

from src.data.joints import CANONICAL_JOINTS, FINGER_FLEXIONS
from src.network.model import Model

# --- device --------------------------------------------------------------------------------------------------------


def get_device(name: str = "auto") -> torch.device:
    """params.yaml device: "auto" (CUDA when there is a GPU, else CPU), or a torch device name ("cpu", "cuda:1")."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def autocast(device: torch.device, amp: bool):
    """bf16 mixed precision on CUDA when amp (the S5 kernel and FFT stay in fp32, src/network/s5.py)."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda")


# --- loss and metrics --------------------------------------------------------------------------------------------


def masked_mse(prediction: torch.Tensor, labels: torch.Tensor, burn_in: int) -> torch.Tensor:
    """MSE over labelled frames only (NaN = unmeasured joint or no label), skipping the first burn_in frames of
    each window: the S5 starts from an empty state there."""
    mask = torch.isfinite(labels)
    mask[:, :burn_in] = False
    error = (prediction.float() - torch.nan_to_num(labels)) ** 2
    return (error * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model: Model, segments: list, burn_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each segment run whole (as it would stream), its first burn_in frames dropped, all concatenated:
    prediction, labels and joint span (rad per unit), each (N, 22)."""
    was_training = model.training
    model.eval()
    device = device_of(model)
    predictions, labels, spans = [], [], []
    for s in segments:
        x = torch.from_numpy(s["emg"].T.copy()).unsqueeze(0).to(device)
        predictions.append(model(x)[0, burn_in:].cpu().numpy())
        labels.append(s["labels"][burn_in:])
        spans.append(np.broadcast_to(s.get("span", np.full(labels[-1].shape[1], np.nan)), labels[-1].shape))
    model.train(was_training)
    return np.concatenate(predictions), np.concatenate(labels), np.concatenate(spans)


def joint_scores(prediction: np.ndarray, labels: np.ndarray, span: np.ndarray) -> list[dict]:
    """Per measured joint: Pearson r, RMSE (fraction of the joint's open-closed range) and RMSE in degrees."""
    rows = []
    for j, name in enumerate(CANONICAL_JOINTS):
        ok = np.isfinite(labels[:, j])
        if ok.sum() < 3 or labels[ok, j].std() == 0:
            continue
        error = prediction[ok, j] - labels[ok, j]
        degrees = error * span[ok, j]  # NaN for uncalibrated gloves: degrees only over the calibrated frames
        calibrated = np.isfinite(degrees)
        rows.append({
            "joint": name,
            "r": float(np.corrcoef(prediction[ok, j], labels[ok, j])[0, 1]),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "rmse_deg": float(np.degrees(np.sqrt(np.mean(degrees[calibrated] ** 2)))) if calibrated.any() else np.nan,
        })
    return rows


def validate(model: Model, sets: dict[str, list], burn_in: int) -> dict:
    """Validation over named sets (pooled: one per dataset; within-subject: one). Each set: segments, each run whole
    (as it streams: slow for hours of data), or batches of windows (x, y) (fast: to pick the best epoch).
    {"loss": MSE over every labelled frame, "r": Pearson r averaged over the measured joints, "finger_r": over the
    finger flexions, "sets": {name: its finger_r}}; loss and r over all sets together."""
    predictions, labels, by_set = [], [], {}
    for name, data in sets.items():
        if data and isinstance(data[0], dict):
            p, y, _ = predict(model, data, burn_in)
        else:
            p, y = predict_windows(model, data, burn_in)
        predictions.append(p)
        labels.append(y)
        by_set[name] = finger_r(joint_scores(p, y, np.full_like(y, np.nan)))
    prediction, label = np.concatenate(predictions), np.concatenate(labels)
    ok = np.isfinite(label)
    rows = joint_scores(prediction, label, np.full_like(label, np.nan))
    return {"loss": float(np.mean((prediction[ok] - label[ok]) ** 2)), "r": mean([row["r"] for row in rows]),
            "finger_r": finger_r(rows), "sets": by_set}


def finger_r(rows: list[dict]) -> float:
    """joint_scores rows -> Pearson r averaged over the finger flexions."""
    return mean([row["r"] for row in rows if is_finger_flexion(row["joint"])])


@torch.no_grad()
def predict_windows(model: Model, batches: list, burn_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Batches of windows (x, y) -> prediction and labels (N, 22) of every frame after each window's burn_in."""
    was_training = model.training
    model.eval()
    device = device_of(model)
    predictions = [model(x.to(device))[:, burn_in:].reshape(-1, y.shape[-1]).cpu().numpy() for x, y in batches]
    labels = [y[:, burn_in:].reshape(-1, y.shape[-1]).numpy() for _, y in batches]
    model.train(was_training)
    return np.concatenate(predictions), np.concatenate(labels)


def is_finger_flexion(joint: str) -> bool:
    return joint in FINGER_FLEXIONS


def mean(values: list[float]) -> float:
    """Mean over the finite values; NaN when there is none."""
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def predict_by_subject(model: Model, segments: list, burn_in: int) -> dict[str, tuple]:
    """Subject -> (its group, prediction, labels, span): predict() on each subject's segments, one pass over all."""
    out = {}
    for subject in sorted({s["group"]["subject"] for s in segments}):
        mine = [s for s in segments if s["group"]["subject"] == subject]
        out[subject] = (mine[0]["group"], *predict(model, mine, burn_in))
    return out


def subject_scores(by_subject: dict[str, tuple]) -> list[dict]:
    """Per subject (predict_by_subject): dataset, condition, mean r over the measured joints, and over the finger
    flexions r and RMSE in degrees. Cross-subject results are the mean over subjects of these."""
    rows = []
    for group, *arrays in by_subject.values():
        joints = joint_scores(*arrays)
        fingers = [j for j in joints if is_finger_flexion(j["joint"])]
        rows.append({
            **group,
            "r": mean([j["r"] for j in joints]),
            "finger_r": mean([j["r"] for j in fingers]),
            "finger_rmse_deg": mean([j["rmse_deg"] for j in fingers]),
        })
    return rows


# --- optimization ------------------------------------------------------------------------------------------------


SCHEDULES = ("onecycle", "wsd")


def lr_factor(step: int, total: int, warmup: float, decay: float, final: float) -> float:
    """Warmup-stable-decay: the learning rate (a fraction of its peak) at `step` of `total`. Linear from 1/25 of the
    peak (as OneCycle starts) up to the peak over the first `warmup` of the steps, held there, then a cosine down to
    `final` of the peak over the last `decay` of them."""
    warm, cool = max(1, round(warmup * total)), max(1, round(decay * total))
    if step < warm:
        return 1 / 25 + (1 - 1 / 25) * step / warm
    start = total - cool
    if step < start:
        return 1.0
    progress = min(1.0, (step - start) / cool)
    return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2


def schedule_note(schedule: dict | None) -> str:
    """The run report's line on the learning-rate schedule."""
    s = dict(schedule or {"name": "onecycle"})
    if s.get("name", "onecycle") == "onecycle":
        return "onecycle (peak at 10 %, cosine to ~0)"
    return (f"wsd: warmup {s.get('warmup', 0.05):.0%}, peak held, cosine decay over the last {s.get('decay', 0.2):.0%} "
            f"to {s.get('final', 0.01):g} of the peak")


def make_optimizer(
    model: Model, lr: float, lr_dynamics: float, weight_decay: float, total_steps: int, lr_spatial: float | None = None,
    schedule: dict | None = None,
):
    """AdamW with a learning-rate schedule, three parameter groups:
    - the S5 dynamics (dt, A and B, as in its paper): a lower learning rate and no weight decay, they set the
      memory of the model;
    - the spatial front-end: lr_spatial (default lr);
    - everything else: lr.
    schedule (params schedule:): {name: onecycle} (default: up to the peak over the first 10 %, a cosine down to
    ~0 over the rest, so already 3/4 of the peak at 1/3 of the run) or {name: wsd, warmup, decay, final}
    (lr_factor: the peak held for most of the run, the decay at the end). Every group follows it from its own peak."""
    dynamics = [p for m in model.modules() if hasattr(m, "dynamics_parameters") for p in m.dynamics_parameters()]
    spatial = list(model.spatial.parameters())
    others = [p for p in model.parameters() if all(p is not q for q in dynamics + spatial)]
    lr_spatial = lr_spatial or lr
    optimizer = torch.optim.AdamW(
        [
            {"params": others, "weight_decay": weight_decay},
            {"params": spatial, "lr": lr_spatial, "weight_decay": weight_decay},
            {"params": dynamics, "lr": lr_dynamics, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    settings = dict(schedule or {"name": "onecycle"})
    name = settings.pop("name", "onecycle")
    if name == "onecycle":
        return optimizer, torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[lr, lr_spatial, lr_dynamics], total_steps=total_steps, pct_start=0.1
        )
    if name == "wsd":
        warmup, decay, final = settings.get("warmup", 0.05), settings.get("decay", 0.2), settings.get("final", 0.01)
        if not (0 <= warmup and 0 < decay and warmup + decay <= 1 and 0 <= final <= 1):
            raise ValueError(f"schedule wsd: warmup {warmup} + decay {decay} must fit in the run, final in [0, 1]")
        return optimizer, torch.optim.lr_scheduler.LambdaLR(  # scales each group's own peak
            optimizer, lambda step: lr_factor(step, total_steps, warmup, decay, final)
        )
    raise ValueError(f"schedule {name!r}: one of {SCHEDULES}")


def steps_per_epoch(n_windows: int, batch: int) -> int:
    return math.ceil(n_windows / batch)


def augment(x: torch.Tensor, gain: float = 0.0, rotation: float = 0.0, noise: float = 0.0) -> torch.Tensor:
    """What changes from one session to the next, drawn at random for every window of a batch, x (B, channels, T):
    - rotation: the band turned by up to +- `rotation` of the electrode spacing (placement), interpolating each
      channel with its neighbour around the ring;
    - gain: every channel scaled by a factor in [1 - gain, 1 + gain] (electrode contact, skin);
    - noise: Gaussian noise of this standard deviation (normalized units: 1 ~ strong contraction)."""
    b, c, _ = x.shape
    if rotation:
        shift = (torch.rand(b, 1, 1, device=x.device) * 2 - 1) * rotation  # in electrodes
        neighbour = torch.where(shift >= 0, x.roll(-1, dims=1), x.roll(1, dims=1))
        x = (1 - shift.abs()) * x + shift.abs() * neighbour
    if gain:
        x = x * (1 + (torch.rand(b, c, 1, device=x.device) * 2 - 1) * gain)
    if noise:
        x = x + noise * torch.randn_like(x)
    return x


def train_epoch(
    model: Model, batches, optimizer, schedule, burn_in: int, augmentation: dict | None = None, clip: float = 1.0,
    on_step=None, amp: bool = False,
) -> float:
    """One pass over `batches` (x, y), each x augmented (augment(**augmentation)); returns the mean training loss.
    on_step(loss): called after every step (progress display). amp: bf16 mixed precision (CUDA only)."""
    model.train()
    device = device_of(model)
    losses = []
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if augmentation:
            x = augment(x, **augmentation)
        with autocast(device, amp):
            prediction = model(x)
        loss = masked_mse(prediction, y, burn_in)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if on_step:
            on_step(losses[-1])
    return float(np.mean(losses))


def model_kwargs(model_params: dict, fs: int, r: int) -> dict:
    """params.yaml model: -> Model kwargs, in samples (the checkpoint is self-contained)."""
    kwargs = {**model_params, "r": r}
    kwargs["kernel_size"] = kwargs["kernel_size"] or (1 if fs < 1000 else round(0.01 * fs) + 1)  # ~10 ms of taps
    envelope_s = kwargs.pop("envelope_s")
    kwargs["envelope_window"] = round(envelope_s * fs) if envelope_s else None
    return kwargs


# --- checkpoints -------------------------------------------------------------------------------------------------


def save_checkpoint(path: Path, model: Model, kwargs: dict, **info) -> None:
    """{"model": state_dict, "kwargs": what Model was built with, **info (epoch, val_r, ...)}."""
    torch.save({"model": model.state_dict(), "kwargs": kwargs, **info}, path)


def load_pretrained(model: Model, path: Path, kwargs: dict) -> None:
    """The front-end and S5 blocks of a scripts/pretrain.py checkpoint into `model`; its joint head stays new. The
    model must be built alike (params.yaml model: and the same fs)."""
    checkpoint = torch.load(path, map_location="cpu")
    pretrained = {k: v for k, v in checkpoint["kwargs"].items() if k != "dropout"}
    different = {k: (v, kwargs.get(k)) for k, v in pretrained.items() if kwargs.get(k) != v}
    if different:
        raise ValueError(f"{path} was pretrained with another model (pretrained, now): {different}")
    weights = {k: v for k, v in checkpoint["model"].items() if not k.startswith("head.")}
    result = model.load_state_dict(weights, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("head.")]
    if missing or result.unexpected_keys:  # e.g. an S4D checkpoint: its blocks would be silently left untrained
        raise ValueError(f"{path} does not fit the model: missing {missing}, unexpected {result.unexpected_keys}")


def load_model(path: Path) -> tuple[Model, dict]:
    """The model saved by save_checkpoint, in eval mode, and the whole checkpoint."""
    checkpoint = torch.load(path, map_location="cpu")
    model = Model(**checkpoint["kwargs"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
