"""What scripts/train.py prints, with rich: the setup, a progress bar and one row per epoch, the test results."""

import numpy as np
import torch
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from src.training.trainer import mean

console = Console()


def n_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def setup(subject: str, data: dict, model, kwargs: dict, train: dict) -> None:
    """One panel: the data, the model (parameters per part) and the training settings."""
    head = torch.nn.ModuleList([model.norm, model.head])
    parts = [("spatial", model.spatial), *((f"block {i}", b) for i, b in enumerate(model.blocks)), ("norm + head", head)]
    shape = ", ".join(f"{k} {kwargs[k]}" for k in ("d_model", "d_state", "n_blocks", "kernel_size"))
    augmentation = ", ".join(f"{k} {v}" for k, v in (train.get("augmentation") or {}).items()) or "none"
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    for key, value in data.items():
        grid.add_row(key, str(value))
    grid.add_row("model", f"[bold]{n_params(model):,}[/] parameters ({shape})")
    grid.add_row("", " · ".join(f"{name} {n_params(m):,}" for name, m in parts))
    grid.add_row("training", f"{train['epochs']} epochs x {train['windows']} windows of {train['window_s']} s, "
                 f"batch {train['batch']}")
    grid.add_row("", f"lr {train['lr']} (dynamics {train['lr_dynamics']}), weight decay {train['weight_decay']}")
    grid.add_row("augmentation", augmentation)
    console.print(Panel(grid, title=f"[bold]{subject}", border_style="blue", expand=False))


def epoch_progress() -> Progress:
    """A bar over the batches of an epoch, with the running loss; it disappears when the epoch ends."""
    return Progress(
        TextColumn("epoch {task.fields[epoch]:>3}"), BarColumn(), MofNCompleteColumn(),
        TextColumn("loss {task.fields[loss]:.4f}"), TimeRemainingColumn(), console=console, transient=True,
        disable=not console.is_terminal,  # no bar in a log file
    )


def short(name: str) -> str:
    return name.removeprefix("ninapro_")[:6]


def epoch_header(sets: list[str]) -> None:
    """sets: the validation sets (datasets), a finger r column each."""
    names = "".join(f"  {short(s):>6}" for s in sets) if len(sets) > 1 else ""
    console.print(f"[dim]{'epoch':>5}  {'train':>8}  {'val':>8}  {'val r':>6}  {'finger':>8}{names}  {'rank':>5}  "
                  f"{'lr':>8}  {'time':>5}")


def epoch_row(epoch: int, train_loss: float, val: dict, rank: float, lr: float, seconds: float, best: bool) -> None:
    """One line per epoch (val: trainer.validate): the losses, r over all joints, finger flexion r (all sets, then per
    set); the best finger r so far in green with a star (its checkpoint is saved)."""
    finger = f"[bold green]{val['finger_r']:6.3f} *[/]" if best else f"{val['finger_r']:6.3f}  "
    sets = "".join(f"  {r:6.3f}" for r in val["sets"].values()) if len(val["sets"]) > 1 else ""
    console.print(f"{epoch:5d}  {train_loss:8.4f}  {val['loss']:8.4f}  {val['r']:6.3f}  {finger}{sets}  {rank:5.1f}  "
                  f"{lr:8.1e}  {seconds:4.0f}s")


def deg(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:.1f}"  # – : an uncalibrated glove, no degrees


def pretrain_header() -> None:
    console.print(f"[dim]{'epoch':>5}  {'train':>8}  {'val':>8}  {'lr':>8}  {'time':>5}")


def pretrain_row(epoch: int, train_loss: float, val_loss: float, lr: float, seconds: float, best: bool) -> None:
    """One line per pretraining epoch; the lowest validation loss so far in green with a star (saved)."""
    val = f"[bold green]{val_loss:8.4f} *[/]" if best else f"{val_loss:8.4f}"
    console.print(f"{epoch:5d}  {train_loss:8.4f}  {val}  {lr:8.1e}  {seconds:4.0f}s")


def colour(r: float) -> str:
    return "green" if r >= 0.9 else "yellow" if r >= 0.75 else "red"


def test_results(rows: list[dict], is_finger, best_epoch: int, best_r: float) -> None:  # best_r: val finger r
    """Per joint r and RMSE (degrees), then the means over all joints and over the finger flexions."""
    table = Table("joint", "r", "RMSE (deg)", title="test, per joint", title_style="bold")
    for row in rows:
        table.add_row(row["joint"], f"[{colour(row['r'])}]{row['r']:.3f}", deg(row["rmse_deg"]))
    table.add_section()
    fingers = [row for row in rows if is_finger(row["joint"])]
    for name, group in (("all joints", rows), ("finger flexions", fingers)):
        r, rmse = mean([x["r"] for x in group]), mean([x["rmse_deg"] for x in group])
        table.add_row(f"[bold]{name} ({len(group)})", f"[bold {colour(r)}]{r:.3f}", f"[bold]{deg(rmse)}")
    console.print(table)
    console.print(f"best epoch {best_epoch} (val finger r {best_r:.3f})")


def subject_results(rows: list[dict]) -> None:
    """Cross-subject test: each test subject's finger flexion r and RMSE, then the means per dataset and condition."""
    table = Table("subject", "condition", "finger r", "RMSE (deg)", title="test, per subject (finger flexions)",
                  title_style="bold")
    for row in rows:
        r = row["finger_r"]
        table.add_row(row["subject"], row["condition"], f"[{colour(r)}]{r:.3f}", deg(row["finger_rmse_deg"]))
    for key in ("dataset", "condition"):
        table.add_section()
        for value in sorted({row[key] for row in rows}):
            group = [row for row in rows if row[key] == value]
            r, rmse = mean([x["finger_r"] for x in group]), mean([x["finger_rmse_deg"] for x in group])
            n = f"{len(group)} subjects"
            table.add_row(f"[bold]{value}", n, f"[bold {colour(r)}]{r:.3f}", f"[bold]{deg(rmse)}")
    console.print(table)
