import argparse
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.data.datasets import DATASETS
from src.process.build import auto_workers, datasets_to_build, run, subject_splits
from src.process.calibration import Calibration, session_statistics

console = Console()


def read(data: dict, fs: int, config: dict, workers: int) -> tuple[list[dict], set[str]]:
    """The calibration of every interim session of the datasets (a progress row each), and the train session keys."""
    interim, sessions, train = Path(data["interim"].format(fs=fs)), [], set()
    progress = Progress(TextColumn("{task.description:<12}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                        console=console, disable=not console.is_terminal)
    with progress:
        for name in datasets_to_build(data):
            dataset = DATASETS[name]()
            folders = sorted(m.parent for m in (interim / name).glob("*/*/meta.json"))
            splits = subject_splits(dataset, data["split"])
            train |= {f"{name}/{f.parent.name}/{f.name}" for f in folders if splits.get(f.parent.name) == "train"}
            row = progress.add_task(name, total=len(folders))
            for statistics in run(session_statistics, [(f, dataset.config.cues, config) for f in folders], workers):
                sessions.append(statistics)
                progress.update(row, advance=1)
    return sessions, train


def show(calibration: Calibration, templates: np.ndarray, table, groups) -> None:
    out = Table("dataset (hand)", "ring z", "rotation", "mirror", "mean score", "confident agree", "sessions",
                "calibrated", "own rotation", "in baseline", "trimmed", title="placements (in baseline: train "
                "sessions the templates are built from; trimmed: left out as inconsistent, trim_z)",
                title_justify="left", title_style="bold")
    for name, g in groups.iterrows():
        rows = table[table["group"] == name]
        colour = "red" if g["source"] == "none" else "yellow" if g["mean_score"] < 0.5 else "green"
        out.add_row(name, f"{g['z']:.3f}", f"[{colour}]{g['rotation_deg']:.0f}°" if g["source"] != "none" else
                    "[red]none", "yes" if g["mirror"] else "no", f"{g['mean_score']:.2f}", g["agree"],
                    str(g["sessions"]), str(g["calibrated"]), str(int((rows["source"] == "session").sum())),
                    str(g["in_baseline"]), f"[yellow]{g['trimmed']}" if g["trimmed"] else "0")
    console.print(out)
    out = Table("movement", *(f"{a:.0f}°" for a in calibration.array.angles), title="baseline (log power - rest)",
                title_justify="left", title_style="bold")
    for action, pattern in zip(calibration.actions, templates, strict=True):
        out.add_row(action, *("–" if not np.isfinite(v) else f"[{'green' if v > 0 else 'red'}]{v:+.1f}"
                              for v in pattern))
    console.print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interim sessions -> the calibration baseline (train subjects) and "
                                     "every session's placement, which scripts/build_dataset.py builds the virtual "
                                     "band with (src/process/calibration.py; config/calibration.yaml).")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text())
    data, fs = params["data"], params["processor"]["fs"]
    workers = auto_workers() if data["workers"] == "auto" else int(data["workers"])
    calibration = Calibration()
    sessions, train = read(data, fs, calibration.config, workers)
    with console.status("aligning the train sessions, placing every session"):
        templates, table, groups = calibration.fit(sessions, train)
    out = Path(data["calibration"].format(fs=fs))
    calibration.save(out, templates, table, groups)
    show(calibration, templates, table, groups)
    console.print(f"saved -> {out}: baseline.npy {templates.shape}, placements.parquet ({len(table)} sessions); "
                  "now scripts/build_dataset.py")


if __name__ == "__main__":
    main()
