import argparse
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.data.datasets import DATASETS
from src.data.joints import JOINT_INDEX
from src.process import kinematics
from src.process.build import auto_workers, datasets_to_build, run, subject_splits

console = Console()
GROUPS = {  # joints summarized together in the table
    "finger MCP": [f"{f}_mcp_flex" for f in ("index", "middle", "ring", "pinky")],
    "finger PIP": [f"{f}_pip_flex" for f in ("index", "middle", "ring", "pinky")],
    "thumb": ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp_flex", "thumb_ip_flex"],
    "abduction": ["index_middle_abd", "middle_ring_abd", "ring_pinky_abd"],
    "wrist": ["wrist_flex", "wrist_dev"],
}


def read(data: dict, fs: int, config: dict, workers: int) -> tuple[list[dict], set[str]]:
    """The postures of every interim session with joints (a progress row per dataset), and the train session keys."""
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
            jobs = [(f, dataset.config.cues, config) for f in folders]
            for postures in run(kinematics.session_postures, jobs, workers):
                if postures is not None:
                    sessions.append(postures)
                progress.update(row, advance=1)
    return sessions, train


def show(corrections: dict, targets: dict, config: dict) -> None:
    out = Table("dataset", "shared gestures", *GROUPS, title="corrections: gain / offset (deg), mean over the group's "
                "kept joints (joints: gain+offset / offset only / none / dropped)", title_justify="left",
                title_style="bold")
    reference = set(config["reference"])
    for name, c in sorted(corrections.items()):
        cells = []
        for joints in GROUPS.values():
            index = [JOINT_INDEX[j] for j in joints]
            methods = [c["method"][i] for i in index]
            kept = [i for i in index if c["method"][i] != "drop"]
            counts = "/".join(str(methods.count(m)) for m in ("gain", "offset", "none", "drop"))
            if not kept:
                cells.append(f"[red]dropped[/] [dim]({counts})")
                continue
            gain = np.mean([c["gain"][i] for i in kept])
            offset = np.degrees(np.mean([c["offset"][i] for i in kept]))
            cells.append(f"×{gain:.2f} {offset:+.0f}° [dim]({counts})")
        label = f"[bold]{name}[/] (reference)" if name in reference else name
        out.add_row(label, str(len(c["gestures"])), *cells)
    console.print(out)
    out = Table("gesture", *GROUPS, title="templates: mean angle over the group (deg)", title_justify="left",
                title_style="bold")
    for gesture, t in sorted(targets.items()):
        means = [[t[JOINT_INDEX[j]] for j in js if np.isfinite(t[JOINT_INDEX[j]])] for js in GROUPS.values()]
        out.add_row(gesture, *(f"{np.degrees(np.mean(m)):.0f}" if m else "–" for m in means))
    console.print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interim sessions -> every dataset's glove correction (offset and "
                                     "gain per joint towards the reference datasets' postures), which "
                                     "scripts/build_dataset.py labels the joints with (processor kin_scale: "
                                     "anatomical; src/process/kinematics.py, config/kinematics.yaml).")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text())
    data, fs = params["data"], params["processor"]["fs"]
    workers = auto_workers() if data["workers"] == "auto" else int(data["workers"])
    config = kinematics.load_config()
    sessions, train = read(data, fs, config, workers)
    corrections, targets = kinematics.fit(sessions, train, config)
    out = Path(data["calibration"].format(fs=fs))
    kinematics.save(out, corrections, targets, config)
    show(corrections, targets, config)
    console.print(f"saved -> {out / kinematics.FILE}: {len(corrections)} datasets, {len(targets)} gesture templates; "
                  "now scripts/build_dataset.py")


if __name__ == "__main__":
    main()
