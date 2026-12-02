import argparse
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.data.datasets import DATASETS, first_percent
from src.process.build import (
    auto_workers,
    build_index,
    build_session,
    datasets_to_build,
    interim_jobs,
    prepare_session,
    processed_jobs,
    run,
    subject_splits,
)
from src.process.calibration import load_placements
from src.process.kinematics import load_corrections
from src.process.processor import Processor
from src.process.save import write_index

console = Console()


def run_stage(progress: Progress, row, stage: str, function, jobs: list[tuple], workers: int) -> int:
    """The jobs of one stage on the dataset's row (built / skipped / failed sessions); returns the failures."""
    counts = {"built": 0, "skipped": 0, "failed": 0}
    progress.reset(row, total=len(jobs), stage=stage, note="")
    for status, folder, detail in run(function, jobs, workers):
        counts[status] += 1
        if status == "failed":
            console.print(f"  [red]FAILED[/] {folder}: {detail}")
        elif not console.is_terminal:  # a log file: no bars, one line per session
            console.print(f"  {status:<7} {folder} {detail}")
        note = f"{counts['built']} built, {counts['skipped']} skipped"
        progress.update(row, advance=1, note=note + (f", [red]{counts['failed']} failed" if counts["failed"] else ""))
    return counts["failed"]


def build_interim(name: str, subjects: list[str], data: dict, processor, workers: int, overwrite: bool, progress,
                  row) -> int:
    """raw -> interim of one dataset, on its progress row; returns the failed sessions."""
    dataset, interim_dir = DATASETS[name](), Path(data["interim"].format(fs=processor.fs))
    jobs, missing = interim_jobs(dataset, processor, subjects, Path(data["raw"]) / name, interim_dir, overwrite)
    if missing:
        console.print(f"  [yellow]{name}[/]: {len(missing)} of {len(subjects)} subjects not downloaded, skipped")
    n_failed = run_stage(progress, row, "interim", build_session, jobs, workers)
    write_index(interim_dir / name)
    progress.update(row, stage="interim")
    return n_failed


def build_processed(name: str, subjects: list[str], data: dict, processor, placements: dict,
                    kin_corrections: dict | None, workers: int, overwrite: bool, progress, row) -> int:
    """interim -> processed of one dataset (each band at its placement, its joints by its glove correction); returns
    the failed sessions."""
    dataset = DATASETS[name]()
    interim_dir, out_dir = (Path(data[k].format(fs=processor.fs)) for k in ("interim", "processed"))
    jobs = processed_jobs(dataset, processor, subjects, interim_dir, out_dir, placements, kin_corrections, overwrite)
    n_failed = run_stage(progress, row, "processed", prepare_session, jobs, workers)
    write_index(out_dir / name, subject_splits(dataset, data["split"]))
    progress.update(row, stage="done")
    return n_failed


def summary(name: str, table, path: Path) -> None:
    """One index (pretrain / regression) as a table: per dataset subjects, sessions, hours and share of the draws."""
    if table is None:
        console.print(f"[bold]{name}[/]: no processed sessions")
        return
    out = Table("dataset", "subjects", "test subjects", "sessions", "hours", "share", title=f"{name} ({path})",
                title_justify="left", title_style="bold")
    for dataset, row in table.iterrows():
        counts = (str(int(row[c])) for c in ("subjects", "test_subjects", "sessions"))
        out.add_row(dataset, *counts, f"{row['hours']:.1f}", f"{row['share']:.2f}")
    out.add_section()
    out.add_row("[bold]total", str(table["subjects"].sum()), str(table["test_subjects"].sum()),
                str(table["sessions"].sum()), f"[bold]{table['hours'].sum():.1f}", "1.00")
    console.print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="data/raw -> interim -> processed -> pretrain / regression index "
                                     "(src/process/build.py). Settings: params.yaml data: and processor:. Resumable.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--percent", type=float, help="build the first N%% of each dataset's subjects; default: params")
    parser.add_argument("--overwrite", action="store_true", help="rebuild sessions that are already built")
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text())
    data = params["data"]
    processor = Processor(**params["processor"])
    percent = args.percent if args.percent is not None else data["percent"]
    workers = auto_workers() if data["workers"] == "auto" else int(data["workers"])
    console.print(f"[bold]build[/] at {processor.fs} Hz, {percent:g} % of the subjects, {workers} workers")

    progress = Progress(
        TextColumn("{task.description:<12}"), TextColumn("{task.fields[stage]:<9}"), BarColumn(),
        MofNCompleteColumn(), TextColumn("{task.fields[note]}"), TimeElapsedColumn(), console=console,
        disable=not console.is_terminal,
    )
    with progress:
        built, n_failed = {}, 0  # name -> (progress row, subjects)
        for name in datasets_to_build(data):
            dataset, row = DATASETS[name](), progress.add_task(name, total=None, stage="", note="")
            if dataset.config.effective_fs < processor.fs:
                rate = dataset.config.effective_fs
                progress.update(row, total=0, stage="skipped", note=f"its rate {rate:.0f} Hz < fs")
                continue
            built[name] = row, first_percent(dataset.subjects(), percent)
            n_failed += build_interim(name, built[name][1], data, processor, workers, args.overwrite, progress, row)
        calibration = Path(data["calibration"].format(fs=processor.fs))
        placements = load_placements(calibration)
        if placements is None:
            console.print(f"[yellow]no {calibration}/placements.parquet[/]: run scripts/calibration_baseline.py on the "
                          "interim sessions, then this again (it resumes)")
            sys.exit(1)
        kin_corrections = None
        if processor.kin_scale == "anatomical":
            kin_corrections = load_corrections(calibration)
            if kin_corrections is None:
                console.print(f"[yellow]no {calibration}/kinematics.json[/] (processor kin_scale: anatomical): run "
                              "scripts/kinematic_baseline.py on the interim sessions, then this again (it resumes)")
                sys.exit(1)
        for name, (row, subjects) in built.items():
            n_failed += build_processed(name, subjects, data, processor, placements, kin_corrections, workers,
                                        args.overwrite, progress, row)

    out_dir = Path(data["processed"].format(fs=processor.fs))
    for name, table in build_index(data, data["sampling_alpha"], out_dir, calibration).items():  # every built dataset
        summary(name, table, out_dir / f"{name}.parquet")
    if n_failed:
        console.print(f"[red]{n_failed} sessions failed[/] (listed above)")
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
