import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from src.data.datasets import DATASETS, first_percent
from src.data.download import AWS, download_file, is_downloaded, s3_folders, sync_s3
from src.process.build import datasets_to_build

RETRY_ROUNDS, RETRY_PAUSE_S = 3, 600  # files that failed are tried again at the end, after a pause
console = Console()


class Downloads:
    """One progress row per dataset: files done of all its files, and how many have failed (until a retry works)."""

    def __init__(self, progress: Progress):
        self.progress, self.rows, self.failed, self.lock = progress, {}, set(), Lock()

    def add(self, name: str, n_files: int, n_done: int, label: str) -> None:
        self.rows[name] = self.progress.add_task(label, total=n_files, completed=n_done, failed="")

    def run(self, jobs: list[tuple], workers: int) -> list[tuple]:
        """(dataset, file, folder) jobs, `workers` at a time; returns the ones that failed."""
        with ThreadPoolExecutor(workers) as pool:
            ok = list(pool.map(self.one, jobs))
        return [job for job, done in zip(jobs, ok, strict=True) if not done]

    def sync(self, jobs: list[tuple]) -> None:
        """(dataset, s3 folder, files, local folder) jobs, one after the other (each sync is parallel inside)."""
        for name, source, files, folder in jobs:
            if not sync_s3(source, files, folder):
                console.print(f"  [yellow]aws s3 sync failed[/] {source}: over http instead")
            self.progress.advance(self.rows[name], sum(is_downloaded(f, folder) for f in files))

    def one(self, job: tuple) -> bool:
        name, file, folder = job
        try:
            download_file(file, folder)
            self.progress.advance(self.rows[name])
            if not console.is_terminal:  # a log file: no bars, one line per file
                console.print(f"  done   {folder / file.name}")
            ok = True
        except Exception as error:
            console.print(f"  [red]FAILED[/] {name}/{file.name}: {error!r}")
            ok = False
        with self.lock:
            (self.failed.discard if ok else self.failed.add)((name, file.name))
            n = sum(dataset == name for dataset, _ in self.failed)
            self.progress.update(self.rows[name], failed=f"[red]{n} failed" if n else "")
        return ok


def interleave(groups: list[list]) -> list:
    """Round robin over the datasets: the downloads in flight come from different servers."""
    longest = max((len(g) for g in groups), default=0)
    return [g[i] for i in range(longest) for g in groups if i < len(g)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw files of params.yaml data: (resumable).")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    data = yaml.safe_load(args.params.read_text())["data"]
    progress = Progress(
        TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TextColumn("files"),
        TextColumn("{task.fields[failed]}"), TimeElapsedColumn(), console=console, disable=not console.is_terminal,
    )
    downloads = Downloads(progress)
    via = "PhysioNet through aws s3, the rest http" if AWS else "http (no aws cli)"
    console.print(f"[bold]pull[/] {data['percent']:g} % of the subjects: {via}")
    with progress, ThreadPoolExecutor(1) as background:
        groups, synced = [], []
        for name in datasets_to_build(data):
            dataset = DATASETS[name]()
            folder = Path(data["raw"]) / name
            subjects = first_percent(dataset.subjects(), data["percent"])
            files = list({f.name: f for s in subjects for f in dataset.files_to_download(s)}.values())  # shared once
            to_download = [f for f in files if not is_downloaded(f, folder)]
            label = f"{name:<12} {len(subjects):>3}/{len(dataset.subjects())} subjects"
            downloads.add(name, len(files), len(files) - len(to_download), label)
            on_s3 = s3_folders(to_download)
            synced += [(name, source, files, folder) for source, files in on_s3.items()]
            in_s3 = {f.name for files in on_s3.values() for f in files}
            groups.append([(name, f, folder) for f in to_download if f.name not in in_s3])
        syncing = background.submit(downloads.sync, synced)  # S3 alongside the HTTP downloads
        failed = downloads.run(interleave(groups), workers=4)
        syncing.result()
        left = [(name, f, folder) for name, _, files, folder in synced for f in files if not is_downloaded(f, folder)]
        failed += downloads.run(left, workers=4)  # what the sync did not get, over HTTP

        for attempt in range(1, RETRY_ROUNDS + 1):
            if not failed:
                break
            console.print(f"[yellow]retry {attempt}/{RETRY_ROUNDS}[/]: {len(failed)} files, in {RETRY_PAUSE_S} s")
            time.sleep(RETRY_PAUSE_S)
            failed = downloads.run(failed, workers=1)  # one at a time: gentler on a rate limit

    for _, file, folder in failed:
        console.print(f"  [red]MISSING[/] {folder / file.name}: run scripts/pull_data.py again later")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
