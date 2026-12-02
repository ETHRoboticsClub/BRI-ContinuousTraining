"""The stages of scripts/build_dataset.py (and of scripts/pull_data.py: which datasets):

    interim     data/raw/<dataset>           -> <interim>/<dataset>/<subject>/<session>    real EMG at fs, joints in rad
    processed   <interim>/<dataset>          -> <processed>/<dataset>/<subject>/<session>  virtual.npy, labels.npy (0-1)
                each band placed (ring height, rotation, mirror) by <calibration>/placements.parquet
                (scripts/calibration_baseline.py, run on the interim sessions in between); the joints labelled by
                processor kin_scale, anatomical: each dataset's glove correction, <calibration>/kinematics.json
                (scripts/kinematic_baseline.py, also in between)
    index       <processed>/*/sessions.parquet -> <processed>/pretrain.parquet, regression.parquet

Both datasets share the processed sessions; each index lists its sessions and p, how often to draw each one:
  pretrain    every session of the `pretrain` datasets, train subjects only; p by seconds of active EMG
  regression  the sessions with kinematics of the `regression` datasets, train and test (`split`); p by duration
p: recording setup and dataset by (seconds)^alpha, subjects of a dataset alike (src/process/sampling.py), 0 for test.
"""

import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.gestures import families, to_shared, vocabulary
from src.process.sampling import probabilities, session_seconds
from src.process.save import is_saved, make_meta, save_arrays, save_session, session_folder

GB_PER_WORKER = 2.0  # peak RAM of one session (largest: NinaPro DB8 A1, a ~1 GB file)
WITH_KINEMATICS = ["measured", "mirrored"]
INDEX_COLUMNS = ["key", "dataset", "device_group", "subject", "session", "split", "label_source", "duration_s",
                 "active_s"]


def datasets_to_build(data: dict) -> list[str]:
    """params data: `build`, or every dataset of `pretrain` and `regression` when it is null."""
    return data.get("build") or sorted(set(data["pretrain"]) | set(data["regression"]))


def subject_splits(dataset, split: dict) -> dict[str, str]:
    """Subject -> train / test: the dataset's own split (test_percent of each condition, or the official one). The
    subjects of split `test_subjects` ("<dataset>/<subject>") replace the draw of their condition: they are its test
    subjects, the others of that condition train (e.g. one amputee held out, the other one trains)."""
    splits = dataset.splits(split["test_percent"], split["seed"])
    chosen = [k.split("/", 1)[1] for k in split.get("test_subjects") or [] if k.split("/", 1)[0] == dataset.name]
    for condition in {dataset.condition(s) for s in chosen if s in splits}:
        for subject in splits:
            if dataset.condition(subject) == condition:
                splits[subject] = "test" if subject in chosen else "train"
    return splits


def run(function, jobs: list[tuple], workers: int):
    """function(*job) for every job, `workers` processes at a time; yields the results as they finish."""
    if workers == 1:
        yield from (function(*job) for job in jobs)  # no subprocesses: easier to debug
        return
    with Pool(workers) as pool:
        yield from pool.imap_unordered(call, [(function, job) for job in jobs])


def call(task: tuple):
    function, job = task
    return function(*job)


def auto_workers() -> int:
    """From the CPUs and the free RAM (GB_PER_WORKER each)."""
    try:
        meminfo = Path("/proc/meminfo").read_text().splitlines()
        free_gb = next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable")) / 2**20
    except (OSError, StopIteration):
        free_gb = 8.0
    return max(1, min((os.cpu_count() or 1) - 1, int(free_gb // GB_PER_WORKER)))


# --- interim: raw -> real EMG at fs, joints in rad -----------------------------------------------------------------
# A job returns (status, folder, detail): status built, skipped (already built with these settings) or failed.


def interim_jobs(dataset, processor, subjects, raw_dir: Path, interim_dir: Path, overwrite: bool):
    """The build_session jobs of the downloaded subjects, and the subjects not downloaded."""
    ready = [s for s in subjects if dataset.is_downloaded(s, raw_dir)]
    sessions = [(s, name) for s in ready for name in dataset.sessions(s)]
    jobs = [(dataset, s, name, processor, raw_dir, interim_dir, overwrite) for s, name in sessions]
    return jobs, [s for s in subjects if s not in ready]


def build_session(dataset, subject, name, processor, raw_dir: Path, interim_dir: Path, overwrite: bool) -> tuple:
    folder = session_folder(interim_dir, dataset.name, subject, name)
    if not overwrite and is_saved(folder, processor.settings()):
        return "skipped", folder, ""
    try:
        start = time.time()
        session = processor.process(dataset.load_session(subject, name, raw_dir), dataset)
        save_session(folder, session, make_meta(dataset, session, processor))
        return "built", folder, f"{time.time() - start:.0f} s"
    except Exception as error:
        return "failed", folder, repr(error)


# --- processed: interim -> virtual band, joints 0-1 ----------------------------------------------------------------


def config_meta(cues: dict, device_group: str) -> dict:
    """meta.json fields from the current configs: editing the gesture vocabulary or a mapping only redoes this stage."""
    return {
        "stimulus_names": {str(cue): label for cue, (label, _) in cues.items()},
        "cue_gestures": {str(cue): gesture for cue, (_, gesture) in cues.items()},
        "gesture_names": list(vocabulary()),
        "gesture_families": list(families()),
        "device_group": device_group,
    }


def is_prepared(folder: Path, source: Path, processor, from_config: dict) -> bool:
    """Built with the same settings and configs, after its interim session."""
    meta_file = folder / "meta.json"
    if not meta_file.exists() or (source / "meta.json").stat().st_mtime > meta_file.stat().st_mtime:
        return False
    meta = json.loads(meta_file.read_text())
    return all(meta.get(k) == v for k, v in from_config.items()) and is_saved(folder, processor.prepare_settings())


def processed_jobs(dataset, processor, subjects, interim_dir: Path, out_dir: Path, placements: dict,
                   kin_corrections: dict | None, overwrite: bool) -> list[tuple]:
    """The prepare_session jobs of every interim session of the subjects, each with its placement and its dataset's
    glove correction (kin_corrections: scripts/kinematic_baseline.py; None: none)."""
    sources = [m.parent for s in subjects for m in sorted((interim_dir / dataset.name / s).glob("*/meta.json"))]
    cues, group = dataset.config.cues, dataset.config.device_group
    correction = (kin_corrections or {}).get(dataset.name)
    jobs = []
    for src in sources:
        key = src.relative_to(interim_dir).as_posix()
        jobs.append((processor, src, out_dir / key, cues, group, placements.get(key), correction, overwrite))
    return jobs


def prepare_session(processor, source: Path, folder: Path, cues: dict, device_group: str, placement: dict | None,
                    kin_correction: dict | None, overwrite: bool) -> tuple:
    if placement is None:
        return "failed", folder, "no placement: rerun scripts/calibration_baseline.py (new interim session)"
    from_config = config_meta(cues, device_group) | {"placement": placement, "kin_correction": kin_correction}
    if not overwrite and is_prepared(folder, source, processor, from_config):
        return "skipped", folder, ""
    try:
        start = time.time()
        meta = json.loads((source / "meta.json").read_text())
        arrays, meta = processor.prepare(np.load(source / "emg.npy"), np.load(source / "kin.npy"), meta, placement,
                                         kin_correction)
        stimulus = np.load(source / "stimulus.npy")
        gesture = to_shared(stimulus, cues)
        envelope = processor.normalizer.envelope(arrays["virtual"])
        seconds = session_seconds(envelope, gesture, np.asarray(meta["virtual_covered"], bool), meta["label_fs"])
        save_arrays(folder, arrays | {"stimulus": stimulus, "gesture": gesture}, meta | from_config | seconds)
        return "built", folder, f"{time.time() - start:.0f} s"
    except Exception as error:
        return "failed", folder, repr(error)


# --- index: the two datasets ---------------------------------------------------------------------------------------


def read_sessions(names: list[str], out_dir: Path) -> pd.DataFrame:
    tables = [pd.read_parquet(f) for name in names if (f := out_dir / name / "sessions.parquet").exists()]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=INDEX_COLUMNS)


def write_dataset(sessions: pd.DataFrame, seconds: str, alpha: float, path: Path) -> pd.DataFrame | None:
    """The sessions, their split and hours, and p: the probability of drawing each (train subjects only).
    Returns a summary per dataset (None when there is no session)."""
    if sessions.empty:
        return None
    sessions = sessions.reset_index(drop=True)
    table = sessions[[*INDEX_COLUMNS, *(["placement_score"] if "placement_score" in sessions else [])]].copy()
    table["p"] = probabilities(sessions.assign(_s=sessions[seconds].where(sessions["split"] != "test", 0)), "_s", alpha)
    table.to_parquet(path, index=False)
    test = table["split"] == "test"
    per_dataset = table.assign(hours=table["duration_s"] / 3600, test_subject=table["subject"].where(test))
    return per_dataset.groupby("dataset").agg(
        subjects=("subject", "nunique"), test_subjects=("test_subject", "nunique"), sessions=("key", "count"),
        hours=("hours", "sum"), share=("p", "sum"),
    )


def with_placement_scores(sessions: pd.DataFrame, calibration: Path | None) -> pd.DataFrame:
    """placement_score: each session's score at its placement (<calibration>/placements.parquet placed_score), what a
    training run can require (min_placement_score); NaN when unknown (not matched, or an older calibration)."""
    path = calibration / "placements.parquet" if calibration is not None else None
    placed = pd.read_parquet(path) if path is not None and path.exists() else pd.DataFrame()
    scores = placed.set_index("key")["placed_score"] if "placed_score" in placed else pd.Series(dtype=float)
    return sessions.assign(placement_score=sessions["key"].map(scores).astype(float))


def build_index(names: dict, alpha: float, out_dir: Path, calibration: Path | None = None
                ) -> dict[str, pd.DataFrame | None]:
    """names: {"pretrain": [datasets], "regression": [datasets]} -> out_dir/<name>.parquet; their summaries."""
    pretrain = with_placement_scores(read_sessions(names["pretrain"], out_dir), calibration)
    pretrain = pretrain[pretrain["split"] != "test"]  # the test subjects stay unseen, also without labels
    regression = with_placement_scores(read_sessions(names["regression"], out_dir), calibration)
    regression = regression[regression["label_source"].isin(WITH_KINEMATICS)]
    return {
        "pretrain": write_dataset(pretrain, "active_s", alpha, out_dir / "pretrain.parquet"),
        "regression": write_dataset(regression, "duration_s", alpha, out_dir / "regression.parquet"),
    }
