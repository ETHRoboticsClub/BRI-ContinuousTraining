import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.loading import drop_joints, group_of, joint_span


def recording(folder: Path, p: float, exclude: dict | None = None) -> tuple[list[dict], dict]:
    """The segments of one processed recording (meta segments: its continuous stretches), and its meta. exclude:
    drop_joints."""
    meta = json.loads((folder / "meta.json").read_text())
    emg = np.load(folder / "virtual.npy", mmap_mode="r")
    labels = drop_joints(np.load(folder / "labels.npy", mmap_mode="r"), meta, exclude)
    gesture = np.load(folder / "gesture.npy")
    classes = np.where(gesture >= 0, gesture, len(meta["gesture_names"]))  # no cue: the extra class "none"
    r, n = meta["fs"] // meta["label_fs"], len(labels)
    common = {"span": joint_span(meta), "group": group_of(meta)}
    segments = [
        common | {"emg": emg[a * r : b * r], "labels": labels[a:b], "classes": classes[a:b], "weight": p * (b - a) / n}
        for a, b in meta["segments"]
    ]
    return segments, meta


def validation_subjects(index: pd.DataFrame, percent: float, seed: int, eligible: set[str] | None = None) -> set[str]:
    """percent of each dataset's train subjects (rounded, at least one when it has two or more), drawn per dataset.
    eligible: only these subjects can be drawn (None: all)."""
    chosen = set()
    for dataset, rows in index[index["split"] == "train"].groupby("dataset"):
        subjects = sorted(s for s in rows["subject"].unique() if eligible is None or s in eligible)
        n = max(1, round(len(subjects) * percent / 100)) if len(subjects) > 1 and percent > 0 else 0
        rng = np.random.default_rng([seed, zlib.crc32(dataset.encode())])
        chosen |= {subjects[i] for i in rng.permutation(len(subjects))[:n]}
    return chosen


def placement_filter(index: pd.DataFrame, min_score: float | None) -> pd.DataFrame:
    """The index without the train sessions placed with a score below min_score (index placement_score: the session's
    match to the calibration baseline at its placement). Test sessions stay (the test is the same whatever the
    filter), and so do sessions without a score (nothing to match them by). None: every session."""
    if min_score is None:
        return index
    if "placement_score" not in index:
        raise ValueError("min_placement_score: the index has no placement_score; rebuild it (scripts/build_dataset.py, "
                         "after scripts/calibration_baseline.py)")
    low = (index["split"] != "test") & (index["placement_score"] < min_score)
    return index[~low]


def placement_note(min_score: float | None, dropped: dict | None) -> str:
    """The run report's line on the placement filter."""
    if min_score is None:
        return "every session (no min_placement_score)"
    total = sum((dropped or {}).values())
    per = ", ".join(f"{d} {n}" for d, n in sorted((dropped or {}).items()))
    return f"score >= {min_score}: {total} train sessions dropped" + (f" ({per})" if per else "")


def pooled_split(processed: Path, val_percent: float, seed: int, dataset: str = "regression",
                 exclude: dict | None = None, val_intact: bool = False, min_placement_score: float | None = None):
    """Train, validation and test segments of <dataset>.parquet (regression or pretrain: no test subjects in it), and
    info (fs, label_fs, classes, dropped: train sessions under min_placement_score). exclude: drop_joints.
    val_intact: validation subjects drawn from the intact ones only (an amputee would be all of a dataset's
    validation: NinaPro DB8 holds one subject out); amputees train. min_placement_score: placement_filter (the
    validation subjects are drawn before it: the same with and without)."""
    path = processed / f"{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no {path} (scripts/build_dataset.py)")
    full = pd.read_parquet(path)
    index = placement_filter(full, min_placement_score)
    eligible = None
    if val_intact:
        conditions = {row.subject: json.loads((processed / row.key / "meta.json").read_text())["condition"]
                      for row in full.drop_duplicates("subject").itertuples()}
        eligible = {subject for subject, condition in conditions.items() if condition == "intact"}
    val_subjects = validation_subjects(full, val_percent, seed, eligible)
    train, val, test = [], [], []
    for row in index.itertuples():
        segments, meta = recording(processed / row.key, row.p, exclude)
        if row.split == "test":
            test += segments
        elif row.subject in val_subjects:
            val += segments
        else:
            train += segments
    dropped = full[~full["key"].isin(index["key"])]
    info = {"fs": meta["fs"], "label_fs": meta["label_fs"], "classes": [*meta["gesture_names"], "none"],
            "dropped": dropped.groupby("dataset").size().to_dict()}
    return train, val, test, info
