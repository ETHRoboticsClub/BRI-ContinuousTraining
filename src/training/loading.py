"""Segments and windows. A segment is one continuous stretch of a recording, a dict:

    emg      (T * r, channels)  the virtual EMG at fs (a memory-mapped slice for the pooled data)
    labels   (T, 22)            the joints, 0 (~ open) - 1 (~ closed); NaN: not measured or no label
    classes  (T,)               the movement of every frame, for the probes (>= 0)
    span     (22,)              radians from 0 to 1 per joint (RMSE in degrees)
    group    dict               dataset, subject, condition: the results are reported per group
    weight   float              (optional) how often training draws it; default its length

Within-subject (subject_split below: one subject's sessions) or pooled (src/training/pooled.py)."""

import json
from pathlib import Path

import numpy as np
import torch

from src.data.joints import CANONICAL_JOINTS
from src.process.build import WITH_KINEMATICS


def stimulus_classes(metas: list[dict], stimuli: list[np.ndarray]) -> list[str]:
    """Class names of the stimulus ids, 0 (rest) to the highest any session uses, from the sessions' stimulus_names
    (the dataset's own cue names): the probes name the classes by index."""
    names = {0: "rest"} | {int(cue): name for m in metas for cue, name in m.get("stimulus_names", {}).items()}
    top = max(int(s.max()) for s in stimuli)
    return [names.get(i, str(i)) for i in range(top + 1)]


def joint_span(meta: dict) -> np.ndarray:
    """Per joint: radians from 0 (~ open hand) to 1 (~ closed hand) of the labels; NaN where not measured, and where
    the angles are not degrees (an uncalibrated glove whose gain was not fitted: only r). meta kin_span when the build
    wrote it (src/process/processor.py to_labels)."""
    if "kin_span" in meta:
        measured = set(meta.get("measured_joints", range(len(meta["kin_span"]))))
        return np.array([np.nan if v is None or j not in measured else v for j, v in enumerate(meta["kin_span"])])
    if meta.get("kin_units") != "rad":
        return np.full(len(meta["kin_stats"]["low"]), np.nan)
    low, high = meta["kin_stats"]["low"], meta["kin_stats"]["high"]
    return np.array([np.nan if a is None or b is None else b - a for a, b in zip(low, high, strict=True)])


def drop_joints(labels: np.ndarray, meta: dict, exclude: dict | None) -> np.ndarray:
    """The labels with the joints `exclude` names for this dataset ({dataset: [joints]}) set to NaN (a copy)."""
    joints = (exclude or {}).get(meta["dataset"])
    if not joints:
        return labels
    labels = np.array(labels)
    labels[:, [CANONICAL_JOINTS.index(j) for j in joints]] = np.nan
    return labels


def group_of(meta: dict) -> dict:
    return {"dataset": meta["dataset"], "subject": meta["subject"], "condition": meta["condition"]}


def cut(segment: dict, a: int, b: int, r: int) -> dict:
    """Frames [a, b) of a segment, the EMG cut to match."""
    out = {key: value for key, value in segment.items() if key not in ("emg", "labels", "classes")}
    return out | {"emg": segment["emg"][a * r : b * r], "labels": segment["labels"][a:b],
                  "classes": segment["classes"][a:b]}


def window(segment: dict, start: int, frames: int, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """emg (channels, frames * r), labels (frames, 22), classes (frames,) from `start`. A segment shorter than the
    window is padded in front: silent EMG, no labels (as if the recording started later)."""
    piece = cut(segment, start, start + frames, r)
    missing = frames - len(piece["labels"])
    emg, labels, classes = np.asarray(piece["emg"]), np.asarray(piece["labels"]), np.asarray(piece["classes"])
    if missing:
        emg = np.concatenate([np.zeros((missing * r, emg.shape[1]), emg.dtype), emg])
        labels = np.concatenate([np.full((missing, labels.shape[1]), np.nan, labels.dtype), labels])
        classes = np.concatenate([np.zeros(missing, classes.dtype), classes])
    return emg.T, labels, classes


def random_windows(segments: list, n_windows: int, frames: int, r: int, batch: int, rng):
    """Batches of random windows: x (B, channels, frames * r), y (B, frames, 22). Segments drawn by their weight
    (default: their room for a window, so shorter than a window never), the start uniform within the segment."""
    lengths = np.array([len(s["labels"]) for s in segments])
    weights = np.array([s.get("weight", max(0, n - frames)) for s, n in zip(segments, lengths, strict=True)], float)
    which = rng.choice(len(segments), n_windows, p=weights / weights.sum())
    starts = [rng.integers(0, max(0, lengths[i] - frames) + 1) for i in which]
    for i in range(0, n_windows, batch):
        chosen = zip(which[i : i + batch], starts[i : i + batch], strict=True)
        windows = [window(segments[s], a, frames, r) for s, a in chosen]
        x = np.stack([w[0] for w in windows]).astype(np.float32)
        y = np.stack([w[1] for w in windows]).astype(np.float32)
        yield torch.from_numpy(x), torch.from_numpy(y)


def probe_batches(segments: list, frames: int, r: int, n_windows: int, batch: int = 8) -> list:
    """Fixed windows evenly spread over the segments, for nn-probes (the same every epoch):
    batches of (x (B, channels, frames * r), class of every frame (B * frames,))."""
    segments = [s for s in segments if len(s["labels"]) >= frames]
    per_segment = max(1, n_windows // max(1, len(segments)))
    windows = []
    for s in segments[:n_windows]:
        starts = np.linspace(0, len(s["labels"]) - frames, per_segment).astype(int)
        windows += [window(s, a, frames, r) for a in starts]
    batches = []
    for i in range(0, len(windows), batch):
        chunk = windows[i : i + batch]
        x = torch.from_numpy(np.stack([w[0] for w in chunk]).astype(np.float32))
        y = torch.from_numpy(np.concatenate([w[2] for w in chunk]).astype(np.int64))
        batches.append((x, y))
    return batches


# --- within-subject: one subject's sessions ------------------------------------------------------------------------


def repetitions(stimulus: np.ndarray) -> list[tuple[int, int, int]]:
    """(movement, start, end) of every run of the same movement (stimulus > 0), in frames."""
    edges = np.flatnonzero(np.diff(np.r_[0, stimulus, 0]) != 0)
    return [(int(stimulus[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if stimulus[a] > 0]


def holdout_blocks(stimulus: np.ndarray, repetition: int) -> list[tuple[int, int]]:
    """[start, end) of the `repetition`-th (1-based) repetition of every movement, with half of the rest on each
    side."""
    runs = repetitions(stimulus)
    blocks = []
    for movement in sorted({m for m, _, _ in runs}):
        of_movement = [i for i, (m, _, _) in enumerate(runs) if m == movement]
        if len(of_movement) < repetition:
            continue
        i = of_movement[repetition - 1]
        before = runs[i - 1][2] if i > 0 else 0
        after = runs[i + 1][1] if i + 1 < len(runs) else len(stimulus)
        blocks.append(((before + runs[i][1]) // 2, (runs[i][2] + after) // 2))
    return blocks


def subject_split(data_dir: Path, subject: str, splits: dict, val_repetition: int, exclude: dict | None = None):
    """Train, validation and test segments of one subject ("<dataset>/<subject>"), and info (fs, label_fs, classes).

    splits: the test of each dataset (params train: within_subject), one of
    - test_sessions: these sessions whole (DB8: A3 repeats the movements of A1 and A2);
    - test_repetition: this repetition of every movement, with the rest around it, out of every session (NinaPro DB2,
      DB5, DB7: each session is another exercise, so a held-out session would hold unseen movements).
    Validation: the `val_repetition`-th repetition of every movement of the sessions not in the test, alike; the rest
    trains. Sessions without joint labels (DB2 E3: cues only) are left out. exclude: drop_joints."""
    dataset = subject.split("/", 1)[0]
    if dataset not in splits:
        raise ValueError(f"no within-subject split for {dataset} (params train: within_subject has "
                         f"{', '.join(splits)})")
    split = splits[dataset]
    test_sessions, test_repetition = split.get("test_sessions", []), split.get("test_repetition")
    folders = sorted(p.parent for p in (data_dir / subject).glob("*/meta.json"))
    if not folders:
        raise FileNotFoundError(f"no processed sessions in {data_dir / subject} (scripts/build_dataset.py)")
    metas = [json.loads((folder / "meta.json").read_text()) for folder in folders]
    labelled = [(f, m) for f, m in zip(folders, metas, strict=True) if m["label_source"] in WITH_KINEMATICS]
    if not labelled:
        sources = sorted({m["label_source"] for m in metas})
        raise ValueError(f"{subject} has no joint labels (label_source {sources}): within-subject training "
                         f"needs a dataset with kinematics ({', '.join(WITH_KINEMATICS)}), as params data: regression")
    train, val, test, stimuli = [], [], [], []
    for folder, meta in labelled:
        stimulus = np.load(folder / "stimulus.npy")
        stimuli.append(stimulus)
        labels = drop_joints(np.load(folder / "labels.npy"), meta, exclude)
        session = {"emg": np.load(folder / "virtual.npy"), "labels": labels,
                   "classes": np.clip(stimulus, 0, None), "span": joint_span(meta), "group": group_of(meta)}
        n, r = len(session["labels"]), meta["fs"] // meta["label_fs"]
        if meta["session"] in test_sessions:
            test.append(cut(session, 0, n, r))
            continue
        blocks = [(a, b, val) for a, b in holdout_blocks(stimulus, val_repetition)]
        if test_repetition:
            blocks += [(a, b, test) for a, b in holdout_blocks(stimulus, test_repetition)]
        blocks.sort(key=lambda block: block[0])
        at = 0
        for a, b, into in blocks:
            if a < at:
                raise ValueError(f"{meta['key']}: the held-out repetitions overlap (val_repetition {val_repetition}, "
                                 f"test_repetition {test_repetition})")
            train.append(cut(session, at, a, r))
            into.append(cut(session, a, b, r))
            at = b
        train.append(cut(session, at, n, r))
    sessions = [m["session"] for _, m in labelled]
    if not test:
        raise ValueError(f"{subject}: no test data, {split} gives none of its labelled sessions {sessions}")
    if not val:
        raise ValueError(f"{subject}: no validation block, no movement of its train sessions has {val_repetition} "
                         f"repetitions (val_repetition)")
    classes = stimulus_classes([m for _, m in labelled], stimuli)
    return train, val, test, {"fs": meta["fs"], "label_fs": meta["label_fs"], "classes": classes}
