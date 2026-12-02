"""The joint labels on one scale for every dataset (processor kin_scale: anatomical).

A label is the joint angle mapped by its anatomical range (config/kinematics.yaml range_deg: the same for every
dataset): 0 ~ open / extended, 1 ~ closed / flexed. Unlike the percentiles of each session (kin_scale: percentile),
a session's own protocol does not set its scale: a grip around a cylinder stays less closed than a fist, a relaxed
hand stays where it is.

What differs from one dataset to the next is the glove: an uncalibrated CyberGlove reads its raw sensors with default
gains, a camera has its own zero. Each dataset gets a correction per joint, corrected = gain * angle + offset, fitted
(`fit`) so that the postures it shares with the reference datasets (their glove's frame) land where theirs do:
  posture   the median angle over the held part of every cue run of a shared gesture (the middle hold_fraction of
            the run), per session; rest left out (the relaxed hand depends on protocol and person). Sessions without
            cues: fist and hand open found from the joints, as the calibration finds them.
  templates per gesture, the median posture over the sessions of the datasets fitted so far (first the reference)
  fit       per joint, over the shared gestures (the dataset's median posture x, the template y): a gain and offset
            when min_gestures spread over min_spread_deg and x, y correlate by min_corr, the gain sd(y) / sd(x) (a
            line symmetric in x and y: least squares of y on x would shrink the gain by the noise of x) within
            gain_bounds; else an offset only, median(y - x); none without a shared gesture. A correction that moves
            the dataset's postures by more than max_offset_range of the joint's anatomical range (the median shift
            |corrected - x| over its shared gestures) is no glove error but a channel that measures something else, or
            the other way round: the joint is dropped (labels NaN for that dataset). Templates leave the dataset out (it is not fitted to itself), repeated
            `iterations` times from every dataset fitted so far: a gesture the reference lacks (fist, hand open) is
            then known through the datasets that share it.
  range     the joints the reference gloves read in anatomical degrees are labelled by range_deg; the others
            (reference_range: thumb, DIP, abductions, palm arch of an uncalibrated CyberGlove) by the reference
            gloves' typical extent, so that labels stay near [0, 1]. A joint whose sessions typically span more than
            max_spread_deg is a raw sensor, no angle: dropped for its dataset, a reference too; and so is one whose
            corrected typical extent lies outside the label range by more than max_offset_range of it.
Only intact train subjects fit. The result: <calibration>/kinematics.json (scripts/kinematic_baseline.py), which
scripts/build_dataset.py turns into each session's label anchors (`label_anchors`)."""

import json
import warnings
from pathlib import Path

import numpy as np
import yaml

from src.data.gestures import to_shared, vocabulary
from src.data.joints import CANONICAL_JOINTS, N_JOINTS
from src.process.calibration import action_frames
from src.process.calibration import load_config as calibration_config
from src.process.filters import runs

CONFIG = Path(__file__).parent / "config" / "kinematics.yaml"
FILE = "kinematics.json"
MIN_HELD_S = 0.5  # a session's posture of a gesture from at least this much held


def load_config(path: Path = CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    missing = sorted(set(CANONICAL_JOINTS) - set(config["range_deg"]))
    if missing:
        raise ValueError(f"{path}: range_deg lacks {missing}")
    known = set(vocabulary())
    unknown = sorted({*config["exclude_gestures"], *config["without_cues"]} - known)
    if unknown:
        raise ValueError(f"{path}: gestures not in the vocabulary: {unknown}")
    return config


def anatomical_range(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) (22,) rad: the angles labelled 0 and 1."""
    low, high = np.radians(np.array([config["range_deg"][j] for j in CANONICAL_JOINTS], float)).T
    return low, high


def identity() -> dict:
    """No correction. method per joint: gain (gain and offset fitted), offset, none (identity), drop (left out)."""
    return {"gain": [1.0] * N_JOINTS, "offset": [0.0] * N_JOINTS, "method": ["none"] * N_JOINTS, "gestures": []}


def label_range(correction: dict | None, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) (22,) rad in the reference's frame: the label range `fit` stored with the correction (anatomical,
    or the reference glove's own for config reference_range), else the anatomical range."""
    if correction and "low" in correction:
        return (np.array([np.nan if v is None else v for v in correction["low"]], float),
                np.array([np.nan if v is None else v for v in correction["high"]], float))
    return anatomical_range(config)


def label_anchors(correction: dict | None, config: dict) -> dict:
    """The angles of the session (its own units) labelled 0 and 1: {low, high} as Normalizer.kin takes them (the
    label range taken back through the correction)."""
    c = correction or identity()
    gain, offset = np.asarray(c["gain"], float), np.asarray(c["offset"], float)
    low, high = label_range(correction, config)
    drop = np.array([m == "drop" for m in c["method"]])
    low, high = np.where(drop, np.nan, (low - offset) / gain), np.where(drop, np.nan, (high - offset) / gain)
    return {"low": [None if np.isnan(v) else float(v) for v in low],
            "high": [None if np.isnan(v) else float(v) for v in high]}


def label_span(correction: dict | None, config: dict, kin_units: str | None) -> list[float | None]:
    """Radians per label unit of each joint, for RMSE in degrees: the label range (in the reference's degrees) where
    the angles are calibrated (kin_units rad) or the joint's gain was fitted; None elsewhere."""
    c = correction or identity()
    low, high = label_range(correction, config)
    return [float(h - lo) if m != "drop" and (kin_units == "rad" or m == "gain") else None
            for lo, h, m in zip(low, high, c["method"], strict=True)]


# --- postures --------------------------------------------------------------------------------------------------------


def session_postures(folder: Path, cues: dict, config: dict) -> dict | None:
    """An interim session -> {key, dataset, subject, intact, kin_units, postures {gesture: (22,) rad}}; None without
    joints."""
    meta = json.loads((folder / "meta.json").read_text())
    kin = np.load(folder / "kin.npy")
    if not np.isfinite(kin).any():
        return None
    gesture = to_shared(np.load(folder / "stimulus.npy"), cues)[: len(kin)]
    kin = kin[: len(gesture)]
    names, fs, postures = vocabulary(), meta["label_fs"], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # unmeasured joints
        extent = np.nanpercentile(kin, [1, 99], axis=0)  # (2, 22): the session's typical extent per joint
        if (gesture >= 0).any():
            f = config["hold_fraction"]
            for g in np.unique(gesture[gesture >= 0]):
                if names[g] in config["exclude_gestures"]:
                    continue
                held = np.zeros(len(gesture), bool)
                for a, b in runs(gesture == g):
                    cut = round((b - a) * (1 - f) / 2)
                    held[a + cut : b - cut] = True
                if held.sum() >= MIN_HELD_S * fs:
                    postures[names[g]] = np.nanmedian(kin[held], axis=0)
        else:
            frames = action_frames(gesture, kin, meta, calibration_config())
            for name in config["without_cues"]:
                if name in frames:
                    postures[name] = np.nanmedian(kin[frames[name]], axis=0)
    return {"key": meta["key"], "dataset": meta["dataset"], "subject": meta["subject"],
            "intact": meta.get("condition") == "intact", "kin_units": meta.get("kin_units"), "postures": postures,
            "extent": extent}


def apply(posture: np.ndarray, correction: dict) -> np.ndarray:
    out = np.asarray(correction["gain"]) * posture + np.asarray(correction["offset"])
    return np.where([m == "drop" for m in correction["method"]], np.nan, out)


def dataset_postures(sessions: list[dict], min_sessions: int, correction: dict | None = None) -> dict:
    """Gesture -> (22,) the median posture over the sessions holding it (at least min_sessions), corrected."""
    by = {}
    for s in sessions:
        for g, p in s["postures"].items():
            by.setdefault(g, []).append(apply(p, correction) if correction else p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {g: np.nanmedian(ps, axis=0) for g, ps in by.items() if len(ps) >= min_sessions}


def templates(sessions: list[dict], corrections: dict, min_sessions: int) -> dict:
    """Gesture -> (22,) the median posture over every session of the corrected datasets."""
    return dataset_postures([{**s, "postures": {g: apply(p, corrections[s["dataset"]]) for g, p in
                                                s["postures"].items()}}
                             for s in sessions if s["dataset"] in corrections], min_sessions)


def raw_channels(sessions: list[dict], config: dict) -> np.ndarray:
    """(22,) bool: the joints of a dataset that are no angle (a raw sensor): its sessions' typical extent (median
    over them of p99 - p1) wider than max_spread_deg, which no joint moves."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spread = np.nanmedian([np.diff(s["extent"], axis=0)[0] for s in sessions], axis=0)
    return np.nan_to_num(spread) > np.radians(config["max_spread_deg"])


def reference_range(sessions: list[dict], drops: dict, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) (22,) rad: the anatomical range, but for the joints of config reference_range the reference
    gloves' own (median over their train sessions of each session's p1 and p99): a joint the reference glove does not
    read in anatomical degrees (uncalibrated: thumb rotation over 120 deg, abductions offset) keeps its frame."""
    low, high = anatomical_range(config)
    extents = np.array([np.where(drops[s["dataset"]], np.nan, s["extent"]) for s in sessions])  # (S, 2, 22)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = np.nanmedian(extents, axis=0) if len(extents) else np.full((2, N_JOINTS), np.nan)
    for name in config.get("reference_range") or []:
        j = CANONICAL_JOINTS.index(name)
        if np.isfinite(typical[:, j]).all() and typical[1, j] > typical[0, j]:
            low[j], high[j] = typical[:, j]
    return low, high


def implausible(sessions: list[dict], correction: dict, low: np.ndarray, high: np.ndarray, config: dict) -> np.ndarray:
    """(22,) bool: the joints whose corrected typical extent (median over the sessions of the middle of each one's
    p1-p99) lies farther outside the label range than max_offset_range of it: also the joints no gesture corrected
    (no template), which would otherwise be labelled as they come."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        middle = np.nanmedian([s["extent"].mean(axis=0) for s in sessions], axis=0)
    middle = np.asarray(correction["gain"]) * middle + np.asarray(correction["offset"])
    margin = config["max_offset_range"] * (high - low)
    return np.isfinite(middle) & ((middle < low - margin) | (middle > high + margin))


def fit_dataset(sessions: list[dict], targets: dict, config: dict, span: np.ndarray | None = None) -> dict:
    """The correction of one dataset (its train sessions) towards the templates (module docstring). span: (22,) rad
    each joint's label range (default the anatomical)."""
    own = dataset_postures(sessions, config["min_sessions"])
    shared = sorted(set(own) & set(targets))
    out = identity() | {"gestures": shared}
    low, high = config["gain_bounds"]
    span = np.subtract(*anatomical_range(config)[::-1]) if span is None else span
    for j in range(N_JOINTS):
        x = np.array([own[g][j] for g in shared])
        y = np.array([targets[g][j] for g in shared])
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if not len(x):
            continue
        gain, offset, method = 1.0, float(np.median(y - x)), "offset"
        if len(x) >= config["min_gestures"] and np.ptp(y) >= np.radians(config["min_spread_deg"]) and x.std() > 0:
            r = np.corrcoef(x, y)[0, 1]
            g = y.std() / x.std()
            if r >= config["min_corr"] and low <= g <= high:
                gain, offset, method = float(g), float(y.mean() - g * x.mean()), "gain"
        shift = float(np.median(np.abs((gain - 1) * x + offset)))  # how far it moves the dataset's own postures
        if shift > config["max_offset_range"] * span[j]:
            method = "drop"
        out["gain"][j], out["offset"][j], out["method"][j] = gain, offset, method
    return out


def fit(sessions: list[dict], train: set[str], config: dict | None = None) -> tuple[dict, dict]:
    """Every dataset's correction and the final templates, from the intact train sessions: ({dataset: correction},
    {gesture: (22,) rad})."""
    config = config or load_config()
    use = [s for s in sessions if s["key"] in train and s["intact"] and s["postures"]]
    datasets = sorted({s["dataset"] for s in use})
    reference = [d for d in config["reference"] if d in datasets]
    if not reference:
        raise ValueError(f"no train session of the reference datasets {config['reference']} holds a posture")
    drops = {d: raw_channels([s for s in use if s["dataset"] == d], config) for d in datasets}

    def base(d: str) -> dict:  # a reference: identity, its raw channels left out
        return identity() | {"method": ["drop" if x else "none" for x in drops[d]]}

    low, high = reference_range([s for s in use if s["dataset"] in reference], drops, config)
    span = high - low
    corrections = {d: base(d) for d in reference}
    for _ in range(config["iterations"]):
        fitted = {}
        for d in datasets:
            if d in reference:
                continue
            others = {k: c for k, c in corrections.items() if k != d}  # leave one out: not fitted to itself
            targets = templates(use, others, config["min_sessions"])
            fitted[d] = fit_dataset([s for s in use if s["dataset"] == d], targets, config, span)
            fitted[d]["method"] = ["drop" if x else m for x, m in zip(drops[d], fitted[d]["method"], strict=True)]
        corrections = {d: base(d) for d in reference} | fitted
    for d, c in corrections.items():
        off = implausible([s for s in use if s["dataset"] == d], c, low, high, config)
        c["method"] = ["drop" if x else m for x, m in zip(off, c["method"], strict=True)]
        c["low"], c["high"] = low.tolist(), high.tolist()  # the label range: with the correction, so a change rebuilds
        if d in reference:
            c["gestures"] = sorted(dataset_postures([s for s in use if s["dataset"] == d], config["min_sessions"]))
    return corrections, templates(use, corrections, config["min_sessions"])


def save(folder: Path, corrections: dict, targets: dict, config: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    out = {
        "about": "corrected = gain * angle + offset (rad) per joint, then labelled by the anatomical range "
                 "(src/process/kinematics.py)",
        "joints": CANONICAL_JOINTS, "config": config, "corrections": corrections,
        "label_range_deg": {j: [round(float(np.degrees(lo)), 2), round(float(np.degrees(h)), 2)] for j, lo, h in
                            zip(CANONICAL_JOINTS, *label_range(next(iter(corrections.values()), None), config),
                                strict=True)},
        "templates_deg": {g: [None if not np.isfinite(v) else round(float(np.degrees(v)), 2) for v in t]
                          for g, t in sorted(targets.items())},
    }
    (folder / FILE).write_text(json.dumps(out, indent=1))


def load_corrections(folder: Path) -> dict | None:
    """Dataset -> its correction (scripts/kinematic_baseline.py); None when not computed."""
    path = folder / FILE
    return json.loads(path.read_text())["corrections"] if path.exists() else None
