import json
import pickle
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.joints import FINGER_FLEXIONS, JOINT_INDEX
from src.process import kinematics
from src.process.calibration import action_frames, load_config
from src.process.normalize import Normalizer

PERCENTILES = (1, 2, 5, 10, 25, 50, 75, 80, 85, 90, 95, 98, 99, 99.5, 99.9)
CACHE_VERSION = 1
MIN_SPAN_RAD = 0.1  # a joint anchor narrower than ~6 deg is no scale (rest and fist alike on that joint): left out
FINGERS = [JOINT_INDEX[j] for j in FINGER_FLEXIONS if not j.startswith("thumb") and "_dip_" not in j]  # MCP + PIP


@contextmanager
def _quiet():
    """numpy's warnings for all-NaN slices (unmeasured joints, uncovered electrodes) are expected here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def session_record(key: str, interim: Path, processed: Path, config: dict, placement: dict | None = None) -> dict:
    """One session (its interim and processed folders) -> its record (module docstring)."""
    meta = json.loads((processed / key / "meta.json").read_text())
    imeta = json.loads((interim / key / "meta.json").read_text())
    p = meta["processor"]
    normalizer = Normalizer(meta["fs"], meta["label_fs"], p["rms_window_s"], tuple(p["emg_anchors"]),
                            tuple(p["kin_anchors"]))
    virtual = np.load(processed / key / "virtual.npy", mmap_mode="r")
    gesture = np.load(processed / key / "gesture.npy")
    labels = np.load(processed / key / "labels.npy")
    kin = np.load(interim / key / "kin.npy")
    covered = np.asarray(meta["virtual_covered"], bool)
    r = meta["fs"] // meta["label_fs"]

    env = normalizer.envelope(virtual)  # (T, A), the anchors' moving RMS
    n = min(len(env), len(gesture), len(kin), len(labels))
    env, gesture, kin, labels = env[:n], gesture[:n], kin[:n], labels[:n]
    power = (np.asarray(virtual[: n * r], np.float64).reshape(n, r, -1) ** 2).mean(axis=1)  # (T, A) per frame
    frames = action_frames(gesture, kin, imeta, config)

    with _quiet():
        record = {
            "key": key, "dataset": meta["dataset"], "subject": meta["subject"], "session": meta["session"],
            "condition": meta.get("condition"), "hand": meta.get("hand"), "device_group": meta.get("device_group"),
            "label_source": meta.get("label_source"), "kin_units": meta.get("kin_units"),
            "duration_s": meta["duration_s"], "n_channels": meta["n_channels"], "covered": covered,
            "emg_floor": _values(imeta["emg_stats"]["floor"]),
            "emg_active": _values(imeta["emg_stats"]["active"]),
            "env_q": np.percentile(env, PERCENTILES, axis=0).astype(np.float32),
            "action_env": {a: np.median(env[m], axis=0) for a, m in frames.items()},
            "action_power": {a: power[m].mean(axis=0) for a, m in frames.items()},
            "action_seconds": {a: float(m.sum() / meta["label_fs"]) for a, m in frames.items()},
            "kin_q": np.nanpercentile(kin, PERCENTILES, axis=0).astype(np.float32) if np.isfinite(kin).any() else None,
            "kin_action": {a: np.nanmedian(kin[m], axis=0) for a, m in frames.items()},
            "label_action": {a: np.nanmean(labels[m], axis=0) for a, m in frames.items()},
            "placement": placement or meta.get("placement"),
        }
    return record


def _values(values) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], float)


def load_dataset(name: str, interim: Path, processed: Path, cache: Path, placements: pd.DataFrame | None = None,
                 max_sessions: int | None = None, seed: int = 0, refresh: bool = False) -> list[dict]:
    """Every processed session of a dataset as a record, cached in cache/<name>.pkl (refresh: recompute).
    max_sessions: at most this many, drawn at random (large datasets: EMG-EPN-612 has ~1200)."""
    path = cache / f"{name}.pkl"
    keys = sorted(f.parent.relative_to(processed).as_posix() for f in (processed / name).glob("*/*/meta.json"))
    if max_sessions and len(keys) > max_sessions:
        keys = sorted(np.random.default_rng(seed).choice(keys, max_sessions, replace=False).tolist())
    stored = {}
    if path.exists() and not refresh:
        data = pickle.loads(path.read_bytes())
        if data.get("version") == CACHE_VERSION:
            stored = data["records"]
    config = load_config()
    records, new = [], False
    for key in keys:
        if key not in stored:
            placement = None
            if placements is not None and key in placements.index:
                row = placements.loc[key]
                placement = {"z": float(row.z), "rotation_deg": float(row.rotation_deg), "mirror": bool(row.mirror),
                             "score": float(row.score), "source": row.source}
            stored[key], new = session_record(key, interim, processed, config, placement), True
        records.append(stored[key])
    if new:
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"version": CACHE_VERSION, "records": stored}))
    return records


# --- per subject ---------------------------------------------------------------------------------------------------


def patterns(record: dict, actions: list[str]) -> dict[str, np.ndarray]:
    """Each movement's power over rest at every virtual electrode (dB); NaN where not covered. {} without rest."""
    power = record["action_power"]
    if "rest" not in power:
        return {}
    out = {}
    for a in actions:
        if a in power and a != "rest":
            d = 10 * np.log10(np.maximum(power[a], 1e-20) / np.maximum(power["rest"], 1e-20))
            out[a] = np.where(record["covered"], d, np.nan)
    return out


def subject_patterns(records: list[dict], actions: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Subject -> movement -> its mean pattern over the subject's sessions (dB over rest)."""
    by_subject = {}
    for rec in records:
        for a, x in patterns(rec, actions).items():
            by_subject.setdefault(rec["subject"], {}).setdefault(a, []).append(x)
    with _quiet():
        return {s: {a: np.nanmean(xs, axis=0) for a, xs in p.items()} for s, p in by_subject.items()}


def pattern_agreement(by_subject: dict, actions: list[str]) -> pd.DataFrame:
    """Subject x movement: correlation of the subject's pattern (around the ring) with the mean of the other subjects
    (leave one out: an outlier does not pull the reference to itself). NaN without that movement."""
    rows = {}
    for s, mine in by_subject.items():
        row = {}
        for a in actions:
            others = [p[a] for t, p in by_subject.items() if t != s and a in p]
            if a not in mine or not others:
                continue
            with _quiet():
                ref = np.nanmean(others, axis=0)
            ok = np.isfinite(mine[a]) & np.isfinite(ref)
            if ok.sum() >= 3 and mine[a][ok].std() > 0 and ref[ok].std() > 0:
                row[a] = np.corrcoef(mine[a][ok], ref[ok])[0, 1]
        rows[s] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=[a for a in actions if a != "rest"])


def subject_table(records: list[dict], actions: list[str]) -> pd.DataFrame:
    """One row per subject, its sessions averaged: amount of data, EMG amplitude and dynamic range, rest level in the
    model's units, placement score, how its patterns agree with the others, and its joints (range, fist and hand-open
    levels of the training labels)."""
    q = {p: i for i, p in enumerate(PERCENTILES)}
    rows = []
    with _quiet():
        for rec in records:
            cov = rec["covered"]
            fist, opened = rec["label_action"].get("fist"), rec["label_action"].get("hand_open")
            finger_range = None
            if rec["kin_q"] is not None and rec["kin_units"] == "rad":
                finger_range = np.degrees(np.nanmedian(rec["kin_q"][q[98], FINGERS] - rec["kin_q"][q[2], FINGERS]))
            rows.append({
                "subject": rec["subject"], "condition": rec["condition"], "sessions": 1,
                "minutes": rec["duration_s"] / 60,
                "active_uV": np.nanmedian(rec["emg_active"]) * 1e6,
                "floor_uV": np.nanmedian(rec["emg_floor"]) * 1e6,
                "range_db": np.nanmedian(20 * np.log10(rec["emg_active"] / rec["emg_floor"])),
                "rest_db": np.nanmedian(20 * np.log10(rec["env_q"][q[10], cov] / rec["env_q"][q[95], cov])),
                "peak_db": np.nanmedian(20 * np.log10(rec["env_q"][q[99.9], cov] / rec["env_q"][q[95], cov])),
                "placement_score": (rec["placement"] or {}).get("score", np.nan),
                "fist_label": np.nanmean(fist[FINGERS]) if fist is not None else np.nan,
                "open_label": np.nanmean(opened[FINGERS]) if opened is not None else np.nan,
                "finger_range_deg": finger_range if finger_range is not None else np.nan,
            })
    table = pd.DataFrame(rows)
    numeric = table.drop(columns=["subject", "condition", "sessions"]).groupby(table["subject"]).mean()
    out = table.groupby("subject").agg(condition=("condition", "first"), sessions=("sessions", "sum")).join(numeric)
    agreement = pattern_agreement(subject_patterns(records, actions), actions)
    out["pattern_r"] = agreement.mean(axis=1)
    return out


def robust_z(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """(x - median) / (1.4826 MAD) per column, over the subjects: |z| > 3 ~ an outlier (robust: the outliers do not
    widen the scale they are judged by)."""
    out = {}
    for c in columns:
        x = table[c].astype(float)
        mad = 1.4826 * (x - x.median()).abs().median()
        out[c] = (x - x.median()) / mad if mad > 0 else x * 0
    return pd.DataFrame(out, index=table.index)


# --- anchors ---------------------------------------------------------------------------------------------------------

def emg_levels(records: list[dict], anchor, actions: list[str]) -> pd.DataFrame:
    """Subject x movement: log10 of the movement's envelope / the anchor, mean over the covered electrodes and the
    subject's sessions. anchor: a percentile of PERCENTILES (of the session's own envelope) or a movement name (its
    median envelope: a calibration recording as the scale, e.g. "fist" ~ a maximal contraction)."""
    rows = {}
    with _quiet():
        for rec in records:
            if isinstance(anchor, str):
                if anchor not in rec["action_env"]:
                    continue
                scale = rec["action_env"][anchor]
            else:
                scale = rec["env_q"][PERCENTILES.index(anchor)]
            cov = rec["covered"] & (scale > 0)
            row = {a: np.nanmean(np.log10(rec["action_env"][a][cov] / scale[cov])) for a in actions
                   if a in rec["action_env"]}
            rows.setdefault(rec["subject"], []).append(row)
    return pd.DataFrame({s: pd.DataFrame(r).mean() for s, r in rows.items()}).T.reindex(columns=actions)


def emg_anchor_spread(records: list[dict], anchors: list, actions: list[str]) -> pd.DataFrame:
    """Anchor x movement: the sd over subjects of emg_levels (log10 units: 0.1 ~ a factor 1.26). Lower: the anchor
    puts the same movement at the same level for everyone."""
    return pd.DataFrame({str(a): emg_levels(records, a, actions).std() for a in anchors}).T


def kin_levels(records: list[dict], anchor, actions: list[str], joints: list[int] = FINGERS,
               corrections: dict | None = None) -> pd.DataFrame:
    """Subject x movement: the movement's joint angles mapped by the anchor to 0 (open) - 1 (closed), mean over
    `joints` and the subject's sessions. anchor: (low, high), each a percentile of PERCENTILES (of the session's own
    joint) or a movement name (its median angle, e.g. ("hand_open", "fist")); or "anatomical": the anatomical range
    after each dataset's glove correction (corrections: kinematics.json, scripts/kinematic_baseline.py; None:
    uncorrected), as the build labels with processor kin_scale anatomical."""
    q = {p: i for i, p in enumerate(PERCENTILES)}
    config = kinematics.load_config() if anchor == "anatomical" else None
    rows = {}
    with _quiet():
        for rec in records:
            if rec["kin_q"] is None:
                continue
            if anchor == "anatomical":
                used = kinematics.label_anchors((corrections or {}).get(rec["dataset"]), config)
                ends = [np.array(used[k], float) for k in ("low", "high")]  # None (dropped joint) -> NaN
            else:
                ends = [rec["kin_action"].get(e) if isinstance(e, str) else rec["kin_q"][q[e]] for e in anchor]
            if any(e is None for e in ends):
                continue
            low, high = ends
            span = np.where(np.abs(high - low) > MIN_SPAN_RAD, high - low, np.nan)
            row = {a: np.nanmean(((rec["kin_action"][a] - low) / span)[joints]) for a in actions
                   if a in rec["kin_action"]}
            rows.setdefault(rec["subject"], []).append(row)
    return pd.DataFrame({s: pd.DataFrame(r).mean() for s, r in rows.items()}).T.reindex(columns=actions)


def kin_anchor_spread(records: list[dict], anchors: list, actions: list[str], joints: list[int] = FINGERS,
                      corrections: dict | None = None) -> pd.DataFrame:
    """Anchor x movement: the sd over subjects of kin_levels (0-1 units). Lower is better (module docstring)."""
    return pd.DataFrame({a if isinstance(a, str) else f"{a[0]}-{a[1]}":
                         kin_levels(records, a, actions, joints, corrections).std() for a in anchors}).T


def anchor_comparison(by_dataset: dict[str, list[dict]], anchors: list, actions: list[str], levels=emg_levels,
                      **kwargs) -> pd.DataFrame:
    """Per anchor, how far it brings the datasets into one space, over the movements it is not built from:
        within    sd over the subjects of a dataset, averaged over datasets (subject variability left)
        between   sd of the datasets' mean levels (what separates the datasets: the protocol, device, glove)
        pooled    sd over every subject of every dataset
    levels: emg_levels or kin_levels (kwargs: its joints)."""
    rows = []
    for anchor in anchors:
        ends = anchor if isinstance(anchor, tuple) else (anchor,)
        used = {a for a in ends if isinstance(a, str)}  # a movement anchor scores 1 on itself: not judged on it
        scored = [a for a in actions if a not in used and a != "rest"]
        tables = {name: levels(recs, anchor, scored, **kwargs) for name, recs in by_dataset.items()}
        tables = {name: t for name, t in tables.items() if not t.empty}
        if not tables:
            continue
        pooled = pd.concat(tables.values())
        means = pd.DataFrame({name: t.mean() for name, t in tables.items()}).T
        rows.append({
            "anchor": str(anchor),
            "within": np.nanmean([t.std().mean() for t in tables.values()]),
            "between": means.std().mean(),
            "pooled": pooled.std().mean(),
            "datasets": len(tables),
        })
    return pd.DataFrame(rows).set_index("anchor")
