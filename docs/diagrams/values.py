"""Writes values.typ: the real numbers the diagrams draw (calibration baseline, placements, a glove correction, the
index shares), read from the built data. Run from the repo root after `dvc pull` (needs data/calibration_200hz,
data/pooled_200hz and, for the postures, data/interim_200hz):

    python docs/diagrams/values.py && make -C docs/diagrams
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.datasets import DATASETS
from src.process import kinematics
from src.process.build import subject_splits
from src.process.virtual_array import VirtualArray

OUT = Path(__file__).with_name("values.typ")
LAYOUTS = ["emg_fk", "ninapro_db5", "ninapro_db8", "putemg", "grabmyo"]  # drawn on the unrolled forearm
MATRIX = "ninapro_db8"  # whose virtual-band matrix is drawn
POSTURES = {"ninapro_db7": ["middle_mcp_flex", "wrist_flex"]}  # dataset: joints whose glove fit is drawn


def typ(value) -> str:
    """A Python value as a Typst literal."""
    if isinstance(value, dict):
        return "(" + ", ".join(f'"{k}": {typ(v)}' for k, v in value.items()) + ("" if value else ":") + ")"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(typ(v) for v in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "none"
    return f"{float(value):.4g}" if isinstance(value, float) else str(value)


def postures(params: dict, name: str, joints: list[str]) -> dict:
    """Per joint: the dataset's median posture of every shared gesture (deg, before its correction), the template,
    and the fitted gain, offset (deg) and method."""
    config = kinematics.load_config()
    fit = json.loads(Path(params["data"]["calibration"].format(fs=200), kinematics.FILE).read_text())
    dataset = DATASETS[name]()
    splits = subject_splits(dataset, params["data"]["split"])
    interim = Path(params["data"]["interim"].format(fs=200)) / name
    folders = sorted(m.parent for m in interim.glob("*/*/meta.json") if splits.get(m.parent.parent.name) == "train")
    sessions = [s for f in folders if (s := kinematics.session_postures(f, dataset.config.cues, config)) and s["intact"]]
    own = kinematics.dataset_postures(sessions, config["min_sessions"])
    c = fit["corrections"][name]
    out = {}
    for joint in joints:
        j = fit["joints"].index(joint)
        points = [(float(np.degrees(own[g][j])), float(fit["templates_deg"][g][j])) for g in c["gestures"]
                  if g in own and np.isfinite(own[g][j]) and fit["templates_deg"][g][j] is not None]
        out[joint] = {"gain": c["gain"][j], "offset": float(np.degrees(c["offset"][j])), "method": c["method"][j],
                      "range": fit["label_range_deg"][joint], "points": points}
    return out


def layouts(groups: pd.DataFrame) -> dict:
    """Per dataset: its ring electrodes placed on the forearm (angle, z, after its calibrated rotation and mirror),
    bipolar or not, its placement, and which virtual electrodes are covered."""
    array, out = VirtualArray.load(), {}
    for name in LAYOUTS + [MATRIX]:
        g = groups[groups["group"] == name].iloc[0]
        positions = array.inputs(DATASETS[name]().config.electrodes)
        positions = positions[np.isfinite(positions[:, 0])]
        placed = array.place(positions, g.rotation_deg, bool(g.mirror))
        at = array.at(g.z)
        out[name] = {"points": placed.round(3).tolist(), "bipolar": bool(positions[0, 2] == 1), "z": g.z,
                     "rotation": g.rotation_deg, "mirror": bool(g.mirror),
                     "covered": at.covered(positions, g.rotation_deg, bool(g.mirror)).ravel().tolist()}
        if name == MATRIX:
            out[name]["matrix"] = at.matrix(positions, rotation=g.rotation_deg, mirror=bool(g.mirror)).round(3).tolist()
    return out


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    calibration = Path(params["data"]["calibration"].format(fs=200))
    pooled = Path(params["data"]["processed"].format(fs=200))
    about = json.loads((calibration / "baseline.json").read_text())
    groups = pd.read_parquet(calibration / "groups.parquet")
    placed = pd.read_parquet(calibration / "placements.parquet")
    fit = json.loads((calibration / kinematics.FILE).read_text())
    shares = {}
    for name in ("pretrain", "regression"):
        index = pd.read_parquet(pooled / f"{name}.parquet")
        per = index.groupby("dataset").agg(hours=("duration_s", lambda s: s.sum() / 3600), share=("p", "sum"))
        shares[name] = {d: {"hours": r.hours, "share": r.share} for d, r in per.iterrows()}
    values = {
        "baseline-actions": about["actions"],
        "baseline": np.load(calibration / "baseline.npy").round(3).tolist(),
        "placements": {r.group: {"z": r.z, "rotation": r.rotation_deg, "mirror": bool(r.mirror), "score": r.mean_score,
                                 "sessions": int(r.sessions)} for r in groups.itertuples()},
        "scores": placed["placed_score"].dropna().round(3).tolist(),
        "shares": shares,
        "postures": {d: postures(params, d, j) for d, j in POSTURES.items()},
        "layouts": layouts(groups),
        "joints": fit["joints"],
        "methods": {d: c["method"] for d, c in fit["corrections"].items()},
        "references": fit["config"]["reference"],
        "array": VirtualArray.load().settings(),
    }
    lines = ["// Generated by values.py from the built data: do not edit."]
    lines += [f"#let {key} = {typ(value)}" for key, value in values.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
