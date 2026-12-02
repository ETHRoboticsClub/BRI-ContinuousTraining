import math

import numpy as np

from src.data.electrodes import ElectrodeLayout
from src.data.joints import N_JOINTS
from src.process import kinematics
from src.process.filters import causal_filter, pick_nearest, resample, resample_kin
from src.process.normalize import Normalizer
from src.process.virtual_array import VirtualArray


class Processor:
    """Two stages, each a list of steps run in order:
    - `process`: raw session (native rates, volts, canonical joints) -> interim (data/interim): EMG at fs, filtered;
      joints at label_fs, aligned to the EMG; the normalization anchors (meta emg_stats, kin_stats);
    - `prepare`: interim -> processed (data/processed), what training reads: the EMG on the virtual band, each channel
      / its own active level; the joints in 0-1: by each session's percentiles (kin_scale percentile) or by the
      anatomical range after the dataset's glove correction (kin_scale anatomical: src/process/kinematics.py)."""

    def __init__(
        self,
        fs=500,
        label_fs=100,
        highpass=10,
        notch=True,
        rms_window_s=0.1,
        emg_anchors=(10, 95),
        kin_anchors=(2, 98),
        kin_lowpass=6,
        kin_max_repeat_s=0.1,
        kin_max_gap_s=0.1,
        settle_s=0.2,
        kin_scale="percentile",
        virtual_array: VirtualArray | None = None,
    ):
        if kin_scale not in ("percentile", "anatomical"):
            raise ValueError(f"kin_scale must be percentile or anatomical, not {kin_scale!r}")
        if fs % label_fs != 0:
            raise ValueError(f"fs ({fs}) must be a multiple of label_fs ({label_fs})")
        self.fs = fs
        self.label_fs = label_fs
        self.highpass = highpass
        self.notch = notch
        self.normalizer = Normalizer(fs, label_fs, rms_window_s, tuple(emg_anchors), tuple(kin_anchors))
        self.virtual_array = virtual_array or VirtualArray.load()
        self.kin_lowpass = kin_lowpass
        self.kin_max_repeat_s = kin_max_repeat_s
        self.kin_max_gap_s = kin_max_gap_s
        self.settle_s = settle_s
        self.kin_scale = kin_scale
        self.kinematics = kinematics.load_config() if kin_scale == "anatomical" else None
        self.emg_per_label = int(fs // label_fs)

    def settings(self) -> dict:
        return {
            "processor": type(self).__name__,
            "fs": self.fs,
            "label_fs": self.label_fs,
            "highpass": self.highpass,
            "notch": self.notch,
            "rms_window_s": self.normalizer.rms_window_s,
            "emg_anchors": list(self.normalizer.emg_anchors),
            "kin_anchors": list(self.normalizer.kin_anchors),
            "kin_lowpass": self.kin_lowpass,
            "kin_max_repeat_s": self.kin_max_repeat_s,
            "kin_max_gap_s": self.kin_max_gap_s,
            "settle_s": self.settle_s,
        }

    def prepare_settings(self) -> dict:
        """The settings of a processed session: the interim ones, the virtual array's and the joint scale's."""
        scale = {}  # percentile: as before the anatomical scale existed (sessions built then stay valid)
        if self.kinematics is not None:
            scale = {"kin_scale": self.kin_scale, "kin_range_deg": self.kinematics["range_deg"]}
        return {**self.settings(), "virtual_array": self.virtual_array.settings(), **scale}

    def process(self, session, dataset):
        session = self.resample_emg(session)  # before filtering: fewer samples to filter
        session = self.filter_emg(session, dataset.config.mains_hz)
        session = self.resample_labels(session)
        session = self.align_labels(session, dataset.config.kin_lag_s)
        session = self.drop_settling(session)
        session = self.add_stats(session)
        return session

    def prepare(self, emg: np.ndarray, kin: np.ndarray, meta: dict, placement: dict | None = None,
                kin_correction: dict | None = None):
        """An interim session (emg (T, C) volts, kin (T / r, J) rad, its meta) -> the processed arrays (virtual,
        labels) and meta. placement: where the band sits (z, rotation_deg, mirror: scripts/calibration_baseline.py);
        None: the virtual array's own height, not turned. kin_correction: the dataset's glove correction
        (scripts/kinematic_baseline.py; anatomical scale only), None: none."""
        virtual, info = self.to_virtual(emg, meta, placement)
        labels, kin_info = self.to_labels(kin, meta, kin_correction)
        meta = {**meta, **info, **kin_info, "processor": self.prepare_settings()}
        return {"virtual": virtual, "labels": labels}, meta

    def to_labels(self, kin: np.ndarray, meta: dict, kin_correction: dict | None = None) -> tuple[np.ndarray, dict]:
        """Joints (rad) -> labels 0-1 and meta: kin_anchors_used (the angles labelled 0 and 1, the session's own
        units), kin_span (rad per label unit for RMSE in degrees; None where the angles are not in degrees)."""
        if self.kin_scale == "anatomical":
            anchors = kinematics.label_anchors(kin_correction, self.kinematics)
            span = kinematics.label_span(kin_correction, self.kinematics, meta.get("kin_units"))
        else:
            anchors = {"low": meta["kin_stats"]["low"], "high": meta["kin_stats"]["high"]}
            calibrated = meta.get("kin_units") == "rad"
            span = [b - a if calibrated and a is not None and b is not None else None
                    for a, b in zip(anchors["low"], anchors["high"], strict=True)]
        labels = self.normalizer.kin(kin, anchors).astype(np.float32)
        return labels, {"kin_anchors_used": anchors, "kin_span": span, "kin_correction": kin_correction}

    def resample_emg(self, session):
        session.emg = resample(session.emg, session.fs, self.fs)
        session.fs = self.fs
        return session

    def filter_emg(self, session, mains_hz):
        mains = mains_hz if self.notch else None
        session.emg = causal_filter(session.emg, self.fs, self.highpass, mains)
        return session

    def resample_labels(self, session):
        if session.kin is None:
            session.kin = np.full((len(session.emg) // self.emg_per_label, N_JOINTS), np.nan, np.float32)
        else:
            session.kin = resample_kin(
                session.kin,
                session.kin_fs,
                self.label_fs,
                session.segments,
                self.kin_lowpass,
                self.kin_max_gap_s,
                self.kin_max_repeat_s,
            )

        if session.stimulus is None:
            session.stimulus = np.full(len(session.kin), -1, np.int16)
        else:
            session.stimulus = pick_nearest(session.stimulus, session.kin_fs, self.label_fs).astype(np.int16)

        session.segments = [math.ceil(start * self.label_fs / session.kin_fs) for start in session.segments]
        session.kin_fs = self.label_fs
        return session

    def align_labels(self, session, kin_lag_s):
        lag = round(kin_lag_s * self.label_fs)  # > 0: kin[k] shows the hand kin_lag_s after its timestamp
        if lag and len(session.segments) > 1:
            raise ValueError("kin_lag_s would shift the joins of the EMG and the labels apart")
        if lag > 0:
            session.emg = session.emg[lag * self.emg_per_label :]
        elif lag < 0:
            session.kin = session.kin[-lag:]
            session.stimulus = session.stimulus[-lag:]

        n = min(len(session.emg) // self.emg_per_label, len(session.kin), len(session.stimulus))
        session.emg = session.emg[: n * self.emg_per_label]
        session.kin = session.kin[:n]
        session.stimulus = session.stimulus[:n]
        session.segments = [start for start in session.segments if start < n]
        return session

    def drop_settling(self, session):
        """No label for the first settle_s of every segment: the causal high-pass rings after each start or join."""
        n = round(self.settle_s * self.label_fs)
        for start in session.segments:
            session.kin[start : start + n] = np.nan
        return session

    def add_stats(self, session):
        """The normalization anchors: meta emg_stats (per channel), kin_stats (per joint)."""
        session.info["emg_stats"] = self.normalizer.emg_stats(session.emg)
        session.info["kin_stats"] = self.normalizer.kin_stats(session.kin)
        return session

    def to_virtual(self, emg: np.ndarray, meta: dict, placement: dict | None = None) -> tuple[np.ndarray, dict]:
        """The EMG / active level on the virtual band (T, H * A), each virtual channel / its own active level (meta
        virtual_stats); virtual electrodes no real one covers stay 0. placement: as prepare."""
        array, turn = self.virtual_array, {}
        if placement is not None:
            array = array.at(placement["z"])
            turn = {"rotation": placement["rotation_deg"], "mirror": placement["mirror"]}
        positions = array.inputs(ElectrodeLayout.from_meta(meta))
        virtual = array(self.normalizer.emg(emg, meta["emg_stats"]), positions, **turn).reshape(len(emg), -1)
        stats = self.normalizer.emg_stats(virtual)
        info = {
            "virtual_stats": stats,
            "virtual_covered": array.covered(positions, **turn).ravel().tolist(),
            "placement": placement,
            "n_virtual": virtual.shape[1],
        }
        return self.normalizer.emg(virtual, stats), info
