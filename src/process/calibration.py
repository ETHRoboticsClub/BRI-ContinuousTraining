"""The calibration baseline: where every band sits on the forearm, from the movements it was calibrated with.

A session's calibration: for each movement of config/calibration.yaml it holds (rest, fist, wrist flexion, ...), the
covariance of its real EMG (each channel / its active level). Any placement of the band (ring height z, rotation,
mirror) then gives the log power of every virtual electrode of the calibration ring for each movement, exactly: the
virtual EMG is linear in the real one. Compared up to a gain per virtual electrode (centred over the movements) and per
movement (centred around the ring), so only the spatial shape counts, whatever the electrode contact.

The baseline: per movement its pattern around the forearm (log power - rest, n_angles values), the mean over the train
sessions once aligned, every dataset weighing alike (config weight). Alignment: every session matched to the templates
over all placements, the templates averaged again, until it settles. Then trimmed (config trim_z): a session that
agrees with the templates far less than the rest of its dataset (robust z of its score) leaves the templates, the
others are matched again, until none leaves; trimmed sessions are still placed and built, they only do not shape the
reference. Last, the frame is turned (and reflected) so that wrist flexion - extension points palmar (0 deg) and
radial - ulnar deviation radial (+90 deg). On the chip: record the movements, compute the same patterns for
every candidate rotation, keep the best match (`scores`)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.electrodes import FOREARM_LENGTH_CM, ElectrodeLayout
from src.data.gestures import to_shared, vocabulary
from src.data.joints import JOINT_INDEX
from src.process.filters import runs
from src.process.normalize import Normalizer
from src.process.virtual_array import VirtualArray

CONFIG = Path(__file__).parent / "config" / "calibration.yaml"
FINGER_FLEXION = [JOINT_INDEX[f"{f}_{j}_flex"] for f in ("index", "middle", "ring", "pinky") for j in ("mcp", "pip")]
EPS = 1e-12


def load_config(path: Path = CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    unknown = sorted({g for gs in config["actions"].values() for g in gs} - set(vocabulary()))
    if unknown:
        raise ValueError(f"{path}: gestures not in the vocabulary: {unknown}")
    return config


# --- a session's calibration ---------------------------------------------------------------------------------------


def in_state(mask: np.ndarray, flexion: np.ndarray, closed: bool, min_range: float) -> np.ndarray:
    """Every run of a cue -> its frames past the middle of the run's finger flexion, towards closed or open. A run
    whose flexion changes less than min_range is held throughout (or the glove missed it): kept whole."""
    out = mask.copy()
    for a, b in runs(mask):
        f = flexion[a:b]
        if not np.isfinite(f).any() or np.nanmax(f) - np.nanmin(f) < min_range:
            continue
        middle = (np.nanmax(f) + np.nanmin(f)) / 2
        with np.errstate(invalid="ignore"):
            out[a:b] = f >= middle if closed else f <= middle
    return out


def action_frames(gesture: np.ndarray, kin: np.ndarray, meta: dict, config: dict) -> dict[str, np.ndarray]:
    """Movement -> (T,) bool: its held frames (edge_s off both ends), when at least min_s. From the cues, or without
    cues from the joints (config kinematic). With both, a fist or hand-open cue keeps only the frames where the hand
    is in that state (a cue can span the whole move there and back: NinaPro DB8)."""
    names, fs = vocabulary(), meta["label_fs"]
    flexion = None
    if meta.get("kin_stats") and np.isfinite(kin).any():
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # unlabelled frames
            flexion = np.nanmean(Normalizer.kin(kin, meta["kin_stats"])[:, FINGER_FLEXION], axis=1)
    if (gesture >= 0).any():
        masks = {a: np.isin(gesture, [names.index(g) for g in gs]) for a, gs in config["actions"].items()}
        if flexion is not None:
            for action, closed in (("fist", True), ("hand_open", False)):
                masks[action] = in_state(masks[action], flexion, closed, config["kinematic"]["min_range"])
    elif flexion is not None:
        masks = {}
        still = np.abs(np.gradient(flexion)) * fs <= config["kinematic"]["still_per_s"]
        for action, (low, high) in config["kinematic"]["actions"].items():
            masks[action] = still & (flexion >= (-np.inf if low is None else low))
            masks[action] &= flexion <= (np.inf if high is None else high)
    else:
        return {}
    edge, out = round(config["edge_s"] * fs), {}
    for action, mask in masks.items():
        held = np.zeros_like(mask)
        for a, b in runs(mask):
            held[a + edge : b - edge] = True
        if held.sum() >= config["min_s"] * fs:
            out[action] = held
    return out


def session_statistics(folder: Path, cues: dict, config: dict) -> dict:
    """An interim session -> its calibration: key, dataset, subject, group (dataset, and the left arms apart: a left
    arm is a right one mirrored), intact, ring positions (C, 3), active level per channel,
    covariances {movement: (C, C)} of the EMG / active level over its held frames."""
    meta = json.loads((folder / "meta.json").read_text())
    r = meta["fs"] // meta["label_fs"]
    emg = Normalizer.emg(np.load(folder / "emg.npy"), meta["emg_stats"])
    gesture = to_shared(np.load(folder / "stimulus.npy"), cues)
    frames = action_frames(gesture, np.load(folder / "kin.npy"), meta, config)
    n = min(len(emg) // r, len(gesture))
    covariances = {}
    for action, mask in frames.items():
        x = emg[: n * r].reshape(n, r, -1)[mask[:n]].reshape(-1, emg.shape[1]).astype(np.float64)
        covariances[action] = x.T @ x / len(x)
    return {
        "key": meta["key"], "dataset": meta["dataset"], "subject": meta["subject"],
        "group": meta["dataset"] + (" (left)" if meta.get("hand") == "left" else ""),
        "intact": meta.get("condition") == "intact",
        "positions": VirtualArray.load().inputs(ElectrodeLayout.from_meta(meta)),
        "active": np.asarray(meta["emg_stats"]["active"], float), "covariances": covariances,
    }


# --- placements ------------------------------------------------------------------------------------------------------


def ring_height(sessions: list[dict], array: VirtualArray, tie: float) -> float:
    """Where a dataset's ring goes: its ring of largest amplitude (median active level, relative to the session's
    strongest ring, over its sessions); between two adjacent rings when within `tie` of each other and at most
    reach_cm apart (both feed it)."""
    positions = sessions[0]["positions"]
    zs = np.unique(np.round(positions[np.isfinite(positions[:, 1]), 1], 4))
    if len(zs) == 1:
        return float(zs[0])
    amplitude = []
    for s in sessions:
        per_ring = np.array([np.median(s["active"][np.isclose(positions[:, 1], z, atol=1e-3)]) for z in zs])
        amplitude.append(per_ring / per_ring.max())
    amplitude = np.median(amplitude, axis=0)
    best = int(amplitude.argmax())
    for other in (best - 1, best + 1):
        close = 0 <= other < len(zs) and abs(zs[other] - zs[best]) * FOREARM_LENGTH_CM <= array.reach_cm
        if close and amplitude[other] >= (1 - tie) * amplitude[best]:
            return float((zs[best] + zs[other]) / 2)
    return float(zs[best])


def candidates(config: dict, mirrors=(False, True)) -> list[tuple[float, bool]]:
    return [(float(rot), m) for m in mirrors for rot in np.arange(0, 360, config["rotation_step_deg"])]


_MATRICES = {}


def placement_matrices(positions: np.ndarray, array: VirtualArray, z: float, placements: list[tuple[float, bool]]):
    """(N, A, C) the calibration ring's matrix for each placement, (N, A) covered; cached per electrode layout."""
    key = (positions.tobytes(), z, tuple(placements))
    if key not in _MATRICES:
        ring = array.at(z)
        _MATRICES[key] = (np.stack([ring.matrix(positions, rotation=rot, mirror=m) for rot, m in placements]),
                          np.stack([ring.covered(positions, rot, m).ravel() for rot, m in placements]))
    return _MATRICES[key]


def log_power(session: dict, array: VirtualArray, z: float, placements: list[tuple[float, bool]], actions: list[str]):
    """(N, k, A) log power of the calibration ring for each placement (rotation, mirror) and movement, and (N, A)
    which virtual electrodes are covered (0 where not)."""
    matrices, covered = placement_matrices(session["positions"], array, z, placements)
    sigma = np.stack([session["covariances"][a] for a in actions])
    power = ((matrices[:, None] @ sigma[None]) * matrices[:, None]).sum(-1)  # (N, k, A): m_a . sigma_k m_a
    return np.where(covered[:, None], np.log(np.maximum(power, EPS)), 0.0).astype(np.float32), covered


def shapes(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N, k, A) log power -> its spatial shape: centred over the movements (a gain per electrode) and around the
    valid electrodes (a level per movement); 0 where not valid (N, A)."""
    x = x - x.mean(axis=1, keepdims=True)
    w = valid[:, None, :]
    x = x - (x * w).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1)
    return x * w


def scores(x: np.ndarray, covered: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """(N,) correlation of each placement's shapes (x (N, k, A), covered (N, A)) with the templates' (k, A) of the
    same movements (NaN: unknown there); NaN with fewer than two known movements or half the ring."""
    known = np.isfinite(templates).any(axis=1)
    x, templates = x[:, known], templates[known]
    valid = covered & np.isfinite(templates).all(axis=0)
    if len(templates) < 2:
        return np.full(len(x), np.nan)
    a = shapes(x, valid)
    b = shapes(np.broadcast_to(np.nan_to_num(templates), x.shape), valid)
    r = (a * b).sum((1, 2)) / np.sqrt((a**2).sum((1, 2)) * (b**2).sum((1, 2)) + EPS)
    return np.where(valid.sum(-1) >= x.shape[-1] / 2, r, np.nan)


class GridBatch:
    """Many sessions evaluated over the same placements, stacked (sessions, placements, movements, angles) with a mask
    of the movements each holds, so `scores` and `templates` run on all of them at once: the alignment repeats them
    every round. On the GPU when there is one.

    `scores` without forming the templates' shapes for every session and placement: `shapes` centres over the
    compared movements and then over the valid angles, together an orthogonal projection P of those entries. So
    sum(P(x) * P(t)) = sum(P(x) * t), and |P(t)|^2 = sum t^2 - (row sums)^2 / angles - (column sums)^2 / movements
    + total^2 / (movements * angles), every sum over the compared entries: small matrix products. P(x) depends on the
    session and on where the templates are known only, so it is kept from one round to the next."""

    CHUNK = 128  # sessions per step when P(x) is formed (bounds memory)

    def __init__(self, evaluated: list[tuple[list[str], np.ndarray, np.ndarray]], actions: list[str],
                 groups: list | None = None):
        """groups: per session its group (dataset): `templates` weighs every group alike; None: every session."""
        n, a = evaluated[0][1].shape[0], evaluated[0][1].shape[-1]
        x = np.zeros((len(evaluated), n, len(actions), a), np.float32)  # log_power's precision
        held = np.zeros((len(evaluated), len(actions)), bool)
        for i, (names, xi, _) in enumerate(evaluated):
            index = [actions.index(name) for name in names]
            x[i][:, index] = xi
            held[i, index] = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.x = torch.as_tensor(x, device=self.device)
        self.covered = torch.as_tensor(np.stack([e[2] for e in evaluated]), device=self.device)
        self.held = torch.as_tensor(held, device=self.device)
        self.rest = actions.index("rest")
        codes = np.unique(groups, return_inverse=True)[1] if groups is not None else np.arange(len(evaluated))
        self.groups = torch.as_tensor(codes, device=self.device)
        self._known, self._projected = None, None

    def _project(self, known: torch.Tensor):
        """For the templates' known entries: the compared movements (S, K), valid angles (S, N, A), P(x), |P(x)|^2."""
        m = self.held & known.any(dim=1)
        angles = ~((~known)[None] & m[:, :, None]).any(dim=1)  # every compared template known there
        valid = self.covered & angles[:, None, :]
        count = m.sum(dim=1)
        px, norm = torch.empty_like(self.x), torch.empty(valid.shape[:2], dtype=torch.float64, device=self.device)
        for i in range(0, len(self.x), self.CHUNK):  # `shapes`
            part = slice(i, i + self.CHUNK)
            mk, w = m[part, None, :, None], valid[part, :, None, :]
            y = self.x[part] * mk
            y = (y - y.sum(dim=2, keepdim=True) / count[part].clamp(min=1)[:, None, None, None]) * mk
            y = (y - (y * w).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True).clamp(min=1)) * w
            px[part], norm[part] = y, (y.double() ** 2).sum(dim=(2, 3))
        return m.double(), valid.double(), count.double(), px, norm

    def scores(self, templates: np.ndarray) -> np.ndarray:
        """(sessions, placements): `scores` of every session against the templates of its movements."""
        t = torch.as_tensor(templates, dtype=torch.float64, device=self.device)
        known = torch.isfinite(t)
        if self._known is None or not torch.equal(known, self._known):
            self._known, self._projected = known, self._project(known)
        m, w, count, px, norm = self._projected
        t = torch.nan_to_num(t)
        dot = torch.einsum("snka,ka->sn", px, t.float()).double()
        rows = torch.einsum("sna,ka->snk", w, t)  # each movement's sum over the valid angles
        squares = torch.einsum("sna,ka,sk->sn", w, t**2, m)
        columns = torch.einsum("sk,ka->sa", m, t)  # each angle's sum over the compared movements
        total = torch.einsum("snk,sk->sn", rows, m)
        angles = w.sum(dim=-1)
        t_norm = (squares - torch.einsum("snk,sk->sn", rows**2, m) / angles.clamp(min=1)
                  - torch.einsum("sna,sa->sn", w, columns**2) / count.clamp(min=1)[:, None]
                  + total**2 / (count[:, None] * angles).clamp(min=1))
        r = dot / torch.sqrt(norm * t_norm.clamp(min=0) + EPS)
        ok = (angles >= self.x.shape[-1] / 2) & (count >= 2)[:, None]
        return torch.where(ok, r, torch.nan).cpu().numpy()

    def templates(self, at: dict[int, int]) -> np.ndarray:
        """`mean_templates` of the sessions at[i] (session -> placement index): each one's `relative` pattern there,
        every group weighing alike (each session 1 / its group's sessions among them)."""
        index = torch.as_tensor(list(at), device=self.device)
        held = self.held[index] & self.held[index, self.rest][:, None]  # `relative`: {} without rest
        if not held.any():
            raise ValueError("no train session holds rest and another calibration movement")
        n = torch.as_tensor(list(at.values()), device=self.device)
        x, covered = self.x[index, n].double(), self.covered[index, n]  # (S, K, A), (S, A)
        d = x - x[:, self.rest : self.rest + 1]
        w = covered[:, None, :].to(d.dtype)
        d = d - (d * w).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True).clamp(min=1)
        both = held[:, :, None] & covered[:, None, :]  # the values `relative` keeps
        size = both.sum(dim=(1, 2)).clamp(min=1)[:, None, None]
        centre = torch.where(both, d, 0).sum(dim=(1, 2), keepdim=True) / size
        sd = torch.sqrt(torch.where(both, (d - centre) ** 2, 0).sum(dim=(1, 2), keepdim=True) / size)
        groups = self.groups[index]
        w = (1.0 / torch.bincount(groups).double())[groups][:, None, None]  # (S, 1, 1)
        known = both & torch.isfinite(d)
        total = torch.where(known, d / (sd + EPS) * w, 0).sum(dim=0)
        weight = torch.where(known, w, 0).sum(dim=0)
        return torch.where(weight > 0, total / weight.clamp(min=EPS), torch.nan).cpu().numpy()


def above_rest(x: np.ndarray, covered: np.ndarray, actions: list[str]) -> dict[str, np.ndarray]:
    """One placement's log power (k, A) -> each movement's power over rest at every virtual electrode, in dB; NaN
    where not covered. {} without rest."""
    if "rest" not in actions:
        return {}
    d = (x - x[actions.index("rest")]) * 10 / np.log(10)
    d[:, ~covered] = np.nan
    return dict(zip(actions, d, strict=True))


def relative(x: np.ndarray, covered: np.ndarray, actions: list[str]) -> dict[str, np.ndarray]:
    """One placement's log power (k, A) -> each movement - rest, centred around the ring, scaled to unit sd over all;
    NaN where not covered. {} without rest."""
    if "rest" not in actions:
        return {}
    d = x - x[actions.index("rest")]
    d = d - d[:, covered].mean(axis=1, keepdims=True)
    d = d / (d[:, covered].std() + EPS)
    d[:, ~covered] = np.nan
    return dict(zip(actions, d, strict=True))


def mean_templates(patterns: list[dict], actions: list[str], groups: list | None = None) -> np.ndarray:
    """(n_actions, A) the mean pattern of every movement (NaN: no session has it). groups: per pattern its group
    (dataset): every group weighs alike (each pattern 1 / its group's patterns); None: every pattern alike."""
    if not patterns:
        raise ValueError("no train session holds rest and another calibration movement")
    groups = list(range(len(patterns))) if groups is None else list(groups)
    counts = {g: groups.count(g) for g in groups}
    weights = np.array([1 / counts[g] for g in groups])
    out = []
    for a in actions:
        rows = [i for i, p in enumerate(patterns) if a in p]
        if not rows:
            out.append(np.full(len(patterns[0]["rest"]), np.nan))
            continue
        xs, w = np.array([patterns[i][a] for i in rows]), weights[rows][:, None]
        known = np.isfinite(xs)
        weight = (w * known).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):  # angles no session covers
            out.append(np.where(weight > 0, (np.nan_to_num(xs) * w).sum(axis=0) / weight, np.nan))
    return np.array(out)


def direction(pattern: np.ndarray, angles: np.ndarray) -> float:
    """Where a pattern around the ring points: the phase of its first harmonic (deg)."""
    ok = np.isfinite(pattern)
    return float(np.degrees(np.angle((pattern[ok] * np.exp(1j * np.radians(angles[ok]))).sum())) % 360)


def circular(degrees: float) -> float:
    """|angle| folded into 0-180."""
    return abs((degrees + 180) % 360 - 180)


def compose(placement: tuple[float, bool], frame: tuple[float, bool]) -> tuple[float, bool]:
    """A placement (rotation, mirror: angle -> +-angle + rotation) followed by the frame's."""
    (rot, m), (frot, fm) = placement, frame
    return float(((-rot if fm else rot) + frot) % 360), m != fm


# --- the baseline ----------------------------------------------------------------------------------------------------


class Calibration:
    def __init__(self, config: dict | None = None, array: VirtualArray | None = None):
        self.config = config or load_config()
        self.actions = list(self.config["actions"])
        self.array = (array or VirtualArray.load()).with_angles(self.config["n_angles"])

    def evaluate(self, session: dict, z: float, placements: list[tuple[float, bool]]):
        actions = [a for a in self.actions if a in session["covariances"]]
        x, covered = log_power(session, self.array, z, placements, actions)
        return actions, x, covered

    def match(self, session: dict, z: float, templates: np.ndarray, placements: list[tuple[float, bool]]) -> np.ndarray:
        if len(session["covariances"]) < 2:  # nothing to match: no placement of its own
            return np.full(len(placements), np.nan)
        actions, x, covered = self.evaluate(session, z, placements)
        return scores(x, covered, templates[[self.actions.index(a) for a in actions]])

    def weighting(self, sessions: list[dict]) -> list | None:
        """The groups `templates` weigh alike (config weight: dataset), or None (session: every session alike)."""
        return [s["dataset"] for s in sessions] if self.config.get("weight", "dataset") == "dataset" else None

    def templates_at(self, sessions: list[dict], heights: dict, placements: dict) -> np.ndarray:
        patterns, used = [], []
        for s in sessions:
            if s["key"] in placements:
                actions, x, covered = self.evaluate(s, heights[s["dataset"]], [placements[s["key"]]])
                pattern = relative(x[0], covered[0], actions)
                if pattern:
                    patterns.append(pattern)
                    used.append(s)
        groups = self.weighting(used)
        return mean_templates(patterns, self.actions, groups)

    def patterns(self, session: dict, placement: dict, shape: bool = False) -> dict[str, np.ndarray]:
        """A session's movements at its placement ({z, rotation_deg, mirror}): power over rest per virtual electrode
        (dB), or with shape the pattern the baseline holds (centred, unit sd)."""
        if "rest" not in session["covariances"]:
            return {}
        turn = [(placement["rotation_deg"], placement["mirror"])]
        actions, x, covered = self.evaluate(session, placement["z"], turn)
        return (relative if shape else above_rest)(x[0], covered[0], actions)

    def align(self, sessions: list[dict], heights: dict) -> tuple[np.ndarray, dict]:
        """Group alignment over the train sessions: templates in an arbitrary frame, each session's placement. Seeded
        from each of the `seeds` sessions with the most movements; the alignment with the best mean score is kept."""
        grid = candidates(self.config)
        batch = GridBatch([self.evaluate(s, heights[s["dataset"]], grid) for s in sessions], self.actions,
                          self.weighting(sessions))
        templates, at = self._align(batch, sessions)
        return templates, {sessions[i]["key"]: grid[n] for i, n in at.items()}

    def _align(self, batch: "GridBatch", sessions: list[dict]) -> tuple[np.ndarray, dict[int, int]]:
        """`align` on a GridBatch of the sessions: (templates, session index -> placement index in the grid)."""
        start = candidates(self.config).index((0.0, False))  # the first session sets the frame, as it is
        ranked = sorted((i for i, s in enumerate(sessions) if "rest" in s["covariances"]),
                        key=lambda i: -len(sessions[i]["covariances"]))
        best = (-np.inf, None, None)
        for first in ranked[: self.config["seeds"]]:
            at = {first: start}  # session -> placement (index in grid)
            templates = batch.templates(at)
            for _ in range(self.config["iterations"]):
                r = batch.scores(templates)
                found = np.flatnonzero(np.isfinite(r).any(axis=1))
                new = dict(zip(found.tolist(), np.nanargmax(r[found], axis=1).tolist(), strict=True))
                total = np.nanmax(r[found], axis=1)
                settled, at = new == at, new
                templates = batch.templates(at)
                if settled:
                    break
            if np.mean(total) > best[0]:
                best = (np.mean(total), templates, dict(at))
        return best[1], best[2]

    def trim(self, batch: "GridBatch", sessions: list[dict], at: dict[int, int]):
        """The baseline from consistent, confidently placed sessions. Each round, the templates of the kept sessions,
        every kept session matched to them again (its best placement) and scored there; a session leaves when
          score   its score is below baseline_min_score, or
          margin  its lead over any placement >= 45 deg away is below baseline_min_margin (an ambiguous placement), or
          z       its score lies more than trim_z robust sd (1.4826 MAD) below the median of its group (dataset, hand),
                  groups with fewer than trim_min_sessions scores excepted.
        Until none leaves, at most trim_rounds rounds (each criterion off when null).
        Returns (templates, kept at, rows: per scored session key, group, score, margin, z, kept, round it left, why)."""
        c, at, left, why = self.config, dict(at), {}, {}
        z_max, min_score, min_margin = c.get("trim_z"), c.get("baseline_min_score"), c.get("baseline_min_margin")
        rotations = np.array([rot for rot, _ in candidates(c)])
        active = any(v is not None for v in (z_max, min_score, min_margin))
        scored, margin = {}, {}
        for round_ in range(1, (c.get("trim_rounds") or 0) + 1 if active else 1):
            templates = batch.templates(at)
            r = batch.scores(templates)
            scored, margin = {}, {}
            for i in at:
                if np.isfinite(r[i]).any():
                    at[i] = int(np.nanargmax(r[i]))
                    scored[i] = float(r[i, at[i]])
                    far = np.abs((rotations - rotations[at[i]] + 180) % 360 - 180) >= 45
                    margin[i] = scored[i] - float(np.nanmax(r[i][far])) if np.isfinite(r[i][far]).any() else np.nan
            out = {}
            if min_score is not None:
                out |= {i: "score" for i in scored if scored[i] < min_score}
            if min_margin is not None:
                out |= {i: "margin" for i in scored if i not in out and margin[i] < min_margin}
            if z_max is not None:
                for group in {sessions[i]["group"] for i in scored}:
                    members = [i for i in scored if sessions[i]["group"] == group]
                    values = np.array([scored[i] for i in members])
                    mad = 1.4826 * np.median(np.abs(values - np.median(values)))
                    if len(members) < c.get("trim_min_sessions", 5) or mad <= 0:
                        continue
                    z = (values - np.median(values)) / mad
                    out |= {i: "z" for i, zi in zip(members, z, strict=True) if zi < -z_max and i not in out}
            if not out or len(out) == len(at):  # none left, or none would stay
                break
            for i, reason in out.items():
                left[i], why[i] = round_, reason
                del at[i]
        templates = batch.templates(at)
        rows = []
        for group in {sessions[i]["group"] for i in scored} | {sessions[i]["group"] for i in left}:
            members = [i for i in scored if i not in left and sessions[i]["group"] == group]  # not one left last round
            values = np.array([scored[i] for i in members]) if members else np.array([])
            med = np.median(values) if len(values) else np.nan
            mad = 1.4826 * np.median(np.abs(values - med)) if len(values) else np.nan
            for i in members:
                rows.append({"key": sessions[i]["key"], "group": group, "baseline_score": scored[i],
                             "baseline_margin": margin[i], "baseline_z": (scored[i] - med) / mad if mad > 0 else np.nan,
                             "in_baseline": True, "trimmed_round": 0, "trim_reason": None})
            rows += [{"key": sessions[i]["key"], "group": group, "baseline_score": np.nan, "baseline_margin": np.nan,
                      "baseline_z": np.nan, "in_baseline": False, "trimmed_round": left[i], "trim_reason": why[i]}
                     for i in left if sessions[i]["group"] == group]
        rows += [{"key": sessions[i]["key"], "group": sessions[i]["group"], "baseline_score": np.nan,
                  "baseline_margin": np.nan, "baseline_z": np.nan, "in_baseline": True, "trimmed_round": 0,
                  "trim_reason": None} for i in at if i not in scored]
        return templates, at, pd.DataFrame(rows, columns=["key", "group", "baseline_score", "baseline_margin",
                                                          "baseline_z", "in_baseline", "trimmed_round", "trim_reason"])

    def frame(self, templates: np.ndarray) -> tuple[float, bool]:
        """The frame placement that puts the anchors where the anatomy does (palmar 0, radial +90)."""
        angles, index = self.array.angles, self.actions.index
        palmar, radial = self.config["anchors"]["palmar"], self.config["anchors"]["radial"]
        towards = direction(templates[index(palmar[0])] - templates[index(palmar[1])], angles)
        side = direction(templates[index(radial[0])] - templates[index(radial[1])], angles)
        mirror = np.sin(np.radians(side - towards)) < 0  # radial must lie +90 from palmar
        return float((towards if mirror else -towards) % 360), bool(mirror)

    def free_matches(self, sessions: list[dict], heights: dict, templates: np.ndarray, train: set[str]):
        """Per session its best placement over all of them: score, margin (over any placement >= 45 deg away),
        confident (min_score, min_margin); and its score at every placement {key: (N,)}."""
        grid, rows, curves = candidates(self.config), [], {}
        matched = [s for s in sessions if len(s["covariances"]) >= 2]  # `match`: else nothing to match
        batch = GridBatch([self.evaluate(s, heights[s["dataset"]], grid) for s in matched], self.actions)
        found = dict(zip((s["key"] for s in matched), batch.scores(templates), strict=True))
        for s in sessions:
            r = curves[s["key"]] = found.get(s["key"], np.full(len(grid), np.nan))
            row = {"key": s["key"], "dataset": s["dataset"], "group": s["group"], "subject": s["subject"],
                   "split": "train" if s["key"] in train else "test", "actions": ",".join(sorted(s["covariances"])),
                   "score": np.nan, "margin": np.nan, "free_rotation": np.nan, "free_mirror": False}
            if np.isfinite(r).any():
                best = int(np.nanargmax(r))
                far = [i for i, (rot, _) in enumerate(grid) if circular(rot - grid[best][0]) >= 45]
                row |= {"score": r[best], "margin": r[best] - np.nanmax(r[far]), "free_rotation": grid[best][0],
                        "free_mirror": grid[best][1]}
            rows.append(row)
        table = pd.DataFrame(rows)
        c = self.config
        table["confident"] = (table["score"] >= c["min_score"]) & (table["margin"] >= c["min_margin"])
        return table, curves

    def group_placements(self, table: pd.DataFrame, curves: dict, heights: dict) -> pd.DataFrame:
        """Per group (a dataset, its left arms apart): the placement whose score summed over its train sessions is
        the best (weak sessions add up rather than being outvoted), and how many confident sessions agree with it
        (same mirror, within 45 deg). No train session with a score: not turned (source none)."""
        grid, rows = candidates(self.config), []
        for name, group in table.groupby("group"):
            train = group[(group["split"] == "train") & group["score"].notna()]
            total = np.nansum([curves[k] for k in train["key"]], axis=0) if len(train) else np.zeros(len(grid))
            rotation, mirror = grid[int(np.argmax(total))] if len(train) else (0.0, False)
            sure = train[train["confident"]]
            off = np.abs((sure["free_rotation"].to_numpy(float) - rotation + 180) % 360 - 180)
            agree = (sure["free_mirror"].to_numpy() == mirror) & (off <= 45)
            rows.append({
                "group": name, "dataset": group["dataset"].iloc[0], "z": heights[group["dataset"].iloc[0]],
                "rotation_deg": rotation, "mirror": mirror, "sessions": len(group),
                "calibrated": int(group["score"].notna().sum()), "confident": int(group["confident"].sum()),
                "agree": f"{int(agree.sum())}/{len(sure)}", "mean_score": float(np.max(total) / max(len(train), 1)),
                "source": "sessions" if len(train) else "none",
            })
        groups = pd.DataFrame(rows).set_index("group")
        for name, g in groups.iterrows():
            if g["dataset"] in self.documented:  # the layout's angles are anatomical (dataset config): as they are
                train = table[(table["group"] == name) & (table["split"] == "train") & table["score"].notna()]
                at = grid.index((0.0, False))
                scores = [curves[k][at] for k in train["key"]]
                groups.loc[name, ["rotation_deg", "mirror", "source"]] = [0.0, False, "documented"]
                groups.loc[name, "mean_score"] = float(np.nanmean(scores)) if scores else np.nan
        return groups

    @property
    def documented(self) -> dict:
        """Dataset -> {deviation_deg}: placed as documented, not fitted (config documented)."""
        return self.config.get("documented") or {}

    def place(self, sessions: list[dict], heights: dict, templates: np.ndarray, train: set[str]):
        """Each session's placement: its own rotation (within max_deviation_deg of its group's, the group's mirror)
        when its free match is confident, else its group's; placed_score: its score there (NaN: nothing to match), what
        a training run can require (params min_placement_score). Returns (sessions table, groups table)."""
        c, by_key, grid = self.config, {s["key"]: s for s in sessions}, candidates(self.config)
        table, curves = self.free_matches(sessions, heights, templates, train)
        groups = self.group_placements(table, curves, heights)
        final = []
        for row in table.itertuples():
            d = groups.loc[row.group]
            placement, source = (d["rotation_deg"], d["mirror"]), "dataset" if d["source"] != "none" else "none"
            if d["source"] == "documented":
                source = "documented"
            deviation = self.documented.get(d["dataset"], {}).get("deviation_deg", c["max_deviation_deg"])
            if row.confident:
                near = [(rot, m) for rot, m in candidates(c, (bool(d["mirror"]),))
                        if circular(rot - d["rotation_deg"]) <= deviation]
                r = self.match(by_key[row.key], d["z"], templates, near)
                if np.isfinite(r).any() and np.nanmax(r) >= c["min_score"]:
                    placement, source = near[int(np.nanargmax(r))], "session"
            on_grid = (float(placement[0]) % 360, bool(placement[1]))
            placed = float(curves[row.key][grid.index(on_grid)]) if on_grid in grid else np.nan
            final.append({"z": d["z"], "rotation_deg": placement[0], "mirror": placement[1], "source": source,
                          "placed_score": placed})
        return pd.concat([table, pd.DataFrame(final)], axis=1), groups

    def fit(self, sessions: list[dict], train: set[str]):
        """The baseline from the intact train sessions (keys in `train`: amputees and damaged arms move differently),
        and every session's placement: (templates (n_actions, A), sessions table, groups table)."""
        sessions, by_dataset = sorted(sessions, key=lambda s: s["key"]), {}  # read in any order: the same fit
        for s in sessions:
            by_dataset.setdefault(s["dataset"], []).append(s)
        heights = {name: ring_height([s for s in group if s["key"] in train] or group, self.array, self.config[
            "ring_tie"]) for name, group in by_dataset.items()}
        train_sessions = [s for s in sessions if s["key"] in train and s["covariances"] and s["intact"]
                          and s["dataset"] not in self.documented]  # placed as documented: a check, not a template
        grid = candidates(self.config)
        batch = GridBatch([self.evaluate(s, heights[s["dataset"]], grid) for s in train_sessions], self.actions,
                          self.weighting(train_sessions))
        templates, at = self._align(batch, train_sessions)
        templates, at, trimmed = self.trim(batch, train_sessions, at)
        frame = self.frame(templates)
        placements = {train_sessions[i]["key"]: compose(grid[n], frame) for i, n in at.items()}
        baseline = [s for s in train_sessions if s["key"] in placements]
        templates = self.templates_at(baseline, heights, placements)
        table, groups = self.place(sessions, heights, templates, train)
        table = table.merge(trimmed.drop(columns="group"), on="key", how="left")
        table["in_baseline"] = table["in_baseline"].astype("boolean").fillna(False).astype(bool)
        counts = table[table["split"] == "train"].groupby("group")["in_baseline"]
        groups["in_baseline"] = counts.sum().reindex(groups.index).fillna(0).astype(int)
        groups["trimmed"] = table.groupby("group")["trimmed_round"].apply(lambda r: int((r > 0).sum()))
        return templates, table, groups

    def save(self, folder: Path, templates: np.ndarray, table: pd.DataFrame, groups: pd.DataFrame) -> None:
        """baseline.npy (n_actions, n_angles) float32 and baseline.json (what it is), placements.parquet (per session:
        z, rotation_deg, mirror, the build's input), groups.parquet (per dataset and hand)."""
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "baseline.npy", templates.astype(np.float32))
        about = {
            "actions": self.actions, "angles_deg": self.array.angles.tolist(),
            "pattern": "log power of each virtual electrode during the movement - at rest, centred around the ring, "
                       "unit sd; compare shapes only (calibration.scores)",
            "virtual_array": self.array.settings(), "config": self.config,
            "counts": {a: int(sum(a in xs.split(",") for xs in table.loc[table["split"] == "train", "actions"]))
                       for a in self.actions},
        }
        (folder / "baseline.json").write_text(json.dumps(about, indent=1))
        table.to_parquet(folder / "placements.parquet", index=False)
        groups.reset_index().to_parquet(folder / "groups.parquet", index=False)


def load_placements(folder: Path) -> dict[str, dict] | None:
    """Session key -> {z, rotation_deg, mirror} (scripts/calibration_baseline.py); None when not computed."""
    path = folder / "placements.parquet"
    if not path.exists():
        return None
    table = pd.read_parquet(path)
    return {row.key: {"z": float(row.z), "rotation_deg": float(row.rotation_deg), "mirror": bool(row.mirror)}
            for row in table.itertuples()}
