from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.signal import butter, sosfiltfilt

st.set_page_config(page_title="PHED 4136 | Gait Lab", layout="wide")

MODULES = [
    ("01", "Read the signals", "Points and analogs", "Build confidence reading C3D channels and deciding what each trace represents."),
    ("02", "Estimate CoM and inspect GRF", "Marker choice and force", "Make a defensible CoM-marker choice, then relate force-plate traces to contact."),
    ("03", "Prepare force data", "Scaling, baseline, filtering", "Choose and explain the processing steps applied to six force and moment channels."),
    ("04", "Find contact and interpret COP", "Foot strike, toe-off, COP", "Mark contact boundaries and explain how the COP path relates to the force data."),
    ("05", "View motion and coordinate systems", "3D markers and LCS", "Connect the moving marker model to pelvis and limb local coordinate systems."),
    ("06", "Interpret joint angles", "Ankle, knee, hip", "Relate angle components to anatomy, coordinate frames, and extraction sequence."),
    ("07", "Compare inverse dynamics", "Joint forces and moments", "Trace motion and external forces into joint results, then compare two trials."),
    ("08", "Relate EMG to gait", "Muscle activity and GRF", "Mark activation bursts and relate them to force-plate contacts and gait events."),
]
# Channel names as they appear in the course C3D files (e.g. p6_trial8.c3d).
FORCE_CHANNELS = [f"F{plate}{axis}" for plate in (1, 2) for axis in "XYZ"]
MOMENT_CHANNELS = [f"M{plate}{axis}" for plate in (1, 2) for axis in "XYZ"]
PLATE_CHANNELS = FORCE_CHANNELS + MOMENT_CHANNELS
# Defaults from the course script COP_final2.py / process_cop() and the instructor's answers of 2026-11-03:
# forces and moments both x -1000 (moments come out in N·m, COP in m); 4th-order zero-lag Butterworth
# (2nd order run forwards and backwards); 100 N foot strike / 60 N toe off; five foot strikes per foot.
# The fixed baseline windows are file-specific and land mid-stance on p6_trial8.c3d, so they are only a reference.
COURSE = {
    "force_scale": -1000.0,
    "moment_scale": -1000.0,
    "baseline_s": {"FP1": (6.6, 6.9), "FP2": (14.0, 14.25)},
    "cutoff_hz": 20,
    "filter_order": 2,
    "hs_threshold_n": 100.0,
    "to_threshold_n": 60.0,
}
CSV_FLOAT = "%.8g"
BUNDLE_FORMAT = "phed4136-learning-bundle"
SCHEMA_VERSION = 2
PREDICTIONS = ["Forward, from heel toward toe", "Backward, from toe toward heel", "Hardly at all"]
PALETTE = ["#116b68", "#d36b39", "#3f5d8a", "#8c4c63", "#71883f", "#72598e"]


def plate_channels(plate: str) -> list[str]:
    p = plate[-1]
    return [f"F{p}{axis}" for axis in "XYZ"] + [f"M{p}{axis}" for axis in "XYZ"]


def sample_rate(frame: pd.DataFrame) -> float:
    return 1 / float(np.median(np.diff(frame.time_s.to_numpy(dtype=float))))


# ---------------------------------------------------------------- synthetic demo trial

DEMO_CAL = np.diag([500.0, 500.0, 1000.0, 600000.0, 300000.0, 300000.0])  # N/V and N·mm/V, like the course plates
DEMO_PLATE_CENTRES = ((0.0, 0.1), (0.0, -0.1))  # metres; plate 1 under the left foot, split-belt style
DEMO_PLATE_HALF = (0.9, 0.09)  # half length (X) and half width (Y), metres
DEMO_STRIDE, DEMO_STANCE, DEMO_BELT = 1.05, 0.62, 1.2  # s, s, m/s
DEMO_OFFSETS = {"L": 0.18, "R": 0.70}  # time of the first foot strike of each foot
COURSE_MARKERS = ["SACR", "LGTR", "RGTR", "LTH1", "LTH2", "LTH3", "LSH1", "LSH2", "LSH3", "LCAL", "L5TH", "LLML", "RTH1", "RTH2", "RTH3",
                  "RSH1", "RSH2", "RSH3", "RCAL", "R5TH", "RLML", "LASI", "RASI", "LLEP", "LMEP", "LMML", "RLEP", "RMEP", "RMML"]


def demo_stance(t: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Stance progress s (0 at foot strike, 1 at toe off; >1 in swing) and the swing fraction (0–1)."""
    phase = (t - DEMO_OFFSETS[side]) % DEMO_STRIDE
    return phase / DEMO_STANCE, np.clip((phase - DEMO_STANCE) / (DEMO_STRIDE - DEMO_STANCE), 0, 1)


def demo_markers(t: np.ndarray) -> dict[str, np.ndarray]:
    """Course marker set (metres, lab: walking +X, left +Y, up +Z) for a walker on a treadmill.

    The stance foot rides the belt backward; the swing foot comes forward; the knee is placed by
    two-link geometry. Synthetic: shaped to look like walking, not measured.
    """
    n, reach = t.size, DEMO_BELT * DEMO_STANCE / 2
    bob = 0.015 * np.cos(4 * np.pi * t / DEMO_STRIDE)
    out = {"SACR": np.column_stack([np.full(n, -0.13), np.zeros(n), 1.00 + bob])}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        s, swing = demo_stance(t, side)
        stance = s <= 1
        ax = np.where(stance, reach - 2 * reach * np.clip(s, 0, 1), -reach + 2 * reach * (1 - np.cos(np.pi * swing)) / 2)
        az = 0.08 + np.where(stance, 0.0, 0.10 * np.sin(np.pi * swing))
        ankle = np.column_stack([ax, np.full(n, sign * 0.09), az])
        hip = np.column_stack([np.zeros(n), np.full(n, sign * 0.09), 0.90 + bob])
        d = ankle - hip
        dist = np.minimum(np.linalg.norm(d, axis=1), 0.895)
        along = d / np.linalg.norm(d, axis=1, keepdims=True)
        bend = np.cross(along, np.array([0.0, 1.0, 0.0]))  # forward, perpendicular to the leg in the sagittal plane
        knee = hip + along * (dist / 2)[:, None] + bend * np.sqrt(np.maximum(0.45 ** 2 - (dist / 2) ** 2, 0))[:, None]
        lat = np.array([0.0, sign, 0.0])
        out[f"{side}ASI"] = np.column_stack([np.full(n, 0.07), np.full(n, sign * 0.12), 1.00 + bob])
        out[f"{side}GTR"] = hip + lat * 0.08 + [0, 0, -0.02]
        out[f"{side}LEP"], out[f"{side}MEP"] = knee + lat * 0.05, knee - lat * 0.05
        out[f"{side}LML"], out[f"{side}MML"] = ankle + lat * 0.035, ankle - lat * 0.035
        out[f"{side}CAL"] = ankle + [-0.06, 0, -0.04]
        out[f"{side}5TH"] = ankle + lat * 0.04 + [0.15, 0, -0.06]
        for seg, top, bottom in (("TH", hip, knee), ("SH", knee, ankle)):
            axis = (top - bottom) / np.linalg.norm(top - bottom, axis=1, keepdims=True)
            front = np.cross(np.array([0.0, 1.0, 0.0]), axis)
            middle = (top + bottom) / 2 + lat * 0.06
            # SH2 is the front marker on the left shank, SH3 on the right, so the course's shank recipe points Y forward on both sides
            first, second = (front, -front) if side == "L" else (-front, front)
            out[f"{side}{seg}1"] = middle + axis * 0.06
            out[f"{side}{seg}2"] = middle - axis * 0.03 + first * 0.03
            out[f"{side}{seg}3"] = middle - axis * 0.03 + second * 0.03
    return out


def demo_c3d() -> bytes:
    """Deterministic synthetic trial shaped like the course files; not measured biomechanics data.

    Like the course files, the force-plate channels are raw volts and the C3D carries each plate's
    calibration matrix and corners, and the walker is on a treadmill with one belt (plate) per foot.
    Plate axes: x = lab +X, y = lab −Y, z = down. Plate 1 carries the left foot and plate 2 the right.
    The COP rolls heel to toe under the foot while the belt carries the foot backward. The walker is
    off plate 1 during 6.48–7.53 s so the course baseline windows (6.6–6.9 s and 14.0–14.25 s) are quiet.
    """
    rng = np.random.default_rng(4136)
    fs, duration = 1200, 16.0
    t = np.arange(0, duration, 1 / fs)
    to_plate = np.diag([1.0, -1.0, -1.0])  # lab -> plate axes (its own inverse)
    feet = demo_markers(t)
    analogs, labels = [], []
    for plate, side in (("1", "L"), ("2", "R")):
        s, _ = demo_stance(t, side)
        on = s <= 1
        pulse = np.where(on, np.sin(np.pi * np.clip(s, 0, 1)) ** 1.5, 0.0)
        if plate == "1":
            pulse[(t >= 6.48) & (t < 7.53)] = 0
        on = pulse > 0
        grf = np.array([-80 * np.sin(2 * np.pi * s) * on * pulse ** 0.3, (25 if plate == "2" else -25) * np.sin(np.pi * s) * on, 720 * pulse])
        cx, cy = DEMO_PLATE_CENTRES[int(plate) - 1]
        heel = feet[f"{side}CAL"]
        cop_dx = heel[:, 0] + 0.02 + 0.18 * np.clip(s, 0, 1) - cx  # heel to toe along the foot, which rides the belt
        cop_dy = heel[:, 1] + 0.02 * np.sin(np.pi * np.clip(s, 0, 1)) * (1 if plate == "1" else -1) - cy
        moments = np.array([cop_dy * grf[2], -cop_dx * grf[2], 3 * np.sin(2 * np.pi * s) * on])  # N·m about the plate centre, lab axes
        wrench = np.vstack([to_plate @ grf, to_plate @ moments * 1000])  # reaction in plate axes; moments in N·mm
        volts = np.linalg.solve(DEMO_CAL, wrench)
        bias = np.array([25.0, -15.0, 400.0 if plate == "1" else 200.0, 2000.0, -1500.0, 500.0]) / np.diag(DEMO_CAL)  # plate offsets, in volts
        noise = np.array([12.0, 12.0, 12.0, 800.0, 800.0, 800.0]) / np.diag(DEMO_CAL)
        for row, name in enumerate(plate_channels(f"FP{plate}")):
            analogs.append(volts[row] + bias[row] + rng.normal(0, noise[row], t.size))
            labels.append(name)
    order = [labels.index(c) for c in PLATE_CHANNELS]
    analogs = [analogs[i] for i in order] + [np.sin(2 * np.pi * t)]
    labels = PLATE_CHANNELS + ["SYNC"]

    point_rate, ratio = 120, fs // 120
    pt = t[::ratio]
    walker = demo_markers(pt)
    points = np.ones((4, len(COURSE_MARKERS), pt.size))
    for j, name in enumerate(COURSE_MARKERS):
        points[:3, j] = (walker[name] * 1000 + rng.normal(0, 0.5, walker[name].shape)).T
    corners = np.zeros((3, 4, 2))
    hx, hy = DEMO_PLATE_HALF
    for k, (cx, cy) in enumerate(DEMO_PLATE_CENTRES):
        for i, (px, py) in enumerate(((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))):  # plate quadrants +x+y, -x+y, -x-y, +x-y
            corners[:, i, k] = [(cx + px) * 1000, (cy - py) * 1000, 0.0]
    c3d = ezc3d.c3d()
    c3d["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    c3d["parameters"]["POINT"]["RATE"]["value"] = [point_rate]
    c3d["parameters"]["POINT"]["LABELS"]["value"] = COURSE_MARKERS
    c3d["data"]["points"] = points
    c3d["parameters"]["ANALOG"]["RATE"]["value"] = [fs]
    c3d["parameters"]["ANALOG"]["LABELS"]["value"] = labels
    c3d["data"]["analogs"] = np.array(analogs).reshape(1, len(labels), -1)
    c3d.add_parameter("FORCE_PLATFORM", "TYPE", [4, 4])
    c3d.add_parameter("FORCE_PLATFORM", "CORNERS", corners)
    c3d.add_parameter("FORCE_PLATFORM", "ORIGIN", np.zeros((3, 2)))
    c3d.add_parameter("FORCE_PLATFORM", "CAL_MATRIX", np.repeat(DEMO_CAL[:, :, None], 2, axis=2))
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "trial_demo.c3d"
        c3d.write(str(path))
        return path.read_bytes()


# ---------------------------------------------------------------- reading and validating files

@st.cache_data(show_spinner=False, max_entries=8)
def c3d_tables(raw: bytes) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (markers, analogs, metadata) from C3D bytes. Raises ValueError for unusable files."""
    if not raw:
        raise ValueError("The file is empty.")
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "uploaded_trial.c3d"
        path.write_bytes(raw)
        try:
            c3d = ezc3d.c3d(str(path))
        except Exception as exc:
            raise ValueError("This file has a .c3d name but could not be read as a C3D file.") from exc
    points = c3d["data"]["points"]
    point_rate = float(c3d["header"]["points"]["frame_rate"])
    point_labels = [str(label).strip().replace(" ", "_") for label in c3d["parameters"]["POINT"]["LABELS"]["value"]]
    units_value = c3d["parameters"]["POINT"]["UNITS"]["value"]
    point_units = str(units_value[0]) if units_value else "unknown units"
    if points.ndim != 3 or points.shape[1] == 0 or point_rate <= 0 or not point_labels:
        raise ValueError("The C3D file needs point labels, marker samples, and a valid point sampling rate.")
    point_labels = point_labels[:points.shape[1]]
    marker_frame = {"time_s": np.arange(points.shape[2]) / point_rate}
    for index, label in enumerate(point_labels):
        for row, axis in enumerate("XYZW"):
            marker_frame[f"{label}_{axis}"] = points[row, index, :]
    analog_labels = [str(label).strip().replace(" ", "_") for label in c3d["parameters"]["ANALOG"]["LABELS"]["value"]]
    analog_data = c3d["data"]["analogs"]
    analog_rate = float(c3d["header"]["analogs"]["frame_rate"])
    if not analog_labels or analog_data.ndim != 3 or analog_data.shape[2] == 0 or analog_rate <= 0:
        raise ValueError("The C3D file needs analog channel labels and analog samples as well as marker data.")
    analog_frame = {"time_s": np.arange(analog_data.shape[2]) / analog_rate}
    for index, label in enumerate(analog_labels[:analog_data.shape[1]]):
        analog_frame[label if label not in analog_frame else f"{label}_{index}"] = analog_data[0, index, :]
    analog_units = c3d["parameters"]["ANALOG"].get("UNITS", {}).get("value", [])
    platforms = force_platforms(c3d, 1000.0 if point_units.strip().lower() == "mm" else 1.0)
    meta = {
        "point_rate_hz": point_rate,
        "point_units": point_units,
        "marker_labels": point_labels,
        "analog_labels": list(analog_frame)[1:],
        "analog_units": dict(zip(analog_labels, map(str, analog_units))) if len(analog_units) else {},
        "analog_rate_hz": analog_rate,
        "duration_s": float(marker_frame["time_s"][-1]) if points.shape[2] else 0.0,
        "force_platforms": platforms,
    }
    return pd.DataFrame(marker_frame), pd.DataFrame(analog_frame), meta


def force_platforms(c3d, length_per_m: float) -> list[dict]:
    """Each plate's calibration and placement from the C3D FORCE_PLATFORM group, or [] if absent.

    For type 4 plates the analog channels are volts; CAL_MATRIX turns them into the reaction force (N)
    and moment (N·mm) in the plate's own axes. The corners (lab coordinates, listed by plate quadrant
    +x+y, −x+y, −x−y, +x−y) give the plate axes and centre. The walking surface is taken to be lab
    Z = 0, so a plate set below it (as under a treadmill belt) gets a height correction h.
    """
    group = c3d["parameters"].get("FORCE_PLATFORM", {})
    try:
        cal = np.asarray(group["CAL_MATRIX"]["value"], dtype=float)
        corners = np.asarray(group["CORNERS"]["value"], dtype=float) / length_per_m
    except (KeyError, TypeError, ValueError):
        return []
    if cal.ndim != 3 or cal.shape[:2] != (6, 6) or cal.shape[2] < 2 or corners.ndim != 3 or corners.shape[:2] != (3, 4) or corners.shape[2] < 2:
        return []
    plates = []
    for k in range(2):
        c = corners[:, :, k]
        x, y = c[:, 0] - c[:, 1], c[:, 1] - c[:, 2]
        if np.linalg.norm(x) == 0 or np.linalg.norm(y) == 0:
            return []
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
        centre = c.mean(axis=1)
        # shortcut: ORIGIN (sensor offset) is ignored; it is zero in the course files. Use it if a file sets it.
        plates.append({"cal": cal[:, :, k].tolist(), "axes": np.column_stack([x, y, np.cross(x, y)]).tolist(),
                       "centre_m": centre.round(5).tolist(), "h_m": round(float(max(0.0, -centre[2])), 5)})
    return plates


def split_analogs(analogs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate the twelve force-plate channels from any other analog channels."""
    missing = [c for c in PLATE_CHANNELS if c not in analogs.columns]
    if missing:
        raise ValueError("This C3D's analog channels do not include the force-plate channels " + ", ".join(missing[:4]) + ("…" if len(missing) > 4 else "") + ".")
    others = [c for c in analogs.columns if c != "time_s" and c not in PLATE_CHANNELS]
    other = analogs[["time_s", *others]].copy()
    if not others:
        other["NO_EXTRA_ANALOG"] = 0.0
    return analogs[["time_s", *PLATE_CHANNELS]].copy(), other


@st.cache_data(show_spinner=False, max_entries=16)
def read_signal_csv(raw: bytes, role: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError("The file could not be read as a CSV table.") from exc
    if "time_s" not in frame.columns:
        raise ValueError("A time_s column is required so the data can be aligned.")
    frame["time_s"] = pd.to_numeric(frame["time_s"], errors="coerce")
    if frame["time_s"].isna().any() or not np.isfinite(frame["time_s"].to_numpy()).all():
        raise ValueError("Every time_s value must be a finite number; missing or invalid time rows are not accepted.")
    signal_cols = [c for c in frame.columns if c != "time_s"]
    if not signal_cols:
        raise ValueError("The file needs at least one signal column in addition to time_s.")
    for col in signal_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if frame[col].isna().any() or not np.isfinite(frame[col].to_numpy()).all():
            raise ValueError(f"Signal column {col!r} contains missing or non-numeric values.")
    if len(frame) < 2:
        raise ValueError("At least two timed samples are needed to check signal coverage.")
    frame = frame.sort_values("time_s").drop_duplicates("time_s")
    if len(frame) < 2:
        raise ValueError("The file needs at least two distinct time values.")
    force_like = [c for c in signal_cols if str(c).upper().startswith(("F1", "F2", "M1", "M2"))]
    if role == "analog" and force_like:
        raise ValueError("This looks like force or moment data. Drop it in the forces box instead.")
    if role == "force":
        missing = [c for c in PLATE_CHANNELS if c not in frame.columns]
        if missing:
            raise ValueError("The force file is missing expected channels: " + ", ".join(missing[:4]) + ("…" if len(missing) > 4 else ""))
    return frame.reset_index(drop=True)


def check_manifest(raw: bytes, files: dict[str, bytes], module_id: str) -> tuple[dict | None, str]:
    """Compare an uploaded bundle manifest with the three uploaded files. Returns (manifest, problem)."""
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception:
        return None, "The manifest could not be read as JSON."
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        return None, "This is not a PHED 4136 bundle manifest."
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return None, f"This manifest uses bundle schema {manifest.get('schema_version')}; this app expects {SCHEMA_VERSION}. Re-export the previous assignment."
    if str(manifest.get("module", "99")) >= module_id:
        return None, f"This manifest is from Assignment {manifest.get('module')}, which does not come before Assignment {module_id}."
    listed = manifest.get("files", {})
    for name, content in files.items():
        expected = listed.get(name, {}).get("sha256")
        if expected is None:
            return None, f"The manifest does not list {name}."
        if hashlib.sha256(content).hexdigest() != expected:
            return None, f"{name} does not match the manifest. It may come from a different bundle or have been edited."
    return manifest, ""


# ---------------------------------------------------------------- processing

def calibrate_plates(forces: pd.DataFrame, platforms: list[dict]) -> pd.DataFrame:
    """Volts → ground reaction force on the body (N) and moment about the plate origin (N·m), both in lab axes."""
    out = forces.copy()
    for plate, info in zip(("FP1", "FP2"), platforms):
        channels = plate_channels(plate)
        wrench = np.asarray(info["cal"]) @ forces[channels].to_numpy(dtype=float).T
        axes = np.asarray(info["axes"])
        out[channels[:3]] = (axes @ wrench[:3]).T
        out[channels[3:]] = (axes @ wrench[3:]).T / 1000.0
    return out


def convert_forces(forces: pd.DataFrame, settings: dict, platforms: list[dict] | None) -> pd.DataFrame:
    """Step one of processing: raw channels to N and N·m, by plate calibration or one factor per kind."""
    if settings.get("conversion") == "calibration":
        if not platforms:
            raise ValueError("This C3D has no force-plate calibration, so use the single scale factors.")
        return calibrate_plates(forces, platforms)
    out = forces.copy()
    for channel in PLATE_CHANNELS:
        out[channel] = forces[channel].to_numpy(dtype=float) * (settings["force_scale"] if channel.startswith("F") else settings["moment_scale"])
    return out


def process_forces(forces: pd.DataFrame, settings: dict, platforms: list[dict] | None = None) -> pd.DataFrame:
    """Convert, de-bias (per plate), then low-pass filter, in the order used by COP_final2.py."""
    out = convert_forces(forces, settings, platforms)
    times = out.time_s.to_numpy(dtype=float)
    sos = None
    if settings["filter"]:
        sos = butter(settings["filter_order"], settings["cutoff_hz"], btype="lowpass", fs=sample_rate(out), output="sos")
    for plate in ("FP1", "FP2"):
        start, end = settings["baseline_s"][plate]
        mask = (times >= start) & (times <= end)
        for channel in plate_channels(plate):
            values = out[channel].to_numpy(dtype=float)
            if settings["debias"]:
                values = values - values[mask].mean()
            if sos is not None:
                values = sosfiltfilt(sos, values)
            out[channel] = values
    return out


def detect_contacts(times: np.ndarray, fz: np.ndarray, on_threshold: float, off_threshold: float, min_duration: float = 0.05) -> list[tuple[float, float]]:
    """Contacts start when Fz rises to on_threshold and end when it falls below off_threshold.

    Contacts already under way at the start of the trial, or unfinished at its end, are skipped.
    """
    contacts, start, armed = [], None, fz[0] < off_threshold
    for i, value in enumerate(fz):
        if start is None and armed and value >= on_threshold:
            start = i
        elif start is not None and value < off_threshold:
            if times[i] - times[start] >= min_duration:
                contacts.append((float(times[start]), float(times[i])))
            start = None
        if value < off_threshold:
            armed = True
    return contacts


def edge_contacts(times: np.ndarray, fz: np.ndarray, on_threshold: float, off_threshold: float) -> list[tuple[str, float, float]]:
    """Contacts that detect_contacts skips because a trial edge cuts them off: ("start" | "end", from_s, to_s)."""
    cut = []
    below = np.flatnonzero(fz < off_threshold)
    if fz[0] >= off_threshold:  # already loaded when the recording starts
        end = int(below[0]) if below.size else len(fz) - 1
        cut.append(("start", float(times[0]), float(times[end])))
    if fz[-1] >= off_threshold and below.size:  # still loaded when the recording stops
        rises = np.flatnonzero(fz[below[-1]:] >= on_threshold)
        if rises.size:
            cut.append(("end", float(times[below[-1] + rises[0]]), float(times[-1])))
    return cut


def rough_contacts(times: np.ndarray, fz: np.ndarray, baseline: tuple[float, float]) -> list[tuple[float, float]]:
    """Locate likely contacts in converted (upward-positive) Fz, only to suggest default windows."""
    mask = (times >= baseline[0]) & (times <= baseline[1])
    z = fz - (fz[mask].mean() if mask.any() else np.percentile(fz, 5))
    peak = np.percentile(z, 99)
    if peak <= 0:
        return []
    return detect_contacts(times, z, 0.3 * peak, 0.2 * peak, 0.15)


def marker_xyz(markers: pd.DataFrame, name: str) -> np.ndarray | None:
    cols = [f"{name}_{axis}" for axis in "XYZ"]
    return markers[cols].to_numpy(dtype=float) if all(c in markers.columns for c in cols) else None


def course_axes(markers: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    """Horizontal unit vectors (forward, right) in lab X-Y, from the pelvis markers.

    Forward is SACR → mid-ASIS and right is LASI → RASI, averaged over the trial. Falls back to the
    course files' lab frame (walking toward −Y, left foot at +X) when pelvis markers are missing.
    """
    sacr, lasi, rasi = (marker_xyz(markers, n) for n in ("SACR", "LASI", "RASI"))
    if sacr is None or lasi is None or rasi is None:
        return np.array([0.0, -1.0]), np.array([-1.0, 0.0]), "assumed (no pelvis markers)"
    fwd = np.nanmean((lasi + rasi) / 2 - sacr, axis=0)[:2]
    right = np.nanmean(rasi - lasi, axis=0)[:2]
    fwd /= np.linalg.norm(fwd)
    right -= fwd * (right @ fwd)
    right /= np.linalg.norm(right)
    return fwd, right, "from the pelvis markers"


def lab_axis_name(vec: np.ndarray) -> str:
    i = int(np.argmax(np.abs(vec)))
    return ("+" if vec[i] > 0 else "−") + "XY"[i]


def heel_marker(markers: pd.DataFrame, side: str) -> str | None:
    for name in (f"{side}CAL", f"{side}HEE", f"{side}HEEL", f"{side}_HEEL"):
        if marker_xyz(markers, name) is not None:
            return name
    return None


def plate_foot(markers: pd.DataFrame, contacts: list[tuple[float, float]]) -> str | None:
    """Which foot stands on a plate: at mid-stance the stance heel is the lower one."""
    left, right = heel_marker(markers, "L"), heel_marker(markers, "R")
    if not left or not right or not contacts:
        return None
    t = markers.time_s.to_numpy(dtype=float)
    mids = [(a + b) / 2 for a, b in contacts]
    lz = np.interp(mids, t, marker_xyz(markers, left)[:, 2])
    rz = np.interp(mids, t, marker_xyz(markers, right)[:, 2])
    votes = float(np.mean(lz < rz))
    return "left" if votes > 0.7 else "right" if votes < 0.3 else None


def compute_cop(frame: pd.DataFrame, plate: str, start: float, end: float, min_fz: float,
                markers: pd.DataFrame | None = None, axes: tuple[np.ndarray, np.ndarray] | None = None, heel: str | None = None,
                geometry: dict | None = None) -> pd.DataFrame:
    """COP on the walking surface in lab X-Y (m), then in course axes: COPx forward and COPy to the right.

    With the plate geometry from the C3D: COP = plate centre + ((−My + h·Fx)/Fz, (Mx + h·Fy)/Fz), where h is
    how far the plate origin sits below the walking surface. Without it, the course formula about the plate origin.
    With a heel marker, also the path relative to the foot: the heel's displacement since foot strike
    is subtracted, which removes treadmill belt motion.
    """
    p = plate[-1]
    window = frame[(frame.time_s >= start) & (frame.time_s <= end)]
    fz = window[f"F{p}Z"].to_numpy()
    loaded = fz > min_fz
    cx, cy, _ = geometry["centre_m"] if geometry else (0.0, 0.0, 0.0)
    h = geometry["h_m"] if geometry else 0.0
    safe = np.where(loaded, fz, 1)
    lab_x = np.where(loaded, cx + (-window[f"M{p}Y"].to_numpy() + h * window[f"F{p}X"].to_numpy()) / safe, np.nan)
    lab_y = np.where(loaded, cy + (window[f"M{p}X"].to_numpy() + h * window[f"F{p}Y"].to_numpy()) / safe, np.nan)
    times = window.time_s.to_numpy()
    out = pd.DataFrame({"time_s": times, "time_from_fs_s": times - start, "COPx_lab_m": lab_x, "COPy_lab_m": lab_y})
    if axes is not None:
        fwd, right = axes
        lab = np.column_stack([lab_x, lab_y])
        out["COPx_m"], out["COPy_m"] = lab @ fwd, lab @ right
        if markers is not None and heel:
            mt = markers.time_s.to_numpy(dtype=float)
            xyz = marker_xyz(markers, heel) / 1000.0
            hx, hy = np.interp(times, mt, xyz[:, 0]), np.interp(times, mt, xyz[:, 1])
            moved = np.column_stack([hx - hx[0], hy - hy[0]]) if len(times) else np.empty((0, 2))
            rel = lab - moved
            rel = rel - rel[np.argmax(np.isfinite(rel[:, 0]))]  # start the path at the first loaded sample
            out["COPx_foot_m"], out["COPy_foot_m"] = rel @ fwd, rel @ right
    return out


# ---------------------------------------------------------------- segment frames (Assignment 5)

# The course's segment frames (gait-analysis-app run_segment_kinematics, Kinetics Toolkit create_transform_series):
# an origin, one axis taken exactly, and a second vector that only sets a plane. Each vector runs from the mean of the
# first marker list to the mean of the second. Every frame ends up X to the right, Y forward, Z up.
SEGMENTS = [
    {"key": "Pelvis", "name": "Pelvis", "origin": ["SACR"], "exact": ("y", ["SACR"], ["LASI", "RASI"]), "plane": ("xy", ["SACR"], ["RASI"])},
    {"key": "ThighL", "name": "Left thigh", "origin": ["LGTR", "LASI"], "exact": ("z", ["LLEP", "LMEP"], ["LGTR", "LASI"]), "plane": ("xz", ["LLEP"], ["LMEP"])},
    {"key": "ThighR", "name": "Right thigh", "origin": ["RGTR", "RASI"], "exact": ("z", ["RLEP", "RMEP"], ["RGTR", "RASI"]), "plane": ("xz", ["RMEP"], ["RLEP"])},
    {"key": "ShankL", "name": "Left shank", "origin": ["LLEP", "LMEP"], "exact": ("z", ["LMML", "LLML"], ["LLEP", "LMEP"]), "plane": ("yz", ["LSH3"], ["LSH2"])},
    {"key": "ShankR", "name": "Right shank", "origin": ["RLEP", "RMEP"], "exact": ("z", ["RMML", "RLML"], ["RLEP", "RMEP"]), "plane": ("yz", ["RSH2"], ["RSH3"])},
    {"key": "FootL", "name": "Left foot", "origin": ["LMML", "LLML"], "exact": ("y", ["LMML", "LLML"], ["L5TH"]), "plane": ("xy", ["LMML", "LLML"], ["LMML"])},
    {"key": "FootR", "name": "Right foot", "origin": ["RMML", "RLML"], "exact": ("y", ["RMML", "RLML"], ["R5TH"]), "plane": ("xy", ["RMML", "RLML"], ["RLML"])},
]
STICKS = [("LASI", "RASI"), ("LASI", "SACR"), ("RASI", "SACR"),
          ("LGTR", "LLEP"), ("LLEP", "LLML"), ("LLML", "LCAL"), ("LCAL", "L5TH"), ("L5TH", "LLML"), ("LMEP", "LMML"), ("LLEP", "LMEP"), ("LMML", "LLML"),
          ("RGTR", "RLEP"), ("RLEP", "RLML"), ("RLML", "RCAL"), ("RCAL", "R5TH"), ("R5TH", "RLML"), ("RMEP", "RMML"), ("RLEP", "RMEP"), ("RMML", "RLML"),
          ("LASI", "LGTR"), ("RASI", "RGTR")]
AXIS_COLOURS = {"x": "#d62728", "y": "#2ca02c", "z": "#1f5fbf"}
MARKER_CUTOFF_HZ = 6.0
THIGH_X_CHOICES = ["To the walker's right", "To the walker's left", "Forward", "Up"]


def recipe_text(seg: dict) -> str:
    join = lambda names: names[0] if len(names) == 1 else "mid " + "/".join(names)
    axis, a, b = seg["exact"]
    plane, c, d = seg["plane"]
    other = plane.replace(axis, "")
    third = ({"x", "y", "z"} - {axis, other}).pop()
    rule = {"x": "Y × Z", "y": "Z × X", "z": "X × Y"}[third]
    return (f"origin {join(seg['origin'])} · {axis.upper()} from {join(a)} to {join(b)} · "
            f"{other.upper()} toward {join(d)} from {join(c)}, made square to {axis.upper()} · {third.upper()} = {rule}")


def smooth_markers(markers: pd.DataFrame, names: list[str], rate: float, length_per_m: float, cutoff: float = MARKER_CUTOFF_HZ) -> dict[str, np.ndarray]:
    """Marker paths in metres, gaps filled by straight lines, low-passed like the course (Butterworth, 6 Hz, zero lag)."""
    sos = butter(2, min(cutoff, 0.45 * rate), btype="lowpass", fs=rate, output="sos")
    out = {}
    for name in names:
        xyz = marker_xyz(markers, name)
        if xyz is None or np.isnan(xyz).all() or (xyz == 0).all():
            continue
        xyz = pd.DataFrame(np.where(xyz == 0, np.nan, xyz)).interpolate(limit_direction="both").to_numpy() / length_per_m
        out[name] = sosfiltfilt(sos, xyz, axis=0) if len(xyz) > 15 else xyz
    return out


def segment_frames(pts: dict[str, np.ndarray]) -> tuple[dict[str, dict], list[str]]:
    """Each segment's origin (n, 3) and axes {x, y, z} (n, 3) from the course recipes. Also the segments that lack markers."""
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    mean = lambda names: np.mean([pts[n] for n in names], axis=0)
    frames, missing = {}, []
    for seg in SEGMENTS:
        needed = set(seg["origin"] + seg["exact"][1] + seg["exact"][2] + seg["plane"][1] + seg["plane"][2])
        if not needed <= set(pts):
            missing.append(seg["name"])
            continue
        axis, a, b = seg["exact"]
        plane, c, d = seg["plane"]
        other = plane.replace(axis, "")
        e = unit(mean(b) - mean(a))
        v = mean(d) - mean(c)
        axes = {axis: e, other: unit(v - (v * e).sum(axis=1, keepdims=True) * e)}
        third = ({"x", "y", "z"} - set(axes)).pop()
        first, second = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}[third]
        axes[third] = np.cross(axes[first], axes[second])
        frames[seg["key"]] = {"origin": mean(seg["origin"]), **axes}
    return frames, missing


def direction_name(vec: np.ndarray, fwd: np.ndarray, right: np.ndarray) -> tuple[str, float]:
    """The body direction a lab vector points along most, and how closely (cosine)."""
    v = vec / np.linalg.norm(vec)
    f3, r3 = np.array([*fwd, 0.0]), np.array([*right, 0.0])
    options = {"forward": f3, "backward": -f3, "to the walker's right": r3, "to the walker's left": -r3, "up": np.array([0, 0, 1.0]), "down": np.array([0, 0, -1.0])}
    best = max(options, key=lambda k: v @ options[k])
    return best, float(v @ options[best])


def grf_at(df: pd.DataFrame, plate: str, geometry: dict, times: np.ndarray, min_fz: float) -> tuple[np.ndarray, np.ndarray]:
    """COP on the walking surface (lab, m) and GRF on the body (lab, N) at the given times; NaN while unloaded."""
    cop = compute_cop(df, plate, float(times[0]) - 0.01, float(times[-1]) + 0.01, min_fz, geometry=geometry)
    ft = df.time_s.to_numpy(dtype=float)
    idx = np.clip(np.searchsorted(ft, times), 0, len(ft) - 1)
    p = plate[-1]
    force = df[[f"F{p}X", f"F{p}Y", f"F{p}Z"]].to_numpy(dtype=float)[idx]
    ct = cop.time_s.to_numpy()
    cidx = np.clip(np.searchsorted(ct, times), 0, max(len(ct) - 1, 0))
    xy = cop[["COPx_lab_m", "COPy_lab_m"]].to_numpy()[cidx] if len(ct) else np.full((len(times), 2), np.nan)
    loaded = np.isfinite(xy[:, 0]) & (force[:, 2] > min_fz)
    cop3 = np.column_stack([xy, np.zeros(len(times))])
    cop3[~loaded] = np.nan
    force[~loaded] = np.nan
    return cop3, force


GRF_M_PER_N = 0.0008  # arrow length: 0.8 m per 1000 N


def motion_traces(pts: dict[str, np.ndarray], i: int, frames: dict | None, grfs: list | None, axis_len: float = 0.12) -> list[go.Scatter3d]:
    names = list(pts)
    xyz = np.array([pts[n][i] for n in names])
    traces = [go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", text=names, hoverinfo="text", marker={"size": 3, "color": "#3b3f45"}, name="Markers")]
    sx, sy, sz = [], [], []
    for a, b in STICKS:
        if a in pts and b in pts:
            for coord, arr in zip((sx, sy, sz), range(3)):
                coord.extend([pts[a][i][arr], pts[b][i][arr], None])
    traces.append(go.Scatter3d(x=sx, y=sy, z=sz, mode="lines", line={"color": "#9aa0a6", "width": 4}, hoverinfo="skip", name="Segments"))
    for axis in "xyz":
        ax_, ay_, az_ = [], [], []
        for seg in (frames or {}).values():
            o, v = seg["origin"][i], seg[axis][i] * axis_len
            ax_ += [o[0], o[0] + v[0], None]
            ay_ += [o[1], o[1] + v[1], None]
            az_ += [o[2], o[2] + v[2], None]
        traces.append(go.Scatter3d(x=ax_ or [None], y=ay_ or [None], z=az_ or [None], mode="lines", line={"color": AXIS_COLOURS[axis], "width": 7},
                                   hoverinfo="skip", name=f"{axis.upper()} axes"))
    gx, gy, gz, cx, cy, cz = [], [], [], [], [], []
    for cop, force in grfs or []:
        if np.isfinite(cop[i, 0]):
            tip = cop[i] + force[i] * GRF_M_PER_N
            gx += [cop[i, 0], tip[0], None]
            gy += [cop[i, 1], tip[1], None]
            gz += [cop[i, 2], tip[2], None]
            cx.append(cop[i, 0]); cy.append(cop[i, 1]); cz.append(cop[i, 2])
    traces.append(go.Scatter3d(x=gx or [None], y=gy or [None], z=gz or [None], mode="lines", line={"color": "#e6a700", "width": 9}, hoverinfo="skip", name="GRF"))
    traces.append(go.Scatter3d(x=cx or [None], y=cy or [None], z=cz or [None], mode="markers", marker={"size": 5, "color": "#d62728"}, hoverinfo="skip", name="COP"))
    return traces


def scene_layout(pts: dict[str, np.ndarray], idx: np.ndarray, view: str, fwd: np.ndarray, right: np.ndarray) -> dict:
    allp = np.concatenate([pts[n][idx] for n in pts])
    lo, hi = np.nanmin(allp, axis=0), np.nanmax(allp, axis=0)
    centre, half = (lo + hi) / 2, max(np.max(hi - lo) / 2, 0.6) + 0.1
    lo, hi = centre - half, centre + half
    lo[2] = min(lo[2], -0.05)
    f3, r3 = np.array([*fwd, 0.0]), np.array([*right, 0.0])
    eye = {"Side (from the right)": r3 * 2.0 + [0, 0, 0.2], "Front": f3 * 2.0 + [0, 0, 0.2], "Top": np.array([0, 0, 2.2]) - f3 * 0.01,
           "Isometric": (r3 + f3) * 1.3 + [0, 0, 0.9]}[view]
    return {"xaxis": {"range": [lo[0], hi[0]], "title": "lab X (m)"}, "yaxis": {"range": [lo[1], hi[1]], "title": "lab Y (m)"},
            "zaxis": {"range": [lo[2], lo[2] + 2 * half], "title": "lab Z (m)"}, "aspectmode": "cube",
            "camera": {"eye": dict(zip("xyz", map(float, eye))), "up": {"x": 0, "y": 0, "z": 1}}}


def motion_figure(pts: dict[str, np.ndarray], times: np.ndarray, idx: np.ndarray, frames: dict | None, grfs: list | None, view: str,
                  fwd: np.ndarray, right: np.ndarray, title: str) -> go.Figure:
    """An animated 3D view of the markers (and frames and GRF when given), playable and scrubbable."""
    fig = go.Figure(data=motion_traces(pts, int(idx[0]), frames, grfs),
                    frames=[go.Frame(data=motion_traces(pts, int(i), frames, grfs), name=f"{times[i]:.3f}") for i in idx])
    steps = [{"method": "animate", "label": f"{times[i]:.2f}", "args": [[f"{times[i]:.3f}"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]} for i in idx]
    fig.update_layout(
        title=title, height=640, margin={"l": 0, "r": 0, "t": 40, "b": 0}, paper_bgcolor="white", scene=scene_layout(pts, idx, view, fwd, right),
        legend={"orientation": "h", "y": -0.02},
        updatemenus=[{"type": "buttons", "showactive": False, "x": 0.02, "y": 1.0, "xanchor": "left", "direction": "left", "buttons": [
            {"label": "▶ Play", "method": "animate", "args": [None, {"frame": {"duration": 40, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]},
            {"label": "❚❚ Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]}]}],
        sliders=[{"steps": steps, "currentvalue": {"prefix": "time (s): "}, "x": 0.02, "len": 0.96, "pad": {"t": 10}}])
    return fig


def snapshot_figure(pts, i, frames, grfs, view, fwd, right, title) -> go.Figure:
    fig = go.Figure(data=motion_traces(pts, i, frames, grfs))
    fig.update_layout(title=title, height=440, margin={"l": 0, "r": 0, "t": 36, "b": 0}, paper_bgcolor="white", showlegend=False,
                      scene=scene_layout(pts, np.array([i]), view, fwd, right))
    return fig


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def grf_offset_cm(cop: np.ndarray, force: np.ndarray, joint: np.ndarray, fwd: np.ndarray) -> float:
    """How far in front (+) or behind (−) the joint centre the GRF line passes, at the joint's height (cm)."""
    if not np.isfinite(cop[0]) or force[2] <= 0:
        return float("nan")
    point = cop + force * (joint[2] - cop[2]) / force[2]
    return float((point - joint)[:2] @ fwd * 100)


# ---------------------------------------------------------------- bundles

def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format=CSV_FLOAT).encode()


def make_bundle(module_id: str, *, c3d: bytes, analog: pd.DataFrame, forces: pd.DataFrame, work: dict, lineage: list[str], note: str,
                source_kind: str, force_units: str, processing: dict | None = None, raw_forces: pd.DataFrame | None = None,
                extra_files: dict[str, bytes] | None = None) -> bytes:
    payload = {"trial_source.c3d": c3d, "analog_signal.csv": csv_bytes(analog), "force_signals.csv": csv_bytes(forces)}
    if raw_forces is not None:
        payload["raw_force_signals.csv"] = csv_bytes(raw_forces)
    payload.update(extra_files or {})
    payload["student_work.json"] = json.dumps(work, indent=2).encode()
    manifest = {
        "format": BUNDLE_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "module": module_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "lineage": [m for m in lineage if m != module_id] + [module_id],
        "source_kind": source_kind,
        "source_note": "Synthetic demo signals; not measured participant data." if source_kind == "synthetic_demo" else "Source files supplied by the student; verify course data permissions and metadata.",
        "force_rate_hz": round(sample_rate(forces), 6),
        "force_units": force_units,
        "processing": processing,
        "intake_files": {"c3d": "trial_source.c3d", "analog": "analog_signal.csv", "forces": "force_signals.csv"},
        "files": {name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)} for name, content in payload.items()},
        "student_work": work,
        "next_module_note": note,
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
        for name, content in payload.items():
            zf.writestr(name, content)
    return out.getvalue()


@st.cache_data(show_spinner=False)
def demo_bundle(module_id: str) -> bytes:
    """The bundle a student would carry into module_id when working from the synthetic trial."""
    raw = demo_c3d()
    _, analogs, meta = c3d_tables(raw)
    forces, other = split_analogs(analogs)
    work = {"note": "Built-in synthetic example"}
    if int(module_id) <= 3:
        return make_bundle("01", c3d=raw, analog=other, forces=forces, work=work, lineage=[], note="", source_kind="synthetic_demo", force_units="raw analog units")
    settings = default_processing(forces, meta["force_platforms"])
    processed = process_forces(forces, settings, meta["force_platforms"])
    return make_bundle("03", c3d=raw, analog=other, forces=processed, raw_forces=forces, work=work, lineage=["01", "02"], note="",
                       source_kind="synthetic_demo", force_units=units_note(settings), processing=settings)


def units_note(settings: dict) -> str:
    if settings.get("conversion") == "calibration":
        return "N (ground reaction force on the body) and N·m (moment about each plate's origin), lab axes, from the plate calibration"
    return f"forces × {settings['force_scale']:g} and moments × {settings['moment_scale']:g} (single factors; shear forces and moments approximate)"


def quiet_window(times: np.ndarray, values: np.ndarray, length_s: float = 0.3) -> tuple[float, float]:
    """The window of length_s with the least variation, i.e. the most likely unloaded period."""
    n = max(2, int(round(length_s * sample_rate(pd.DataFrame({"time_s": times})))))
    if n >= len(values):
        return float(times[0]), float(times[-1])
    end = int(pd.Series(values).rolling(n).std().iloc[n - 1:].idxmin())
    return round(float(times[end - n + 1]), 2), round(float(times[end]), 2)


def baseline_spread(times: np.ndarray, values: np.ndarray, window: tuple[float, float]) -> float:
    mask = (times >= window[0]) & (times <= window[1])
    return float(values[mask].std()) if mask.sum() > 1 else float("nan")


def default_processing(forces: pd.DataFrame, platforms: list[dict] | None = None) -> dict:
    """Plate calibration when the C3D has it (else the course factors), course filter, and a baseline
    at each plate's quietest 0.3 s of converted Fz.

    COP_final2.py's fixed windows (COURSE["baseline_s"]) fall mid-stance on p6_trial8.c3d,
    so they are offered as a reference rather than used as the default.
    """
    settings = {"conversion": "calibration" if platforms else "single_factor", "force_scale": COURSE["force_scale"], "moment_scale": COURSE["moment_scale"],
                "debias": True, "filter": True, "cutoff_hz": COURSE["cutoff_hz"], "filter_order": COURSE["filter_order"]}
    converted = convert_forces(forces, settings, platforms)
    times = forces.time_s.to_numpy(dtype=float)
    settings["baseline_s"] = {plate: quiet_window(times, converted[f"F{plate[-1]}Z"].to_numpy(dtype=float)) for plate in ("FP1", "FP2")}
    return settings


# ---------------------------------------------------------------- display helpers

def chart(df: pd.DataFrame, columns: list[str], title: str, start: float | None = None, end: float | None = None, max_points: int = 6000) -> go.Figure:
    view = df
    if start is not None and end is not None:
        view = df[(df.time_s >= start) & (df.time_s <= end)]
    if len(view) > max_points:
        view = view.iloc[::math.ceil(len(view) / max_points)]
    fig = go.Figure()
    for i, col in enumerate(columns):
        fig.add_trace(go.Scatter(x=view.time_s, y=view[col], name=col.replace("_", " "), mode="lines", line={"color": PALETTE[i % len(PALETTE)], "width": 2}))
    fig.update_layout(title=title, height=330, margin={"l": 20, "r": 20, "t": 48, "b": 20}, legend={"orientation": "h", "y": -0.25}, plot_bgcolor="white", paper_bgcolor="white", font={"color": "#25313a"}, xaxis_title="Time (s)", yaxis={"gridcolor": "#e1e5e8", "zerolinecolor": "#aab3ba"}, xaxis={"gridcolor": "#e1e5e8", "zerolinecolor": "#aab3ba"})
    return fig


def six_component_figure(before: pd.DataFrame | None, after: pd.DataFrame, plate: str, window: tuple[float, float], title: str, force_unit: str, moment_unit: str) -> go.Figure:
    channels = plate_channels(plate)
    visible = (after.time_s >= window[0]) & (after.time_s <= window[1])
    # traces fill column by column (forces left, moments right); subplot_titles are read row by row
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, subplot_titles=[channels[r + 3 * c] for r in range(3) for c in range(2)], vertical_spacing=0.1, horizontal_spacing=0.12)
    for i, channel in enumerate(channels):
        row, col = i % 3 + 1, i // 3 + 1
        if before is not None:
            fig.add_trace(go.Scatter(x=before.time_s[visible], y=before.loc[visible, channel], mode="lines", name="Before", legendgroup="before", showlegend=i == 0, line={"color": "#89939a", "dash": "dot", "width": 1.2}), row=row, col=col)
        fig.add_trace(go.Scatter(x=after.time_s[visible], y=after.loc[visible, channel], mode="lines", name="After" if before is not None else channel, legendgroup="after", showlegend=before is not None and i == 0, line={"color": PALETTE[i], "width": 2}), row=row, col=col)
        fig.update_yaxes(title_text=force_unit if channel.startswith("F") else moment_unit, row=row, col=col, gridcolor="#e1e5e8")
    fig.update_xaxes(title_text="Time (s)", gridcolor="#e1e5e8")
    fig.update_layout(title=title, height=760, plot_bgcolor="white", paper_bgcolor="white", font={"color": "#25313a"}, legend={"orientation": "h", "y": 1.04}, margin={"l": 20, "r": 20, "t": 90, "b": 20})
    return fig


def intro(module):
    mid, title, subtitle, purpose = module
    st.markdown(f"<div class='eyebrow'>PHED 4136 · ASSIGNMENT {mid}</div><h1>{title}</h1><p class='dek'>{subtitle} &nbsp; / &nbsp; {purpose}</p>", unsafe_allow_html=True)


def save_bundle(module_id: str, bundle: bytes):
    st.session_state.setdefault("bundles", {})[module_id] = bundle


def offer_download(module_id: str):
    bundle = st.session_state.get("bundles", {}).get(module_id)
    if bundle:
        st.download_button(f"Download Assignment {module_id} handoff ZIP", bundle, f"PHED4136_Assignment{module_id}_Handoff.zip", "application/zip", type="primary", key=f"download_{module_id}")


# ---------------------------------------------------------------- handoff intake

def handoff_intake(module_id: str) -> dict | None:
    """Show assignment orientation, then role-specific uploads with content checks."""
    intro_key = f"{module_id}_handoff_intro_complete"
    if not st.session_state.get(intro_key, False):
        st.markdown("## Step 1 of 2")
        st.markdown("### FIND YOUR ZIP BUNDLE. UNZIP IT AND TAKE A LOOK AT THE FILES.")
        st.write("This assignment continues work from the previous section. Find the ZIP bundle you downloaded, unzip it on your computer, and look through the files so you know what you are carrying forward.")
        st.write("When you are ready, continue to the file drop zones. The app will check each item and explain anything that needs attention.")
        st.info("The bundle contains your C3D trial (trial_source.c3d), an analog signal table (analog_signal.csv), a force and moment table (force_signals.csv), and bundle_manifest.json, which lets the app confirm the files belong together.")
        if st.button("Continue when ready", type="primary", key=f"{module_id}_continue_intro"):
            st.session_state[intro_key] = True
            st.rerun()
        return None

    st.markdown("### Step 2 of 2 · Add the files")
    st.caption("Upload the extracted files one at a time. Each drop zone checks file contents, signal role, and time coverage as well as the extension.")
    if st.button("Back to bundle instructions", key=f"{module_id}_back_to_intro"):
        st.session_state[intro_key] = False
        st.session_state.pop(f"{module_id}_prepared_inputs", None)
        st.rerun()
    use_demo = st.checkbox("Use the built-in synthetic files", key=f"{module_id}_use_demo")
    if use_demo:
        bundle = zipfile.ZipFile(io.BytesIO(demo_bundle(module_id)))
        c3d_raw, analog_raw, force_raw, manifest_raw = (bundle.read(n) for n in ("trial_source.c3d", "analog_signal.csv", "force_signals.csv", "bundle_manifest.json"))
        names = ("trial_source.c3d · built-in example", "analog_signal.csv · built-in example", "force_signals.csv · built-in example")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            c3d_file = st.file_uploader("Drop C3D file here", type=["c3d"], key=f"{module_id}_c3d")
        with c2:
            analog_file = st.file_uploader("Drop analog signal file here", type=["csv"], key=f"{module_id}_analog")
        with c3:
            force_file = st.file_uploader("Drop forces file here", type=["csv"], key=f"{module_id}_force")
        manifest_file = st.file_uploader("Drop bundle_manifest.json here (confirms the three files came from the same bundle)", type=["json"], key=f"{module_id}_manifest")
        c3d_raw = c3d_file.getvalue() if c3d_file else b""
        analog_raw = analog_file.getvalue() if analog_file else b""
        force_raw = force_file.getvalue() if force_file else b""
        manifest_raw = manifest_file.getvalue() if manifest_file else b""
        names = (c3d_file.name if c3d_file else "C3D file", analog_file.name if analog_file else "Analog signal file", force_file.name if force_file else "Forces file")

    checks: list[tuple[str, str]] = []
    markers = meta = analog_frame = force_frame = None
    for label, raw, filename in [("C3D file", c3d_raw, names[0]), ("Analog signal file", analog_raw, names[1]), ("Forces file", force_raw, names[2])]:
        if not raw:
            checks.append((label, "missing"))
            continue
        try:
            if label == "C3D file":
                if not use_demo and not filename.lower().endswith(".c3d"):
                    raise ValueError("Choose a file with the .c3d extension.")
                markers, _, meta = c3d_tables(raw)
                detail = f"C3D readable · {len(meta['marker_labels'])} marker labels · {meta['point_rate_hz']:g} Hz points · {meta['point_units']}"
            elif label == "Analog signal file":
                if not use_demo and not filename.lower().endswith(".csv"):
                    raise ValueError("Choose a CSV file.")
                analog_frame = read_signal_csv(raw, "analog")
                detail = f"CSV readable · {len(analog_frame):,} samples · {len(analog_frame.columns) - 1} signal channel(s)"
            else:
                if not use_demo and not filename.lower().endswith(".csv"):
                    raise ValueError("Choose a CSV file.")
                force_frame = read_signal_csv(raw, "force")
                detail = f"CSV readable · {len(force_frame):,} samples at {sample_rate(force_frame):,.0f} Hz · six force and six moment channels"
            checks.append((label, f"ready — {filename} · {detail}"))
        except ValueError as exc:
            checks.append((label, f"needs attention — {filename} · {exc}"))

    if markers is not None and analog_frame is not None and force_frame is not None:
        ranges = [(float(frame.time_s.min()), float(frame.time_s.max())) for frame in (markers, analog_frame, force_frame)]
        shared_start = max(item[0] for item in ranges)
        shared_end = min(item[1] for item in ranges)
        longest = max(item[1] for item in ranges) - min(item[0] for item in ranges)
        if shared_end <= shared_start or (shared_end - shared_start) < 0.5 * longest:
            checks.append(("Time alignment", "needs attention — these files do not cover the same trial duration. Check that they came from the same ZIP bundle."))
        else:
            checks.append(("Time alignment", f"ready — shared time range {shared_start:.2f}–{shared_end:.2f} s"))

    manifest = None
    if not manifest_raw:
        checks.append(("Bundle manifest", "missing"))
    else:
        manifest, problem = check_manifest(manifest_raw, {"trial_source.c3d": c3d_raw, "analog_signal.csv": analog_raw, "force_signals.csv": force_raw}, module_id)
        if manifest:
            checks.append(("Bundle manifest", f"ready — files match the Assignment {manifest['module']} bundle checksums"))
        else:
            checks.append(("Bundle manifest", f"needs attention — {problem}"))

    for label, result in checks:
        if result == "missing":
            st.warning(f"{label}: waiting for a file.")
        elif result.startswith("needs attention"):
            st.error(f"{label}: {result.removeprefix('needs attention — ')}")
        else:
            st.success(f"{label}: {result.removeprefix('ready — ')}")
    required_checks = {"C3D file", "Analog signal file", "Forces file", "Time alignment", "Bundle manifest"}
    passed = {label for label, result in checks if result.startswith("ready")}
    all_ready = required_checks.issubset(passed) and not any(result.startswith("needs attention") for _, result in checks)
    fingerprint = hashlib.sha256(c3d_raw + analog_raw + force_raw + manifest_raw).hexdigest() if all_ready else None
    prepared_key = f"{module_id}_prepared_inputs"
    prepared = st.session_state.get(prepared_key)
    if not all_ready:
        st.button("Continue to analysis", disabled=True, key=f"{module_id}_continue_disabled")
        return None
    if not prepared or prepared.get("fingerprint") != fingerprint:
        if st.button("Continue to analysis", type="primary", key=f"{module_id}_continue_analysis"):
            st.session_state[prepared_key] = {"fingerprint": fingerprint}
            st.rerun()
        return None
    st.success("All files are ready. You can continue below.")
    if manifest:
        lineage, processing, force_units = manifest.get("lineage", []), manifest.get("processing"), manifest.get("force_units", "unknown")
    else:
        lineage, processing, force_units = [f"{n:02d}" for n in range(1, int(module_id))], None, "unknown (no manifest)"
    return {"markers": markers, "analog": analog_frame, "forces": force_frame, "c3d": c3d_raw, "meta": meta, "source_kind": "synthetic_demo" if use_demo else "student_upload",
            "lineage": lineage, "lineage_confirmed": manifest is not None, "processing": processing, "force_units": force_units,
            "work": (manifest or {}).get("student_work")}


# ---------------------------------------------------------------- page

st.markdown("""
<style>
html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
h1 { font-family: Georgia, serif !important; font-weight: 500 !important; letter-spacing: -.02em; }
.eyebrow { color:#1b8a84; font-size:.76rem; font-weight:700; letter-spacing:.13em; margin: .35rem 0 .4rem; }
.dek { color:inherit; opacity:.75; font-size:1.02rem; margin:0 0 1.4rem; max-width:920px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Gait lab")
    st.caption("A guided workspace for the PHED 4136 assignment sequence")
    st.divider()
    chosen = st.radio("Choose an assignment", MODULES, format_func=lambda m: f"{m[0]}  ·  {m[1]}")
    st.divider()
    st.caption("Prototype scope")
    st.markdown("**Walkthroughs:** 1–5  \n**Scaffolds with handoff:** 6–8")
    st.caption("Accepts the course C3D files. The built-in trial is synthetic.")

intro(chosen)
mid = chosen[0]

if mid == "01":
    st.markdown("### First, choose your trial")
    upload = st.file_uploader("Drop your assigned C3D file here (optional)", type=["c3d"], key="a1_c3d")
    if upload:
        c3d_raw, source_kind = upload.getvalue(), "student_upload"
    else:
        c3d_raw, source_kind = demo_c3d(), "synthetic_demo"
        st.caption("No file added, so the page is using a built-in synthetic trial. It is shaped like the course files but is not measured data.")
    try:
        markers, analogs, meta = c3d_tables(c3d_raw)
        forces, other_analogs = split_analogs(analogs)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.success(f"{upload.name if upload else 'Synthetic trial'} · {len(meta['marker_labels'])} markers at {meta['point_rate_hz']:g} Hz · {len(meta['analog_labels'])} analog channels at {meta['analog_rate_hz']:g} Hz · {meta['duration_s']:.1f} s")
    st.markdown("### Decide what you are looking at")
    st.write("Choose two points (markers) and one analog channel. Look at the axes, units, and timing before deciding what each line tells you.")
    labels = meta["marker_labels"]
    c1, c2 = st.columns(2)
    with c1:
        marker_a = st.selectbox("First point", labels, index=0)
    with c2:
        marker_b = st.selectbox("Second point", [x for x in labels if x != marker_a], index=0)
    analog_labels = meta["analog_labels"]
    analog = st.selectbox("Analog channel (try a vertical force)", analog_labels, index=analog_labels.index("F1Z") if "F1Z" in analog_labels else 0)
    analog_unit = meta["analog_units"].get(analog, "") or "units as stored"
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart(markers, [f"{m}_{axis}" for m in (marker_a, marker_b) for axis in "XYZ"], f"Points · {meta['point_units']}"), width="stretch")
    with c2:
        st.plotly_chart(chart(analogs, [analog], f"Analogs · {analog} · {analog_unit}"), width="stretch")
    st.caption("Each point has X, Y, and Z lines. Both plots share a time base but use separate vertical axes because marker position and analog signal are different measurements. The analog values have not been scaled yet; that happens in Assignment 3.")
    with st.form("a1_decision"):
        reason = st.text_area("What did you use to decide whether the analog trace is plausible?", placeholder="Describe a feature of the trace and what it suggests.")
        interpretation = st.radio("Which statement best describes these traces?", ["They share a time axis, but represent different measured quantities.", "They are two measurements of the same physical quantity.", "I need more evidence before deciding."], index=2)
        submitted = st.form_submit_button("Save my Assignment 1 work")
    if submitted:
        work = {"points": [marker_a, marker_b], "analog_channel": analog, "interpretation": interpretation, "reasoning": reason}
        save_bundle("01", make_bundle("01", c3d=c3d_raw, analog=other_analogs, forces=forces, work=work, lineage=[], note="Assignment 2 continues with a CoM-marker estimate and force data.",
                                      source_kind=source_kind, force_units="raw analog units"))
        st.success("Your decisions and reasoning are saved. The ZIP includes the files Assignment 2 asks for.")
        if interpretation == "They share a time axis, but represent different measured quantities.":
            st.info("Good distinction. Shared timing lets you compare when signals change; channel source and units tell you what each signal measures.")
        else:
            st.info("Before moving on, use channel source and units to decide whether the traces represent the same kind of measurement.")
    offer_download("01")

elif mid in ("02", "03", "04", "05", "06", "07", "08"):
    intake = handoff_intake(mid)
    if intake is None:
        st.stop()
    df, markers, meta = intake["forces"], intake["markers"], intake["meta"]
    duration = float(df.time_s.max())
    bundle_args = {"c3d": intake["c3d"], "analog": intake["analog"], "lineage": intake["lineage"], "source_kind": intake["source_kind"]}

    if mid == "02":
        st.markdown("### Choose a marker as a CoM estimate")
        st.write("Defend a marker as a *surrogate* for whole-body centre of mass. Consider its location and motion, then inspect ground reaction force around a contact.")
        col1, col2 = st.columns(2)
        with col1:
            labels = meta["marker_labels"]
            com_marker = st.selectbox("Your CoM marker estimate", labels, index=labels.index("SACR") if "SACR" in labels else 0)
            plate = st.selectbox("Force plate", ["FP1", "FP2"])
            slider_max = max(0.3, duration)
            contact_time = st.slider("Zoom in around this time (s)", 0.2, slider_max, min(2.0, slider_max), 0.05)
        window = (max(0.0, contact_time - .65), min(duration, contact_time + .65))
        with col2:
            st.plotly_chart(chart(markers, [f"{com_marker}_{axis}" for axis in "XYZW"], f"{com_marker} · four lines · {meta['point_units']} (W is the homogeneous coordinate)"), width="stretch")
        p = plate[-1]
        st.plotly_chart(chart(df, [f"F{p}{axis}" for axis in "XYZ"], f"{plate} ground reaction force · full trial · raw analog units"), width="stretch")
        st.plotly_chart(chart(df, [f"F{p}Z"], f"{plate} vertical force · zoomed {window[0]:.2f}–{window[1]:.2f} s · raw analog units", *window), width="stretch")
        st.caption("Force values have not been scaled or de-biased yet, so they are in raw analog units and may be inverted. Assignment 3 handles that. The selected marker is a student estimate, not a direct whole-body CoM measurement.")
        with st.form("a2_decision"):
            rationale = st.text_area("Why might this marker be a useful CoM estimate? What are its limits? What do its four lines represent?", placeholder="Use its anatomical location and movement to support your choice.")
            contact_explanation = st.text_area("What does the zoomed force trace suggest about contact and noise in this window?", placeholder="Refer to the timing and shape you can see, and compare it with Assignment 1.")
            submitted = st.form_submit_button("Save my Assignment 2 work")
        if submitted:
            work = {"com_marker_estimate": com_marker, "force_plate": plate, "zoom_window_s": [round(window[0], 3), round(window[1], 3)], "rationale": rationale, "contact_explanation": contact_explanation}
            save_bundle("02", make_bundle("02", forces=df, work=work, note="Assignment 3 continues with the force-processing decisions.", force_units=intake["force_units"], processing=intake["processing"], **bundle_args))
            st.success("Your CoM choice, force-plate window, and explanations are saved in the next handoff ZIP.")
        offer_download("02")

    elif mid == "03":
        st.markdown("### Select two contacts and prepare the six channels")
        st.write("Choose exactly two foot-strike windows. Decide how to convert the raw channels to newtons, how to de-bias them, and whether to filter them, then compare every force and moment component before and after.")
        if duration < 1.2:
            st.error("This trial is too short to select two separate contact windows.")
            st.stop()
        if intake["processing"]:
            st.warning("The manifest says these forces were already processed in an earlier assignment. Start from the Assignment 1 or 2 bundle so processing is not applied twice.")
        platforms = meta.get("force_platforms") or []
        defaults = default_processing(df, platforms)
        times = df.time_s.to_numpy(dtype=float)
        contact_plan = st.radio("How will you compare the two contacts?", ["Two contacts on one plate", "One contact on each plate"], horizontal=True)
        if contact_plan == "Two contacts on one plate":
            plate_1 = plate_2 = st.selectbox("Force plate for both contacts", ["FP1", "FP2"])
        else:
            p1, p2 = st.columns(2)
            with p1:
                plate_1 = st.selectbox("Foot strike 1 · force plate", ["FP1", "FP2"], key="a3_plate_1")
            with p2:
                plate_2 = st.selectbox("Foot strike 2 · force plate", [p for p in ["FP1", "FP2"] if p != plate_1], key="a3_plate_2")
        default_converted = convert_forces(df, defaults, platforms)
        suggested = {plate: rough_contacts(times, default_converted[f"F{plate[-1]}Z"].to_numpy(dtype=float), defaults["baseline_s"][plate]) for plate in {plate_1, plate_2}}
        first = suggested[plate_1][0] if suggested[plate_1] else (duration * .12, duration * .12 + min(.4, duration / 5))
        later = [c for c in suggested[plate_2] if c[0] > first[1]]
        second = later[0] if later else (duration * .58, min(duration, duration * .58 + min(.4, duration / 5)))
        pad = lambda w: (round(max(0.0, w[0] - 0.05), 2), round(min(duration, w[1] + 0.05), 2))
        c1, c2 = st.columns(2)
        with c1:
            contact_1 = st.slider("Foot strike 1 · time window (s)", 0.0, duration, pad(first), 0.01, key=f"a3_contact_1_{plate_1}")
            contact_2 = st.slider("Foot strike 2 · time window (s)", 0.0, duration, pad(second), 0.01, key=f"a3_contact_2_{plate_2}")
            st.caption("Default windows are suggested from the vertical-force pattern. Adjust them to the contacts you want to study.")
        with c2:
            conversion_options = {"calibration": "Use each plate's calibration from the C3D", "single_factor": "Use one scale factor for forces and one for moments"}
            if not platforms:
                conversion_options.pop("calibration")
            conversion = st.radio("Convert the raw channels to newtons", list(conversion_options), format_func=conversion_options.get, key="a3_conversion")
            if conversion == "single_factor":
                scale_force = st.number_input("Force scale factor", value=defaults["force_scale"], step=100.0, format="%.6g", help="The course script multiplies force channels by −1000.")
                scale_moment = st.number_input("Moment scale factor", value=defaults["moment_scale"], step=100.0, format="%.6g", help="The course multiplies moments by −1000 too, like the forces.")
                if platforms:
                    st.caption("A single factor treats every channel alike. Open “Why not one factor?” below to see what that does to these plates.")
                else:
                    st.caption("This C3D has no force-plate calibration, so single factors are the only option.")
            else:
                scale_force, scale_moment = defaults["force_scale"], defaults["moment_scale"]
                st.caption("Each plate's six channels are multiplied by its 6×6 calibration matrix from the C3D, then turned from the plate's axes into lab axes. Forces come out in N, moments in N·m.")
            converted = convert_forces(df, {"conversion": conversion, "force_scale": scale_force, "moment_scale": scale_moment}, platforms)
            debias = st.checkbox("Subtract the mean signal in a baseline interval for each plate", value=True)
            baselines = {}
            for plate in ("FP1", "FP2"):
                baselines[plate] = st.slider(f"{plate} baseline interval (s)", 0.0, duration, tuple(defaults["baseline_s"][plate]), 0.01, disabled=not debias, key=f"a3_baseline_{plate}")
                spread = baseline_spread(times, converted[f"F{plate[-1]}Z"].to_numpy(dtype=float), baselines[plate])
                if debias and spread > 50:
                    st.warning(f"{plate}: Fz varies a lot in this window (SD {spread:.0f} N after conversion), so the plate is probably loaded here. A baseline should come from a period with no foot on the plate.")
                elif debias:
                    st.caption(f"{plate} baseline · Fz SD {spread:.0f} N after conversion")
            filtered = st.radio("Filtering", ["Butterworth low-pass", "No filter"], horizontal=True) == "Butterworth low-pass"
            rate = sample_rate(df)
            max_cutoff = max(5, min(100, int(rate / 2) - 1))
            cutoff = st.slider("Low-pass cutoff (Hz)", 5, max_cutoff, min(defaults["cutoff_hz"], max_cutoff), 1, disabled=not filtered)
        st.caption(f"The filter default follows the course: a 4th-order zero-lag Butterworth (2nd order, run forwards and backwards) at 20 Hz; the course uses 20–25 Hz for force data. Each baseline defaults to the quietest 0.3 s of that plate's vertical force. The course script uses fixed windows ({COURSE['baseline_s']['FP1'][0]}–{COURSE['baseline_s']['FP1'][1]} s for FP1, {COURSE['baseline_s']['FP2'][0]}–{COURSE['baseline_s']['FP2'][1]} s for FP2); try them and compare.")
        if debias and any(((times >= a) & (times <= b)).sum() < 2 for a, b in baselines.values()):
            st.error("A baseline interval contains too few samples. Choose a longer interval.")
            st.stop()
        settings = {"conversion": conversion, "force_scale": scale_force, "moment_scale": scale_moment, "debias": debias, "baseline_s": {k: list(v) for k, v in baselines.items()},
                    "filter": filtered, "cutoff_hz": cutoff, "filter_order": COURSE["filter_order"], "sample_rate_hz": round(rate, 6)}
        processed = process_forces(df, settings, platforms)
        overview = chart(processed, list(dict.fromkeys([f"F{plate_1[-1]}Z", f"F{plate_2[-1]}Z"])), "Full-trial vertical force after your choices · N · locate two contacts")
        overview.add_vrect(x0=contact_1[0], x1=contact_1[1], fillcolor="#d36b39", opacity=0.15, line_width=0, annotation_text="Contact 1")
        overview.add_vrect(x0=contact_2[0], x1=contact_2[1], fillcolor="#116b68", opacity=0.13, line_width=0, annotation_text="Contact 2", annotation_position="bottom right")
        if debias:
            for plate, (a, b) in baselines.items():
                overview.add_vrect(x0=a, x1=b, fillcolor="#89939a", opacity=0.18, line_width=0, annotation_text=f"{plate} baseline", annotation_position="bottom left")
        st.plotly_chart(overview, width="stretch")
        windows_are_separate = contact_1[1] < contact_2[0]
        if not windows_are_separate:
            st.warning("Choose two separate windows in time order so each one represents a different contact.")
        else:
            st.success("Two separate, ordered contact windows are selected.")
        if platforms:
            with st.expander("Why not one factor for every channel?"):
                rows = []
                for plate, info in zip(("FP1", "FP2"), platforms):
                    gains = np.abs(np.diag(np.asarray(info["cal"])))
                    rows.append({"Plate": plate, **{f"{c[0]}{c[2]}": f"{g:,.0f} N/V" if c[0] == "F" else f"{g / 1000:,.0f} N·m/V" for c, g in zip(plate_channels(plate), gains)}})
                st.write("A force plate measures volts. Each channel has its own sensitivity, listed in the C3D's calibration matrix:")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                p = plate_1[-1]
                same_steps = {k: v for k, v in settings.items() if k != "conversion"}
                shortcut = process_forces(df, {**same_steps, "conversion": "single_factor", "force_scale": COURSE["force_scale"], "moment_scale": COURSE["moment_scale"]}, platforms)
                calibrated = process_forces(df, {**same_steps, "conversion": "calibration"}, platforms)
                compare = pd.DataFrame({"time_s": df.time_s, "Calibrated": calibrated[f"F{p}Y"], "Everything × −1000": shortcut[f"F{p}Y"]})
                st.plotly_chart(chart(compare, ["Calibrated", "Everything × −1000"], f"{plate_1} F{p}Y (forward–backward in this lab) · contact 1 · N · your baseline and filter applied to both", *contact_1), width="stretch")
                st.caption("Multiplying every channel by −1000 gets the vertical force about right, because its sensitivity is close to 1000 N/V. "
                           "The shear forces and moments have different sensitivities, and the plate's axes don't line up with the lab's, so one factor misjudges their size and can flip their sign. "
                           "Those errors carry into the centre of pressure (Assignment 4) and joint moments (Assignment 7).")
        contact_tabs = st.tabs([f"Foot strike 1 · {plate_1} · {contact_1[0]:.2f}–{contact_1[1]:.2f} s", f"Foot strike 2 · {plate_2} · {contact_2[0]:.2f}–{contact_2[1]:.2f} s"])
        for tab, window, plate, tab_name in zip(contact_tabs, (contact_1, contact_2), (plate_1, plate_2), ("Contact 1", "Contact 2")):
            with tab:
                st.plotly_chart(six_component_figure(converted, processed, plate, window, f"{plate} · {tab_name} · six components", "N", "N·m"), width="stretch")
        st.caption("“Before” is the raw signal after conversion only, so it can share an axis with “After”. The difference between the two lines shows your de-biasing and filtering.")
        with st.form("a3_decision"):
            explanation = st.text_area("How did your choices change the signals? Why did you choose these settings?", placeholder="Explain conversion to newtons, de-biasing, and filtering: what each is, how you applied it, and why it matters.")
            submitted = st.form_submit_button("Save my Assignment 3 work", disabled=not windows_are_separate)
        if submitted:
            work = {"contact_plan": contact_plan, "contact_plates": [plate_1, plate_2], "contact_windows_s": [list(contact_1), list(contact_2)], "processing": settings, "student_explanation": explanation}
            save_bundle("03", make_bundle("03", forces=processed, raw_forces=df, work=work, note="Assignment 4 uses these processed force and moment signals to find contacts and calculate COP.",
                                          force_units=units_note(settings), processing=settings, **bundle_args))
            st.success("Both contact windows, all six processed channels, and your settings are saved in the next handoff ZIP.")
        offer_download("03")

    elif mid == "04":
        st.markdown("### Find contact events and calculate centre of pressure")
        st.write("Contacts are found on the processed vertical force: foot strike when Fz rises to the first threshold, toe off when it falls below the second. "
                 "Choose five contacts, check each boundary, predict where the COP will travel, then look and explain. Do this for each plate (each foot).")
        if intake["processing"]:
            proc = intake["processing"]
            calibrated = proc.get("conversion") == "calibration"
            conversion_text = "plate calibration" if calibrated else f"force × {proc['force_scale']:g}, moment × {proc['moment_scale']:g}"
            st.caption(f"Forces processed in Assignment 3: {conversion_text} · de-bias {'on' if proc['debias'] else 'off'} · {'Butterworth ' + str(proc['cutoff_hz']) + ' Hz' if proc['filter'] else 'no filter'}.")
            if not calibrated:
                st.warning("Your Assignment 3 forces used single scale factors instead of the plate calibration. The contacts below are fine, "
                           "but the COP will be the wrong size or direction. Redo Assignment 3 with the plate calibration to get COP in metres under the foot.")
        elif not intake["lineage_confirmed"]:
            st.info("Without the bundle manifest the app cannot confirm these forces were processed in Assignment 3.")
        col1, col2, col3 = st.columns(3)
        with col1:
            plate = st.selectbox("Force plate", ["FP1", "FP2"], key="a4_plate")
        with col2:
            hs = st.number_input("Foot-strike threshold (N)", min_value=5.0, value=COURSE["hs_threshold_n"], step=5.0, key="a4_hs")
        with col3:
            to = st.number_input("Toe-off threshold (N)", min_value=5.0, value=COURSE["to_threshold_n"], step=5.0, key="a4_to")
        if to > hs:
            st.error("The toe-off threshold should not be higher than the foot-strike threshold.")
            st.stop()
        p = plate[-1]
        times = df.time_s.to_numpy(dtype=float)
        fz = df[f"F{p}Z"].to_numpy(dtype=float)
        contacts = detect_contacts(times, fz, hs, to)
        if not contacts:
            st.warning(f"No complete contacts found on {plate}. Fz ranges from {fz.min():.3g} to {fz.max():.3g}. If that is far below {hs:g} N, these forces are probably unprocessed: complete Assignment 3 first, or check the scaling.")
            st.stop()
        foot = plate_foot(markers, contacts)
        fwd, right, axes_source = course_axes(markers)
        heel = heel_marker(markers, foot[0].upper()) if foot else None
        overview = chart(df, [f"F{p}Z"], f"{plate} vertical force · {len(contacts)} contacts detected" + (f" · {foot} foot" if foot else ""))
        for i, (a, b) in enumerate(contacts):
            overview.add_vrect(x0=a, x1=b, fillcolor="#116b68", opacity=0.12, line_width=0, annotation_text=str(i + 1))
        cut = edge_contacts(times, fz, hs, to)
        for where, a, b in cut:
            overview.add_vrect(x0=a, x1=b, fillcolor="#8a8f98", opacity=0.18, line_width=0, annotation_text="cut off")
        overview.add_hline(y=hs, line_dash="dash", line_color="#d36b39", annotation_text=f"FS {hs:g} N")
        overview.add_hline(y=to, line_dash="dot", line_color="#3f5d8a", annotation_text=f"TO {to:g} N", annotation_position="bottom right")
        st.plotly_chart(overview, width="stretch")
        if cut:
            where = " and ".join(f"the {w} ({a:.2f}–{b:.2f} s)" for w, a, b in cut)
            st.info(f"Not listed: {len(cut)} contact{'s' if len(cut) > 1 else ''} cut off by the edge of the recording at {where}, shaded grey. "
                    "A contact with no foot strike or no toe off can't give a full COP path, so it can't be analysed.")
        if foot:
            st.caption(f"{plate} carries the **{foot} foot**: at mid-stance the {heel} heel marker is the lower of the two heels. "
                       "The course analyses five foot strikes of each foot, so save this plate, then switch plates and save again. One ZIP holds both.")
        else:
            st.caption("The app couldn't tell which foot is on this plate from the heel markers. Use the video or marker data to decide. The course analyses five foot strikes of each foot.")
        labels = [f"Contact {i + 1} · {a:.2f}–{b:.2f} s" for i, (a, b) in enumerate(contacts)]
        chosen_labels = st.multiselect("Contacts to analyse", labels, default=labels[:min(5, len(labels))], key=f"a4_contacts_{plate}")
        if not chosen_labels:
            st.info("Choose at least one contact.")
            st.stop()
        chosen_idx = [labels.index(lab) for lab in chosen_labels]
        focus_label = st.selectbox("Check boundaries and show six components for", chosen_labels, key=f"a4_focus_{plate}")
        focus = labels.index(focus_label)
        with st.expander("Adjust foot strike and toe off for this contact"):
            st.number_input("Foot strike (s)", 0.0, duration, contacts[focus][0], 0.001, format="%.3f", key=f"a4_fs_{plate}_{focus}")
            st.number_input("Toe off (s)", 0.0, duration, contacts[focus][1], 0.001, format="%.3f", key=f"a4_to_{plate}_{focus}")
        events = {}
        for i in chosen_idx:
            fs_t = float(st.session_state.get(f"a4_fs_{plate}_{i}", contacts[i][0]))
            to_t = float(st.session_state.get(f"a4_to_{plate}_{i}", contacts[i][1]))
            if to_t <= fs_t:
                st.error(f"Contact {i + 1}: toe off must come after foot strike.")
                st.stop()
            events[i] = (fs_t, to_t)
        st.plotly_chart(six_component_figure(None, df, plate, events[focus], f"{plate} · contact {focus + 1} · six components between FS and TO", "N", "N·m"), width="stretch")
        platforms = meta.get("force_platforms") or []
        geometry = platforms[int(p) - 1] if platforms and (intake["processing"] or {}).get("conversion") == "calibration" else None
        cops = {i: compute_cop(df, plate, *events[i], to, markers, (fwd, right), heel, geometry) for i in chosen_idx}

        st.markdown("### Predict, then look")
        prediction = st.session_state.get("a4_predictions", {}).get(plate)
        if prediction is None:
            st.write("Next you'll see where the centre of pressure travels during each contact. Commit to a prediction first. There's no penalty for being wrong; the point is to notice what surprises you.")
            with st.form(f"a4_predict_{plate}"):
                guess = st.radio(f"Along the walking direction, during one stance on {plate}, the COP will move…", PREDICTIONS, index=None, key=f"a4_guess_{plate}")
                because = st.text_input("Why do you expect that? (one line)", key=f"a4_because_{plate}")
                locked = st.form_submit_button("Lock in my prediction and show the COP")
            if locked:
                if guess is None:
                    st.warning("Choose one of the three predictions first.")
                else:
                    st.session_state.setdefault("a4_predictions", {})[plate] = {"prediction": guess, "reason": because}
                    st.rerun()
            st.stop()
        st.caption(f"Your prediction for {plate}: **{prediction['prediction']}**" + (f" — “{prediction['reason']}”" if prediction["reason"] else ""))

        frames = {"Position in the lab (as measured)": ("COPx_m", "COPy_m")}
        if heel:
            frames["Relative to the foot (belt motion removed)"] = ("COPx_foot_m", "COPy_foot_m")
        frame_name = st.radio("Show the COP", list(frames), horizontal=True, key=f"a4_frame_{plate}")
        xcol, ycol = frames[frame_name]
        c1, c2 = st.columns(2)
        for column, col, label in ((c1, xcol, "COPx · forward (m)"), (c2, ycol, "COPy · to the right (m)")):
            fig = go.Figure()
            for n, (i, cop) in enumerate(cops.items()):
                fig.add_trace(go.Scatter(x=cop.time_from_fs_s, y=cop[col], mode="lines", name=f"Contact {i + 1}", line={"color": PALETTE[n % len(PALETTE)], "width": 2}))
            fig.update_layout(title=f"{label} vs time", xaxis_title="Time since foot strike (s)", yaxis_title=label, height=330, margin={"l": 20, "r": 20, "t": 48, "b": 20}, plot_bgcolor="white", paper_bgcolor="white")
            with column:
                st.plotly_chart(fig, width="stretch")
        path = go.Figure()
        for n, (i, cop) in enumerate(cops.items()):
            path.add_trace(go.Scatter(x=cop[ycol], y=cop[xcol], mode="lines", name=f"Contact {i + 1}", line={"color": PALETTE[n % len(PALETTE)], "width": 2}))
            first = cop[[ycol, xcol]].dropna().head(1)
            if len(first):
                path.add_trace(go.Scatter(x=first[ycol], y=first[xcol], mode="markers", marker={"color": PALETTE[n % len(PALETTE)], "size": 9, "symbol": "circle-open"}, showlegend=False, hoverinfo="skip"))
        path.update_layout(title="COP path seen from above · open circle = foot strike · walking direction is up the page", xaxis_title="COPy · to the right (m)", yaxis_title="COPx · forward (m)",
                           height=460, margin={"l": 20, "r": 20, "t": 48, "b": 20}, plot_bgcolor="white", paper_bgcolor="white", yaxis={"scaleanchor": "x", "scaleratio": 1})
        st.plotly_chart(path, width="stretch")

        travel = lambda cop, col: float(cop[col].dropna().iloc[-1] - cop[col].dropna().iloc[0]) if cop[col].notna().sum() > 1 else float("nan")
        plate_travel = float(np.nanmedian([travel(c, "COPx_m") for c in cops.values()]))
        foot_travel = float(np.nanmedian([travel(c, "COPx_foot_m") for c in cops.values()])) if heel else float("nan")
        actual = PREDICTIONS[0] if plate_travel > 0.05 else PREDICTIONS[1] if plate_travel < -0.05 else PREDICTIONS[2]
        verdict = "matches" if prediction["prediction"] == actual else "doesn't match"
        message = f"In the lab the COP moved **{plate_travel:+.2f} m** along the walking direction (median of your contacts), so your prediction {verdict} what the plate measured."
        if heel and np.isfinite(foot_travel):
            belt = plate_travel - foot_travel
            if abs(belt) > 0.1:
                message += (f" Relative to the foot it moved **{foot_travel:+.2f} m**. The difference, about {abs(belt):.2f} m, is the foot itself being carried "
                            f"{'backward' if belt < 0 else 'forward'} while it was on the plate. On a treadmill the belt does that. Switch views and compare the two paths.")
            else:
                message += f" Relative to the foot it moved **{foot_travel:+.2f} m**: the foot stayed put on the plate, so the two views agree."
        st.info(message)
        with st.expander("How the COP is calculated and which way the axes point"):
            st.markdown(
                (f"- In lab axes the course formula is COP along X = −My/Fz and COP along Y = Mx/Fz (COP_final2.py), measured from the plate's origin. "
                 f"These plates sit {geometry['h_m'] * 1000:.0f} mm below the walking surface, so the app adds the height correction h·Fx/Fz and h·Fy/Fz, then the plate centre "
                 f"({geometry['centre_m'][0]:.3f}, {geometry['centre_m'][1]:.3f}) m, to place the COP on the surface in lab coordinates.\n" if geometry else
                 "- In lab axes the course formula is COP along X = −My/Fz and COP along Y = Mx/Fz (COP_final2.py), measured from the plate's origin. Without the plate calibration the app can't place it under the foot.\n") +
                f"- Samples with Fz below the toe-off threshold ({to:g} N) are left out, because dividing by a near-zero force gives meaningless positions.\n"
                f"- The course reports COP with **+X forward** and **+Y lateral to the right**. In this lab, forward is the lab's **{lab_axis_name(fwd)}** axis and right is **{lab_axis_name(right)}** ({axes_source}). The plots use the course axes.\n"
                + (f"- “Relative to the foot” subtracts how far the {heel} heel marker moved since foot strike, then starts each path at zero." if heel else ""))
        with st.form("a4_decision"):
            event_reason = st.text_area("How were foot strike and toe off identified? Did you adjust any boundary, and why?", placeholder="Refer to the thresholds, the force traces, and any limitations.")
            cop_interpretation = st.text_area("What do the COPx, COPy, and path plots show? How did they compare with your prediction? Why calculate COP?", placeholder="Describe direction and shape in both views, the theory behind the calculation, and a representative purpose.")
            submitted = st.form_submit_button(f"Save my Assignment 4 work for {plate}")
        if submitted:
            detected = {i: contacts[i] for i in chosen_idx}
            st.session_state.setdefault("a4_plates", {})[plate] = {
                "work": {"foot": foot, "foot_strike_threshold_N": hs, "toe_off_threshold_N": to, "detected_contacts_s": [list(c) for c in contacts],
                         "analysed_contacts": [{"contact": i + 1, "foot_strike_s": events[i][0], "toe_off_s": events[i][1], "adjusted": events[i] != detected[i]} for i in chosen_idx],
                         "prediction": prediction, "cop_forward_travel_m": {"lab": round(plate_travel, 4), "relative_to_foot": None if not np.isfinite(foot_travel) else round(foot_travel, 4)},
                         "event_reasoning": event_reason, "cop_interpretation": cop_interpretation},
                "cop": pd.concat([cop.assign(plate=plate, contact=i + 1) for i, cop in cops.items()], ignore_index=True),
            }
            saved = st.session_state["a4_plates"]
            work = {"plates": {k: v["work"] for k, v in saved.items()},
                    "cop_equations": {"lab_X": "centre_x + (-My + h*Fx)/Fz", "lab_Y": "centre_y + (Mx + h*Fy)/Fz", "units": "m", "geometry": geometry},
                    "course_axes": {"COPx": f"forward (lab {lab_axis_name(fwd)})", "COPy": f"right (lab {lab_axis_name(right)})", "source": axes_source}}
            cop_table = pd.concat([v["cop"] for v in saved.values()], ignore_index=True)
            save_bundle("04", make_bundle("04", forces=df, work=work, note="Assignment 5 continues with marker motion and local coordinate systems.", force_units=intake["force_units"],
                                          processing=intake["processing"], extra_files={"cop_contacts.csv": csv_bytes(cop_table)}, **bundle_args))
        saved = st.session_state.get("a4_plates", {})
        if saved:
            listed = " and ".join(f"{k} ({v['work']['foot'] or 'foot unknown'}, {len(v['work']['analysed_contacts'])} contacts)" for k, v in sorted(saved.items()))
            missing = [k for k in ("FP1", "FP2") if k not in saved]
            st.success(f"Saved in the handoff ZIP: {listed}." + (f" Switch to {missing[0]} and save it too, so both feet are covered." if missing else ""))
        offer_download("04")

    elif mid == "05":
        st.markdown("### Watch the walker, then see the coordinate systems")
        st.write("Joint angles (Assignment 6) and joint moments (Assignment 7) are both built on a frame fixed to each segment. "
                 "Watch the marker model move, predict how one of those frames will point, then look at all seven and at the ground reaction force pushing on the feet.")
        rate = meta["point_rate_hz"]
        length_per_m = 1000.0 if str(meta["point_units"]).strip().lower() == "mm" else 1.0
        needed = sorted({n for seg in SEGMENTS for part in (seg["origin"], seg["exact"][1], seg["exact"][2], seg["plane"][1], seg["plane"][2]) for n in part}
                        | {n for pair in STICKS for n in pair})
        pts = smooth_markers(markers, needed, rate, length_per_m)
        frames, missing = segment_frames(pts)
        if not frames:
            st.error("This C3D doesn't have the course marker set (SACR, ASIS, GTR, epicondyles, malleoli, 5TH, shank clusters), so no segment frames can be built.")
            st.stop()
        if missing:
            st.warning(f"Missing markers, so these frames are left out: {', '.join(missing)}.")
        fwd, right, axes_source = course_axes(markers)
        mt = markers.time_s.to_numpy(dtype=float)

        # which foot and which gait cycle
        prev = (intake.get("work") or {}).get("plates", {})
        options = []
        for plate in ("FP1", "FP2"):
            if plate in prev and len(prev[plate].get("detected_contacts_s", [])) >= 2:
                contacts, foot = [tuple(c) for c in prev[plate]["detected_contacts_s"]], prev[plate].get("foot")
            else:
                contacts = detect_contacts(df.time_s.to_numpy(dtype=float), df[f"F{plate[-1]}Z"].to_numpy(dtype=float), COURSE["hs_threshold_n"], COURSE["to_threshold_n"])
                foot = plate_foot(markers, contacts)
            if len(contacts) >= 2:
                options.append((plate, foot, contacts))
        if not options:
            st.error("No foot strikes found on either plate, so a gait cycle can't be picked. Check that the forces were processed in Assignment 3.")
            st.stop()
        col1, col2, col3 = st.columns([1, 1.4, 1])
        with col1:
            pick = st.selectbox("Follow which foot", range(len(options)), format_func=lambda k: f"{(options[k][1] or 'unknown').capitalize()} foot ({options[k][0]})", key="a5_foot")
        plate, foot, contacts = options[pick]
        cycles = [(contacts[i][0], contacts[i + 1][0]) for i in range(len(contacts) - 1) if contacts[i + 1][0] - contacts[i][0] < 2.5]
        if not cycles:
            st.error("No complete gait cycle (one foot strike to the next) on this plate.")
            st.stop()
        with col2:
            ci = st.selectbox("Gait cycle (foot strike to the next foot strike of the same foot)", range(len(cycles)),
                              format_func=lambda k: f"Cycle {k + 1} · {cycles[k][0]:.2f}–{cycles[k][1]:.2f} s", key="a5_cycle")
        with col3:
            view = st.selectbox("Camera", ["Side (from the right)", "Isometric", "Front", "Top"], key="a5_view")
        t0, t1 = cycles[ci]
        idx_all = np.where((mt >= t0) & (mt <= t1))[0]
        idx = idx_all[::max(1, int(round(rate / 40)))]

        calibrated = (intake["processing"] or {}).get("conversion") == "calibration"
        platforms = meta.get("force_platforms") or []
        grfs = []
        if calibrated and len(platforms) >= 2:
            grfs = [grf_at(df, pl, platforms[k], mt[idx_all], COURSE["to_threshold_n"]) for k, pl in enumerate(("FP1", "FP2"))]
        else:
            st.info("The GRF arrow needs forces calibrated with the plate calibration in Assignment 3, so it is left out here.")
        full = lambda arrays: [(np.full((len(mt), 3), np.nan), np.full((len(mt), 3), np.nan)) for _ in arrays]
        grf_full = full(grfs)
        for k, (cop, force) in enumerate(grfs):
            grf_full[k][0][idx_all], grf_full[k][1][idx_all] = cop, force

        prediction = st.session_state.get("a5_prediction")
        if not prediction:
            st.plotly_chart(motion_figure(pts, mt, idx, None, None, view, fwd, right, f"Markers only · {t0:.2f}–{t1:.2f} s · press Play or drag the slider"),
                            width="stretch", key="a5_markers_only")
            st.markdown("#### Before the frames appear: predict")
            st.write("The course builds each thigh's frame like this:")
            st.markdown(f"- **Left thigh:** {recipe_text(SEGMENTS[1])}\n- **Right thigh:** {recipe_text(SEGMENTS[2])}")
            st.caption("LLEP/RLEP are the lateral knee (epicondyle) markers, LMEP/RMEP the medial ones. GTR is the greater trochanter.")
            with st.form("a5_predict"):
                c1, c2 = st.columns(2)
                with c1:
                    left_guess = st.radio("Which way will the **left** thigh's red X axis point?", THIGH_X_CHOICES, index=None, key="a5_guess_left")
                with c2:
                    right_guess = st.radio("Which way will the **right** thigh's red X axis point?", THIGH_X_CHOICES, index=None, key="a5_guess_right")
                because = st.text_input("Because…", placeholder="Which marker does each X axis run toward, and where is that marker on the leg?", key="a5_because")
                locked = st.form_submit_button("Lock in my prediction and show the frames", type="primary")
            if locked:
                if left_guess is None or right_guess is None:
                    st.warning("Choose a direction for both thighs first.")
                else:
                    st.session_state["a5_prediction"] = {"left_thigh_x": left_guess, "right_thigh_x": right_guess, "because": because}
                    st.rerun()
            st.stop()

        mid_i = int(idx_all[len(idx_all) // 2])
        actual = {side: direction_name(np.nanmean(frames[f"Thigh{side[0].upper()}"]["x"][idx_all], axis=0), fwd, right)[0] for side in ("left", "right") if f"Thigh{side[0].upper()}" in frames}
        st.plotly_chart(motion_figure(pts, mt, idx, frames, grf_full, view, fwd, right,
                                      f"{(foot or 'unknown').capitalize()} foot cycle {ci + 1} · red X, green Y, blue Z · yellow GRF at the red COP"),
                        width="stretch", key="a5_full")
        st.caption("Drag to rotate, scroll to zoom, and press Play or drag the slider. The camera icon at the top right of the plot saves a picture for your report. "
                   f"Markers are low-pass filtered at {MARKER_CUTOFF_HZ:g} Hz, as in the course scripts. GRF arrow: {GRF_M_PER_N * 1000:g} m per 1000 N.")
        got = [f"left thigh X points **{actual.get('left', '?')}** (you said {prediction['left_thigh_x'].lower()})",
               f"right thigh X points **{actual.get('right', '?')}** (you said {prediction['right_thigh_x'].lower()})"]
        right_count = sum(prediction[f"{side}_thigh_x"].lower() == actual.get(side, "").lower() for side in ("left", "right"))
        st.info(f"{right_count} of 2 right: {got[0]}; {got[1]}. The left thigh's X runs lateral to medial and the right thigh's runs medial to lateral, "
                "so both end up pointing to the walker's right. Every frame in the course is built the same way: X to the right, Y forward, Z up. "
                "Keep that in mind in Assignment 6, when the same rotation can mean abduction on one leg and adduction on the other.")
        table = []
        for seg in SEGMENTS:
            if seg["key"] in frames:
                f = frames[seg["key"]]
                table.append({"Segment": seg["name"], "How it is built": recipe_text(seg),
                              **{f"{a.upper()} points": "{} ({:.2f})".format(*direction_name(f[a][mid_i], fwd, right)) for a in "xyz"}})
        st.markdown("#### The seven frames")
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption(f"Directions at mid-cycle ({mt[mid_i]:.2f} s); the number is how closely the axis lines up with that direction (1 = exactly). "
                   f"Forward and right come from the pelvis markers: forward is lab {lab_axis_name(fwd)}, right is lab {lab_axis_name(right)}.")

        st.markdown("#### Pause at two moments")
        st.write("Pick two moments in this cycle that tell you something, for example just after foot strike and in mid-swing. Look at the frames and the GRF at each.")
        side_key = (foot or "left")[0].upper()
        loaded_k = 0 if plate == "FP1" else 1
        moments_out = []
        cols = st.columns(2)
        for k, (label, default) in enumerate((("A", 0.03), ("B", 0.75))):
            with cols[k]:
                tm = st.slider(f"Moment {label} (s)", float(mt[idx_all[0]]), float(mt[idx_all[-1]]), float(t0 + default * (t1 - t0)), 1 / rate, format="%.3f", key=f"a5_moment_{label}")
                i = int(np.argmin(np.abs(mt - tm)))
                st.plotly_chart(snapshot_figure(pts, i, frames, grf_full, view, fwd, right, f"Moment {label} · {mt[i]:.3f} s · {100 * (mt[i] - t0) / (t1 - t0):.0f}% of the cycle"),
                                width="stretch", key=f"a5_snap_{label}")
                row = {"moment": label, "time_s": round(float(mt[i]), 4), "cycle_percent": round(100 * (mt[i] - t0) / (t1 - t0), 1)}
                for side, name in (("L", "left"), ("R", "right")):
                    if f"Thigh{side}" in frames and f"Shank{side}" in frames and "Pelvis" in frames:
                        row[f"{name}_hip_axes_angle_deg"] = round(angle_between(frames["Pelvis"]["z"][i], frames[f"Thigh{side}"]["z"][i]), 1)
                        row[f"{name}_knee_axes_angle_deg"] = round(angle_between(frames[f"Thigh{side}"]["z"][i], frames[f"Shank{side}"]["z"][i]), 1)
                if grfs:
                    cop, force = grf_full[loaded_k][0][i], grf_full[loaded_k][1][i]
                    loaded = bool(np.isfinite(cop[0]))
                    row["followed_foot_loaded"] = loaded
                    for joint, seg in (("ankle", f"Foot{side_key}"), ("knee", f"Shank{side_key}"), ("hip", f"Thigh{side_key}")):
                        if seg in frames:
                            off = grf_offset_cm(cop, force, frames[seg]["origin"][i], fwd) if loaded else float("nan")
                            row[f"grf_vs_{joint}_cm"] = None if not np.isfinite(off) else round(off, 1)
                moments_out.append(row)
                lines = []
                for name in ("left", "right"):
                    if f"{name}_knee_axes_angle_deg" in row:
                        lines.append(f"{name.capitalize()}: hip {row[f'{name}_hip_axes_angle_deg']:.0f}°, knee {row[f'{name}_knee_axes_angle_deg']:.0f}° between long (Z) axes")
                if grfs:
                    if row.get("followed_foot_loaded"):
                        lines.append("GRF on the " + (foot or "followed") + " foot passes " + ", ".join(
                            f"{abs(row[f'grf_vs_{j}_cm']):.0f} cm {'in front of' if row[f'grf_vs_{j}_cm'] > 0 else 'behind'} the {j}"
                            for j in ("ankle", "knee", "hip") if row.get(f"grf_vs_{j}_cm") is not None))
                    else:
                        lines.append(f"The {foot or 'followed'} foot is off the ground: no GRF on it.")
                st.markdown("\n".join(f"- {line}" for line in lines))
        st.caption("The angle between two long axes is a first look only: it ignores direction and the other two axes. Assignment 6 splits joint motion into three angles with a rotation sequence. "
                   "Where the GRF passes a joint is a first look at Assignment 7: a force passing in front of or behind a joint tends to turn it.")

        with st.form("a5_decision"):
            describe = st.text_area("Describe the pelvis, thigh and shank frames at Moment A and Moment B. What changed between them, and why?",
                                    placeholder="Name the moments (gait events), then describe how the axes moved.")
            sides = st.text_area("Both thighs' X axes point to the right. What does that mean when you compare a left and a right hip angle in Assignment 6?",
                                 placeholder="Think about which way a positive rotation about each axis turns each leg.")
            grf_text = st.text_area("Where does the GRF pass the knee and hip at each moment, and what would it tend to do to each joint?",
                                    placeholder="Use the distances above and what you see in the viewer.")
            submitted = st.form_submit_button("Save my Assignment 5 work", type="primary")
        if submitted:
            cols_out = {"time_s": mt[idx_all]}
            for key, f in frames.items():
                for part in ("origin", "x", "y", "z"):
                    for j, ax in enumerate("XYZ"):
                        cols_out[f"{key}_{'O' if part == 'origin' else part}{ax}"] = f[part][idx_all, j]
            frame_csv = pd.DataFrame(cols_out)
            work = {"foot": foot, "plate": plate, "cycle_s": [round(t0, 4), round(t1, 4)], "marker_filter": {"type": "Butterworth zero-lag (2nd order run twice)", "cutoff_hz": MARKER_CUTOFF_HZ},
                    "segment_frames": {seg["key"]: recipe_text(seg) for seg in SEGMENTS if seg["key"] in frames}, "missing_segments": missing,
                    "prediction": prediction, "thigh_x_actual": actual, "prediction_correct": int(right_count), "moments": moments_out,
                    "grf_shown": bool(grfs), "course_axes": {"forward": f"lab {lab_axis_name(fwd)}", "right": f"lab {lab_axis_name(right)}", "source": axes_source},
                    "frames_description": describe, "left_right_comparison": sides, "grf_interpretation": grf_text}
            save_bundle("05", make_bundle("05", forces=df, work=work, note="Assignment 6 turns these segment frames into joint angles.", force_units=intake["force_units"],
                                          processing=intake["processing"], extra_files={"segment_frames.csv": csv_bytes(frame_csv)}, **bundle_args))
            st.success("Saved: your prediction, the two moments, your answers, and every frame's axes over this cycle (segment_frames.csv).")
        offer_download("05")

    else:
        goals = {
            "06": ("Carry forward the coordinate frame work", "Students inspect all three angle components at ankle, knee, and hip and explain anatomical meaning and extraction sequence."),
            "07": ("Combine validated force and kinematics bundles", "Students compare two trials and trace motion and external forces into joint force and moment plots."),
            "08": ("Combine synchronized EMG and force data", "Students identify activation bursts and quiet periods, then relate timing to GRF contacts and gait phases. This stage needs the course EMG scripts and an EMG-bearing data file."),
        }
        st.subheader(goals[mid][0])
        st.write(goals[mid][1])
        st.info("This module is an early learning scaffold. Its calculations and course-specific conventions need the instructor's confirmation; your notes and validated input files can still be carried forward in a named ZIP.")
        prompt = {
            "06": "Which angle components would you inspect first, and what coordinate-system or rotation-sequence details affect their anatomical meaning?",
            "07": "Which two trial characteristics would you compare, and what inputs from earlier assignments contribute to inverse dynamics?",
            "08": "Which EMG bursts and gait events would you want to compare? What processing or synchronization details would you need to confirm?",
        }[mid]
        with st.form(f"a{mid}_scaffold"):
            reflection = st.text_area("Save a planning note for this assignment", placeholder=prompt)
            submitted = st.form_submit_button(f"Save my Assignment {int(mid)} notes")
        if submitted:
            work = {"stage": "learning_scaffold", "student_note": reflection, "input_point_rate_hz": meta["point_rate_hz"], "input_analog_rate_hz": meta["analog_rate_hz"]}
            next_note = f"Assignment {int(mid) + 1} continues with the next PHED 4136 learning module." if mid != "08" else "Final assignment bundle."
            save_bundle(mid, make_bundle(mid, forces=df, work=work, note=next_note, force_units=intake["force_units"], processing=intake["processing"], **bundle_args))
            st.success("Your note and validated input files are saved in the next handoff ZIP.")
        offer_download(mid)

st.divider()
st.caption("Discussion prototype · built-in signals are synthetic · no biomechanical outputs validated")
