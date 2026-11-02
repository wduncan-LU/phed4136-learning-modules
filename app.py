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
# Defaults taken from the course script COP_final2.py / process_cop(), written for p6_trial8.c3d.
# Baseline windows are file-specific; moment scaling is commented out in the course script and still unconfirmed.
COURSE = {
    "force_scale": -1000.0,
    "moment_scale": 1.0,
    "baseline_s": {"FP1": (6.6, 6.9), "FP2": (14.0, 14.25)},
    "cutoff_hz": 20,
    "filter_order": 2,
    "hs_threshold_n": 100.0,
    "to_threshold_n": 60.0,
}
CSV_FLOAT = "%.8g"
BUNDLE_FORMAT = "phed4136-learning-bundle"
SCHEMA_VERSION = 2
PALETTE = ["#116b68", "#d36b39", "#3f5d8a", "#8c4c63", "#71883f", "#72598e"]


def plate_channels(plate: str) -> list[str]:
    p = plate[-1]
    return [f"F{p}{axis}" for axis in "XYZ"] + [f"M{p}{axis}" for axis in "XYZ"]


def sample_rate(frame: pd.DataFrame) -> float:
    return 1 / float(np.median(np.diff(frame.time_s.to_numpy(dtype=float))))


# ---------------------------------------------------------------- synthetic demo trial

@st.cache_data(show_spinner=False)
def demo_c3d() -> bytes:
    """Deterministic synthetic trial shaped like the course files; not measured biomechanics data.

    Forces are stored in raw analog units (newtons / -1000) so the course scale factor applies.
    Moments are stored directly in N·m. The walker is off plate 1 during 6.48–7.53 s so the
    course baseline windows (6.6–6.9 s and 14.0–14.25 s) are quiet.
    """
    rng = np.random.default_rng(4136)
    fs, duration = 1200, 16.0
    t = np.arange(0, duration, 1 / fs)
    analogs, labels = [], []
    for plate, offset in (("1", 0.18), ("2", 0.70)):
        s = ((t - offset) % 1.05) / 0.62
        on = s <= 1
        pulse = np.where(on, np.sin(np.pi * np.clip(s, 0, 1)) ** 1.5, 0.0)
        if plate == "1":
            pulse[(t >= 6.48) & (t < 7.53)] = 0
        on = pulse > 0
        fz = 720 * pulse
        fx = -80 * np.sin(2 * np.pi * s) * on * pulse ** 0.3
        fy = 25 * np.sin(np.pi * s) * on
        cop_x = -0.12 + 0.27 * np.clip(s, 0, 1)
        cop_y = 0.02 * np.sin(np.pi * np.clip(s, 0, 1))
        bias = {"X": -0.05, "Y": 0.03, "Z": -0.4 if plate == "1" else -0.2}
        for axis, values in (("X", fx), ("Y", fy), ("Z", fz)):
            analogs.append(values / COURSE["force_scale"] + bias[axis] + rng.normal(0, 0.012, t.size))
            labels.append(f"F{plate}{axis}")
        for axis, values, b in (("X", fz * cop_y, 2.0), ("Y", -fz * cop_x, -1.5), ("Z", 3 * np.sin(2 * np.pi * s) * on, 0.5)):
            analogs.append(values + b + rng.normal(0, 0.8, t.size))
            labels.append(f"M{plate}{axis}")
    order = [labels.index(c) for c in PLATE_CHANNELS]
    analogs = [analogs[i] for i in order] + [np.sin(2 * np.pi * t)]
    labels = PLATE_CHANNELS + ["SYNC"]

    point_rate, ratio = 120, fs // 120
    pt = t[::ratio]
    markers = {"LASI": (0, 120, 950), "RASI": (0, -120, 950), "SACR": (-150, 0, 960), "LHEE": (-60, 90, 60), "RHEE": (-60, -90, 60)}
    points = np.ones((4, len(markers), pt.size))
    for j, (name, (x0, y0, z0)) in enumerate(markers.items()):
        phase = 2 * np.pi * pt / 1.05 + j
        points[0, j] = 1200 * pt + x0
        points[1, j] = y0 + 15 * np.sin(phase / 2)
        points[2, j] = z0 + (20 if z0 > 500 else 60) * np.sin(phase)
    c3d = ezc3d.c3d()
    c3d["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    c3d["parameters"]["POINT"]["RATE"]["value"] = [point_rate]
    c3d["parameters"]["POINT"]["LABELS"]["value"] = list(markers)
    c3d["data"]["points"] = points
    c3d["parameters"]["ANALOG"]["RATE"]["value"] = [fs]
    c3d["parameters"]["ANALOG"]["LABELS"]["value"] = labels
    c3d["data"]["analogs"] = np.array(analogs).reshape(1, len(labels), -1)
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
    meta = {
        "point_rate_hz": point_rate,
        "point_units": point_units,
        "marker_labels": point_labels,
        "analog_labels": list(analog_frame)[1:],
        "analog_units": dict(zip(analog_labels, map(str, analog_units))) if len(analog_units) else {},
        "analog_rate_hz": analog_rate,
        "duration_s": float(marker_frame["time_s"][-1]) if points.shape[2] else 0.0,
    }
    return pd.DataFrame(marker_frame), pd.DataFrame(analog_frame), meta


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

def process_forces(forces: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Scale, de-bias (per plate), then low-pass filter, in the order used by COP_final2.py."""
    out = forces.copy()
    times = out.time_s.to_numpy(dtype=float)
    sos = None
    if settings["filter"]:
        sos = butter(settings["filter_order"], settings["cutoff_hz"], btype="lowpass", fs=sample_rate(out), output="sos")
    for plate in ("FP1", "FP2"):
        start, end = settings["baseline_s"][plate]
        mask = (times >= start) & (times <= end)
        for channel in plate_channels(plate):
            values = out[channel].to_numpy(dtype=float) * (settings["force_scale"] if channel.startswith("F") else settings["moment_scale"])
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


def rough_contacts(times: np.ndarray, fz_raw: np.ndarray) -> list[tuple[float, float]]:
    """Locate likely contacts in unscaled data, only to suggest default windows."""
    z = fz_raw - np.median(fz_raw)
    if abs(z.min()) > abs(z.max()):
        z = -z
    peak = z.max()
    if peak <= 0:
        return []
    return detect_contacts(times, z, 0.3 * peak, 0.2 * peak, 0.15)


def compute_cop(frame: pd.DataFrame, plate: str, start: float, end: float, min_fz: float) -> pd.DataFrame:
    p = plate[-1]
    window = frame[(frame.time_s >= start) & (frame.time_s <= end)]
    fz = window[f"F{p}Z"].to_numpy()
    loaded = fz > min_fz
    return pd.DataFrame({
        "time_s": window.time_s.to_numpy(),
        "time_from_fs_s": window.time_s.to_numpy() - start,
        "COPx": np.where(loaded, -window[f"M{p}Y"].to_numpy() / np.where(loaded, fz, 1), np.nan),
        "COPy": np.where(loaded, window[f"M{p}X"].to_numpy() / np.where(loaded, fz, 1), np.nan),
    })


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
    _, analogs, _ = c3d_tables(raw)
    forces, other = split_analogs(analogs)
    work = {"note": "Built-in synthetic example"}
    if int(module_id) <= 3:
        return make_bundle("01", c3d=raw, analog=other, forces=forces, work=work, lineage=[], note="", source_kind="synthetic_demo", force_units="raw analog units")
    settings = default_processing(forces)
    processed = process_forces(forces, settings)
    return make_bundle("03", c3d=raw, analog=other, forces=processed, raw_forces=forces, work=work, lineage=["01", "02"], note="",
                       source_kind="synthetic_demo", force_units="N (forces); moment units unconfirmed", processing=settings)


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


def default_processing(forces: pd.DataFrame) -> dict:
    """Course scaling and filter; baseline defaults to each plate's quietest 0.3 s of scaled Fz.

    COP_final2.py's fixed windows (COURSE["baseline_s"]) fall mid-stance on p6_trial8.c3d,
    so they are offered as a reference rather than used as the default.
    """
    times = forces.time_s.to_numpy(dtype=float)
    baselines = {plate: quiet_window(times, forces[f"F{plate[-1]}Z"].to_numpy(dtype=float) * COURSE["force_scale"]) for plate in ("FP1", "FP2")}
    return {"force_scale": COURSE["force_scale"], "moment_scale": COURSE["moment_scale"], "debias": True, "baseline_s": baselines,
            "filter": True, "cutoff_hz": COURSE["cutoff_hz"], "filter_order": COURSE["filter_order"]}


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
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, subplot_titles=channels, vertical_spacing=0.1, horizontal_spacing=0.12)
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
            "lineage": lineage, "lineage_confirmed": manifest is not None, "processing": processing, "force_units": force_units}


# ---------------------------------------------------------------- page

st.markdown("""
<style>
html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
h1 { font-family: Georgia, serif !important; font-weight: 500 !important; letter-spacing: -.02em; color: #1f313b; }
.eyebrow { color:#116b68; font-size:.76rem; font-weight:700; letter-spacing:.13em; margin: .35rem 0 .4rem; }
.dek { color:#52616a; font-size:1.02rem; margin:0 0 1.4rem; max-width:920px; }
section[data-testid="stSidebar"] { background:#f1f3f2; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Gait lab")
    st.caption("A guided workspace for the PHED 4136 assignment sequence")
    st.divider()
    chosen = st.radio("Choose an assignment", MODULES, format_func=lambda m: f"{m[0]}  ·  {m[1]}")
    st.divider()
    st.caption("Prototype scope")
    st.markdown("**Walkthroughs:** 1–4 (4 provisional)  \n**Scaffolds with handoff:** 5–8")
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
        st.write("Choose exactly two foot-strike windows. Decide how to scale and de-bias the data and whether to filter it, then compare every force and moment component before and after.")
        if duration < 1.2:
            st.error("This trial is too short to select two separate contact windows.")
            st.stop()
        if intake["processing"]:
            st.warning("The manifest says these forces were already processed in an earlier assignment. Start from the Assignment 1 or 2 bundle so processing is not applied twice.")
        defaults = default_processing(df)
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
        suggested = {plate: rough_contacts(times, df[f"F{plate[-1]}Z"].to_numpy()) for plate in {plate_1, plate_2}}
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
            scale_force = st.number_input("Force scale factor", value=defaults["force_scale"], step=100.0, format="%.6g", help="The course script multiplies force channels by −1000 to convert to newtons.")
            scale_moment = st.number_input("Moment scale factor", value=defaults["moment_scale"], step=0.1, format="%.6g", help="The course script leaves moments unscaled (the scaling line is commented out). Moment units are not yet confirmed.")
            debias = st.checkbox("Subtract the mean signal in a baseline interval for each plate", value=True)
            baselines = {}
            for plate in ("FP1", "FP2"):
                baselines[plate] = st.slider(f"{plate} baseline interval (s)", 0.0, duration, tuple(defaults["baseline_s"][plate]), 0.01, disabled=not debias, key=f"a3_baseline_{plate}")
                spread = baseline_spread(times, df[f"F{plate[-1]}Z"].to_numpy(dtype=float) * scale_force, baselines[plate])
                if debias and spread > 50:
                    st.warning(f"{plate}: Fz varies a lot in this window (SD {spread:.0f} N after scaling), so the plate is probably loaded here. A baseline should come from a period with no foot on the plate.")
                elif debias:
                    st.caption(f"{plate} baseline · Fz SD {spread:.0f} N after scaling")
            filtered = st.radio("Filtering", ["Butterworth low-pass", "No filter"], horizontal=True) == "Butterworth low-pass"
            rate = sample_rate(df)
            max_cutoff = max(5, min(100, int(rate / 2) - 1))
            cutoff = st.slider("Low-pass cutoff (Hz)", 5, max_cutoff, min(defaults["cutoff_hz"], max_cutoff), 1, disabled=not filtered)
        st.caption(f"Scaling and filter defaults follow the course script COP_final2.py: forces × −1000, then a {COURSE['filter_order']}nd-order zero-lag Butterworth at 20 Hz. Each baseline defaults to the quietest 0.3 s of that plate's vertical force. The course script uses fixed windows ({COURSE['baseline_s']['FP1'][0]}–{COURSE['baseline_s']['FP1'][1]} s for FP1, {COURSE['baseline_s']['FP2'][0]}–{COURSE['baseline_s']['FP2'][1]} s for FP2); try them and compare.")
        if debias and any(((times >= a) & (times <= b)).sum() < 2 for a, b in baselines.values()):
            st.error("A baseline interval contains too few samples. Choose a longer interval.")
            st.stop()
        settings = {"force_scale": scale_force, "moment_scale": scale_moment, "debias": debias, "baseline_s": {k: list(v) for k, v in baselines.items()},
                    "filter": filtered, "cutoff_hz": cutoff, "filter_order": COURSE["filter_order"], "sample_rate_hz": round(rate, 6)}
        processed = process_forces(df, settings)
        overview = chart(processed, list(dict.fromkeys([f"F{plate_1[-1]}Z", f"F{plate_2[-1]}Z"])), "Full-trial vertical force after your choices · N · locate two contacts")
        overview.add_vrect(x0=contact_1[0], x1=contact_1[1], fillcolor="#d36b39", opacity=0.15, line_width=0, annotation_text="Contact 1")
        overview.add_vrect(x0=contact_2[0], x1=contact_2[1], fillcolor="#116b68", opacity=0.13, line_width=0, annotation_text="Contact 2")
        if debias:
            for plate, (a, b) in baselines.items():
                overview.add_vrect(x0=a, x1=b, fillcolor="#89939a", opacity=0.18, line_width=0, annotation_text=f"{plate} baseline", annotation_position="bottom left")
        st.plotly_chart(overview, width="stretch")
        windows_are_separate = contact_1[1] < contact_2[0]
        if not windows_are_separate:
            st.warning("Choose two separate windows in time order so each one represents a different contact.")
        else:
            st.success("Two separate, ordered contact windows are selected.")
        scaled_only = df.copy()
        for channel in PLATE_CHANNELS:
            scaled_only[channel] = df[channel] * (scale_force if channel.startswith("F") else scale_moment)
        contact_tabs = st.tabs([f"Foot strike 1 · {plate_1} · {contact_1[0]:.2f}–{contact_1[1]:.2f} s", f"Foot strike 2 · {plate_2} · {contact_2[0]:.2f}–{contact_2[1]:.2f} s"])
        for tab, window, plate, tab_name in zip(contact_tabs, (contact_1, contact_2), (plate_1, plate_2), ("Contact 1", "Contact 2")):
            with tab:
                st.plotly_chart(six_component_figure(scaled_only, processed, plate, window, f"{plate} · {tab_name} · six components", "N", "moment (units unconfirmed)"), width="stretch")
        st.caption("“Before” is the raw signal multiplied by your scale factors, so it can share an axis with “After”. The difference between the two lines shows your de-biasing and filtering.")
        with st.form("a3_decision"):
            explanation = st.text_area("How did your choices change the signals? Why did you choose these settings?", placeholder="Explain scaling, de-biasing, and filtering: what each is, how you applied it, and why it matters.")
            submitted = st.form_submit_button("Save my Assignment 3 work", disabled=not windows_are_separate)
        if submitted:
            work = {"contact_plan": contact_plan, "contact_plates": [plate_1, plate_2], "contact_windows_s": [list(contact_1), list(contact_2)], "processing": settings, "student_explanation": explanation}
            save_bundle("03", make_bundle("03", forces=processed, raw_forces=df, work=work, note="Assignment 4 uses these processed force and moment signals to find contacts and calculate COP.",
                                          force_units="N (forces); moment units unconfirmed", processing=settings, **bundle_args))
            st.success("Both contact windows, all six processed channels, and your settings are saved in the next handoff ZIP.")
        offer_download("03")

    elif mid == "04":
        st.markdown("### Find contact events and calculate centre of pressure")
        st.write("Contacts are found on the processed vertical force: foot strike when Fz rises to the first threshold, toe off when it falls below the second. Choose the contacts to analyse, check each boundary, then interpret the COP plots.")
        if intake["processing"]:
            proc = intake["processing"]
            st.caption(f"Forces processed in Assignment 3: force scale {proc['force_scale']:g} · moment scale {proc['moment_scale']:g} · de-bias {'on' if proc['debias'] else 'off'} · {'Butterworth ' + str(proc['cutoff_hz']) + ' Hz' if proc['filter'] else 'no filter'}.")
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
        overview = chart(df, [f"F{p}Z"], f"{plate} vertical force · {len(contacts)} contacts detected")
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
        st.caption("The handout asks for several foot strikes of each foot (the posted course code handles five). Repeat this on the other plate if each foot lands on a different plate.")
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
        st.plotly_chart(six_component_figure(None, df, plate, events[focus], f"{plate} · contact {focus + 1} · six components between FS and TO", "N", "moment (units unconfirmed)"), width="stretch")
        cops = {i: compute_cop(df, plate, *events[i], to) for i in chosen_idx}
        c1, c2 = st.columns(2)
        for column, axis in ((c1, "COPx"), (c2, "COPy")):
            fig = go.Figure()
            for n, (i, cop) in enumerate(cops.items()):
                fig.add_trace(go.Scatter(x=cop.time_from_fs_s, y=cop[axis], mode="lines", name=f"Contact {i + 1}", line={"color": PALETTE[n % len(PALETTE)], "width": 2}))
            fig.update_layout(title=f"{axis} vs time · units unconfirmed", xaxis_title="Time since foot strike (s)", height=330, margin={"l": 20, "r": 20, "t": 48, "b": 20}, plot_bgcolor="white", paper_bgcolor="white")
            with column:
                st.plotly_chart(fig, width="stretch")
        path = go.Figure()
        for n, (i, cop) in enumerate(cops.items()):
            path.add_trace(go.Scatter(x=cop.COPx, y=cop.COPy, mode="lines", name=f"Contact {i + 1}", line={"color": PALETTE[n % len(PALETTE)], "width": 2}))
        path.update_layout(title="COPx vs COPy · path · units unconfirmed", xaxis_title="COPx", yaxis_title="COPy", height=420, margin={"l": 20, "r": 20, "t": 48, "b": 20}, plot_bgcolor="white", paper_bgcolor="white", yaxis={"scaleanchor": "x", "scaleratio": 1})
        st.plotly_chart(path, width="stretch")
        st.info(f"COPx = −My/Fz and COPy = Mx/Fz, as in the course script COP_final2.py. Samples with Fz below the toe-off threshold ({to:g} N) are left out. The COP units depend on the moment scaling, which has not been confirmed, and no plate-origin offset is applied.")
        with st.form("a4_decision"):
            event_reason = st.text_area("How were foot strike and toe off identified? Did you adjust any boundary, and why?", placeholder="Refer to the thresholds, the force traces, and any limitations.")
            cop_interpretation = st.text_area("What do the COPx, COPy, and path plots show? Why calculate COP?", placeholder="Describe direction and shape, the theory behind the calculation, and a representative purpose.")
            submitted = st.form_submit_button("Save my Assignment 4 work")
        if submitted:
            detected = {i: contacts[i] for i in chosen_idx}
            work = {"force_plate": plate, "foot_strike_threshold_N": hs, "toe_off_threshold_N": to, "detected_contacts_s": [list(c) for c in contacts],
                    "analysed_contacts": [{"contact": i + 1, "foot_strike_s": events[i][0], "toe_off_s": events[i][1], "adjusted": events[i] != detected[i]} for i in chosen_idx],
                    "cop_equations": {"COPx": "-My/Fz", "COPy": "Mx/Fz", "units": "unconfirmed"}, "event_reasoning": event_reason, "cop_interpretation": cop_interpretation}
            cop_table = pd.concat([cop.assign(contact=i + 1) for i, cop in cops.items()], ignore_index=True)
            save_bundle("04", make_bundle("04", forces=df, work=work, note="Assignment 5 continues with marker motion and local coordinate systems.", force_units=intake["force_units"],
                                          processing=intake["processing"], extra_files={"cop_contacts.csv": csv_bytes(cop_table)}, **bundle_args))
            st.success("Your contact events, thresholds, COP data, and explanations are saved in the next handoff ZIP.")
        offer_download("04")

    else:
        goals = {
            "05": ("Start with a C3D file or marker bundle", "Students inspect animated markers, pause at a useful frame, and relate pelvis and limb coordinate axes to movement."),
            "06": ("Carry forward the coordinate frame work", "Students inspect all three angle components at ankle, knee, and hip and explain anatomical meaning and extraction sequence."),
            "07": ("Combine validated force and kinematics bundles", "Students compare two trials and trace motion and external forces into joint force and moment plots."),
            "08": ("Combine synchronized EMG and force data", "Students identify activation bursts and quiet periods, then relate timing to GRF contacts and gait phases. This stage needs the course EMG scripts and an EMG-bearing data file."),
        }
        st.subheader(goals[mid][0])
        st.write(goals[mid][1])
        st.info("This module is an early learning scaffold. Its calculations and course-specific conventions need the instructor's confirmation; your notes and validated input files can still be carried forward in a named ZIP.")
        prompt = {
            "05": "At a frame you would pause on, what would you look for in the pelvis and limb coordinate systems?",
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
