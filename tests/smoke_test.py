"""Headless smoke test for app.py using Streamlit AppTest.

Run from learning_modules_prototype/:  python tests/smoke_test.py [path/to/course_trial.c3d]

1. Walks all eight assignments with the built-in synthetic files.
2. If a course C3D is available (default: ../grenier_version1/p6_trial8.c3d), uploads it to
   Assignment 1 and carries each downloaded ZIP's files into the next assignment through 1→5,
   the way a student would.
3. Checks the intake rejects a tampered file, misaligned files, and bad CSV/C3D content.
It does not validate any biomechanical result.
"""
import ast
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent.parent
APP = HERE / "app.py"
COURSE_C3D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "grenier_version1" / "p6_trial8.c3d"
tree = ast.parse(APP.read_text())
MODULES = next([tuple(x) for x in ast.literal_eval(n.value)] for n in tree.body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "MODULES")
INTAKE = {"c3d": "trial_source.c3d", "analog": "analog_signal.csv", "force": "force_signals.csv", "manifest": "bundle_manifest.json"}
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    return bool(cond)


def open_module(mid):
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(MODULES[int(mid) - 1]).run()
    return at


def problems(at):
    return [str(e.message) for e in at.exception] + [str(e.value) for e in at.error]


def intake(mid, files=None, demo=False):
    """Open a module, pass the bundle instructions, and supply files. Returns the AppTest."""
    at = open_module(mid)
    at.button(key=f"{mid}_continue_intro").click().run()
    if demo:
        at.checkbox(key=f"{mid}_use_demo").check().run()
    else:
        for role, content in files.items():
            at.file_uploader(key=f"{mid}_{role}").upload(INTAKE[role], content).run()
    return at


def continue_and_save(at, mid, label):
    keys = {b.key for b in at.button}
    if not check(f"{label}: Continue enabled", f"{mid}_continue_analysis" in keys, "; ".join(problems(at))):
        return None
    at.button(key=f"{mid}_continue_analysis").click().run()
    if mid == "04":
        predict(at, label)
    if mid == "05":
        predict_frames(at, label)
    return save(at, mid, label)


def predict_frames(at, label):
    """Assignment 5 hides the segment frames until the student predicts the thigh X axes."""
    check(f"{label}: frames hidden before prediction", not any("Save my Assignment" in str(b.label) for b in at.button), "; ".join(problems(at)))
    at.radio(key="a5_guess_left").set_value("To the walker's right")
    at.radio(key="a5_guess_right").set_value("To the walker's left")
    at.text_input(key="a5_because").input("medial marker")
    next(b for b in at.button if "Lock in my prediction" in str(b.label)).click().run()


def predict(at, label, plate="FP1"):
    """Assignment 4 hides the COP until the student commits to a prediction."""
    check(f"{label}: COP hidden before prediction", not any("Save my Assignment" in str(b.label) for b in at.button))
    at.radio(key=f"a4_guess_{plate}").set_value("Forward, from heel toward toe")
    at.text_input(key=f"a4_because_{plate}").input("heel strikes first")
    next(b for b in at.button if "Lock in my prediction" in str(b.label)).click().run()


def save(at, mid, label):
    for ta in at.text_area:
        ta.set_value("smoke-test note")
    submit = [b for b in at.button if "Save my Assignment" in str(b.label)]
    if not check(f"{label}: save button shown", submit, "; ".join(problems(at))):
        return None
    submit[0].click().run()
    check(f"{label}: no errors", not problems(at), "; ".join(problems(at)))
    data = at.session_state["bundles"].get(mid) if "bundles" in at.session_state else None
    if not check(f"{label}: ZIP produced", data):
        return None
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    check(f"{label}: ZIP has role files", set(INTAKE.values()) <= names, ", ".join(sorted(names)))
    return data


def bundle_files(data):
    zf = zipfile.ZipFile(io.BytesIO(data))
    return {role: zf.read(name) for role, name in INTAKE.items()}


def check_a5(data, label):
    zf = zipfile.ZipFile(io.BytesIO(data))
    work = json.loads(zf.read("student_work.json"))
    check(f"{label}: all seven frames built", len(work["segment_frames"]) == 7 and not work["missing_segments"], str(work["missing_segments"]))
    check(f"{label}: both thigh X axes point right", work["thigh_x_actual"] == {"left": "to the walker's right", "right": "to the walker's right"}, str(work["thigh_x_actual"]))
    check(f"{label}: prediction scored (1 of 2)", work["prediction_correct"] == 1, str(work["prediction_correct"]))
    check(f"{label}: GRF shown", work["grf_shown"])
    a = work["moments"][0]
    check(f"{label}: moment A has the followed foot loaded", a.get("followed_foot_loaded") is True, str(a))
    check(f"{label}: knee angle plausible at moment A (0-40 deg)", 0 <= a["left_knee_axes_angle_deg"] <= 40 and 0 <= a["right_knee_axes_angle_deg"] <= 70, str(a))
    frames = np.genfromtxt(io.BytesIO(zf.read("segment_frames.csv")), delimiter=",", names=True)
    up = np.nanmean(frames["Pelvis_zZ"])
    check(f"{label}: pelvis Z points up", up > 0.9, f"{up:.2f}")
    return work


# 1. Built-in synthetic files ------------------------------------------------------------------
for module in MODULES:
    mid = module[0]
    if mid == "01":
        save(open_module("01"), "01", "demo A01")
        continue
    at = open_module(mid)
    at.button(key=f"{mid}_continue_intro").click().run()
    check(f"demo A{mid}: Continue disabled with no files", at.button(key=f"{mid}_continue_disabled").disabled)
    at.checkbox(key=f"{mid}_use_demo").check().run()
    data = continue_and_save(at, mid, f"demo A{mid}")
    if mid == "04" and data:
        work = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("student_work.json"))
        fp1 = work["plates"]["FP1"]
        check("demo A04: contacts detected", len(fp1["detected_contacts_s"]) >= 3, str(fp1["detected_contacts_s"]))
        check("demo A04: plate 1 is the left foot", fp1["foot"] == "left", str(fp1["foot"]))
        check("demo A04: prediction saved", fp1["prediction"]["prediction"].startswith("Forward"))
        check("demo A04: treadmill carries the COP backward in the lab", fp1["cop_forward_travel_m"]["lab"] < -0.2, str(fp1["cop_forward_travel_m"]))
        check("demo A04: COP moves heel to toe relative to the foot (0.1-0.3 m)", 0.1 < fp1["cop_forward_travel_m"]["relative_to_foot"] < 0.3, str(fp1["cop_forward_travel_m"]))
    if mid == "05" and data:
        check_a5(data, "demo A05")

# 2. Course C3D chain through real uploads --------------------------------------------------------
if COURSE_C3D.exists():
    at = open_module("01")
    at.file_uploader(key="a1_c3d").upload(COURSE_C3D.name, COURSE_C3D.read_bytes()).run()
    check("course A01: C3D accepted", not problems(at), "; ".join(problems(at)))
    bundle = save(at, "01", "course A01")
    for mid in ("02", "03", "04", "05"):
        if not bundle:
            break
        at = intake(mid, bundle_files(bundle))
        bundle = continue_and_save(at, mid, f"course A{mid}")
        if bundle:
            manifest = json.loads(zipfile.ZipFile(io.BytesIO(bundle)).read("bundle_manifest.json"))
            check(f"course A{mid}: lineage carried from manifest", manifest["lineage"] == [f"{n:02d}" for n in range(1, int(mid) + 1)], str(manifest["lineage"]))
        if mid == "05" and bundle:
            work = check_a5(bundle, "course A05")
            b = work["moments"][1]
            check("course A05: followed foot in swing at moment B", b.get("followed_foot_loaded") is False, str(b))
            print(f"  info: p6 moments {work['moments']}")
        if mid == "03" and bundle:
            zf = zipfile.ZipFile(io.BytesIO(bundle))
            check("course A03: raw forces kept raw", b"F1Z" in zf.read("raw_force_signals.csv")[:200])
        if mid == "04" and bundle:
            zf = zipfile.ZipFile(io.BytesIO(bundle))
            work = json.loads(zf.read("student_work.json"))
            cop = np.genfromtxt(io.BytesIO(zf.read("cop_contacts.csv")), delimiter=",", names=True)
            fp1 = work["plates"]["FP1"]
            travel = fp1["cop_forward_travel_m"]
            check("course A04: contacts detected on FP1", len(fp1["detected_contacts_s"]) >= 1, str(fp1["detected_contacts_s"]))
            check("course A04: COP values finite where loaded", np.isfinite(cop["COPx_m"]).sum() > 100)
            check("course A04: foot identified on FP1", fp1["foot"] in ("left", "right"), str(fp1["foot"]))
            check("course A04: treadmill carries the lab COP backward", travel["lab"] < -0.2, str(travel))
            check("course A04: COP moves heel to toe relative to the foot (0.1-0.4 m)", 0.1 < travel["relative_to_foot"] < 0.4, str(travel))
            check("course A04: course axes are forward=-Y, right=-X", work["course_axes"]["COPx"].endswith("−Y)") and work["course_axes"]["COPy"].endswith("−X)"), str(work["course_axes"]))
            import ezc3d, tempfile
            with tempfile.NamedTemporaryFile(suffix=".c3d") as tmp:
                tmp.write(zf.read("trial_source.c3d")); tmp.flush()
                c3d = ezc3d.c3d(tmp.name)
            labels = [x.strip() for x in c3d["parameters"]["POINT"]["LABELS"]["value"]]
            pts, rate = c3d["data"]["points"][:2] / 1000, c3d["header"]["points"]["frame_rate"]
            side = "L" if fp1["foot"] == "left" else "R"
            midfoot = (pts[:, labels.index(side + "CAL")] + pts[:, labels.index(side + "5TH")]) / 2
            mt = np.arange(midfoot.shape[1]) / rate
            ok = np.isfinite(cop["COPx_lab_m"])
            gap = np.hypot(cop["COPx_lab_m"][ok] - np.interp(cop["time_s"][ok], mt, midfoot[0]), cop["COPy_lab_m"][ok] - np.interp(cop["time_s"][ok], mt, midfoot[1]))
            check("course A04: COP lies under the foot (median < 0.12 m from midfoot)", np.median(gap) < 0.12, f"{np.median(gap):.3f} m")
            print(f"  info: median COP-to-midfoot distance {np.median(gap):.3f} m")
            print(f"  info: p6_trial8 FP1 = {fp1['foot']} foot, contacts {[(round(a, 2), round(b, 2)) for a, b in fp1['detected_contacts_s'][:5]]}...")
            print(f"  info: COP forward travel {travel}; COPy (right) range {np.nanmin(cop['COPy_foot_m']):.3f} to {np.nanmax(cop['COPy_foot_m']):.3f} m relative to foot")
        if mid == "05" and bundle:
            check("course A05: A4 processing carried forward", json.loads(zipfile.ZipFile(io.BytesIO(bundle)).read("bundle_manifest.json"))["processing"])
else:
    print(f"  skip: course C3D not found at {COURSE_C3D}")

# 3. Rejections ------------------------------------------------------------------------------------
demo_zip = None
at = open_module("01")
demo_zip = save(at, "01", "reject setup")
files = bundle_files(demo_zip)

tampered = dict(files, force=files["force"].replace(b"\n0.5,", b"\n0.5000001,", 1) + b"0,0,0,0,0,0,0,0,0,0,0,0,0\n")
at = intake("02", tampered)
check("tampered force file blocked by manifest", f"02_continue_analysis" not in {b.key for b in at.button} and any("does not match the manifest" in p for p in problems(at)), "; ".join(problems(at)))

shifted = b"time_s,SYNC\n" + b"".join(f"{100 + i / 100},0\n".encode() for i in range(200))
at = intake("02", {"c3d": files["c3d"], "analog": shifted, "force": files["force"]})
check("misaligned analog file blocked", "02_continue_analysis" not in {b.key for b in at.button} and any("same trial duration" in p for p in problems(at)), "; ".join(problems(at)))

at = intake("02", {"c3d": files["c3d"], "analog": files["analog"], "force": files["force"]})
check("three files without manifest blocked", "02_continue_analysis" not in {b.key for b in at.button}, "; ".join(problems(at)))

for name, analog in (("missing value", b"time_s,SYNC\n0,1\n0.001,\n0.002,3\n"), ("non-numeric value", b"time_s,SYNC\n0,1\n0.001,abc\n"),
                     ("missing time_s", b"t,SYNC\n0,1\n1,2\n"), ("force data in analog zone", b"time_s,F1Z\n0,1\n1,2\n")):
    at = intake("02", {"analog": analog})
    check(f"analog zone rejects {name}", any("Analog signal file" in p for p in problems(at)), "; ".join(problems(at)))
at = intake("02", {"force": b"time_s,F1Z\n0,1\n1,2\n"})
check("force zone rejects missing channels", any("missing expected channels" in p for p in problems(at)))
at = intake("02", {"c3d": b"not a c3d file at all"})
check("C3D zone rejects unreadable file", any("could not be read as a C3D" in p for p in problems(at)))

for name, ok, detail in results:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))
print(f"\n{sum(ok for _, ok, _ in results)}/{len(results)} passed")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
