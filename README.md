# PHED 4136 learning modules prototype

A discussion prototype that organises the eight PHED 4136 gait-analysis assignments as separate learning modules with ZIP handoffs between them. It is independent of the course's own app and has not been validated against the course scripts.

Live demo: <https://biomech-assignments-testing.streamlit.app/> (deployed from `main` on Streamlit Community Cloud; every push to `main` redeploys it). Please don't upload real participant data to the hosted app.

## Run it

From this directory:

```sh
python3 -m pip install -r requirements.txt
streamlit run app.py
```

Last verified locally on October 21, 2026 with Python 3.14, Streamlit 1.66.0, numpy 2.5, pandas 3.0, plotly 7.1, scipy 1.18, and ezc3d 1.7 (smoke test 93/93). The hosted app runs on Streamlit Community Cloud's default Python.

## What each assignment does today

All eight assignments are selectable in the left sidebar. The app reads the course C3D files directly, using their channel names (`F1X`…`M2Z`) and sampling rates. The course test file `p6_trial8.c3d` (not included) runs end to end through Assignments 1–5. Without an upload, Assignment 1 uses a built-in synthetic trial shaped like the course files.

| Assignment | Status | What is implemented |
|---|---|---|
| 1 | Walkthrough | Upload the assigned C3D (or use the synthetic trial), plot X/Y/Z for two points and any analog channel, record an interpretation, export the first ZIP. |
| 2 | Walkthrough | CoM-marker surrogate with its four lines (X, Y, Z, and the homogeneous W), full-trial GRF for a plate, a zoomed foot strike, written rationale. Forces are still raw here. |
| 3 | Walkthrough | Two-contact plan, force/moment scale factors, a de-bias baseline for each plate, Butterworth filter, before/after plots of all six components. Exports processed forces, untouched raw forces, and the settings. |
| 4 | Walkthrough, **provisional** | Detects contacts on processed Fz (foot strike at 100 N, toe off at 60 N), lets the student pick contacts and adjust boundaries, shows six components between FS and TO, overlays COPx/COPy vs time and COP paths. Exports `cop_contacts.csv`. COP units and plate origin are **unconfirmed**. |
| 5–8 | **Scaffold only** | Bundle intake and validation, a goal statement, one planning note, and a named ZIP export. No animation, coordinate systems, joint angles, inverse dynamics, or EMG analysis. |

## Processing defaults and where they come from

Taken from the course script `COP_final2.py` (`process_cop` in the course app):

- Forces × −1000 to give newtons. Moments are left unscaled, because the course script's moment-scaling line is commented out.
- 20 Hz low-pass Butterworth, 2nd order, zero-lag (Kinetics Toolkit `butter` defaults).
- Foot strike at 100 N and toe off at 60 N (from a commented-out `detect_cycles` call in the course script).
- `COPx = −My/Fz`, `COPy = Mx/Fz`.

**Baseline windows differ from the course script.** The script de-biases FP1 over 6.6–6.9 s and FP2 over 14.0–14.25 s. On `p6_trial8.c3d`, both windows fall mid-stance: the scaled Fz averages about 640–700 N there, with an SD of about 200 N. Using them pushes swing phase to roughly −645 N and splits each stance into two short contacts. The app therefore defaults each plate's baseline to its quietest 0.3 s of vertical force. It names the script's windows so students can try them, and warns when a chosen baseline varies by more than 50 N SD.

With moments unscaled, the `p6_trial8` COP moves only ~0.00026 units per contact. A ×1000 moment scale would make that ~0.26 m, about a foot length. This suggests moments need the same factor of 1000 as forces, but the sign, units, and plate origin still need the instructor's confirmation.

## Handoff interaction

Each assignment exports `PHED4136_AssignmentNN_Handoff.zip`. It contains:
- `trial_source.c3d`, `analog_signal.csv` (non-force analog channels, such as `SINE`), and `force_signals.csv` (the 12 plate channels);
- `student_work.json` and `bundle_manifest.json`;
- from Assignment 3, `raw_force_signals.csv`, and from Assignment 4, `cop_contacts.csv`.

The manifest (schema 2) records a SHA-256 checksum for every file, the force sampling rate and units, the processing settings, and the lineage.

Assignments 2–8 start with an orientation view, then show three drop zones (C3D, analog signal, forces) plus an optional fourth for `bundle_manifest.json`. The intake checks that:

- the C3D is readable and has marker labels, marker samples, and analog channels;
- each CSV has a finite numeric `time_s` column and no missing or non-numeric signal values;
- the analog file has no force/moment columns, and the forces file has all twelve plate channels;
- the three files share a time range covering at least half of the longest span;
- if a manifest is added: it is a schema 2 manifest from an earlier assignment, and all three files match its checksums.

Continue stays disabled until every check passes. With a manifest, the bundle's lineage and Assignment 3 processing settings carry forward. Without one, lineage is inferred and marked unconfirmed. "Use the built-in synthetic files" supplies a matching demo bundle for any assignment.

## Testing

```sh
python tests/smoke_test.py            # uses ../grenier_version1/p6_trial8.c3d if present (local course checkout)
python tests/smoke_test.py other.c3d  # or another course file
```

The test uses Streamlit's `AppTest`, including real file uploads. It covers:
- all eight assignments with the synthetic files;
- the course C3D carried by downloaded ZIP files from Assignment 1 through 5, checking lineage, raw-force preservation, contact detection, and finite COP values;
- rejection of a tampered file (checksum mismatch), misaligned files, and bad CSV/C3D content.

93/93 checks passed on October 21. It does not validate biomechanical results.

## Known limitations

- COP units, sign, and plate origin are unconfirmed (see above). No plate-origin offset is applied.
- The manifest is optional, so a student can still continue with three files that only overlap in time.
- Assignment 3's suggested contact windows come from a rough detector on raw Fz. They are only starting points.
- Contacts already under way at the start of the trial, or unfinished at the end, are not listed in Assignment 4.
- `p6_trial8.c3d` has no EMG channels, so Assignment 8 cannot be tested with it.
- Course data, retention rules, and hosted use need the instructor's confirmation. Keep C3D files out of Git (`.gitignore` excludes `*.c3d` and `*.zip`).
