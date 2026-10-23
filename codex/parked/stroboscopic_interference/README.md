# Parked stroboscopic interference experiment

**Status: parked, 22 October 2026.** Daping reports that interference has been
fixed after discussion with Hugh. This experiment is retained for possible
future use and is no longer part of the Polarcam GUI. The particular adjustment
that solved interference has not been recorded here.

Nothing in this folder is imported or started by the normal application. The
other high-speed ROI controls, interference-tuning diagnostics, exposure/drive
timing readout and camera crash fixes remain in the application.

## What is preserved

| File | Purpose |
| --- | --- |
| [stroboscopic.py](stroboscopic.py) | Raw-ROI recording, NPZ saving, camera-time validation and phase folding |
| [stroboscopic_window.py](stroboscopic_window.py) | Original experiment window; not a standalone executable |
| [test_stroboscopic.py](test_stroboscopic.py) | Synthetic checks that can still be run explicitly |
| [OPERATING_NOTES.md](OPERATING_NOTES.md) | The old GUI workflow, defaults and file format |
| [LAB_HANDOVER.md](LAB_HANDOVER.md) | Hardware context, proposed exposure-integrated fitting, ambiguities and validation plan |
| [original_idea.md](original_idea.md) | Original discussion, preserved unchanged |
| [gui_integration.patch](gui_integration.patch) | Removed GUI wiring and two GUI lifecycle tests, preserved as a restoration reference |

The source implementation is in commit `d4c7b39` (`new test for interference`).
The archived Python code has only import-path changes needed for its new home.
No fitter was implemented, and the experiment did not establish a calibrated
stage amplitude or validate cancellation on the lab hardware.

The original discussion contains a round-trip `4*pi*n/lambda` phase-to-distance
example and old machine-specific links. Treat it as historical context; the
handover explains why the actual scattering geometry must be established before
converting fitted optical phase into physical stage travel.

## Reuse a saved recording without restoring the GUI

Use the repository's configured Python environment, with the repository root
as the working directory. These modules depend on NumPy and the current
`polarcam.live.intensity_tuning` channel-mapping helper. The parked window also
needs Tk, Matplotlib and Pillow. It expects a `BasicVideoPlayer` owner with the
old integration hooks and cannot be launched directly.

Example for an existing `polarcam-strobe-1` NPZ:

```python
import json
import numpy as np
from codex.parked.stroboscopic_interference.stroboscopic import analyse

with np.load("your_strobe_recording.npz", allow_pickle=False) as saved:
    metadata = json.loads(str(saved["metadata_json"]))
    arrays = {key: saved[key] for key in saved.files if key != "metadata_json"}
assert metadata["schema"] == "polarcam-strobe-1"
result = analyse(
    arrays,
    origin=metadata["sensor_origin_xy"],
    frequency=metadata["settings"]["drive_hz_manual"],
    uncertainty=metadata["settings"]["frequency_uncertainty_hz"],
    block_s=0.05,
    block_index=0,
)
if result["fold_error"]:
    print(result["fold_error"])
else:
    print("Valid exposures:", result["valid"].sum())
    print("Largest phase gap (degrees):", result["largest_phase_gap_deg"])
```

Run the archived checks explicitly from the repository root:

```powershell
.venv\Scripts\python.exe -m unittest discover -s codex/parked/stroboscopic_interference -p test_stroboscopic.py -v
```

The generic `frame_packet` API still supplies camera timestamps, frame IDs and
integrity flags. It is retained with the camera transport tests. Removing the
experimental window does not remove or change the acquisition process boundary.

## Restoring it later, only if requested

1. Read the handover's timing limitations first. The model still needs actual
   camera validation; a frequency-counter reading alone is not synchronized
   drive phase.
2. Copy `stroboscopic.py` and `stroboscopic_window.py` back into
   `src/polarcam/live/`. Do not revert the complete `d4c7b39` commit: it also
   contains the camera-process and shutdown fixes.
3. Review `gui_integration.patch`. It restores the button, per-frame callback,
   start/stop/close guards and two tests to their original locations. Check it
   against the current checkout before applying; GUI evolution may require
   restoring these pieces manually:

   ```powershell
   git apply --check codex/parked/stroboscopic_interference/gui_integration.patch
   ```

4. Run the camera-process and GUI lifecycle suites as well as the archived
   stroboscopic checks. If promoting the code back into the application, update
   the test import path so the promoted module itself is tested.
5. Revalidate camera timestamps, actual exposure/FPS, saturation and repeated
   short blocks on the lab camera before fitting. The fitting sections are a
   design proposal, not a previously validated amplitude measurement.

This folder deliberately does not provide an automatic GUI-restoration command
or launch hook. It preserves the work without reintroducing an unused feature.
