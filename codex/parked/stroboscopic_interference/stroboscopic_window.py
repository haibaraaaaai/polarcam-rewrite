"""Tk-only experiment window; camera ownership remains with the ROI analyser."""
from __future__ import annotations

import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageTk

from .stroboscopic import StrobeRecording, analyse


class StroboscopicWindow:
    def __init__(self, owner):
        self.owner = owner
        self.window = tk.Toplevel(owner.root)
        self.window.title("Stroboscopic interference test")
        self.window.geometry("1080x820")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.recording = None
        self.path = None
        self.arrays = None
        self.loaded_metadata = None
        self._pending_save = False
        self._started = 0.
        self._last_update = 0.
        self.frequency = tk.StringVar(value=owner._interference_frequency_var.get() or "830")
        self.uncertainty = tk.StringVar(value="0.3")
        self.exposure = tk.StringVar(value="20")
        self.fps = tk.StringVar(value="810")
        self.duration = tk.StringVar(value="2")
        self.block = tk.StringVar(value="0.05")
        self.block_index = tk.StringVar(value="0")
        self.channel = tk.StringVar(value="ROI mean")
        self.readback = tk.StringVar(value="Start the ROI analyser to read camera settings.")
        self.status = tk.StringVar(value="Select a spot or background patch in Live view first. Keep the generator settings fixed during each recording.")
        self.details = tk.StringVar(value="No recording yet.")
        body = ttk.Frame(self.window, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        ttk.Label(body, text="Short exposures + detuned frame rate", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(body, text="Raw intensity versus estimated drive phase. NI frequency is entered manually; this window does not control the generator.", wraplength=1040).pack(anchor="w", pady=(3, 8))
        row = ttk.Frame(body)
        row.pack(fill=tk.X)
        self._entry(row, "Drive (Hz)", self.frequency)
        self._entry(row, "Uncertainty ±Hz", self.uncertainty)
        self._entry(row, "Exposure (µs)", self.exposure)
        self._entry(row, "FPS request", self.fps)
        self.prepare_button = ttk.Button(row, text="Apply / start ROI analyser", command=self.prepare)
        self.prepare_button.pack(side=tk.LEFT, padx=6)
        ttk.Label(body, textvariable=self.readback, wraplength=1040).pack(anchor="w", pady=5)
        row = ttk.Frame(body)
        row.pack(fill=tk.X)
        self._entry(row, "Record (s)", self.duration)
        self.record_button = ttk.Button(row, text="Record test…", command=self.record)
        self.record_button.pack(side=tk.LEFT, padx=5)
        self.stop_button = ttk.Button(row, text="Stop test", command=lambda: self.finish("Stopped by user"))
        self.stop_button.pack(side=tk.LEFT)
        self.save_button = ttk.Button(row, text="Save / retry…", command=self.save_as)
        self.save_button.pack(side=tk.LEFT, padx=5)
        self.load_button = ttk.Button(row, text="Open test…", command=self.load)
        self.load_button.pack(side=tk.LEFT)
        ttk.Label(body, textvariable=self.status, wraplength=1040, justify=tk.LEFT).pack(anchor="w", pady=5)
        row = ttk.Frame(body)
        row.pack(fill=tk.X)
        self._entry(row, "View block (s)", self.block)
        self._entry(row, "Block index (0 = first)", self.block_index)
        ttk.Button(row, text="Previous", command=lambda: self.step(-1)).pack(side=tk.LEFT, padx=3)
        ttk.Button(row, text="Next", command=lambda: self.step(1)).pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.channel, values=("ROI mean", "I0", "I90", "I45", "I135", "All four"),
                     state="readonly", width=10).pack(side=tk.LEFT, padx=6)
        ttk.Button(row, text="Replot", command=self.plot).pack(side=tk.LEFT)
        self.figure = Figure(figsize=(10, 4.6), dpi=100, constrained_layout=True)
        self.axes = self.figure.subplots(1, 2)
        self.canvas = FigureCanvasAgg(self.figure)
        self.plot_label = ttk.Label(body)
        self.plot_label.pack(fill=tk.BOTH, expand=True, pady=5)
        ttk.Label(body, textvariable=self.details, wraplength=1040, justify=tk.LEFT).pack(anchor="w")
        ttk.Label(body, text="Each point is one exposure. Only the selected block is folded; blocks are not averaged together.\n"
                  "Phase zero is arbitrary. Frequency uncertainty is a drift estimate, not a measured jitter bound. No displacement or waveform fit is made.",
                  wraplength=1040, justify=tk.LEFT).pack(anchor="w", pady=(8, 0))
        self._timer = owner.root.after(100, self.tick)

    @staticmethod
    def _entry(parent, label, variable):
        ttk.Label(parent, text=label).pack(side=tk.LEFT, padx=(5, 2))
        ttk.Entry(parent, textvariable=variable, width=7).pack(side=tk.LEFT)

    @property
    def active(self):
        return self.recording is not None and self.recording.active

    @property
    def unsaved(self):
        return self.recording is not None and bool(self.recording.frames) and not self.recording.saved

    def show(self):
        self.window.deiconify()
        self.window.lift()

    def prepare(self):
        if self.active:
            self.status.set("Stop this test before changing acquisition settings.")
            return
        try:
            exposure, fps = float(self.exposure.get()), float(self.fps.get())
            if not all(np.isfinite(v) and v > 0 for v in (exposure, fps)):
                raise ValueError("Exposure and FPS must be positive.")
            owner = self.owner
            if (owner._live_capture_running or owner._fetch_busy or owner._spotrec_running
                    or owner._spotrec_proc is not None):
                raise ValueError("Finish the current camera capture before starting this test.")
            if owner._intensity_diagnostic.active or owner._intensity_tuner.active is not None:
                raise ValueError("Finish the other interference diagnostic before applying settings.")
            owner._stop_live_intensity_analysis()
            owner._live_capture_exp_ms_var.set(str(exposure / 1000))
            owner._live_capture_fps_var.set(str(fps))
            owner._interference_frequency_var.set(self.frequency.get())
            owner._start_live_intensity_analysis()
            if owner._live_intensity_running:
                self.status.set("Wait for camera readback, then Record test. Check that the actual exposure is short enough.")
            else:
                self.status.set("Analyser did not start. Check the camera status and select an ROI in Live view.")
        except (ValueError, RuntimeError) as exc:
            self.status.set(str(exc))

    def record(self):
        if self.active or self.unsaved:
            self.status.set("Stop and save the previous test first.")
            return
        try:
            owner = self.owner
            if not owner._live_intensity_running:
                raise ValueError("Select an ROI in Live view, then Apply / start ROI analyser.")
            last = owner._live_intensity_last_received_at
            if last is None or time.perf_counter() - last > .5:
                raise ValueError("Wait for fresh camera frames before recording.")
            timing = owner._live_intensity_timing_snapshot or {}
            if not timing.get("exposure_us") or not owner._live_intensity_gains_snapshot:
                raise ValueError("Wait for exposure and gain readback before recording.")
            frequency, uncertainty = float(self.frequency.get()), float(self.uncertainty.get())
            if not np.isfinite(frequency) or frequency <= 0 or not np.isfinite(uncertainty) or uncertainty < 0:
                raise ValueError("Enter a positive drive frequency and nonnegative uncertainty.")
            settings = dict(drive_hz_manual=frequency, frequency_uncertainty_hz=uncertainty,
                            exposure_request_us=float(self.exposure.get()), fps_request=float(self.fps.get()),
                            camera=owner._intensity_diagnostic_settings())
            recording = StrobeRecording(settings, float(self.duration.get()))
            path = filedialog.asksaveasfilename(parent=self.window, title="Save stroboscopic test",
                     initialfile=f"strobe_{time.strftime('%Y%m%d-%H%M%S')}.npz", defaultextension=".npz",
                     filetypes=[("Stroboscopic test", "*.npz")])
            if not path:
                return
            self.recording, self.path = recording, Path(path)
            self.arrays, self.loaded_metadata = None, None
            self._pending_save = True
            self._started = time.perf_counter()
            self._last_update = 0.
            self.block_index.set("0")
            self.status.set("Recording raw ROI pixels and camera timestamps…")
        except (ValueError, TypeError) as exc:
            self.status.set(str(exc))

    def observe(self, frame, packet, origin, context):
        if not self.active:
            return
        # Frames queued before Record was pressed belong to the preceding view.
        if packet["received_at"] < self._started:
            return
        try:
            self.recording.add(frame, packet, origin, context)
        except Exception as exc:
            self.recording.finish(f"Capture error: {exc}")

    def finish(self, reason):
        if self.active:
            self.recording.finish(reason)
        if self._pending_save:
            self._pending_save = False
            if self.recording.frames:
                self.arrays = self.recording.arrays()
                self.loaded_metadata = self.recording.metadata
                self._save()
                self.plot()
            else:
                self.status.set(f"No frames recorded. {reason}")

    def _save(self):
        try:
            self.recording.save(self.path)
            self.status.set(f"Saved {len(self.recording.frames)} exposures. {self.recording.metadata.get('stop_reason', '')}\n{self.path}")
        except (OSError, ValueError, TypeError) as exc:
            self.status.set(f"Save failed; data kept in memory. Use Save / retry: {exc}")

    def save_as(self):
        if self.active:
            self.status.set("Stop the test before saving.")
            return
        if self.recording is None or not self.recording.frames:
            return
        path = filedialog.asksaveasfilename(parent=self.window, initialfile=self.path.name if self.path else "strobe.npz",
                  defaultextension=".npz", filetypes=[("Stroboscopic test", "*.npz")])
        if path:
            self.path = Path(path)
            self._save()

    def load(self):
        if self.active or self.unsaved:
            self.status.set("Stop and save the current test before opening another.")
            return
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("Stroboscopic test", "*.npz")])
        if not path:
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata_json"]))
                if metadata.get("schema") != "polarcam-strobe-1":
                    raise ValueError("Not a stroboscopic test recording.")
                arrays = {key: data[key] for key in data.files if key != "metadata_json"}
            self.arrays, self.loaded_metadata = arrays, metadata
            self.recording = None
            self.frequency.set(str(metadata["settings"]["drive_hz_manual"]))
            self.uncertainty.set(str(metadata["settings"]["frequency_uncertainty_hz"]))
            self.block_index.set("0")
            self.status.set(f"Opened {path}")
            self.plot()
        except (OSError, ValueError, KeyError) as exc:
            self.status.set(f"Could not open test: {exc}")

    def step(self, direction):
        try:
            self.block_index.set(str(max(0, int(self.block_index.get()) + direction)))
            self.plot()
        except ValueError:
            self.details.set("Block index must be an integer.")

    def plot(self):
        if self.arrays is None or self.active:
            return
        try:
            f, df = float(self.frequency.get()), float(self.uncertainty.get())
            block_s, block_index = float(self.block.get()), int(self.block_index.get())
            result = analyse(self.arrays, self.loaded_metadata["sensor_origin_xy"], f, df, block_s, block_index)
            left, right = self.axes
            left.clear()
            right.clear()
            names = ("ROI mean", "I0", "I90", "I45", "I135")
            columns = range(1, 5) if self.channel.get() == "All four" else [names.index(self.channel.get())]
            for col in columns:
                left.plot(result["time_s"], result["signal"][:, col], ".-", markersize=2, lw=.5, label=names[col])
            left.set(xlabel=f"Time (s) · {result['time_source']}", ylabel="Raw intensity (DN / sensor pixel)", title="Full recording")
            left.legend(fontsize=8)
            warnings = []
            if result["fold_error"]:
                self.details.set(result["fold_error"])
                right.text(.5, .5, "Phase view unavailable\nCamera timestamps required", ha="center", transform=right.transAxes)
            else:
                left.axvspan(result["block_start_s"], result["block_end_s"], color="orange", alpha=.2)
                use = result["valid"]
                for col in columns:
                    artist = right.scatter(result["phase_deg"][use], result["signal"][use, col], s=12, label=names[col])
                    right.plot(result["bin_phase_deg"], result["bin_mean"][:, col], "-", lw=1,
                               color=artist.get_facecolor()[0], alpha=.8)
                right.set(xlabel="Estimated drive phase (degrees; arbitrary zero)", ylabel="Raw intensity (DN / sensor pixel)",
                          title=f"Block {block_index} · points: exposures; line: bin means", xlim=(0, 360))
                right.legend(fontsize=8)
                if result["largest_phase_gap_deg"] > 45:
                    warnings.append("Sparse phase coverage: change requested FPS or inspect a longer block.")
                if result["drift_bound_deg"] > 10:
                    warnings.append("Frequency uncertainty could blur this block by more than 10°.")
                if use.sum() < 10:
                    warnings.append("Too few usable exposures in this block.")
                timing = self.loaded_metadata.get("capture_context", {}).get("timing", {})
                exposure = timing.get("exposure_us")
                exp_note = "Exposure readback unavailable."
                if exposure:
                    smear = 360 * f * float(exposure) * 1e-6
                    exp_note = f"Exposure {float(exposure):g} µs spans {smear:.2f}° of drive phase."
                    if smear > 15:
                        warnings.append("Exposure is long compared with the drive period; waveform detail is averaged away.")
                self.details.set(
                    f"Block {block_index} / {result['total_blocks'] - 1}: {use.sum()} usable / {result['selected'].sum()} exposures; "
                    f"{np.count_nonzero(result['bin_counts'])}/24 phase bins occupied; largest phase gap {result['largest_phase_gap_deg']:.1f}°.\n"
                    f"±{df:g} Hz → up to {result['drift_bound_deg']:.1f}° accumulated phase error across this block. {exp_note}\n"
                    f"Camera timestamp median rate {result['timestamp_fps']:.2f} fps; largest interval {1000 * result['largest_interval_s']:.3f} ms. "
                    f"Whole recording: {result['saturated'].sum()} saturated; {result['incomplete'].sum()} incomplete; "
                    f"{result['id_jumps']} frame-ID discontinuities; {result['missing_ids']} missing IDs; {result['unknown_integrity']} integrity flags unavailable.\n"
                    + " ".join(warnings))
            for axis in self.axes:
                axis.grid(alpha=.2)
            self.canvas.draw()
            self._plot_image = ImageTk.PhotoImage(Image.fromarray(np.asarray(self.canvas.buffer_rgba()).copy()), master=self.window)
            self.plot_label.configure(image=self._plot_image)
        except (ValueError, KeyError, IndexError) as exc:
            self.details.set(f"Could not plot: {exc}")

    def tick(self):
        owner = self.owner
        timing = owner._live_intensity_timing_snapshot or {}
        exposure = timing.get("exposure_us")
        fps = timing.get("resulting_fps") or timing.get("fps")
        state = "Running" if owner._live_intensity_running else "Stopped; last readback"
        self.readback.set(f"{state} · camera exposure: {exposure if exposure is not None else '—'} µs; FPS: {fps if fps is not None else '—'}. "
                          "Test saves raw pixels, regardless of the live background checkbox.")
        if self.active:
            elapsed = time.perf_counter() - self._started
            if elapsed > self.recording.metadata["duration_requested_s"] + 1:
                self.finish("Wall-clock timeout (inspect timestamp span)")
            elif elapsed - self._last_update > .2:
                self._last_update = elapsed
                self.status.set(f"Recording… {len(self.recording.frames)} exposures")
        elif self._pending_save:
            self.finish(self.recording.metadata.get("stop_reason", "Stopped"))
        for widget in (self.prepare_button, self.record_button, self.load_button, self.save_button):
            widget.state(["disabled"] if self.active else ["!disabled"])
        self.stop_button.state(["!disabled"] if self.active else ["disabled"])
        self._timer = owner.root.after(100, self.tick)

    def close(self):
        self.finish("Test window closed")
        # Keep results and a failed save accessible by reopening the window.
        self.window.withdraw()
