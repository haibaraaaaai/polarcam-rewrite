"""Short-exposure sampling of a repeatable drive, using camera timestamps.

Folding reconstructs intensity versus *drive* phase, not displacement or optical
phase. Frequency is supplied by the user; there is no common NI/camera clock.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np

from polarcam.live.intensity_tuning import roi_channel_means


class StrobeRecording:
    MAX_BYTES = 128 * 1024 * 1024
    MAX_FRAMES = 100_000

    def __init__(self, settings: dict, duration: float):
        if not np.isfinite(duration) or not .05 <= duration <= 30:
            raise ValueError("Recording duration must be 0.05–30 seconds.")
        self.metadata = {"schema": "polarcam-strobe-1", "created_local": datetime.now().astimezone().isoformat(),
                         "settings": settings, "duration_requested_s": float(duration),
                         "signal": "raw sensor ROI; no background subtraction or temporal averaging",
                         "timestamp_note": "SDK acquisition timestamp, device-specific timing semantics; no absolute phase reference",
                         "timestamp_source": "IDS Buffer.Timestamp_ns()",
                         "channel_order": ["I0", "I90", "I45", "I135"]}
        self.frames = []
        self.packets = []
        self.active = True
        self.saved = False
        self.nbytes = 0
        self.context = None
        self.origin = None

    def finish(self, reason: str):
        if self.active:
            self.active = False
            self.metadata["stop_reason"] = reason

    def add(self, crop, packet: dict, origin: tuple[int, int], context: dict):
        if not self.active:
            return
        # A fixed footprint and settings are essential for interpreting changes.
        signature = json.dumps(context, sort_keys=True, allow_nan=False)
        if self.context is None:
            self.context = signature
            self.origin = tuple(origin)
            self.metadata["capture_context"] = context
            self.metadata["sensor_origin_xy"] = list(origin)
        elif (signature != self.context or tuple(origin) != self.origin
              or crop.shape != self.frames[0].shape):
            self.finish("Camera settings or ROI changed; last changed frame excluded")
            return
        if (len(self.frames) >= self.MAX_FRAMES
                or self.nbytes + crop.nbytes > self.MAX_BYTES):
            self.finish("Memory limit reached")
            return
        # Use the device interval to bound acquisition if available. A separate
        # GUI watchdog handles absent timestamps / stalled streams.
        if self.packets:
            first = self.packets[0].get("timestamp_ns")
            stamp = packet.get("timestamp_ns")
            if first is not None and stamp is not None:
                if (int(stamp) - int(first)) * 1e-9 >= self.metadata["duration_requested_s"]:
                    self.finish("Requested duration reached")
                    return
        frame = np.asarray(crop, dtype=np.uint16).copy()
        self.frames.append(frame)
        self.packets.append(dict(packet))
        self.nbytes += frame.nbytes

    def arrays(self) -> dict:
        if not self.frames:
            raise ValueError("No frames recorded.")
        raw = np.stack(self.frames)
        valid_stamp = np.array([p.get("timestamp_ns") is not None for p in self.packets])
        valid_id = np.array([p.get("frame_id") is not None for p in self.packets])
        return {
            "raw_roi": raw,
            "timestamp_ns": np.array([p.get("timestamp_ns") or 0 for p in self.packets], dtype=np.uint64),
            "timestamp_valid": valid_stamp,
            "frame_id": np.array([p.get("frame_id") or 0 for p in self.packets], dtype=np.uint64),
            "frame_id_valid": valid_id,
            "received_at_s": np.array([p["received_at"] for p in self.packets]),
            "incomplete": np.array([-1 if p.get("incomplete") is None else int(p["incomplete"]) for p in self.packets], dtype=np.int8),
            "saturation_level": np.array([p.get("saturation_level", 4095) for p in self.packets], dtype=np.uint16),
        }

    def save(self, path):
        if self.active:
            raise ValueError("Stop the recording before saving.")
        path = Path(path)
        arrays = self.arrays()
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays, metadata_json=json.dumps(self.metadata, allow_nan=False))
        temporary.replace(path)
        self.saved = True


def analyse(arrays: dict, origin, frequency: float, uncertainty: float,
            block_s: float = .05, block_index: int = 0, bins: int = 24) -> dict:
    """Fold one time block; never resample by frame number or host arrival time."""
    if (not all(np.isfinite(v) for v in (frequency, uncertainty, block_s))
            or frequency <= 0 or uncertainty < 0 or block_s <= 0 or block_index < 0 or bins < 4):
        raise ValueError("Use positive frequency / block length and nonnegative uncertainty / block index.")
    raw = arrays["raw_roi"]
    if len(raw) < 2:
        raise ValueError("At least two frames are needed.")
    means = np.array([[np.mean(c) for c in roi_channel_means(frame, origin[0] % 2, origin[1] % 2)]
                      for frame in raw])
    signal = np.column_stack((raw.mean(axis=(1, 2)), means))
    saturated = raw.max(axis=(1, 2)) >= arrays["saturation_level"]
    incomplete = arrays["incomplete"] == 1
    ids = arrays["frame_id"]
    id_jumps = sum(int(ids[i]) != int(ids[i - 1]) + 1 for i in range(1, len(ids))
                   if arrays["frame_id_valid"][i] and arrays["frame_id_valid"][i - 1])
    host_t = arrays["received_at_s"] - arrays["received_at_s"][0]
    result = dict(signal=signal, saturated=saturated, incomplete=incomplete, id_jumps=id_jumps,
                  missing_ids=int((~arrays["frame_id_valid"]).sum()),
                  unknown_integrity=int((arrays["incomplete"] < 0).sum()),
                  time_s=host_t, time_source="Host receipt (diagnostic only)", fold_error=None)
    stamps = arrays["timestamp_ns"]
    if not arrays["timestamp_valid"].all() or any(int(b) <= int(a) for a, b in zip(stamps[:-1], stamps[1:])):
        result["fold_error"] = "No reliable increasing camera timestamps. Phase folding disabled; raw data retained."
        return result
    # Subtract integers first: preserves sub-microsecond intervals at large epochs.
    t = np.array([int(v) - int(stamps[0]) for v in stamps], dtype=float) * 1e-9
    interval = np.diff(t)
    result.update(time_s=t, time_source="Camera timestamp", timestamp_fps=1 / np.median(interval),
                  largest_interval_s=float(interval.max()), timestamp_span_s=float(t[-1]),
                  total_blocks=int(np.floor(t[-1] / block_s)) + 1)
    start = block_index * block_s
    selected = (t >= start) & (t < start + block_s)
    valid = selected & ~saturated & ~incomplete
    # Use a local arbitrary phase origin for each block; avoids false claims
    # about long-term phase coherence. Blocks are not aligned or pooled.
    phase = np.mod((t - start) * frequency, 1.0)
    counts = np.zeros(bins, dtype=int)
    bin_mean = np.full((bins, signal.shape[1]), np.nan)
    index = np.minimum((phase * bins).astype(int), bins - 1)
    for b in range(bins):
        use = valid & (index == b)
        counts[b] = int(use.sum())
        if counts[b]:
            bin_mean[b] = signal[use].mean(axis=0)
    ordered = np.sort(phase[valid])
    gap = float(np.diff(np.r_[ordered, ordered[0] + 1]).max() * 360) if len(ordered) else 360.
    result.update(selected=selected, valid=valid, phase_deg=360 * phase,
                  bin_phase_deg=(np.arange(bins) + .5) * 360 / bins,
                  bin_mean=bin_mean, bin_counts=counts, largest_phase_gap_deg=gap,
                  drift_bound_deg=360 * uncertainty * block_s,
                  block_start_s=start, block_end_s=start + block_s)
    return result
