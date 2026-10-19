from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import monotonic, sleep, strftime

import numpy as np
from PySide6.QtWidgets import QApplication

from Controlling.controller.controller import Controller
from polarcam.live.background_profiles import read_background_profile
from polarcam.live.acquisition_helpers import save_raw_peak


log = logging.getLogger(__name__)
BACKGROUND_PROFILE_FILENAME = "background_profile.npy"
LEGACY_BACKGROUND_PROFILE_FILENAMES = ("background_profile_gaussian_sigma20.npy",)


def _as_saved_frame(frame: np.ndarray) -> np.ndarray:
    """Preserve native camera depth for saved recordings."""
    arr = np.asarray(frame)
    if arr.dtype in (np.uint8, np.uint16):
        return np.array(arr, copy=True)
    if np.issubdtype(arr.dtype, np.integer):
        return np.asarray(arr, dtype=np.uint16)
    return np.asarray(np.clip(arr, 0, 65535), dtype=np.uint16)


def _find_background_profile_path() -> Path | None:
    candidates = []
    for name in (BACKGROUND_PROFILE_FILENAME, *LEGACY_BACKGROUND_PROFILE_FILENAMES):
        candidates.append(Path.cwd() / name)
        candidates.append(Path(__file__).resolve().parent / name)
    for path in candidates:
        try:
            if path.exists():
                return path
        except Exception:
            continue
    return None


def _load_background_profile(path: Path | None = None) -> tuple[np.ndarray, dict]:
    path = path if path is not None else _find_background_profile_path()
    if path is None:
        raise RuntimeError("Background subtraction requested, but no profile is available. Select a background first.")
    return read_background_profile(path)


def _crop_background_profile(
    profile: np.ndarray,
    frame_shape: tuple[int, int],
    actual_roi: dict | None,
    requested_roi: tuple[int, int, int, int] | None,
) -> np.ndarray | None:
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    if tuple(profile.shape) == (fh, fw):
        return profile
    x0 = y0 = None
    if isinstance(actual_roi, dict):
        x0 = actual_roi.get("OffsetX", actual_roi.get("x"))
        y0 = actual_roi.get("OffsetY", actual_roi.get("y"))
    if (x0 is None or y0 is None) and requested_roi is not None:
        try:
            x0 = requested_roi[0]
            y0 = requested_roi[1]
        except Exception:
            x0 = None
            y0 = None
    if x0 is None or y0 is None:
        return None
    try:
        ix = int(round(float(x0)))
        iy = int(round(float(y0)))
    except Exception:
        return None
    if ix < 0 or iy < 0:
        return None
    if (iy + fh) > int(profile.shape[0]) or (ix + fw) > int(profile.shape[1]):
        return None
    return np.asarray(profile[iy : iy + fh, ix : ix + fw], dtype=np.float32)


def _subtract_background(
    frame: np.ndarray,
    profile: np.ndarray | None,
    actual_roi: dict | None,
    requested_roi: tuple[int, int, int, int] | None,
) -> np.ndarray:
    arr = np.asarray(frame)
    if profile is None:
        return np.array(arr, copy=True)
    if arr.ndim != 2:
        raise ValueError("Background subtraction requires a 2D camera frame.")
    bg = _crop_background_profile(profile, (int(arr.shape[0]), int(arr.shape[1])), actual_roi, requested_roi)
    if bg is None:
        raise ValueError("Selected background does not cover the camera ROI; select a matching full-frame profile.")
    work = arr.astype(np.float32, copy=False) - bg
    np.maximum(work, 0.0, out=work)
    if arr.dtype == np.uint8:
        return np.asarray(np.clip(np.rint(work), 0.0, 255.0), dtype=np.uint8)
    if arr.dtype == np.uint16:
        return np.asarray(np.clip(np.rint(work), 0.0, 65535.0), dtype=np.uint16)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        return np.asarray(np.clip(np.rint(work), float(info.min), float(info.max)), dtype=arr.dtype)
    return work.astype(arr.dtype, copy=False)


def _phase_marker_frame(
    frame_shape: tuple[int, int],
    actual_roi: dict | None,
    requested_roi: tuple[int, int, int, int] | None,
    dtype: np.dtype,
) -> np.ndarray | None:
    if len(frame_shape) != 2:
        return None
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        return None
    x0 = None
    y0 = None
    if isinstance(actual_roi, dict):
        x0 = actual_roi.get("OffsetX", actual_roi.get("x"))
        y0 = actual_roi.get("OffsetY", actual_roi.get("y"))
    if (x0 is None or y0 is None) and requested_roi is not None:
        try:
            x0 = requested_roi[0]
            y0 = requested_roi[1]
        except Exception:
            x0 = None
            y0 = None
    if x0 is None or y0 is None:
        return None
    try:
        px = int(round(float(x0))) % 2
        py = int(round(float(y0))) % 2
    except Exception:
        return None
    marker = np.zeros((h, w), dtype=dtype)
    marker[min(py, h - 1), min(px, w - 1)] = 1
    return marker


def fetch_frames(
    out_dir: Path,
    n_frames: int = 100,
    stop_after: int | None = 50,
    fps: float | None = None,
    exp_ms: float | None = None,
    gain: float | None = None,
    gain_analog: float | None = None,
    gain_digital: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    stop_flag: Path | None = None,
    out_path: Path | None = None,
    preview_path: Path | None = None,
    preview_every: int | None = None,
    subtract_background: bool = False,
    frame_timeout_s: float = 5.0,
    background_profile_path: Path | None = None,
    background_profile_sha256: str | None = None,
) -> tuple[Path, float | None, int, dict | None]:
    frame_timeout_s = float(frame_timeout_s)
    if not np.isfinite(frame_timeout_s) or frame_timeout_s <= 0.0:
        raise ValueError("Frame timeout must be finite and > 0 seconds.")
    background_profile = None
    background_metadata = {
        "background_profile_path": None,
        "background_profile_file": None,
        "background_profile_sha256": None,
        "background_profile_source_path": None,
    }
    if subtract_background:
        background_profile, background_metadata = _load_background_profile(background_profile_path)
        if background_profile_sha256 and background_metadata["background_profile_sha256"] != background_profile_sha256:
            raise RuntimeError("Background changed before recording started; select the intended profile and retry.")
    app = QApplication.instance() or QApplication([])
    controller = Controller()

    collected: list[np.ndarray] = []
    raw_peak = None
    done = False
    actual_fps: float | None = None
    actual_roi: dict | None = None
    actual_timing: dict | None = None
    actual_gains: dict | None = None
    first_frame_seen = False
    max_raw_value: int | None = None
    capture_error: str | None = None
    dropped_first_frame = False
    last_frame_at: float | None = None

    def _on_error(message: str) -> None:
        nonlocal capture_error, done
        if capture_error is None:
            capture_error = str(message)
        done = True

    def _check_capture_state() -> None:
        nonlocal done
        if capture_error is not None:
            raise RuntimeError(capture_error)
        if stop_flag is not None and stop_flag.exists():
            done = True
        if not done and last_frame_at is not None:
            if monotonic() - last_frame_at >= frame_timeout_s:
                raise RuntimeError(f"No camera frames received for {frame_timeout_s:g} seconds.")

    def _timing_matches(snapshot: dict | None) -> bool:
        if not isinstance(snapshot, dict):
            return False
        if exp_ms is not None:
            exp_us = snapshot.get("exposure_us")
            if exp_us is None or abs(float(exp_us) - (1000.0 * float(exp_ms))) > 1.0:
                return False
        if fps is not None:
            snap_fps = snapshot.get("fps")
            if snap_fps is None:
                snap_fps = snapshot.get("resulting_fps")
            if snap_fps is None:
                return False
            snap_fps = float(snap_fps)
            req_fps = float(fps)
            tol = 2.0
            if abs(snap_fps - req_fps) <= tol:
                return True
            fps_max = snapshot.get("fps_max")
            if fps_max is not None:
                try:
                    fps_max_f = float(fps_max)
                except Exception:
                    fps_max_f = None
                if fps_max_f is not None:
                    # Accept the camera snapping to its hardware ceiling when the
                    # requested FPS exceeds what the current readout mode can do.
                    if req_fps >= (fps_max_f - tol) and abs(snap_fps - fps_max_f) <= tol:
                        return True
            return False
        return True

    preview_every_n = int(preview_every) if preview_every is not None else None
    if preview_every_n is not None and preview_every_n < 1:
        preview_every_n = 1

    def _write_preview(frame_native: np.ndarray) -> None:
        if preview_path is None:
            return
        try:
            # A small atomic sidecar exposes camera readbacks while recording.
            # This is camera FPS, not an estimate from the throttled preview.
            status_path = preview_path.with_suffix(".json")
            status_tmp = status_path.with_suffix(".json.tmp")
            status_tmp.write_text(json.dumps({
                "actual_fps": actual_fps,
                "timing": actual_timing,
                "roi": actual_roi,
                "count": len(collected),
            }), encoding="utf-8")
            status_tmp.replace(status_path)
            tmp = preview_path.with_suffix(preview_path.suffix + ".tmp")
            with tmp.open("wb") as f:
                np.save(f, frame_native)
            tmp.replace(preview_path)
        except Exception:
            return

    def _on_frame(arr_obj: object) -> None:
        nonlocal done, first_frame_seen, max_raw_value, dropped_first_frame, last_frame_at
        nonlocal raw_peak
        if done:
            return
        try:
            frame_native = np.asarray(arr_obj, copy=True)
            last_frame_at = monotonic()
            if not dropped_first_frame:
                dropped_first_frame = True
                first_frame_seen = True
                return
            try:
                cur_max = int(np.max(frame_native))
                max_raw_value = cur_max if max_raw_value is None else max(max_raw_value, cur_max)
            except Exception:
                pass
            # Match exactly the measurement frames that will be saved, excluding
            # the warm-up frame and synthetic phase marker.
            if background_profile is not None and len(collected) < n_frames:
                if raw_peak is None:
                    raw_peak = frame_native.copy()
                else:
                    np.maximum(raw_peak, frame_native, out=raw_peak)
            frame_native = _subtract_background(
                frame_native,
                profile=background_profile,
                actual_roi=actual_roi,
                requested_roi=roi,
            )
            frame_saved = _as_saved_frame(frame_native)
            collected.append(frame_saved)
            if preview_every_n is not None and (len(collected) % preview_every_n) == 0:
                _write_preview(frame_saved)
            first_frame_seen = True
            if stop_after is not None and len(collected) >= stop_after:
                done = True
        except Exception as exc:
            _on_error(f"Frame processing failed: {exc}")

    def _on_timing(payload: object) -> None:
        nonlocal actual_fps, actual_timing
        try:
            d = dict(payload or {})
            actual_timing = d
            rf = d.get("resulting_fps")
            if rf is None:
                rf = d.get("fps")
            if rf is not None:
                actual_fps = float(rf)
        except Exception:
            return

    def _on_roi(payload: object) -> None:
        nonlocal actual_roi
        try:
            actual_roi = dict(payload or {})
        except Exception:
            return

    def _on_gains(payload: object) -> None:
        nonlocal actual_gains
        try:
            actual_gains = dict(payload or {})
        except Exception:
            return

    connections = []
    try:
        for signal, callback in ((controller.cam.error, _on_error), (controller.cam.roi, _on_roi),
                                 (controller.cam.gains, _on_gains), (controller.cam.timing, _on_timing)):
            signal.connect(callback)
            connections.append((signal, callback))
        controller.open()
        _check_capture_state()
        if roi is None:
            controller.full_sensor()
        else:
            x, y, w, h = roi
            controller.set_roi(float(w), float(h), float(x), float(y))
        try:
            controller.refresh_roi()
        except Exception:
            pass
        use_gain_analog = gain_analog if gain_analog is not None else gain
        use_gain_digital = gain_digital
        controller.set_timing(fps, exp_ms)
        if use_gain_analog is not None or use_gain_digital is not None:
            try:
                ga = float(use_gain_analog) if use_gain_analog is not None else None
                gd = float(use_gain_digital) if use_gain_digital is not None else None
                controller.set_gains(ga, gd)
            except Exception:
                pass
        controller.cam.frame.connect(_on_frame)
        connections.append((controller.cam.frame, _on_frame))
        try:
            controller.refresh_timing()
        except Exception:
            pass
        try:
            controller.refresh_gains()
        except Exception:
            pass
        # Give the controller a short chance to publish timing/gain snapshots, but
        # do not refuse capture if the camera reports a snapped/clamped value.
        # The saved JSON still records the actual timing so analysis can inspect it.
        t_cfg = monotonic()
        while not done and (monotonic() - t_cfg) < 0.75:
            app.processEvents()
            _check_capture_state()
            if actual_timing is not None or (exp_ms is None and fps is None):
                break
            sleep(0.005)
            try:
                controller.refresh_timing()
            except Exception:
                pass
            try:
                controller.refresh_gains()
            except Exception:
                pass
        _check_capture_state()
        if not done:
            last_frame_at = monotonic()
            controller.start()
        try:
            controller.refresh_timing()
        except Exception:
            pass
        try:
            controller.refresh_gains()
        except Exception:
            pass

        t0 = monotonic()
        while not done and actual_roi is None and (monotonic() - t0) < 0.5:
            app.processEvents()
            _check_capture_state()
            sleep(0.01)

        # Wait briefly for first frame, retry start once if needed.
        t_first = monotonic()
        while not done and not first_frame_seen and (monotonic() - t_first) < 0.75:
            app.processEvents()
            _check_capture_state()
            sleep(0.002)
        if not done and not first_frame_seen:
            try:
                controller.stop()
            except Exception:
                pass
            controller.start()
            t_retry = monotonic()
            while not done and not first_frame_seen and (monotonic() - t_retry) < 1.25:
                app.processEvents()
                _check_capture_state()
                sleep(0.002)

        while not done:
            app.processEvents()
            _check_capture_state()
            sleep(0.002)
    finally:
        for signal, callback in reversed(connections):
            try:
                signal.disconnect(callback)
            except Exception:
                pass
        try:
            controller.stop()
        except Exception:
            pass
        try:
            controller.close()
        except Exception:
            pass
        # This is a transient stop request, not part of the recording. Clean it
        # here as well as in the GUI, including when the GUI has already closed.
        if stop_flag is not None:
            try:
                stop_flag.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove stop flag %s", stop_flag, exc_info=True)

    if not collected:
        if capture_error:
            raise RuntimeError(capture_error)
        raise RuntimeError("No frames captured.")
    if capture_error:
        raise RuntimeError(capture_error)

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = strftime("%Y%m%d-%H%M%S")
    if out_path is None:
        out_path = out_dir / f"frame_stack_{ts}.npy"
    stack = np.stack(collected[:n_frames], axis=0)
    frame_count_saved = int(stack.shape[0]) if stack.ndim >= 1 else 0
    marker = _phase_marker_frame(
        frame_shape=(int(stack.shape[1]), int(stack.shape[2])) if stack.ndim >= 3 else (),
        actual_roi=actual_roi,
        requested_roi=roi,
        dtype=stack.dtype,
    )
    if marker is not None and stack.ndim == 3:
        stack = np.concatenate([stack, marker[np.newaxis, ...]], axis=0)
    np.save(out_path, stack)
    raw_peak_info = save_raw_peak(out_path, raw_peak, frame_count_saved) if raw_peak is not None else None
    return out_path, actual_fps, int(frame_count_saved), {
        "roi": actual_roi,
        "timing": actual_timing,
        "gains": actual_gains,
        "max_raw_value": max_raw_value,
        "raw_peak": raw_peak_info,
        "max_saved_value": (int(np.max(stack)) if stack.size else None),
        "phase_marker_appended": bool(marker is not None),
        **background_metadata,
        "background_subtracted": bool(subtract_background and (background_profile is not None)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a short burst of frames.")
    parser.add_argument("--out-dir", default="frame_runs", help="Output directory")
    parser.add_argument("--n-frames", type=int, default=100, help="Max frames in stack")
    parser.add_argument("--stop-after", type=int, default=None, help="Stop acquisition after N frames")
    parser.add_argument("--fps", type=float, default=None, help="Requested frame rate")
    parser.add_argument("--exp-ms", type=float, default=None, help="Exposure time (ms)")
    parser.add_argument("--gain", type=float, default=None, help="Requested analog gain (legacy)")
    parser.add_argument("--gain-analog", type=float, default=None, help="Requested analog gain")
    parser.add_argument("--gain-digital", type=float, default=None, help="Requested digital gain")
    parser.add_argument("--roi", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--stop-flag", default=None, help="Path to a stop-flag file")
    parser.add_argument("--out-path", default=None, help="Exact output .npy path")
    parser.add_argument("--preview-path", default=None, help="Path to write a single-frame preview .npy")
    parser.add_argument("--preview-every", type=int, default=None, help="Write preview every N frames")
    parser.add_argument("--subtract-background", action="store_true", help="Subtract stored background profile")
    parser.add_argument("--background-profile", type=Path, help="Exact active background NPY selected by the GUI")
    parser.add_argument("--background-profile-sha256", help="Reject a profile changed since the GUI started this capture")
    parser.add_argument("--frame-timeout", type=float, default=5.0, help="Maximum seconds without a camera frame (default: 5)")
    parser.add_argument("--json", action="store_true", help="Emit JSON with path and actual_fps")
    args = parser.parse_args()

    out_path, actual_fps, count, actual_info = fetch_frames(
        Path(args.out_dir),
        n_frames=max(1, int(args.n_frames)),
        stop_after=(max(1, int(args.stop_after)) if args.stop_after is not None else None),
        fps=args.fps,
        exp_ms=args.exp_ms,
        gain=args.gain,
        gain_analog=args.gain_analog,
        gain_digital=args.gain_digital,
        roi=tuple(args.roi) if args.roi else None,
        stop_flag=Path(args.stop_flag) if args.stop_flag else None,
        out_path=Path(args.out_path) if args.out_path else None,
        preview_path=Path(args.preview_path) if args.preview_path else None,
        preview_every=args.preview_every,
        subtract_background=bool(args.subtract_background),
        frame_timeout_s=args.frame_timeout,
        background_profile_path=args.background_profile,
        background_profile_sha256=args.background_profile_sha256,
    )
    if args.json:
        print(json.dumps({
            "path": str(out_path),
            "actual_fps": actual_fps,
            "count": count,
            "roi": (actual_info or {}).get("roi"),
            "timing": (actual_info or {}).get("timing"),
            "gains": (actual_info or {}).get("gains"),
            "max_raw_value": (actual_info or {}).get("max_raw_value"),
            "raw_peak": (actual_info or {}).get("raw_peak"),
            "max_saved_value": (actual_info or {}).get("max_saved_value"),
            "phase_marker_appended": (actual_info or {}).get("phase_marker_appended"),
            "background_profile_path": (actual_info or {}).get("background_profile_path"),
            "background_profile_file": (actual_info or {}).get("background_profile_file"),
            "background_profile_source_path": (actual_info or {}).get("background_profile_source_path"),
            "background_profile_sha256": (actual_info or {}).get("background_profile_sha256"),
            "background_subtracted": (actual_info or {}).get("background_subtracted"),
        }))
    else:
        print(str(out_path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
