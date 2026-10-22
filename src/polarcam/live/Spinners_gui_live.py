# pol_basic_player_min_throttled_display_with_qu_single_decode_process_all.py
import time
import json
import os
import shutil
import traceback
from collections import deque
from pathlib import Path
import threading
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

try:
    from scipy.signal import welch as _welch  # type: ignore
    from scipy.signal import csd as _csd  # type: ignore
except Exception:  # pragma: no cover
    _welch = None
    _csd = None

try:
    mpl_cfg = Path(__file__).resolve().parent / ".mplconfig"
    mpl_cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cfg))
    import matplotlib

    matplotlib.use("Agg")  # offscreen rendering for Tkinter image labels
    from matplotlib.figure import Figure  # type: ignore
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas  # type: ignore
except Exception:  # pragma: no cover
    Figure = None
    FigureCanvas = None

import Detection_alg_offline as detect_spinners
from pol_reconstruction import make_qu_reconstructor
from polarcam.live.recording_io import read_recording_metadata, recording_fps, recording_phase_marker, strip_phase_marker
from polarcam.live.intensity_tuning import IntensityDiagnostic, IntensityTuner, display_envelope, roi_channel_means
from polarcam.live.interference_timing import timing_readout
from polarcam.live import intensity_spots, moving_spots
from polarcam.live import recording_diagnostics
from polarcam.optics import camera_theta_models, theta_from_radius
from polarcam.live.acquisition_helpers import (preview_u8, capture_path, filename_label, brightness_source, moving_clipping_source, spot_brightness, BRIGHTNESS_EDGES)
from polarcam.live.background_profiles import read_background_profile, save_active_background
from polarcam.live.camera_process import CameraProcessController, dispatch_camera_events


def _dispatch_camera_events() -> None:
    dispatch_camera_events()


def _capture_error_message(output: str) -> str:
    """Keep subprocess tracebacks in the terminal and a short cause in the GUI."""
    details = str(output or "Capture failed.").strip()
    print(details, file=sys.stderr)
    lines = [line.strip() for line in details.splitlines() if line.strip()]
    return lines[-1].removeprefix("RuntimeError: ") if lines else "Capture failed."


def _append_timing_log(msg: str) -> None:
    try:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        path = Path.cwd() / "spot_analysis_timing.txt"
        with path.open("a", encoding="utf-8") as f:
            f.write(f"{ts} {msg}\n")
    except Exception:
        pass


def _welch_fallback(
    x: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    window: str = "hann",
    detrend: str = "constant",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Minimal Welch PSD fallback using NumPy only (two-sided).
    Returns empty arrays on failure.
    """
    x = np.asarray(x)
    if x.ndim != 1 or nperseg <= 0 or x.size < nperseg:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    fs = float(fs) if fs and fs > 0.0 else 1.0
    noverlap = int(noverlap) if noverlap is not None else 0
    step = max(1, int(nperseg) - max(0, noverlap))
    if step <= 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    if window in ("hann", "hanning"):
        win = np.hanning(nperseg)
    else:
        win = np.ones(nperseg, dtype=np.float64)

    scale = fs * float(np.sum(win * win))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    nseg = 1 + (x.size - nperseg) // step
    if nseg <= 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    acc = None
    for i in range(nseg):
        start = i * step
        seg = x[start : start + nperseg]
        if detrend == "constant":
            seg = seg - np.mean(seg)
        seg = seg * win
        fft = np.fft.fft(seg, n=nperseg)
        p = (np.abs(fft) ** 2) / scale
        acc = p if acc is None else (acc + p)

    psd = acc / float(nseg)
    freqs = np.fft.fftfreq(nperseg, d=1.0 / fs)
    return np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)


def _csd_fallback(
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    window: str = "hann",
    detrend: str = "constant",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Minimal cross spectral density fallback using NumPy only (two-sided).
    Returns empty arrays on failure.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size < nperseg or y.size < nperseg:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.complex128)

    fs = float(fs) if fs and fs > 0.0 else 1.0
    noverlap = int(noverlap) if noverlap is not None else 0
    step = max(1, int(nperseg) - max(0, noverlap))
    if step <= 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.complex128)

    if window in ("hann", "hanning"):
        win = np.hanning(nperseg)
    else:
        win = np.ones(nperseg, dtype=np.float64)

    scale = fs * float(np.sum(win * win))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    nseg = 1 + (x.size - nperseg) // step
    if nseg <= 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.complex128)

    acc = None
    for i in range(nseg):
        start = i * step
        seg_x = x[start : start + nperseg]
        seg_y = y[start : start + nperseg]
        if detrend == "constant":
            seg_x = seg_x - np.mean(seg_x)
            seg_y = seg_y - np.mean(seg_y)
        seg_x = seg_x * win
        seg_y = seg_y * win
        fft_x = np.fft.fft(seg_x, n=nperseg)
        fft_y = np.fft.fft(seg_y, n=nperseg)
        c = (np.conj(fft_x) * fft_y) / scale  # Same convention as scipy.signal.csd.
        acc = c if acc is None else (acc + c)

    pxy = acc / float(nseg)
    freqs = np.fft.fftfreq(nperseg, d=1.0 / fs)
    return np.asarray(freqs, dtype=np.float64), np.asarray(pxy, dtype=np.complex128)


def _safe_welch(
    x: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
) -> tuple[np.ndarray, np.ndarray]:
    if _welch is not None:
        try:
            return _welch(
                x,
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
                detrend="constant",
                return_onesided=False,
                scaling="density",
            )
        except Exception:
            pass
    return _welch_fallback(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        detrend="constant",
    )


def _safe_csd(
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
) -> tuple[np.ndarray, np.ndarray]:
    if _csd is not None:
        try:
            return _csd(
                x,
                y,
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
                detrend="constant",
                return_onesided=False,
                scaling="density",
            )
        except Exception:
            pass
    return _csd_fallback(
        x,
        y,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        detrend="constant",
    )


def _to_gray_u8(frame: np.ndarray) -> Optional[np.ndarray]:
    try:
        return preview_u8(frame)
    except (ValueError, TypeError):
        return None


class BasicVideoPlayer:
    DEFAULT_RING_SCORE_MIN = 0.0
    ABS_RANGE_MIN = 0.50
    AUTO_INSPECT_TOP_N = 5
    AUTO_INSPECT_FRAMES = 3125
    AUTO_INSPECT_FPS = 1500.0
    AUTO_INSPECT_ROI_RAW = 14
    MIN_RING_FRAMES = 20
    S_MAP_SMOOTH_K = int(detect_spinners.S_MAP_SMOOTH_K)
    EDGE_EXCLUDE_PX = int(detect_spinners.EDGE_EXCLUDE_PX)
    PLAYBACK_FPS = 20.0
    # Overview S-map display scale. 0.5 is "half-res".
    S_MAP_DISPLAY_SCALE = 0.25
    S_MAP_RING_R = 14          # full-res pixels (slightly larger rings for visibility)
    S_MAP_DISPLAY_GAMMA = 1.25  # less aggressive than log; suppresses background noise
    # Directionality analysis
    MIN_DIR_FRAMES = 32
    DIR_EXCLUDE_DC_HZ = 0.1
    DIR_BAND_HALF_WIDTH_BINS = 2
    # Directionality integration:
    # Use symmetric bounds: integrate all negative freqs (-fmax..0) and all positive (0..+fmax).
    # This is effectively (-inf..0) and (0..inf) within Welch's available band.
    DIR_PSD_THRESHOLD_FRAC = 0.02  # retained (no longer used for integration bounds)
    DIR_FILTER_B_MIN = 0.4
    BACKGROUND_PROFILE_FILENAME = "background_profile.npy"
    LEGACY_BACKGROUND_PROFILE_FILENAMES = ("background_profile_gaussian_sigma20.npy",)
    BACKGROUNDS_DIRNAME = "backgrounds"
    DATASETS_ROOT_DIRNAME = "datasets"
    FLAT_FIELD_FILENAME = BACKGROUND_PROFILE_FILENAME
    POL_VALID_BLOCK_SUM_MIN = 10.0
    POL_VALID_BLOCK_SUM_MAX = 500.0
    ROI_EXPOSURE_MS_DEFAULT = 1.2
    ROI_SIZE_DEFAULT = 14
    ROI_DIGITAL_GAIN_DEFAULT = 1.0
    ROI_FPS_REQUEST_DEFAULT = 1640.0
    ROI_CAPTURE_FRAMES_DEFAULT = 1640
    THETA_RECON_MODELS = camera_theta_models()
    CAPTURE_DEFAULT_SAVE_DIRNAME = str(Path("datasets") / "attempt240nmsoundonbuffer")
    RECORDINGS_ROOT_DIRNAME = "recordings"
    RECORDINGS_WIDEFIELD_DIRNAME = "stationary rods 25nm 02072026"
    RECORDINGS_SPOT_DIRNAME = "spots"
    RECORDINGS_FOF1_DIRNAME = "fof1"
    INFILL_TRAINING_STACKS_DIR = (
        Path("misc analysis and plotting scripts")
        / "gpt prompted exploration"
        / "Background ml recon"
        / "data"
        / "coverslip_stacks"
    )

    def _show_error(self, title: str, message: str) -> None:
        try:
            print(f"[popup error] {title}: {message}", file=sys.stderr, flush=True)
        except Exception:
            pass
        try:
            messagebox.showerror(title, message)
        except Exception:
            pass

    def _find_centers_on_s_map(self, s_map_full: np.ndarray) -> list[tuple[float, float]]:
        """
        DoG-based spot finding on the full-resolution S-map.

        This is intended for "3-15px diameter" blobs (tune sigmas/area/k as needed).
        Edge exclusion is applied by cropping before running the detector.
        """
        if s_map_full is None:
            return []

        edge = int(self.EDGE_EXCLUDE_PX)
        h, w = s_map_full.shape
        if edge > 0 and (2 * edge) < min(h, w):
            work = s_map_full[edge : h - edge, edge : w - edge]
            offset = edge
        else:
            work = s_map_full
            offset = 0

        centers = detect_spinners.find_spot_centers_dog(
            work,
            sigma_small=float(detect_spinners.DOG_SIGMA_SMALL),
            sigma_large=float(detect_spinners.DOG_SIGMA_LARGE),
            k_std=float(self._dog_k_std),
            min_area=int(self._spot_min_area),
            max_area=int(self._spot_max_area) if self._spot_max_area is not None else None,
            connectivity=int(detect_spinners.DOG_CONNECTIVITY),
        )
        if offset:
            centers = [(cx + offset, cy + offset) for (cx, cy) in centers]
        edits = self._manual_spot_edits.get(str(self.video_path), {})
        removed = edits.get("removed", [])
        centers = [p for p in centers if not any(np.hypot(p[0]-q[0], p[1]-q[1]) < 3 for q in removed)]
        for point in edits.get("added", []):
            if not any(np.hypot(point[0]-p[0], point[1]-p[1]) < 3 for p in centers):
                centers.append(point)
        return centers

    def _show_st2_popup(self, s_map: np.ndarray):
        """
        Save S_map images with detected spots.
        """
        # Diagnostics disabled: no S_map or frame image saving.
        return

    def _anisotropy_range_s_map(
        self,
        min_x: np.ndarray,
        max_x: np.ndarray,
        min_y: np.ndarray,
        max_y: np.ndarray,
        raw_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        # S: squared sum of the anisotropy ranges (unnormalised; no intensity weighting).
        rx = (max_x.astype(np.float32) - min_x.astype(np.float32))
        ry = (max_y.astype(np.float32) - min_y.astype(np.float32))
        s_int = (rx * rx) + (ry * ry)

        # Expand to raw pixel grid so spot coordinates remain in full-res space.
        h, w = raw_shape
        si_h, si_w = s_int.shape
        if (si_h, si_w) == (h, w):
            s_full = s_int
        elif (si_h, si_w) == (h - 1, w - 1):
            # Full-resolution intersection grid: preserve detail and just pad to sensor extents.
            s_full = np.pad(s_int, ((0, 1), (0, 1)), mode="edge")
        elif cv2 is not None:
            s_full = cv2.resize(s_int, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            s_full = np.repeat(np.repeat(s_int, 2, axis=0), 2, axis=1)
            s_full = s_full[:h, :w]
        return (s_full.astype(np.float32, copy=False), s_int.astype(np.float32, copy=False))

    def _ring_likeness_score(
        self, xy_series: list[tuple[float, float]], eps: float = 1e-12
    ) -> float:
        # High when points form a tight annulus (circular/elliptical) in XY.
        if len(xy_series) < int(self.MIN_RING_FRAMES):
            return 0.0

        arr = np.asarray(xy_series, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            return 0.0
        x = arr[:, 0]
        y = arr[:, 1]
        if x.size < 3:
            return 0.0

        mx = float(np.mean(x))
        my = float(np.mean(y))
        zx = x - mx
        zy = y - my

        # covariance of centered points (2x2), ddof=1
        a = float(np.var(zx, ddof=1))
        c = float(np.var(zy, ddof=1))
        b = float(np.cov(zx, zy, ddof=1)[0, 1])
        C = np.array([[a + eps, b], [b, c + eps]], dtype=np.float64)

        try:
            w, V = np.linalg.eigh(C)
        except Exception:
            return 0.0
        w = np.maximum(w, eps)
        W = V @ np.diag(1.0 / np.sqrt(w)) @ V.T

        Z = np.stack([zx, zy], axis=0)  # (2, N)
        U = W @ Z
        r = np.sqrt(U[0] * U[0] + U[1] * U[1])

        q25 = float(np.quantile(r, 0.25))
        q75 = float(np.quantile(r, 0.75))
        score = q25 / (q75 + eps)
        if score < 0.0:
            score = 0.0
        if score > 1.0:
            score = 1.0
        return float(score)

    def _apply_ring_filter(self, force: bool = False) -> None:
        if getattr(self, "_analysis_detection_mode", "Time variation") != "Time variation":
            return
        # Final filter: keep only spots whose XY scatter is annulus-like.
        # IMPORTANT: do not hold the analysis lock while computing ring scores (can be slow and blocks UI).
        with self._analysis_lock:
            if not self._spot_centers_all or not self._spot_xy_series_all:
                return
            ring_thr = float(self._ring_score_min)
            abs_thr = float(self.ABS_RANGE_MIN)
            abs_enabled = bool(self._abs_range_filter_enabled)
            centers_all = list(self._spot_centers_all)
            phi_all = list(self._spot_phi_series_all) if self._spot_phi_series_all else []
            xy_all = list(self._spot_xy_series_all)
            spot_win = int(self._spot_window_size)

        if ring_thr <= 0.0:
            # Threshold disabled => keep everything without computing the expensive score.
            keep = list(range(len(centers_all)))
        else:
            keep = []
            for i, series in enumerate(xy_all):
                if self._ring_likeness_score(series) >= ring_thr:
                    keep.append(i)
        ring_keep_n = len(keep)

        if abs_enabled:
            keep = [i for i in keep if self._spot_xy_max_axis_range(xy_all[i]) > abs_thr]

        manual = self._manual_spot_edits.get(str(self.video_path), {}).get("added", [])
        keep = sorted(set(keep) | {i for i, p in enumerate(centers_all)
                                  if any(np.hypot(p[0]-q[0], p[1]-q[1]) < 3 for q in manual)})

        prev_n = len(centers_all)
        if not keep:
            if abs_enabled:
                msg = (
                    f"Filters kept 0/{prev_n} "
                    f"(ring {ring_keep_n}/{prev_n}, max(range(X),range(Y))>{abs_thr:.2f})."
                )
            else:
                msg = f"Ring filter kept 0/{prev_n} (min={ring_thr:.2f})."
            self._ui_call(self.bottom_var.set, msg)
            if not force:
                return
            with self._analysis_lock:
                self._spot_centers = []
                self._spot_phi_series = []
                self._spot_xy_series = []
                self._spot_idx = 0
                self._spot_window_cache = []
                self._spot_window_cache_size = None
                self._spot_view_cache = []
            self._ui_call(self._rebuild_smap_overlay)
            return

        # Build filtered lists.
        filt_centers = [centers_all[i] for i in keep]
        filt_xy = [xy_all[i] for i in keep]
        filt_phi = [phi_all[i] for i in keep] if phi_all else []

        # Sort by XY range (strongest first) using the *spot-averaged* series,
        # but do the heavy part outside the lock so UI can keep updating.
        order = list(range(len(filt_centers)))
        if filt_xy:
            scores = [self._spot_xy_range_score(series) for series in filt_xy]
            if not all(score == float("-inf") for score in scores):
                order = sorted(order, key=lambda i: scores[i], reverse=True)
        filt_centers = [filt_centers[i] for i in order]
        filt_xy = [filt_xy[i] for i in order]
        if filt_phi:
            filt_phi = [filt_phi[i] for i in order]

        with self._analysis_lock:
            self._spot_centers = filt_centers
            self._spot_xy_series = filt_xy
            self._spot_phi_series = filt_phi
            # Snapshot the "post-hollowness" list for the directionality toggle.
            # Store list objects (not deep copies) so ongoing frame appends still update.
            self._dir_filter_base = (self._spot_centers, self._spot_xy_series, self._spot_phi_series)
            self._spot_idx = 0
            self._spot_window_cache = [None for _ in self._spot_centers]
            self._spot_window_cache_size = spot_win
            self._spot_view_cache = [
                {
                    "spot_u8": None,
                    "spot_win": None,
                    "phi_len": None,
                    "xy_len": None,
                    "fft": None,
                    "phi": None,
                    "xy": None,
                    "dir_len": None,
                    "dir_psd": None,
                    "dir_hand": None,
                    "dir_B": None,
                }
                for _ in self._spot_centers
            ]

        if abs_enabled:
            msg = (
                f"Filters kept {len(keep)}/{prev_n} "
                f"(ring {ring_keep_n}/{prev_n}, max(range(X),range(Y))>{abs_thr:.2f})."
            )
        else:
            msg = f"Ring filter kept {len(keep)}/{prev_n} (min={ring_thr:.2f})."
        self._ui_call(self.bottom_var.set, msg)
        self._ui_call(self._rebuild_smap_overlay)
        # If enabled, apply directionality filtering after hollowness filtering.
        if bool(getattr(self, "_dir_filter_enabled", False)):
            self._ui_call(self._apply_directionality_filter, True)

    def _load_font(self, size: int) -> ImageFont.ImageFont:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size=size)
        except Exception:
            return ImageFont.load_default()

    def _start_ui_pump(self) -> None:
        # Tkinter must only be touched from the main thread on macOS.
        # Worker threads enqueue UI work into _ui_queue and the main thread drains it.
        if getattr(self, "_ui_pump_after_id", None) is not None:
            return

        def _tick():
            try:
                while True:
                    fn, args, kwargs = self._ui_queue.get_nowait()
                    try:
                        fn(*args, **kwargs)
                    except Exception:
                        # Don't let a single UI callback kill the pump.
                        pass
            except queue.Empty:
                pass
            self._ui_pump_after_id = self.root.after(30, _tick)

        self._ui_pump_after_id = self.root.after(30, _tick)

    def _ui_call(self, fn, *args, **kwargs) -> None:
        # Safe UI scheduling from any thread.
        if threading.get_ident() == self._ui_thread_id:
            self.root.after(0, lambda: fn(*args, **kwargs))
        else:
            self._ui_queue.put((fn, args, kwargs))

    def _find_flat_field_path(self, base_dir: Optional[Path]) -> Optional[Path]:
        # Prefer the directory containing the currently loaded video.
        candidates = []
        if base_dir is not None:
            candidates.append(base_dir / self.FLAT_FIELD_FILENAME)
        # Also check the working directory and this script's directory.
        candidates.append(Path.cwd() / self.FLAT_FIELD_FILENAME)
        try:
            candidates.append(Path(__file__).resolve().parent / self.FLAT_FIELD_FILENAME)
        except Exception:
            pass
        for p in candidates:
            try:
                if p.exists():
                    return p
            except Exception:
                continue
        return None

    def _find_background_profile_path(self, base_dir: Optional[Path] = None) -> Optional[Path]:
        candidates = []
        names = (self.BACKGROUND_PROFILE_FILENAME, *tuple(self.LEGACY_BACKGROUND_PROFILE_FILENAMES))
        if base_dir is not None:
            for name in names:
                candidates.append(base_dir / name)
        for name in names:
            candidates.append(Path.cwd() / name)
        try:
            for name in names:
                candidates.append(Path(__file__).resolve().parent / name)
        except Exception:
            pass
        for path in candidates:
            try:
                if path.exists():
                    return path
            except Exception:
                continue
        return None

    def _background_profile_storage_path(self) -> Path:
        return Path.cwd() / self.BACKGROUND_PROFILE_FILENAME

    def _background_profiles_dir(self) -> Path:
        out = self._session_dir() / "backgrounds"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _datasets_initial_dir(self) -> Path:
        return self._session_dir()

    def _set_active_background_profile(
        self, profile: np.ndarray, source_path: Optional[Path] = None, *, refresh_ui: bool = True,
    ) -> Path:
        arr = np.asarray(profile, dtype=np.float32)
        if arr.ndim != 2:
            raise RuntimeError(f"Background profile must be 2D, got shape {tuple(arr.shape)}.")
        out_path = self._background_profile_storage_path()
        with self._analysis_lock:
            metadata = save_active_background(arr, out_path, source_path)
            self._background_profile = arr
            self._background_profile_path = out_path
            self._background_profile_metadata = metadata
            stat = out_path.stat()
            self._background_profile_signature = (stat.st_mtime_ns, stat.st_size)
        if refresh_ui:
            if self._live_intensity_running:
                self._prepare_live_intensity_background()
            self._refresh_background_profile_info()
            if source_path is not None:
                self.bottom_var.set(f"Active background profile: {source_path}")
        return out_path

    def _refresh_background_profile_info(self) -> None:
        path = self._find_background_profile_path()
        if path is None:
            self._background_profile_info_var.set("Background profile: none")
            return
        shape_txt = ""
        prof = self._load_background_profile()
        if prof is None:
            self._background_profile_info_var.set("Background profile: could not load")
            return
        shape_txt = f" {int(prof.shape[1])}x{int(prof.shape[0])}"
        source = getattr(self, "_background_profile_metadata", {}).get("background_profile_source_path")
        name = Path(source).name if source else f"{path.name}; source unknown"
        digest = getattr(self, "_background_profile_metadata", {}).get("background_profile_sha256", "")
        self._background_profile_info_var.set(f"BG: {name} |{shape_txt} | ID {digest[:12]}")

    def _background_capture_args(self) -> list[str]:
        path = self._find_background_profile_path()
        if path is None:
            raise RuntimeError("Select a background profile before recording with subtraction.")
        _, metadata = read_background_profile(path)
        frozen = self._background_profiles_dir() / "used" / (metadata["background_profile_sha256"] + ".npy")
        frozen.parent.mkdir(parents=True, exist_ok=True)
        if not frozen.exists():
            shutil.copy2(path, frozen)
            self._write_json_atomic(frozen.with_suffix(".json"), metadata)
        _, pinned = read_background_profile(frozen)
        if pinned["background_profile_sha256"] != metadata["background_profile_sha256"]:
            raise RuntimeError("Background changed while preparing capture; please retry.")
        return ["--subtract-background", "--background-profile", str(frozen),
                "--background-profile-sha256", pinned["background_profile_sha256"]]

    def _background_average_frame_path(self, source_path: Path) -> Path:
        return source_path.with_name(f"{source_path.stem} average frame{source_path.suffix}")

    def _background_mean_from_npy_path(self, path: Path) -> tuple[np.ndarray, bool]:
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=True)
        except Exception as e:
            raise RuntimeError(f"Could not load NPY: {e}")
        if getattr(arr, "dtype", None) == object:
            raise RuntimeError("Object-array NPY files are not supported.")
        arr = np.asarray(arr)
        if arr.ndim >= 3:
            arr = self._strip_phase_marker_frame(arr)
        source_was_stack = bool(arr.ndim >= 3)
        if arr.ndim == 2:
            mean_frame = arr.astype(np.float32, copy=False)
        elif arr.ndim == 3:
            if int(arr.shape[-1]) in (1, 3, 4) and int(arr.shape[0]) > 4 and int(arr.shape[1]) > 4:
                mean_frame = np.mean(arr.astype(np.float32, copy=False), axis=-1)
            else:
                mean_frame = np.mean(arr.astype(np.float32, copy=False), axis=0)
        elif arr.ndim == 4:
            mean_frame = np.mean(arr.astype(np.float32, copy=False), axis=0)
            if mean_frame.ndim == 3 and int(mean_frame.shape[-1]) in (1, 3, 4):
                mean_frame = np.mean(mean_frame, axis=-1)
        else:
            raise RuntimeError(f"Unsupported NPY shape {tuple(arr.shape)}.")
        mean_frame = np.asarray(mean_frame, dtype=np.float32)
        if mean_frame.ndim != 2:
            raise RuntimeError(f"Averaged background must be 2D, got shape {tuple(mean_frame.shape)}.")
        return mean_frame, source_was_stack

    def _select_background_profile_stack(self) -> None:
        if self._acquisition_busy():
            messagebox.showinfo("Background profile", "Finish the current acquisition before changing background.")
            return
        path = filedialog.askopenfilename(
            title="Select background NPY recording",
            initialdir=str(self._background_profiles_dir()),
            filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")],
        )
        if not path:
            return
        src_path = Path(path)
        try:
            mean_frame, source_was_stack = self._background_mean_from_npy_path(src_path)
        except Exception as e:
            messagebox.showerror("Background profile", str(e))
            return
        expected_shape = None
        existing = self._load_background_profile()
        if existing is not None and existing.ndim == 2:
            expected_shape = tuple(int(v) for v in existing.shape)
        if expected_shape is None:
            live_frame = getattr(self, "_live_last_frame", None)
            if live_frame is not None and getattr(live_frame, "ndim", 0) == 2:
                expected_shape = tuple(int(v) for v in live_frame.shape)
        if expected_shape is not None and tuple(mean_frame.shape) != tuple(expected_shape):
            messagebox.showerror(
                "Background profile",
                f"Selected stack averages to shape {tuple(mean_frame.shape)}, expected full-frame shape {tuple(expected_shape)}.",
            )
            return
        average_frame_path = None
        if source_was_stack:
            average_frame_path = self._background_average_frame_path(src_path)
            try:
                np.save(average_frame_path, mean_frame.astype(np.float32, copy=False))
            except Exception as e:
                messagebox.showerror("Background profile", f"Could not save average frame beside source: {e}")
                return
        try:
            out_path = self._set_active_background_profile(
                mean_frame.astype(np.float32, copy=False),
                source_path=(average_frame_path if average_frame_path is not None else src_path),
            )
        except Exception as e:
            messagebox.showerror("Background profile", f"Could not save averaged profile: {e}")
            return
        msg = [f"Active background profile updated:\n{out_path}", f"\nShape: {tuple(mean_frame.shape)}"]
        if average_frame_path is not None:
            msg.insert(1, f"\nSaved average frame beside source:\n{average_frame_path}")
        messagebox.showinfo(
            "Background profile",
            "".join(msg),
        )

    def _capture_background_profile_from_live_settings(self) -> None:
        if self._spotrec_running or self._spotrec_proc is not None or self._fetch_busy:
            messagebox.showinfo("Background capture", "Finish the current recording before capturing a background.")
            return
        if getattr(self, "_live_capture_running", False):
            messagebox.showinfo("Background capture", "Wait for the current live capture to finish.")
            return
        exp_ms = self._parse_float(self._live_exp_ms_var.get())
        gain = self._parse_float(self._live_gain_var.get())
        if exp_ms is None or exp_ms <= 0.0:
            messagebox.showerror("Background capture", "Live exposure time must be > 0 ms.")
            return
        if gain is None:
            gain = 0.0

        with self._live_capture_lock:
            if self._live_capture_running:
                return
            self._live_capture_running = True
        capture_seconds = 6.0
        self._live_capture_status_var.set(
            f"Capturing {capture_seconds:.0f} s full-field background at max FPS..."
        )
        self._stop_live_intensity_analysis()
        self._stop_live_feed()
        self._set_live_capture_busy(True)
        sound_meta = self._sound_metadata()

        def _worker() -> None:
            stop_flag = None
            tmp_stack = None
            try:
                out_dir = self._background_profiles_dir()
                ts = time.strftime("%Y%m%d-%H%M%S")
                tmp_stack = out_dir / f"_background_capture_stack_{ts}.npy"
                stop_flag = out_dir / f"_background_capture_stop_{ts}.flag"
                if stop_flag.exists():
                    stop_flag.unlink()
                script = Path(__file__).resolve().parent / "fetch_frames.py"
                args = [
                    sys.executable,
                    str(script),
                    "--out-dir",
                    str(out_dir),
                    "--out-path",
                    str(tmp_stack),
                    "--n-frames",
                    "100000",
                    "--stop-flag",
                    str(stop_flag),
                    "--exp-ms",
                    str(float(exp_ms)),
                    "--gain-analog",
                    str(float(gain)),
                    "--gain-digital",
                    "1.0",
                    "--json",
                ]
                proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                time.sleep(float(capture_seconds))
                stop_flag.write_text("stop", encoding="utf-8")
                try:
                    stdout, stderr = proc.communicate(timeout=30.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    stdout, stderr = proc.communicate()
                    raise RuntimeError(
                        f"Background capture did not stop cleanly after {capture_seconds:.0f} seconds."
                    )
                if proc.returncode != 0:
                    raise RuntimeError(_capture_error_message(stderr or stdout or "Background capture failed."))
                payload = (stdout or "").strip().splitlines()
                if not payload:
                    raise RuntimeError("Background capture returned no output.")
                data = json.loads(payload[-1])
                stack_path = Path(str(data.get("path", tmp_stack)))
                actual_fps = data.get("actual_fps")
                count = int(data.get("count", 0) or 0)
                if not stack_path.exists():
                    raise RuntimeError("Background capture stack was not written.")
                arr = np.load(stack_path, mmap_mode="r", allow_pickle=False)
                arr = self._strip_phase_marker_frame(arr)
                if arr.ndim != 3:
                    raise RuntimeError(f"Expected full-field frame stack, got shape {tuple(arr.shape)}.")
                min_frame = np.array(arr[0], dtype=np.float32)
                for frame in arr[1:]:
                    np.minimum(min_frame, frame, out=min_frame)
                mmap = getattr(arr, "_mmap", None)
                if mmap is not None:
                    mmap.close()
                del arr
                profile_path = capture_path(
                    out_dir, "background_min", sound_meta.get("conditions_at_start", {}).get("filename_label", ""),
                    timestamp=f"{ts}_exp{float(exp_ms):.4g}ms_gain{float(gain):.4g}",
                )
                np.save(profile_path, min_frame.astype(np.float32, copy=False))
                active_path = self._set_active_background_profile(min_frame, profile_path, refresh_ui=False)
                with self._analysis_lock:
                    active_metadata = dict(self._background_profile_metadata)
                bg_sidecar_requested = {
                    "fps": None,
                    "exp_ms": float(exp_ms),
                    "gain_analog": float(gain),
                    "gain_digital": 1.0,
                    "duration_s": float(capture_seconds),
                    "capture_type": "minimum_projection",
                }
                bg_sidecar_actual = {
                    "fps": (float(actual_fps) if actual_fps is not None else None),
                    "frames": count,
                    "timing": data.get("timing"),
                    "gains": data.get("gains"),
                    "roi": data.get("roi"),
                    "max_raw_value": data.get("max_raw_value"),
                    "max_saved_value": data.get("max_saved_value"),
                    "phase_marker_appended": data.get("phase_marker_appended"),
                    "profile_shape": list(min_frame.shape),
                    "profile_min": float(np.min(min_frame)) if min_frame.size else None,
                    "profile_mean": float(np.mean(min_frame)) if min_frame.size else None,
                    "profile_max": float(np.max(min_frame)) if min_frame.size else None,
                }
                self._write_recording_sidecar(
                    profile_path,
                    recording_type="background_min_profile",
                    requested=bg_sidecar_requested,
                    actual=bg_sidecar_actual,
                    roi=(data.get("roi") if isinstance(data.get("roi"), dict) else {}),
                    background=self._background_metadata(False, actual=False, profile_path=None),
                    sound=sound_meta,
                    extra={"source_stack_file": stack_path.name, "active_background_profile": str(active_path)},
                )
                self._write_recording_sidecar(
                    active_path,
                    recording_type="active_background_min_profile",
                    requested=bg_sidecar_requested,
                    actual=bg_sidecar_actual,
                    roi=(data.get("roi") if isinstance(data.get("roi"), dict) else {}),
                    background=self._background_metadata(False, actual=False, profile_path=None),
                    sound=sound_meta,
                    extra={"source_profile": str(profile_path), **active_metadata},
                )
                self._ui_call(self._refresh_background_profile_info)
                try:
                    stack_path.unlink()
                except Exception:
                    pass
                fps_txt = f"{float(actual_fps):.2f} fps" if actual_fps is not None else "max FPS"
                msg = f"Background captured: {profile_path.name}\nframes={count} | {fps_txt}"
                self._ui_call(self._live_capture_status_var.set, msg)
                self._ui_call(self.bottom_var.set, f"Active background profile: {profile_path}")
            except Exception as e:
                self._ui_call(self._live_capture_status_var.set, f"Background capture failed: {e}")
                self._ui_call(messagebox.showerror, "Background capture", str(e))
            finally:
                try:
                    if stop_flag is not None and stop_flag.exists():
                        stop_flag.unlink()
                except Exception:
                    pass
                self._ui_call(self._finish_background_capture)

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_background_capture(self) -> None:
        with self._live_capture_lock:
            self._live_capture_running = False
        self._set_live_capture_busy(False)
        if self._notebook.select() in (str(self._live_tab), str(self._spotrec_tab)):
            self._start_live_feed(preserve_zoom=True)

    def _load_background_profile(self, base_dir: Optional[Path] = None) -> Optional[np.ndarray]:
        path = self._find_background_profile_path(base_dir=base_dir)
        if path is None:
            return None
        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None
        with self._analysis_lock:
            cached = getattr(self, "_background_profile", None)
            cached_path = getattr(self, "_background_profile_path", None)
            cached_signature = getattr(self, "_background_profile_signature", None)
        if cached is not None and cached_path is not None and cached_signature == signature:
            try:
                if Path(cached_path).resolve() == path.resolve():
                    return cached
            except Exception:
                if str(cached_path) == str(path):
                    return cached
        try:
            prof, metadata = read_background_profile(path)
        except Exception:
            return None
        if prof.ndim != 2:
            return None
        with self._analysis_lock:
            self._background_profile = prof
            self._background_profile_path = path
            self._background_profile_metadata = metadata
            self._background_profile_signature = signature
        return prof

    def _crop_background_profile(
        self,
        frame_shape: tuple[int, int],
        roi: Optional[dict | tuple[int, int, int, int]] = None,
        base_dir: Optional[Path] = None,
        profile: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        prof = profile if profile is not None else self._load_background_profile(base_dir=base_dir)
        if prof is None:
            return None
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        if tuple(prof.shape) == (fh, fw):
            return prof
        x0 = y0 = None
        if isinstance(roi, dict):
            x0 = roi.get("OffsetX", roi.get("x"))
            y0 = roi.get("OffsetY", roi.get("y"))
        elif isinstance(roi, tuple) and len(roi) >= 2:
            x0 = roi[0]
            y0 = roi[1]
        if x0 is None or y0 is None:
            return None
        try:
            ix = int(round(float(x0)))
            iy = int(round(float(y0)))
        except Exception:
            return None
        if ix < 0 or iy < 0:
            return None
        if (iy + fh) > int(prof.shape[0]) or (ix + fw) > int(prof.shape[1]):
            return None
        return np.asarray(prof[iy : iy + fh, ix : ix + fw], dtype=np.float32)

    def _subtract_background_frame(
        self,
        frame: np.ndarray,
        roi: Optional[dict | tuple[int, int, int, int]] = None,
        base_dir: Optional[Path] = None,
        profile: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        arr = np.asarray(frame)
        if arr.ndim != 2:
            return np.array(arr, copy=True)
        bg = self._crop_background_profile(
            frame_shape=(int(arr.shape[0]), int(arr.shape[1])),
            roi=roi,
            base_dir=base_dir,
            profile=profile,
        )
        if bg is None:
            return np.array(arr, copy=True)
        if arr.dtype in (np.dtype(np.uint8), np.dtype(np.uint16)):
            work = np.subtract(arr, bg, dtype=np.result_type(np.float32, bg.dtype))
            np.maximum(work, 0.0, out=work)
            np.rint(work, out=work)
            np.clip(work, 0.0, float(np.iinfo(arr.dtype).max), out=work)
            return work.astype(arr.dtype)
        work = arr.astype(np.float32, copy=False) - bg
        np.maximum(work, 0.0, out=work)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            return np.asarray(np.clip(np.rint(work), float(info.min), float(info.max)), dtype=arr.dtype)
        return work.astype(arr.dtype, copy=False)

    def _ensure_flat_field_loaded(self, shape: tuple[int, int], base_dir: Optional[Path]) -> bool:
        """
        Load and cache the flat-field correction (inverse profile) for the given shape.
        Returns True if correction can be applied.
        """
        if not bool(self._flat_field_enabled):
            return False
        if bool(getattr(self, "_flat_warned_mismatch", False)):
            return False

        with self._analysis_lock:
            inv = self._flat_inv
            prof_path = self._flat_profile_path
        if inv is not None and tuple(inv.shape) == tuple(shape) and prof_path is not None:
            return True

        p = self._find_flat_field_path(base_dir)
        if p is None:
            tried = []
            if base_dir is not None:
                tried.append(str((base_dir / self.FLAT_FIELD_FILENAME).resolve()))
            tried.append(str((Path.cwd() / self.FLAT_FIELD_FILENAME).resolve()))
            try:
                tried.append(str((Path(__file__).resolve().parent / self.FLAT_FIELD_FILENAME).resolve()))
            except Exception:
                pass
            self._ui_call(
                messagebox.showwarning,
                "Flat-field",
                "Could not find flat-field profile. Tried:\n" + "\n".join(tried),
            )
            return False

        try:
            prof = np.load(p, allow_pickle=True)
        except Exception as e:
            self._ui_call(messagebox.showerror, "Flat-field", f"Could not load profile: {e}")
            return False

        prof = np.asarray(prof)
        if prof.ndim != 2:
            self._ui_call(messagebox.showerror, "Flat-field", f"Profile must be 2D. Got {prof.shape}.")
            return False
        if tuple(prof.shape) != tuple(shape):
            if not getattr(self, "_flat_warned_mismatch", False):
                self._flat_warned_mismatch = True
                self._flat_field_enabled = False
                self._ui_call(
                    messagebox.showwarning,
                    "Flat-field",
                    f"Flat-field disabled: profile shape {prof.shape} does not match frame shape {shape}.",
                )
                self._ui_call(self._flat_field_enabled_var.set, False)
            return False

        prof_f = prof.astype(np.float32, copy=False)
        # New correction rule:
        # - any profile value <= 1 is treated as "no illumination" and set to 255
        # - frames are divided by this profile, so /255 suppresses those regions.
        prof_adj = prof_f.copy()
        prof_adj[~np.isfinite(prof_adj)] = 255.0
        prof_adj[prof_adj <= 7.0] = 255.0
        inv_f = 1.0 / prof_adj

        with self._analysis_lock:
            self._flat_profile = prof_adj
            self._flat_inv = inv_f
            self._flat_profile_path = p
            self._flat_field_enabled = True
        return True

    def _apply_flat_field(self, gray_u8: np.ndarray, base_dir: Optional[Path]) -> np.ndarray:
        """
        Intensity manipulation is disabled: analyze the stored values directly.
        """
        return gray_u8

    def _parse_float(self, text: str) -> Optional[float]:
        try:
            return float(str(text).strip())
        except Exception:
            return None

    def _parse_int(self, text: str) -> Optional[int]:
        try:
            return int(round(float(str(text).strip())))
        except Exception:
            return None

    def _sync_fetch_from(self, changed: str) -> None:
        if getattr(self, "_fetch_sync_lock", False):
            return
        self._fetch_sync_lock = True
        try:
            fps = self._parse_float(self._fetch_fps_var.get())
            n_frames = self._parse_int(self._fetch_n_var.get())
            duration = self._parse_float(self._fetch_dur_var.get())

            if fps is None or fps <= 0.0:
                return

            if changed == "fps":
                if n_frames is not None and n_frames > 0:
                    dur = float(n_frames) / float(fps)
                    self._fetch_dur_var.set(f"{dur:.4f}")
            elif changed == "frames":
                if n_frames is not None and n_frames > 0:
                    dur = float(n_frames) / float(fps)
                    self._fetch_dur_var.set(f"{dur:.4f}")
            elif changed == "duration":
                if duration is not None and duration >= 0.0:
                    n = max(1, int(round(float(duration) * float(fps))))
                    self._fetch_n_var.set(str(n))
        finally:
            self._fetch_sync_lock = False

    def _set_fetch_busy(self, busy: bool) -> None:
        self._fetch_busy = bool(busy)
        if getattr(self, "_fetch_btn", None) is not None:
            if busy:
                self._fetch_btn.state(["disabled"])
            else:
                self._fetch_btn.state(["!disabled"])
                try:
                    self._fetch_btn.configure(state=tk.NORMAL)
                except Exception:
                    pass

    def _capture_frames_to_npy(
        self,
        out_path: Path,
        n_frames: int,
        fps: Optional[float],
        exp_ms: Optional[float],
        gain_analog: Optional[float],
        subtract_background: bool,
        sound_meta: Optional[dict] = None,
        conditions: Optional[dict] = None,
    ) -> tuple[Path, Optional[float]]:
        script = Path(__file__).resolve().parent / "fetch_frames.py"
        out_dir = out_path.parent
        args = [
            sys.executable,
            str(script),
            "--out-path",
            str(out_path),
            "--out-dir",
            str(out_dir),
            "--n-frames",
            str(n_frames),
            "--stop-after",
            str(n_frames),
            "--json",
        ]
        if fps is not None:
            args.extend(["--fps", str(float(fps))])
        if exp_ms is not None:
            args.extend(["--exp-ms", str(float(exp_ms))])
        if gain_analog is not None:
            args.extend(["--gain-analog", str(float(gain_analog))])
        args.extend(["--gain-digital", "1.0"])
        if subtract_background:
            args.extend(self._background_capture_args())

        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(err or "fetch_frames.py failed.")

        payload = (proc.stdout or "").strip().splitlines()
        if not payload:
            raise RuntimeError("fetch_frames.py returned no output.")
        try:
            data = json.loads(payload[-1])
            path = Path(str(data.get("path", "")))
            actual_fps = data.get("actual_fps")
            actual_fps = float(actual_fps) if actual_fps is not None else None
        except Exception as e:
            raise RuntimeError(f"Could not parse fetch_frames output: {e}")
        if not path.exists():
            raise RuntimeError("fetch_frames.py did not produce an output file.")
        bg_meta = self._background_metadata(
            bool(subtract_background),
            actual=data.get("background_subtracted"),
            profile_path=data.get("background_profile_path"),
            profile_info=data,
        )
        self._write_recording_sidecar(
            path,
            recording_type="fetch_frames",
            requested={
                "fps": (float(fps) if fps is not None else None),
                "exp_ms": (float(exp_ms) if exp_ms is not None else None),
                "gain_analog": (float(gain_analog) if gain_analog is not None else None),
                "gain_digital": 1.0,
                "frames": int(n_frames),
            },
            actual={
                "fps": actual_fps,
                "frames": data.get("count"),
                "timing": data.get("timing"),
                "gains": data.get("gains"),
                "max_raw_value": data.get("max_raw_value"),
                "max_saved_value": data.get("max_saved_value"),
                "phase_marker_appended": data.get("phase_marker_appended"),
            },
            roi=(data.get("roi") if isinstance(data.get("roi"), dict) else {}),
            background=bg_meta,
            sound=sound_meta,
            extra={"fetch_frames_output": data, "conditions": dict(conditions or {})},
        )
        return path, actual_fps


    def _fetch_frames_worker(
        self,
        fps: float,
        exp_ms: float,
        n_frames: int,
        gain_analog: float,
        subtract_background: bool,
        sound_meta: Optional[dict] = None,
        conditions: Optional[dict] = None,
    ) -> None:
        try:
            out_dir = self._infill_training_stacks_dir()
            ts = time.strftime("%Y%m%d-%H%M%S")
            out_path = capture_path(out_dir, "frame_stack", (conditions or {}).get("filename_label", ""), timestamp=ts)
            self._ui_call(self.bottom_var.set, f"Fetching {n_frames} frame(s) to {out_dir}...")
            saved_path, actual_fps = self._capture_frames_to_npy(
                out_path, n_frames, fps, exp_ms, gain_analog, subtract_background,
                sound_meta=sound_meta, conditions=conditions,
            )
        except Exception as e:
            self._ui_call(self._show_error, "Fetch frames", str(e))
            self._ui_call(self.bottom_var.set, "Fetch frames failed.")
        else:
            def _load_and_start():
                if not self._close_video():
                    self._set_fetch_busy(False)
                    return
                if conditions:
                    self._detection_mode_var.set(conditions["detector"])
                if self._load_npy_source(str(saved_path)):
                    use_fps = actual_fps if actual_fps and actual_fps > 0.0 else fps
                    if use_fps and use_fps > 0.0:
                        self.source_fps = float(use_fps)
                        if actual_fps and actual_fps > 0.0:
                            self._fetch_fps_var.set(f"{float(actual_fps):.3f}")
                    name = Path(saved_path).name
                    self.status_var.set(
                        f"Loaded: {name}  src≈{self.source_fps:.2f}fps  Q/U: 0%"
                    )
                    self.bottom_var.set(f"Fetch frames complete: {name}")
                self._set_fetch_busy(False)
            self._ui_call(_load_and_start)
        finally:
            self._ui_call(self._set_fetch_busy, False)

    def _on_fetch_frames(self) -> None:
        if getattr(self, "_fetch_busy", False):
            return
        if self._live_capture_running or self._spotrec_running or self._spotrec_proc is not None:
            messagebox.showinfo("Spot detection", "Finish the current capture before recording a frame stack.")
            return

        fps = self._parse_float(self._fetch_fps_var.get())
        exp_ms = self._parse_float(self._fetch_exp_ms_var.get())
        gain_analog = self._parse_float(self._fetch_gain_analog_var.get())
        n_frames = self._parse_int(self._fetch_n_var.get())
        subtract_background = bool(self._fetch_background_subtract_var.get())

        if fps is None or fps <= 0.0:
            messagebox.showerror("Fetch frames", "Frame rate must be > 0.")
            return
        if exp_ms is None or exp_ms <= 0.0:
            messagebox.showerror("Fetch frames", "Exposure time must be > 0 ms.")
            return
        if gain_analog is None or gain_analog < 0.0:
            messagebox.showerror("Fetch frames", "Analogue gain must be >= 0.")
            return
        if n_frames is None or n_frames < 1:
            messagebox.showerror("Fetch frames", "Number of frames must be >= 1.")
            return

        # Reset analysis state before fetching a fresh stack.
        if not self._close_video():
            return
        self._set_fetch_busy(True)
        sound_meta = self._sound_metadata()
        conditions = self._capture_conditions()
        t = threading.Thread(
            target=self._fetch_frames_worker,
            args=(
                float(fps),
                float(exp_ms),
                int(n_frames),
                float(gain_analog),
                subtract_background,
                sound_meta,
                conditions,
            ),
            daemon=True,
        )
        t.start()

    def _close_loaded_source(self) -> None:
        if self.cap is None and self.npy_frames is None and not self.video_path:
            self.bottom_var.set("No loaded file to close.")
            return
        loaded_name = Path(self.video_path).name if self.video_path else "loaded source"
        if self._close_video():
            self.bottom_var.set(f"Closed {loaded_name}. File handle released.")

    def _on_flat_field_toggle(self) -> None:
        # Intensity manipulation is disabled; keep this forced off.
        self._flat_field_enabled = False
        self._flat_field_enabled_var.set(False)
        with self._analysis_lock:
            self._flat_profile = None
            self._flat_inv = None
            self._flat_profile_path = None
            self._flat_warned_mismatch = False

    def _on_live_background_toggle(self) -> None:
        enabled = bool(self._live_background_subtract_var.get())
        if enabled and self._load_background_profile() is None:
            self._live_background_subtract_var.set(False)
            messagebox.showinfo("Background subtraction", "Select or capture a background first.")
            enabled = False
        self._live_background_subtract_enabled = enabled
        if enabled:
            self._save_background_subtract_var.set(True)
        if self._live_intensity_running:
            self._prepare_live_intensity_background()

    def _clear_all_caches(self) -> None:
        """
        Hard-reset any caches / large references that can build up across runs.
        Intended to be called when a *new* source is opened so performance matches
        the first run.
        """
        # Cancel scheduled UI work that may reference old images/widgets.
        try:
            while True:
                self._ui_queue.get_nowait()
        except Exception:
            pass

        # Stop playback timers + clear playback buffers.
        self._stop_spot_playback()
        self._play_raw_u8 = []
        self._play_s_u8 = []
        self._play_frame_i = 0
        self._play_raw_ref = None
        self._play_s_ref = None
        self._dir_psd_ref = None
        self._dir_hand_ref = None
        self._dir_error_last = None

        # Clear all per-spot rendered images (PhotoImage refs keep memory alive in Tk).
        self._spot_img_ref = None
        self._fft_img_ref = None
        self._phi_img_ref = None
        self._xy_img_ref = None

        # Clear spot caches.
        self._spot_window_cache = []
        self._spot_window_cache_size = None
        self._spot_view_cache = []
        self._set_selected_center_override(None, source="analysis")

        # Clear decoded frame cache (AVI only; NPY isn't cached anyway).
        with self._gray_lock:
            self._gray_frames = []

        # Clear directionality filter base snapshot.
        self._dir_filter_base = ([], [], [])
        self._dir_filter_enabled = bool(self._dir_filter_enabled_var.get())
        self._abs_range_filter_enabled = bool(self._abs_range_filter_enabled_var.get())
        self._auto_inspect_enabled = bool(self._auto_inspect_enabled_var.get())
        with self._auto_inspect_start_lock:
            self._auto_inspect_running = False
        self._analysis_finished = False
        self._spot_inspect_overrides = {}
        # Clear flat-field cache (profile depends on input frame shape).
        self._flat_profile = None
        self._flat_inv = None
        self._flat_profile_path = None
        self._flat_warned_mismatch = False
        self._flat_field_enabled = bool(self._flat_field_enabled_var.get())
        self._background_profile = None
        self._background_profile_path = None
        self._reset_live_tracking(keep_shift=False)

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AVI/NPY Spot Analysis (DoG spot detection)")
        self.root.geometry("1600x1000")
        self.root.minsize(1200, 800)
        self.root.resizable(True, True)
        self._ui_thread_id = threading.get_ident()
        self._ui_queue: "queue.Queue[tuple[object, tuple, dict]]" = queue.Queue()
        self._ui_pump_after_id = None
        self._sound_on_var = tk.BooleanVar(value=False)
        self._detection_mode_var = tk.StringVar(value="Time variation")
        self._moving_min_frames_var = tk.StringVar(value="5")
        self._moving_k_var = tk.StringVar(value="1")
        self._moving_tolerance_var = tk.StringVar(value="6")
        self._moving_positive_var = tk.BooleanVar(value=False)
        self._moving_result = None
        self._moving_window = None
        self._moving_status_var = tk.StringVar(value="For a deliberately translated sample; NPY stacks only.")
        self._moving_settings = moving_spots.Settings()

        self._analysis_detection_mode = "Time variation"
        self._capture_role_var = tk.StringVar(value="Sample")
        self._interference_state_var = tk.StringVar(value="Unknown")
        self._capture_condition_note_var = tk.StringVar(value="")
        self._filename_label_var = tk.StringVar(value="")
        self._session_dir_var = tk.StringVar(value="")
        self._save_background_subtract_var = tk.BooleanVar(value=False)
        self._brightness_peak = None
        self._brightness_frames = 0
        self._brightness_summary_var = tk.StringVar(value="Load or capture frames to measure spot brightness.")
        self._experiment_var = tk.StringVar(value="hinges")
        self._experiment_kind = "hinges"
        self._session_id = time.strftime("%Y-%m-%d")
        self._session_root_override = None
        self._manual_spot_edits = {}
        self._manual_add_armed = False
        self._capture_conditions_cache = {}
        self._source_recording_metadata = []
        self._source_phase = {}
        self._intensity_channels = None
        self._intensity_mean_frame = None
        self._intensity_origin = (0, 0)
        self._intensity_origin_source = "assumed_full_frame"
        self._intensity_distribution_window = None
        self._intensity_average_var = tk.StringVar(value="3D Cartesian")
        self._intensity_window_var = tk.StringVar(value="1")
        self._intensity_medium_var = tk.StringVar(value="water")
        self._dir_filter_enabled_var = tk.BooleanVar(value=False)
        self._dir_filter_enabled = False
        self._dir_filter_base = ([], [], [])
        self._dir_var = tk.StringVar(value="B: -")
        self._dir_psd_label = None
        self._dir_hand_label = None
        self._abs_range_filter_enabled_var = tk.BooleanVar(value=True)
        self._abs_range_filter_enabled = True
        self._auto_inspect_enabled_var = tk.BooleanVar(value=False)
        self._auto_inspect_enabled = False
        self._auto_inspect_chk = None
        self._auto_inspect_running = False
        self._auto_inspect_start_lock = threading.Lock()
        self._analysis_finished = False
        # Flat-field / illumination correction
        self._flat_field_enabled_var = tk.BooleanVar(value=False)
        self._flat_field_enabled = False
        self._flat_profile = None  # float32 (H,W)
        self._flat_inv = None      # float32 (H,W) : scale/profile, zeros where profile==0
        self._flat_profile_path = None
        self._flat_warned_mismatch = False
        self._background_profile = None
        self._background_profile_path = None
        self._background_profile_info_var = tk.StringVar(value="Background profile: stored average")
        self._fetch_save_dir_override: Optional[Path] = None
        self._spotrec_save_dir_override: Optional[Path] = None
        self._fetch_save_dir_var = tk.StringVar(value="")
        self._spotrec_save_dir_var = tk.StringVar(value="")
        self._spotrec_requested_meta: dict = {}
        self._spotrec_sound_meta: dict = self._sound_metadata()
        # Fetch-frames controls
        self._fetch_busy = False
        self._fetch_sync_lock = False
        self._camera_exp_ms_var = tk.StringVar(value="1.2")
        self._camera_gain_var = tk.StringVar(value="20")
        self._fetch_exp_ms_var = self._camera_exp_ms_var
        self._fetch_gain_analog_var = self._camera_gain_var
        self._fetch_fps_var = tk.StringVar(value="78")
        self._fetch_n_var = tk.StringVar(value="150")
        self._fetch_dur_var = tk.StringVar(value="")
        self._fetch_background_subtract_var = self._save_background_subtract_var
        self._fetch_btn = None
        self._fetch_close_btn = None
        self._sync_fetch_from("fps")
        self._fetch_fps_var.trace_add("write", lambda *_: self._sync_fetch_from("fps"))
        self._fetch_n_var.trace_add("write", lambda *_: self._sync_fetch_from("frames"))
        self._fetch_dur_var.trace_add("write", lambda *_: self._sync_fetch_from("duration"))
        # Live view state
        self._live_running = False
        self._live_controller = None
        self._live_connections = []
        self._live_app = None
        self._live_queue = queue.Queue(maxsize=2)
        self._live_after_id = None
        self._live_img_ref = None
        self._live_img_label = None
        self._live_zoom_label = None
        self._live_zoom_blank_ref = None
        self._live_hist_label = None
        self._live_hist_blank_ref = None
        self._live_hist_pixels = None
        self._live_hist_scope_var = tk.StringVar(value="Magnified image")
        self._live_hist_mean_var = tk.StringVar(value="Image-wide mean: -")
        self._live_hist_mean_label = None
        self._live_mag_max_var = tk.StringVar(value="Magnifier max pixel: -")
        self._live_mag_max_label = None
        self._live_hist_update_interval_s = 0.25
        self._live_hist_last_update_ts = 0.0
        self._live_left_frame = None
        self._live_intensity_running = False
        self._strobe_test = None
        self._live_intensity_controller = None
        self._live_intensity_app = None
        self._live_intensity_after_id = None
        self._live_intensity_plot_label = None
        self._live_intensity_plot_ref = None
        self._live_intensity_start_btn = None
        self._live_intensity_stop_btn = None
        self._live_analyser_apply_btn = None
        self._live_intensity_status_var = tk.StringVar(value="Analyser stopped.")
        self._live_analyser_timing_var = tk.StringVar(value="Actual FPS: —")
        self._interference_frequency_var = tk.StringVar(value="")
        self._interference_timing_var = tk.StringVar(value="Start the ROI analyser for an actual exposure readback.")
        self._interference_frequency_var.trace_add("write", self._refresh_interference_timing)
        self._live_analyser_source_var = tk.StringVar(value="Select a region in the full view, then start.")
        self._live_intensity_buffer = deque()
        self._live_intensity_preview_queue = queue.Queue(maxsize=1)
        self._live_intensity_lock = threading.Lock()
        self._live_intensity_frame_i = 0
        self._live_intensity_fps = float(self.ROI_FPS_REQUEST_DEFAULT)
        self._live_intensity_roi_meta = None
        self._live_intensity_timing_cb = None
        self._live_intensity_roi_cb = None
        self._live_intensity_last_plot_ts = 0.0
        self._live_intensity_last_preview_ts = 0.0
        self._live_intensity_plot_interval_s = 0.10
        self._live_intensity_preview_interval_s = 0.10
        self._live_intensity_window_s = 10.0
        self._live_intensity_background = None
        self._live_intensity_background_crop = None
        self._live_intensity_background_key = None
        self._live_intensity_started_at = None
        self._live_intensity_last_received_at = None
        self._live_intensity_frame_age = 0.0
        self._live_intensity_figure = None
        self._live_intensity_canvas = None
        self._live_intensity_axis = None
        self._live_intensity_line = None
        self._live_intensity_timing_snapshot = None
        self._live_intensity_gains_snapshot = None
        self._live_intensity_roi_snapshot = None
        self._live_intensity_gains_cb = None
        self._live_intensity_error_cb = None
        self._live_intensity_error = None
        self._live_intensity_frame_shape = None
        self._intensity_tuner = IntensityTuner()
        self._intensity_tuning_window = None
        self._intensity_tuning_tree = None
        self._intensity_tuning_buttons = {}
        self._intensity_tuning_label_var = tk.StringVar(value="Trial 1")
        self._intensity_tuning_drive_var = tk.StringVar(value="")
        self._intensity_tuning_duration_var = tk.StringVar(value="5")
        self._intensity_tuning_target_var = tk.StringVar(value="10")
        self._intensity_tuning_confirm_var = tk.BooleanVar(value=False)
        self._intensity_tuning_status_var = tk.StringVar(value="No reference recorded")
        self._intensity_tuning_reference_var = tk.StringVar(value="Reference: -")
        self._intensity_tuning_best_var = tk.StringVar(value="Best completed trial: -")
        self._intensity_tuning_settings_var = tk.StringVar(value="Camera readback: -")
        self._intensity_tuning_progress = tk.DoubleVar(value=0.0)
        self._intensity_diagnostic = IntensityDiagnostic()
        self._intensity_diagnostic_path = None
        self._intensity_diagnostic_saved = True
        self._intensity_diagnostic_save_attempted = False
        self._intensity_diagnostic_duration_var = tk.StringVar(value="60")
        self._intensity_diagnostic_status_var = tk.StringVar(value="No diagnostic recording")
        # Spot capture (tab 3)
        self._spotrec_running = False
        self._spotrec_controller = None
        self._spotrec_app = None
        self._spotrec_queue = queue.Queue(maxsize=4)
        self._spotrec_after_id = None
        self._spotrec_xy_series = []
        self._spotrec_phi_series = []
        self._spotrec_intensity_series = []
        self._spotrec_plot_labels = {}
        self._spotrec_plot_refs = {}
        self._spotrec_spectrum_source_var = tk.StringVar(value="φ")
        self._spotrec_plot_info_var = tk.StringVar(value="Plots appear after Stop recording; no averaging of frames.")
        self._spotrec_background_applied = False
        self._spotrec_frames = []
        self._spotrec_actual_fps = None
        self._spotrec_timing_var = tk.StringVar(value="Actual FPS (camera): —")
        self._spotrec_roi_info_var = tk.StringVar(value="")
        self._spotrec_preview_caption_var = tk.StringVar(value="Click preview to move the ROI centre\n(shared with Live view)")
        self._spotrec_tmp_path = None
        self._spotrec_proc = None
        self._spotrec_stop_flag = None
        self._spotrec_out_path = None
        self._spotrec_roi_meta = None
        self._spotrec_fps_var = tk.StringVar(value="2000")
        self._spotrec_exp_ms_var = self._camera_exp_ms_var
        self._spotrec_gain_analog_var = self._camera_gain_var
        self._spotrec_background_subtract_var = self._save_background_subtract_var
        self._spotrec_size_var = tk.StringVar(value="14")
        self._spotrec_spot_var = tk.StringVar(value="Spot - / -")
        self._spotrec_status_var = tk.StringVar(value="Idle")
        self._spotrec_progress_var = tk.StringVar(value="")
        self._spotrec_start_btn = None
        self._spotrec_stop_btn = None
        self._spotrec_discard_btn = None
        self._spotrec_tmp_path = None
        self._spotrec_preview_label = None
        self._spotrec_preview_scale = 10
        self._spotrec_preview_size = 19
        self._spotrec_preview_after_id = None
        self._spotrec_preview_interval_ms = 100  # ~10 fps
        self._spotrec_preview_frame_i = 0
        self._spotrec_preview_path = None
        self._spotrec_preview_mtime = None
        self._spotrec_preview_every = 100
        self._spotrec_preview_last_frame = None
        self._spot_play_btn = None
        self._spotrec_center_offset = (0, 0)
        self._spotrec_xy_label = None
        self._spotrec_phi_label = None
        self._spotrec_fft_label = None
        self._spotrec_dir_label = None
        self._spotrec_hand_label = None
        self._spotrec_dir_var = tk.StringVar(value="B: -")
        self._spotrec_brownian_var = tk.StringVar(value="Brownian: -")
        self._spotrec_xy_ref = None
        self._spotrec_phi_ref = None
        self._spotrec_fft_ref = None
        self._spotrec_dir_ref = None
        self._spotrec_hand_ref = None
        self._live_start_btn = None
        self._live_stop_btn = None
        self._live_exp_ms_var = self._camera_exp_ms_var
        self._live_gain_var = self._camera_gain_var
        self._live_status_var = tk.StringVar(value="Live feed stopped")
        self._live_camera_error = None
        self._live_theta_var = tk.StringVar(value="")
        self._live_mag_enabled_var = tk.BooleanVar(value=True)
        self._live_background_subtract_var = tk.BooleanVar(value=False)
        self._live_background_subtract_enabled = False
        self._live_capture_background_subtract_var = self._save_background_subtract_var
        self._live_background_capture_btn = None
        self._live_background_select_btn = None
        self._live_display_stretch_var = tk.BooleanVar(value=False)
        self._live_display_stretch_enabled = False
        self._live_display_stretch_lo_var = tk.IntVar(value=0)
        self._live_display_stretch_hi_var = tk.IntVar(value=255)
        self._live_display_stretch_lo_scale = None
        self._live_display_stretch_hi_scale = None
        self._live_xy_mode_var = tk.StringVar(value="Live XY · selected ROI · preview frames")
        self._live_trace_mode_var = tk.StringVar(value="Mean intensity")
        self._live_zoom_var = tk.StringVar(value="8.0")
        self._live_zoom_center = None  # (x,y) in source frame pixels
        self._live_zoom_center_var = tk.StringVar(value="Centre pixel: -")
        self._live_last_frame = None
        self._live_xy_series: list[tuple[float, float]] = []
        self._live_xy_series_maxlen = 180
        self._live_xy_update_every = 1
        self._live_xy_update_counter = 0
        self._live_xy_center_last: Optional[tuple[float, float]] = None
        self._live_xy_frozen_active = False
        self._live_xy_frozen_center: Optional[tuple[float, float]] = None
        self._live_xy_label = None
        self._live_xy_ref = None
        self._live_hist_ref = None
        self._live_capture_btn = None
        self._live_capture_status_var = tk.StringVar(value="Background capture: idle · 6 s, full field")
        self._live_capture_lock = threading.Lock()
        self._live_capture_running = False
        self._live_capture_exp_ms_var = self._camera_exp_ms_var
        self._live_capture_gain_analog_var = self._camera_gain_var
        self._live_capture_gain_digital_var = tk.StringVar(
            value=f"{self.ROI_DIGITAL_GAIN_DEFAULT:.2f}"
        )
        self._live_capture_fps_var = tk.StringVar(
            value=f"{self.ROI_FPS_REQUEST_DEFAULT:.1f}"
        )
        self._live_capture_frames_var = tk.StringVar(
            value=f"{int(self.ROI_CAPTURE_FRAMES_DEFAULT)}"
        )
        self._live_capture_roi_var = self._spotrec_size_var
        self._theta_recon_lut_cache: dict[str, dict] = {}
        self._live_disp_scale = 1.0
        self._live_disp_offset = (0, 0)
        self._live_zoom_output_px = 240
        # Live frame registration/tracking state (center-template translation fit).
        self._live_track_prev = None  # previous blurred uint8 frame
        self._live_track_shift = (0.0, 0.0)  # cumulative dx,dy in full-res pixels
        self._live_track_resp = 0.0
        self._live_track_interval = 1  # track every N displayed frames
        self._live_track_counter = 0
        self._live_track_roi_size = 1200
        self._live_track_template_size = 800
        self._live_track_blur_sigma = 1.2
        self._live_track_bg_sigma = 8.0
        self._live_track_bright_pct = 92.0
        self._live_track_score_min = 0.05
        self._live_track_axis_lock = False
        self._live_track_min_axis_step = 0.25

        # Single capture (decoded once)
        self.cap = None
        self.video_path = None
        self.source_kind = None
        self.npy_frames = None
        self.npy_has_frames_dim = False
        self._source_shape = None

        # Initial S-map metric (first N frames)
        # legacy buffers (kept for now)
        self._q_buf = []
        self._u_buf = []
        self._st2_frames = max(2, int(detect_spinners.S_MAP_FRAMES))
        self._st_popup_done = False
        self._st_popup_img_ref = None  # keep PhotoImage alive
        self._st_popup_label = None
        self._overlay_base_frame = None
        self._s_map = None
        self._s_map_int = None
        self._spot_centers_all = []
        self._spot_centers = []
        self._spot_idx = 0
        self._selected_center_override = None  # Optional[(cx, cy)] from non-analysis selectors.
        self._selected_center_source = "analysis"
        self._spot_phi_series_all = []
        self._spot_phi_series = []
        self._phi_frames_processed = 0
        self._spot_xy_series_all = []
        self._spot_xy_series = []
        self._xy_frames_processed = 0
        self._spot_bounds_int_all = []
        self._spot_window_size = 19
        self._spot_scale = 10
        self._dog_k_std = float(detect_spinners.DOG_K_STD)
        self._spot_min_area = int(detect_spinners.DOG_MIN_AREA)
        self._spot_max_area = int(detect_spinners.DOG_MAX_AREA)
        self._ring_score_min = float(self.DEFAULT_RING_SCORE_MIN)
        self._spot_img_ref = None
        self._fft_img_ref = None
        self._phi_img_ref = None
        self._xy_img_ref = None
        self._dir_psd_ref = None
        self._dir_hand_ref = None
        self._spot_window_cache = []
        self._spot_window_cache_size = None
        self._spot_view_cache = []
        self._spot_inspect_overrides = {}
        # S-map overview canvas (background + overlay items)
        self._smap_canvas = None
        self._smap_bg_ref = None
        self._smap_canvas_img_id = None
        self._smap_spot_ring_ids = []
        self._smap_spot_text_ids = []
        self._smap_overlay_after_id = None
        self._smap_overlay_pending = []
        self._play_popup = None
        self._play_running = False
        self._play_after_id = None
        self._play_frame_i = 0
        self._play_raw_u8 = []
        self._play_s_u8 = []
        self._play_raw_label = None
        self._play_s_label = None
        self._play_status_var = tk.StringVar(value="")
        self._play_raw_max_var = tk.StringVar(value="")
        self._play_raw_ref = None
        self._play_s_ref = None
        self._gray_frames = []
        self._gray_lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self._text_font = self._load_font(size=14)
        # Cache decoded grayscale frames only for AVI sources.
        # NPY sources already store frames on disk; caching them again can blow RAM.
        self._cache_gray_frames = True

        self.frame_count = 0
        self.source_fps = 30.0  # metadata only; display is independent
        self.current_idx = 0

        # Latest decoded frame (kept for debugging / optional image export)
        self.last_frame_gray = None

        # Threads + coordination
        self.decode_thread = None
        self.recon_thread = None
        self.stop_event = threading.Event()

        # EOF indicator for decoder
        self.decode_done = False

        # Processing progress
        self.proc_done = 0  # frames processed by recon thread

        # Queue: bounded to avoid RAM blow-up, BLOCKING put => no frame drops
        self.frame_q = queue.Queue(maxsize=16)

        self._build_ui()
        for variable in (self._capture_role_var, self._interference_state_var,
                         self._capture_condition_note_var, self._filename_label_var, self._detection_mode_var):
            variable.trace_add("write", lambda *_: self._sync_capture_conditions())
        self._sync_capture_conditions()
        self._refresh_save_dir_labels()
        self._update_spotrec_label()
        self._start_ui_pump()
        self._spotrec_size_var.trace_add("write", self._on_shared_roi_changed)

    def _build_ui(self) -> None:
        global_bar = ttk.Frame(self.root, padding=(8, 6, 8, 2))
        global_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(global_bar, text="Experiment").pack(side=tk.LEFT)
        experiment = ttk.Combobox(global_bar, textvariable=self._experiment_var,
                                 values=("hinges", "bfm"), state="readonly", width=8)
        experiment.pack(side=tk.LEFT, padx=4)
        experiment.bind("<<ComboboxSelected>>", self._change_experiment)
        ttk.Button(global_bar, text="Recording folder…", command=self._choose_session_dir).pack(side=tk.LEFT, padx=6)
        ttk.Label(global_bar, text="Drive (manual)").pack(side=tk.LEFT)
        ttk.Combobox(global_bar, textvariable=self._interference_state_var,
                     values=("Unknown", "On", "Off"), state="readonly", width=8).pack(side=tk.LEFT)
        ttk.Label(global_bar, text="Recording").pack(side=tk.LEFT, padx=6)
        ttk.Combobox(global_bar, textvariable=self._capture_role_var,
                     values=("Sample", "Hinge", "Gold-only control", "BFM", "Background", "Other"),
                     state="readonly", width=16).pack(side=tk.LEFT)

        folder = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        folder.pack(fill=tk.X)
        ttk.Label(folder, textvariable=self._session_dir_var).pack(side=tk.LEFT)
        label_row = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        label_row.pack(fill=tk.X)
        ttk.Label(label_row, text="Filename label").pack(side=tk.LEFT)
        ttk.Entry(label_row, textvariable=self._filename_label_var, width=30).pack(side=tk.LEFT, padx=8)
        ttk.Label(label_row, text="Appended to timestamps for frame stacks, backgrounds and spot captures").pack(side=tk.LEFT)
        notes = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        notes.pack(fill=tk.X)
        ttk.Label(notes, text="Sample / illumination / pair ID / notes (saved with captures)").pack(side=tk.LEFT)
        ttk.Entry(notes, textvariable=self._capture_condition_note_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        notebook = ttk.Notebook(self.root)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._notebook = notebook

        self._live_tab = ttk.Frame(notebook)
        self._analysis_tab = ttk.Frame(notebook)
        self._spotrec_tab = ttk.Frame(notebook)
        notebook.add(self._live_tab, text="Live view")
        notebook.add(self._analysis_tab, text="Spot detection")
        notebook.add(self._spotrec_tab, text="Spot recording")
        notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self._build_live_ui(self._live_tab)
        self._build_analysis_ui(self._analysis_tab)
        self._build_spotrec_ui(self._spotrec_tab)

    def _build_live_ui(self, parent: tk.Widget) -> None:
        top = ttk.Frame(parent, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        self._live_start_btn = ttk.Button(top, text="Start live feed", command=self._start_live_feed)
        self._live_start_btn.pack(side=tk.LEFT)
        self._live_stop_btn = ttk.Button(top, text="Stop live feed", command=self._stop_live_feed)
        self._live_stop_btn.state(["disabled"])
        self._live_stop_btn.pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(top, text="FPS 10").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(top, text="Exp (ms)").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._live_exp_ms_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Gain").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._live_gain_var, width=7).pack(side=tk.LEFT)
        ttk.Button(top, text="Apply", command=self._apply_live_settings).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Checkbutton(top, text="Magnifier", variable=self._live_mag_enabled_var).pack(side=tk.LEFT, padx=(12, 0))
        bg_row = ttk.Frame(parent, padding=(8, 0, 8, 4))
        bg_row.pack(side=tk.TOP, fill=tk.X)
        ttk.Checkbutton(
            bg_row,
            text="Subtract background",
            variable=self._live_background_subtract_var,
            command=self._on_live_background_toggle,
        ).pack(side=tk.LEFT, padx=(8, 0))
        self._live_background_select_btn = ttk.Button(
            bg_row,
            text="Select background NPY",
            command=self._select_background_profile_stack,
        )
        self._live_background_select_btn.pack(side=tk.LEFT, padx=(6, 0))
        self._live_background_capture_btn = ttk.Button(
            bg_row,
            text="Capture background (6 s)",
            command=self._capture_background_profile_from_live_settings,
        )
        self._live_background_capture_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(bg_row, textvariable=self._background_profile_info_var).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(parent, textvariable=self._live_capture_status_var,
                  padding=(16, 0, 8, 4), wraplength=1100).pack(fill=tk.X)
        ttk.Label(top, text="Zoom x").pack(side=tk.LEFT, padx=(6, 0))
        ttk.Entry(top, textvariable=self._live_zoom_var, width=5).pack(side=tk.LEFT)

        ttk.Label(top, textvariable=self._live_status_var).pack(side=tk.RIGHT)

        stretch_box = ttk.LabelFrame(parent, text="Display stretch · full view and magnifier", padding=(8, 0, 8, 2))
        stretch_box.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Checkbutton(stretch_box, text="Enable", variable=self._live_display_stretch_var,
                        command=self._on_live_display_stretch_toggle).pack(side=tk.LEFT)
        ttk.Label(stretch_box, text="Low").pack(side=tk.LEFT, padx=(10, 2))
        self._live_display_stretch_lo_scale = tk.Scale(
            stretch_box, from_=0, to=255, orient=tk.HORIZONTAL, resolution=1,
            variable=self._live_display_stretch_lo_var, command=self._on_live_display_stretch_change,
            length=180, width=10)
        self._live_display_stretch_lo_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(stretch_box, text="High").pack(side=tk.LEFT, padx=(10, 2))
        self._live_display_stretch_hi_scale = tk.Scale(
            stretch_box, from_=0, to=255, orient=tk.HORIZONTAL, resolution=1,
            variable=self._live_display_stretch_hi_var, command=self._on_live_display_stretch_change,
            length=180, width=10)
        self._live_display_stretch_hi_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(stretch_box, text="Display only; saved pixels unchanged").pack(side=tk.LEFT, padx=10)

        view = ttk.Frame(parent, padding=8)
        view.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        view.columnconfigure(0, weight=1)
        view.columnconfigure(1, weight=0, minsize=self._live_zoom_output_px + 10)
        view.rowconfigure(0, weight=1)

        left = ttk.Frame(view)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)
        self._live_left_frame = left
        self._live_img_label = tk.Label(left, bg="black")
        self._live_img_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._live_img_label.bind("<Button-1>", self._on_live_click)

        right_outer = ttk.Frame(view)
        right_outer.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right_canvas = tk.Canvas(right_outer, width=340, highlightthickness=0, yscrollincrement=24)
        right_scroll = ttk.Scrollbar(right_outer, orient=tk.VERTICAL, command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.Frame(right_canvas)
        right_window = right_canvas.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda _event: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
        right_canvas.bind("<Configure>", lambda event: right_canvas.itemconfigure(right_window, width=event.width))
        self._live_controls_canvas = right_canvas
        self.root.bind("<MouseWheel>", self._on_live_sidebar_wheel, add="+")
        ttk.Label(parent, textvariable=self._session_dir_var, padding=(8, 0, 8, 4), justify=tk.LEFT, wraplength=1100).pack(
            side=tk.TOP, anchor="w", fill=tk.X
        )
        selected = ttk.LabelFrame(right, text="Selected region", padding=5)
        selected.pack(fill=tk.X)
        self._live_zoom_label = tk.Label(selected, bg="black")
        self._live_zoom_label.pack(fill=tk.X)
        ttk.Label(selected, textvariable=self._live_zoom_center_var).pack(anchor="w", pady=(4, 0))
        self._live_mag_max_label = ttk.Label(selected, textvariable=self._live_mag_max_var)
        self._live_mag_max_label.pack(anchor="w")
        roi_controls = ttk.Frame(selected)
        roi_controls.pack(fill=tk.X, pady=4)
        ttk.Label(roi_controls, text="ROI width (sensor px)").pack(side=tk.LEFT)
        ttk.Entry(roi_controls, textvariable=self._live_capture_roi_var, width=5).pack(side=tk.LEFT, padx=4)
        ttk.Button(roi_controls, text="Apply", command=self._apply_magnifier_roi).pack(side=tk.LEFT)
        self._live_capture_btn = ttk.Button(selected, text="Record this spot…", command=self._use_live_spot)
        self._live_capture_btn.pack(anchor="w")
        ttk.Label(selected, text="Opens Spot recording. Cyan box = shared ROI.").pack(anchor="w")
        ttk.Label(selected, textvariable=self._live_xy_mode_var, wraplength=310).pack(anchor="w", pady=(6, 0))
        self._live_xy_label = ttk.Label(selected)
        self._live_xy_label.pack(anchor="w")
        histogram, self._live_hist_visible_var = self._live_details(
            selected, "Pixel intensity histogram", self._refresh_live_histogram)
        ttk.Label(histogram, textvariable=self._live_hist_scope_var).pack(anchor="w")
        ttk.Label(histogram, text="Pixel count vs intensity (0–255). Before stretch;\nfollows the live background-subtraction setting.",
                  justify=tk.LEFT).pack(anchor="w")
        self._live_hist_label = tk.Label(histogram, bg="white")
        self._live_hist_label.pack(fill=tk.X)
        self._live_hist_mean_label = ttk.Label(stretch_box, textvariable=self._live_hist_mean_var)
        # The full-image mean belongs with the full view, not the magnifier histogram.
        self._live_hist_mean_label.pack(side=tk.RIGHT)

        analyser = ttk.LabelFrame(right, text="High-speed ROI analyser", padding=5)
        analyser.pack(fill=tk.X, pady=(8, 0))
        buttons = ttk.Frame(analyser)
        buttons.pack(fill=tk.X, pady=4)
        self._live_intensity_start_btn = ttk.Button(buttons, text="Start analyser", command=self._start_live_intensity_analysis)
        self._live_intensity_start_btn.pack(side=tk.LEFT)
        self._live_intensity_stop_btn = ttk.Button(buttons, text="Stop analyser", command=self._on_stop_live_intensity_analysis)
        self._live_intensity_stop_btn.state(["disabled"])
        self._live_intensity_stop_btn.pack(side=tk.LEFT, padx=4)
        timing = ttk.Frame(analyser)
        timing.pack(fill=tk.X)
        ttk.Label(timing, text="FPS request").pack(side=tk.LEFT)
        ttk.Entry(timing, textvariable=self._live_capture_fps_var, width=7).pack(side=tk.LEFT, padx=4)
        self._live_analyser_apply_btn = ttk.Button(timing, text="Apply", command=self._apply_analyser_settings)
        self._live_analyser_apply_btn.state(["disabled"])
        self._live_analyser_apply_btn.pack(side=tk.LEFT)
        ttk.Label(analyser, text="Used on Start; Apply updates a running analyser.", wraplength=310).pack(anchor="w")
        ttk.Label(analyser, textvariable=self._live_analyser_timing_var).pack(anchor="w")
        ttk.Button(analyser, text="Stroboscopic interference test…", command=self._open_stroboscopic_test).pack(anchor="w", pady=4)
        frequency, self._interference_timing_visible_var = self._live_details(
            analyser, "Exposure / drive timing", self._refresh_interference_timing)
        frequency_entry = ttk.Frame(frequency)
        frequency_entry.pack(fill=tk.X)
        ttk.Label(frequency_entry, text="Generator Hz (manual)").pack(side=tk.LEFT)
        ttk.Entry(frequency_entry, textvariable=self._interference_frequency_var, width=13).pack(side=tk.LEFT, padx=4)
        ttk.Label(frequency, textvariable=self._interference_timing_var,
                  justify=tk.LEFT, wraplength=300).pack(anchor="w", pady=4)
        ttk.Label(frequency, text="Calculated from camera readback and your entry.\n"
                  "Does not measure or control the generator.\n"
                  "Displayed digits are not a timing accuracy claim.\n"
                  "Target: one cycle per exposure, not per frame.\n"
                  "A timing match does not prove cancellation.",
                  justify=tk.LEFT, wraplength=300).pack(anchor="w")
        digital_gain = ttk.Frame(analyser)
        digital_gain.pack(fill=tk.X)
        ttk.Label(digital_gain, text="Digital gain").pack(side=tk.LEFT)
        ttk.Entry(digital_gain, textvariable=self._live_capture_gain_digital_var, width=7).pack(side=tk.LEFT, padx=4)
        ttk.Label(analyser, textvariable=self._live_analyser_source_var, wraplength=310, justify=tk.LEFT).pack(fill=tk.X)
        trace_controls = ttk.Frame(analyser)
        trace_controls.pack(fill=tk.X, pady=4)
        ttk.Label(trace_controls, text="Plot").pack(side=tk.LEFT)
        trace_selector = ttk.Combobox(trace_controls, textvariable=self._live_trace_mode_var,
                     values=("Mean intensity", "X anisotropy", "Y anisotropy", "X + Y anisotropy", "XY scatter"),
                     state="readonly", width=21)
        trace_selector.pack(side=tk.LEFT, padx=4)
        trace_selector.bind('<<ComboboxSelected>>', lambda event: self._live_render_intensity_plot(force=True))
        ttk.Label(analyser, textvariable=self._live_intensity_status_var, wraplength=310, justify=tk.LEFT).pack(fill=tk.X)
        self._live_intensity_plot_label = ttk.Label(analyser, wraplength=300)
        self._live_intensity_plot_label.pack(anchor="w", pady=(4, 0))

        blank = Image.new("L", (self._live_zoom_output_px, self._live_zoom_output_px), 0)
        self._live_zoom_blank_ref = ImageTk.PhotoImage(blank)
        self._live_zoom_label.configure(image=self._live_zoom_blank_ref)
        hist_blank = Image.new("RGB", (self._live_zoom_output_px, 90), "white")
        self._live_hist_blank_ref = ImageTk.PhotoImage(hist_blank)
        if self._live_hist_label is not None:
            self._live_hist_label.configure(image=self._live_hist_blank_ref)
        self._update_live_display_stretch_widgets()
        self._refresh_background_profile_info()
        live_xy_blank = self._make_xy_scatter_image([])
        self._live_xy_ref = ImageTk.PhotoImage(live_xy_blank)
        self._live_xy_label.configure(image=self._live_xy_ref)
        self._live_render_intensity_plot(force=True)

    def _on_live_sidebar_wheel(self, event):
        widget = event.widget
        # Keep the normal wheel behaviour of controls that edit a value.
        if widget.winfo_class() in ("TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"):
            return
        while widget is not None:
            if widget is self._live_controls_canvas:
                if event.delta and self._live_controls_canvas.yview() != (0.0, 1.0):
                    steps = max(1, int(abs(event.delta) / 120))
                    self._live_controls_canvas.yview_scroll(-3 * steps if event.delta > 0 else 3 * steps, "units")
                    return "break"
                return
            widget = widget.master

    def _live_details(self, parent: tk.Widget, title: str, on_open=None):
        section = ttk.Frame(parent)
        section.pack(fill=tk.X, pady=(6, 0))
        visible = tk.BooleanVar(value=False)
        content = ttk.Frame(section, padding=(4, 4, 0, 4))

        def toggle():
            if visible.get():
                content.pack(fill=tk.X)
                if on_open is not None:
                    on_open()
            else:
                content.pack_forget()

        ttk.Checkbutton(section, text=title, variable=visible, command=toggle).pack(anchor="w")
        return content, visible

    def _refresh_interference_timing(self, *_args) -> None:
        if not self._live_intensity_running:
            text = "Start the ROI analyser for an actual exposure readback."
        elif self._live_intensity_error:
            text = f"Camera error: {self._live_intensity_error}"
        elif (self._live_intensity_last_received_at is None
              or time.perf_counter() - self._live_intensity_last_received_at > 0.5):
            text = "Waiting for recent camera frames; timing is unverified."
        else:
            timing = self._live_intensity_timing_snapshot or {}
            text = timing_readout(timing.get("exposure_us"), self._interference_frequency_var.get())
        self._interference_timing_var.set(text)

    def _build_analysis_ui(self, parent: tk.Widget) -> None:
        top = ttk.Frame(parent, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Open AVI/NPY…", command=self.open_video).pack(side=tk.LEFT)
        self._fetch_btn = ttk.Button(top, text="Capture frame stack", command=self._on_fetch_frames)
        self._fetch_btn.pack(side=tk.LEFT, padx=(8, 0))
        self._fetch_close_btn = ttk.Button(top, text="Close loaded file", command=self._close_loaded_source)
        self._fetch_close_btn.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(top, text="Exp (ms)").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(top, textvariable=self._fetch_exp_ms_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Analogue gain").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(top, textvariable=self._fetch_gain_analog_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="FPS").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(top, textvariable=self._fetch_fps_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Frames").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(top, textvariable=self._fetch_n_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Dur (s)").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Entry(top, textvariable=self._fetch_dur_var, width=8).pack(side=tk.LEFT)
        save_row = ttk.Frame(parent, padding=(8, 0, 8, 4))
        save_row.pack(side=tk.TOP, fill=tk.X)
        ttk.Checkbutton(
            save_row,
            text="Save with background subtraction",
            variable=self._fetch_background_subtract_var,
        ).pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(save_row, textvariable=self._background_profile_info_var).pack(side=tk.LEFT, padx=(6, 0))
        self.status_var = tk.StringVar(value="No frame stack or video loaded")
        ttk.Label(save_row, textvariable=self.status_var).pack(side=tk.LEFT, padx=(12, 0))
        conditions = ttk.Frame(parent, padding=(8, 0, 8, 4))
        conditions.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(conditions, text="Detection").pack(side=tk.LEFT)
        ttk.Combobox(conditions, textvariable=self._detection_mode_var, values=("Time variation", "Intensity", moving_spots.MODE_NAME),
                 state="readonly", width=27).pack(side=tk.LEFT, padx=(6, 12))
        ttk.Label(conditions, text="Exposure/gain and recording conditions are shared across tabs.").pack(side=tk.LEFT, padx=12)
        ttk.Label(parent, textvariable=self._fetch_save_dir_var, padding=(8, 0, 8, 4), justify=tk.LEFT, wraplength=1100).pack(
            side=tk.TOP, anchor="w", fill=tk.X
        )

        main = ttk.Frame(parent, padding=8)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        content = ttk.Frame(main)
        content.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(content)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Middle panel: scrollable so the plots fit on smaller screens.
        right_outer = ttk.Frame(content)
        right_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        right_canvas = tk.Canvas(right_outer, highlightthickness=0)
        right_canvas.configure(width=360)
        right_scroll = ttk.Scrollbar(right_outer, orient=tk.VERTICAL, command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        right_canvas.pack(side=tk.LEFT, fill=tk.Y, expand=False)
        right = ttk.Frame(right_canvas)
        right_window_id = right_canvas.create_window((0, 0), window=right, anchor="nw")

        def _right_on_configure(_evt=None):
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))
            # Keep the embedded frame width matched to the canvas width.
            right_canvas.itemconfigure(right_window_id, width=right_canvas.winfo_width())

        right.bind("<Configure>", _right_on_configure)
        right_canvas.bind("<Configure>", _right_on_configure)

        # Left: main S_map overview (S_smoothed, scaled by 1/2) + overlay circles.
        smap_outer = ttk.Frame(left)
        smap_outer.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._smap_canvas = tk.Canvas(smap_outer, bg="black", highlightthickness=0)
        smap_xscroll = ttk.Scrollbar(smap_outer, orient=tk.HORIZONTAL, command=self._smap_canvas.xview)
        smap_yscroll = ttk.Scrollbar(smap_outer, orient=tk.VERTICAL, command=self._smap_canvas.yview)
        self._smap_canvas.configure(xscrollcommand=smap_xscroll.set, yscrollcommand=smap_yscroll.set)
        self._smap_canvas.grid(row=0, column=0, sticky="nsew")
        smap_yscroll.grid(row=0, column=1, sticky="ns")
        smap_xscroll.grid(row=1, column=0, sticky="ew")
        smap_outer.rowconfigure(0, weight=1)
        smap_outer.columnconfigure(0, weight=1)
        self._smap_canvas.bind("<Button-1>", self._on_smap_click)

        # Right: controls + plots.
        controls = ttk.Frame(right, padding=(0, 0, 0, 10))
        controls.pack(side=tk.TOP, fill=tk.X)

        nav = ttk.Frame(controls)
        nav.pack(side=tk.TOP, fill=tk.X)
        self.spot_prev_btn = ttk.Button(nav, text="<", command=self._prev_spot, width=3)
        self.spot_prev_btn.pack(side=tk.LEFT)
        self.spot_next_btn = ttk.Button(nav, text=">", command=self._next_spot, width=3)
        self.spot_next_btn.pack(side=tk.LEFT, padx=(4, 0))
        self._spot_status_var = tk.StringVar(value="Spot 0 / 0")
        ttk.Label(nav, textvariable=self._spot_status_var).pack(side=tk.LEFT, padx=(8, 0))
        self._spot_play_btn = ttk.Button(nav, text="Replay spot crop", command=self._open_spot_playback)
        self._spot_play_btn.pack(side=tk.RIGHT)
        edits = ttk.Frame(controls)
        edits.pack(fill=tk.X, pady=4)
        self._add_spot_btn = ttk.Button(edits, text="Add spot: click map", command=self._arm_add_spot)
        self._add_spot_btn.pack(side=tk.LEFT)
        self._remove_spot_btn = ttk.Button(edits, text="Remove selected", command=self._remove_manual_spot)
        self._remove_spot_btn.pack(side=tk.LEFT, padx=4)

        brightness = ttk.LabelFrame(controls, text="Spot brightness — no display gain")
        brightness.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(brightness, textvariable=self._brightness_summary_var, wraplength=335, justify=tk.LEFT).pack(fill=tk.X)
        self._brightness_table = ttk.Treeview(brightness, columns=("range", "count"), show="headings", height=11)
        self._brightness_table.heading("range", text="Peak pixel (0–255)")
        self._brightness_table.heading("count", text="Spots")
        self._brightness_table.column("range", width=200, stretch=True)
        self._brightness_table.column("count", width=90, stretch=False, anchor="e")
        self._brightness_table.pack(fill=tk.X)
        params = ttk.Frame(controls)
        params.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        ttk.Label(params, text="DoG threshold (k × SD)").grid(row=0, column=0, sticky="w")
        self._dog_k_var = tk.StringVar(value=f"{self._dog_k_std:.2f}")
        self._dog_k_entry = ttk.Entry(params, textvariable=self._dog_k_var, width=10)
        self._dog_k_entry.grid(row=0, column=1, sticky="w", padx=(6, 0))

        ttk.Label(params, text="Spot window (sensor px)").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self._spot_win_var = tk.StringVar(value=str(self._spot_window_size))
        ttk.Entry(params, textvariable=self._spot_win_var, width=10).grid(row=1, column=1, sticky="w", padx=(6, 0), pady=(6, 0))

        ttk.Label(params, text="Min XY ring score (0 = off)").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self._ring_score_min_var = tk.StringVar(value=f"{self._ring_score_min:.2f}")
        self._ring_score_entry = ttk.Entry(params, textvariable=self._ring_score_min_var, width=10)
        self._ring_score_entry.grid(row=2, column=1, sticky="w", padx=(6, 0), pady=(6, 0))
        self._motion_range_checkbox = ttk.Checkbutton(
            params,
            text=f"Filter max(range(X), range(Y)) > {self.ABS_RANGE_MIN:.2f}",
            variable=self._abs_range_filter_enabled_var,
            command=self._on_abs_range_filter_toggle,
        )
        self._motion_range_checkbox.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self._auto_inspect_chk = ttk.Checkbutton(
            params,
            text=f"Auto inspect top {self.AUTO_INSPECT_TOP_N} spots after analysis",
            variable=self._auto_inspect_enabled_var,
            command=self._on_auto_inspect_toggle,
        )
        self._auto_inspect_chk.grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self._auto_inspect_chk.state(["disabled"])
        ttk.Label(params, text="Ring / range filters: Time variation only.\n"
                  "Odd window 19 uses 18 × 18 sensor pixels for X/Y.",
                  justify=tk.LEFT).grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self._spot_update_btn = ttk.Button(controls, text="Update analysis", command=self._apply_spot_params)
        self._spot_update_btn.pack(side=tk.TOP, anchor="w", pady=(8, 0))

        moving = ttk.LabelFrame(controls, text="Moving sample — experimental")
        self._moving_controls = moving
        moving.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(moving, text="Per-frame DoG k × SD").grid(row=0, column=0, sticky="w")
        ttk.Entry(moving, textvariable=self._moving_k_var, width=7).grid(row=0, column=1, padx=6, pady=4)
        ttk.Label(moving, text="Minimum detected frames").grid(row=1, column=0, sticky="w")
        self._moving_min_entry = ttk.Entry(moving, textvariable=self._moving_min_frames_var, width=7)
        self._moving_min_entry.grid(row=1, column=1, padx=6)
        ttk.Label(moving, text="Match tolerance (sensor px)").grid(row=2, column=0, sticky="w")
        self._moving_tolerance_entry = ttk.Entry(moving, textvariable=self._moving_tolerance_var, width=7)
        self._moving_tolerance_entry.grid(row=2, column=1, padx=6)
        self._moving_positive_check = ttk.Checkbutton(moving,
            text="Require positive contrast in every missed frame", variable=self._moving_positive_var)
        self._moving_positive_check.grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(moving, textvariable=self._moving_status_var, wraplength=330, justify=tk.LEFT).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Button(moving, text="Inspect stage / accepted and rejected tracks…",
                   command=self._open_moving_inspector).grid(row=5, column=0, columnspan=2, sticky="w", pady=4)
        self._detection_mode_var.trace_add("write", self._sync_moving_controls)
        self._sync_moving_controls()

        orientation = ttk.LabelFrame(controls, text="Orientation (Intensity / Moving sample)")
        orientation.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        frame_mode = ttk.Frame(orientation)
        frame_mode.grid(row=0, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Radiobutton(frame_mode, text="Each frame (1)", variable=self._intensity_window_var,
                        value="1").pack(side=tk.LEFT)
        ttk.Radiobutton(frame_mode, text="All frames", variable=self._intensity_window_var,
                        value="All").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(orientation, text="Averaging step").grid(row=1, column=0, sticky="w")
        self._intensity_average_combo = ttk.Combobox(
            orientation, textvariable=self._intensity_average_var, values=intensity_spots.AVERAGING_METHODS,
            state="readonly", width=18)
        self._intensity_average_combo.grid(row=1, column=1, sticky="w", padx=6)
        self._intensity_window_var.trace_add("write", self._sync_intensity_average_control)
        self._sync_intensity_average_control()
        ttk.Label(orientation, text="Sample medium").grid(row=2, column=0, sticky="w")
        self._theta_model_combo = ttk.Combobox(
            orientation, textvariable=self._intensity_medium_var,
            values=tuple(self.THETA_RECON_MODELS), state="readonly", width=18,
        )
        self._theta_model_combo.grid(row=2, column=1, sticky="w", padx=6)
        self._theta_model_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_spot_view())
        ttk.Button(orientation, text="Show orientation distributions…", command=self._open_intensity_distribution).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Label(orientation, text="Opens population plots for all detected spots.\n"
                  "Side plots stay frame by frame.\n"
                  "Uses saved pixels; no extra BG subtraction.", justify=tk.LEFT).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(0, 6))

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        ttk.Label(right, text="Detection-map window").pack(side=tk.TOP, anchor="w")
        self._spot_img_label = ttk.Label(right)
        self._spot_img_label.pack(side=tk.TOP, anchor="w", pady=(2, 10))

        ttk.Label(right, text="X/Y scatter").pack(side=tk.TOP, anchor="w")
        self._spot_variation_var = tk.StringVar(value="No spot selected.")
        ttk.Label(right, textvariable=self._spot_variation_var, justify=tk.LEFT,
                  wraplength=320).pack(side=tk.TOP, anchor="w", pady=(2, 4))
        self._xy_img_label = ttk.Label(right)
        self._xy_img_label.pack(side=tk.TOP, anchor="w", pady=(2, 10))

        ttk.Label(right, text="Phi(t)").pack(side=tk.TOP, anchor="w")
        self._phi_img_label = ttk.Label(right)
        self._phi_img_label.pack(side=tk.TOP, anchor="w", pady=(2, 10))

        ttk.Label(right, text="Theta(t)").pack(side=tk.TOP, anchor="w")
        self._theta_img_label = ttk.Label(right)
        self._theta_img_label.pack(side=tk.TOP, anchor="w", pady=(2, 10))
        self._theta_img_ref = None

        ttk.Label(right, text="Phi FFT").pack(side=tk.TOP, anchor="w")
        self._fft_img_label = ttk.Label(right)
        self._fft_img_label.pack(side=tk.TOP, anchor="w", pady=(2, 0))

        self.bottom_var = tk.StringVar(value="")
        ttk.Label(main, textvariable=self.bottom_var).pack(side=tk.BOTTOM, anchor="w")


    def _build_spotrec_ui(self, parent: tk.Widget) -> None:
        top = ttk.Frame(parent, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, textvariable=self._spotrec_spot_var).pack(side=tk.LEFT)
        self._spotrec_start_btn = ttk.Button(top, text="Start recording", command=self._start_spotrec)
        self._spotrec_start_btn.pack(side=tk.LEFT, padx=(10, 0))
        self._spotrec_stop_btn = ttk.Button(top, text="Stop recording", command=self._stop_spotrec)
        self._spotrec_stop_btn.state(["disabled"])
        self._spotrec_stop_btn.pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(top, text="FPS request").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._spotrec_fps_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Exp (ms)").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._spotrec_exp_ms_var, width=7).pack(side=tk.LEFT)
        ttk.Label(top, text="Analogue gain").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._spotrec_gain_analog_var, width=7).pack(side=tk.LEFT)
        ttk.Checkbutton(
            top,
            text="Save with background subtraction",
            variable=self._spotrec_background_subtract_var,
        ).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(top, text="ROI size (sensor px)").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(top, textvariable=self._spotrec_size_var, width=5).pack(side=tk.LEFT)

        self._spotrec_discard_btn = ttk.Button(top, text="Clear plots (keep file)", command=self._spotrec_discard)
        self._spotrec_discard_btn.state(["disabled"])
        self._spotrec_discard_btn.pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(top, textvariable=self._spotrec_status_var).pack(side=tk.RIGHT)
        ttk.Label(top, textvariable=self._spotrec_progress_var).pack(side=tk.RIGHT, padx=(0, 12))
        readback = ttk.Frame(parent, padding=(8, 0, 8, 4))
        readback.pack(fill=tk.X)
        ttk.Label(readback, textvariable=self._spotrec_timing_var).pack(side=tk.LEFT)
        ttk.Label(readback, textvariable=self._spotrec_roi_info_var).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Label(parent, textvariable=self._background_profile_info_var, padding=(8, 0, 8, 4)).pack(fill=tk.X)
        ttk.Label(parent, textvariable=self._spotrec_save_dir_var, padding=(8, 0, 8, 4), justify=tk.LEFT, wraplength=1100).pack(
            side=tk.TOP, anchor="w", fill=tk.X
        )

        # All nine plots remain reachable on smaller screens.
        scroller = ttk.Frame(parent)
        scroller.pack(fill=tk.BOTH, expand=True)
        scroller.rowconfigure(0, weight=1)
        scroller.columnconfigure(0, weight=1)
        canvas = tk.Canvas(scroller, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(scroller, orient=tk.VERTICAL, command=canvas.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(scroller, orient=tk.HORIZONTAL, command=canvas.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        body = ttk.Frame(canvas)
        item = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=max(event.width, body.winfo_reqwidth())))
        self._spotrec_plots_canvas = canvas
        self.root.bind_all("<MouseWheel>", self._on_spotrec_plots_wheel, add="+")

        preview = ttk.Frame(body, padding=(8, 0, 8, 8))
        preview.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(preview, textvariable=self._spotrec_preview_caption_var, justify=tk.LEFT).pack(side=tk.LEFT)
        self._spotrec_preview_label = tk.Label(preview, bg="black")
        self._spotrec_preview_label.pack(side=tk.LEFT, padx=(10, 0))
        self._spotrec_preview_label.bind("<Button-1>", self._on_spotrec_preview_click)
        options = ttk.Frame(preview, padding=(16, 0))
        options.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Label(options, text="Recording plots · individual frames", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        model_row = ttk.Frame(options)
        model_row.pack(anchor="w", pady=6)
        ttk.Label(model_row, text="θ medium").pack(side=tk.LEFT)
        medium = ttk.Combobox(model_row, textvariable=self._intensity_medium_var,
                             values=("water", "glycerol50"), state="readonly", width=12)
        medium.pack(side=tk.LEFT, padx=6)
        medium.bind("<<ComboboxSelected>>", lambda _event: self._spotrec_refresh_plots())
        ttk.Label(model_row, text="Spectrum signal").pack(side=tk.LEFT, padx=(10, 0))
        spectrum = ttk.Combobox(model_row, textvariable=self._spotrec_spectrum_source_var,
                               values=("φ", "r", "Intensity", "X", "Y"), state="readonly", width=10)
        spectrum.pack(side=tk.LEFT, padx=6)
        spectrum.bind("<<ComboboxSelected>>", lambda _event: self._spotrec_refresh_plots())
        ttk.Label(options, textvariable=self._spotrec_plot_info_var, wraplength=650, justify=tk.LEFT).pack(anchor="w", pady=6)
        ttk.Label(options, text="φ is azimuth; θ is tilt from the surface normal.\n"
                  "Time traces use individual frames, without averaging.\n"
                  "See the guide for spectrum and motion diagnostics.",
                  wraplength=650, justify=tk.LEFT).pack(anchor="w", pady=6)

        plots = ttk.Frame(body, padding=8)
        plots.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        plots.columnconfigure(0, weight=1)
        plots.columnconfigure(1, weight=1)
        plots.columnconfigure(2, weight=1)
        plots.rowconfigure(0, weight=1)
        plots.rowconfigure(1, weight=1)

        for index, key in enumerate(recording_diagnostics.PLOT_KEYS):
            label = ttk.Label(plots)
            label.grid(row=index//3, column=index%3, sticky="nw", padx=4, pady=4)
            self._spotrec_plot_labels[key] = label

    def _on_spotrec_plots_wheel(self, event):
        widget = event.widget
        if widget.winfo_class() in ("TCombobox", "Spinbox", "TSpinbox", "Scale", "TScale"):
            return
        while widget is not None:
            if widget is self._spotrec_plots_canvas:
                if event.delta:
                    self._spotrec_plots_canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
                    return "break"
                return
            widget = widget.master

    def _on_tab_changed(self, _event=None) -> None:
        # Keep live feed active for live + spot examine tabs.
        if not hasattr(self, "_notebook"):
            return
        try:
            current = self._notebook.select()
        except Exception:
            return
        if current != str(getattr(self, "_live_tab", "")):
            self._stop_live_intensity_analysis()
        if (current != str(getattr(self, "_live_tab", ""))) and (current != str(getattr(self, "_spotrec_tab", ""))):
            self._stop_live_feed()
        if current != str(getattr(self, "_spotrec_tab", "")):
            self._stop_spotrec()
            self._stop_spotrec_preview_loop()
        else:
            self._sync_live_zoom_center_to_selected_spot(reset_xy=True)
            if (
                (not self._spotrec_running)
                and (self._spotrec_proc is None)
                and (not self._live_running)
                and (not self._live_intensity_running)
            ):
                self._start_live_feed()
            self._start_spotrec_preview_loop()
            if len(self._spotrec_xy_series) and not self._spotrec_running and self._spotrec_proc is None:
                self._spotrec_refresh_plots()
        if current == str(getattr(self, "_live_tab", "")):
            self._sync_live_zoom_center_to_selected_spot(reset_xy=True)

    def _set_selected_center_override(
        self, center: Optional[tuple[float, float]], source: str = "analysis"
    ) -> None:
        if center is None:
            self._selected_center_override = None
            self._selected_center_source = "analysis"
            return
        cx, cy = center
        self._selected_center_override = (float(cx), float(cy))
        self._selected_center_source = str(source)


    def _recordings_day_dir(self) -> Path:
        out = self._session_dir()
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _session_dir(self) -> Path:
        out = (Path(self._session_root_override) if self._session_root_override is not None
               else Path.cwd() / self._experiment_kind / "polarcam" / self._session_id)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _acquisition_busy(self) -> bool:
        return bool(self._fetch_busy or self._spotrec_running or self._spotrec_proc is not None
                    or self._live_capture_running
                    or self._live_intensity_running)

    def _change_experiment(self, _event=None) -> None:
        if self._acquisition_busy():
            self._experiment_var.set(self._experiment_kind)
            messagebox.showinfo("Session", "Stop recording/analysis before changing experiment.")
            return
        self._experiment_kind = self._experiment_var.get()
        self._session_root_override = None
        self._sync_capture_conditions()
        self._refresh_save_dir_labels()

    def _choose_session_dir(self) -> None:
        if self._acquisition_busy():
            messagebox.showinfo("Session", "Stop recording/analysis before changing the session folder.")
            return
        path = filedialog.askdirectory(title="Choose recording folder (frames / backgrounds / spots)",
                                       initialdir=str(self._session_dir()))
        if path:
            self._session_root_override = Path(path)
            self._sync_capture_conditions()
            self._refresh_save_dir_labels()


    def _fetch_save_dir(self) -> Path:
        out = self._session_dir() / "frames"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _spotrec_save_dir(self) -> Path:
        out = self._session_dir() / "spots"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _refresh_save_dir_labels(self) -> None:
        self._session_dir_var.set(f"Recording folder: {self._session_dir()}")
        try:
            self._fetch_save_dir_var.set(f"Save: {self._fetch_save_dir()}")
        except Exception:
            self._fetch_save_dir_var.set("Save: -")
        try:
            self._spotrec_save_dir_var.set(f"Save: {self._spotrec_save_dir()}")
        except Exception:
            self._spotrec_save_dir_var.set("Save: -")

    def _choose_fetch_save_dir(self) -> None:
        self._choose_session_dir()


    def _choose_spotrec_save_dir(self) -> None:
        self._choose_session_dir()

    def _recordings_subdir(self, kind: str) -> Path:
        out = self._recordings_day_dir() / str(kind)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _fof1_dir(self) -> Path:
        out = self._recordings_subdir(self.RECORDINGS_FOF1_DIRNAME)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _infill_training_stacks_dir(self) -> Path:
        return self._fetch_save_dir()


    def _write_json_atomic(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        text = json.dumps(payload, indent=2, ensure_ascii=True)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def _sync_capture_conditions(self) -> None:
        state = self._interference_state_var.get()
        self._sound_on_var.set(state == "On")  # compatibility for existing diagnostic code
        self._capture_conditions_cache = {
            "recording_role": self._capture_role_var.get(),
            "interference_drive": state,
            "condition_note": self._capture_condition_note_var.get().strip(),
            "filename_label": filename_label(self._filename_label_var.get()),
            "experiment": self._experiment_kind,
            "session_id": self._session_id,
            "source": "manual_operator_declaration_not_hardware_readback",
            "detector": self._detection_mode_var.get(),
        }

    def _sound_metadata(self) -> dict:
        conditions = self._capture_conditions()
        state = conditions.get("interference_drive", "Unknown")
        return {
            "sound_on": True if state == "On" else False if state == "Off" else None,
            "source": "shared_manual_drive_declaration_not_hardware_readback",
            "conditions_at_start": conditions,
        }

    def _capture_conditions(self) -> dict:
        return dict(self._capture_conditions_cache)

    def _background_metadata(
        self,
        requested: bool,
        actual: Optional[bool] = None,
        profile_path: Optional[Path | str] = None,
        profile_info: Optional[dict] = None,
    ) -> dict:
        # Use the recorder's start-of-capture metadata, never the current active
        # file: the operator may have selected another profile in the meantime.
        p = Path(profile_path) if profile_path else None
        info = profile_info or {}
        return {
            "background_subtract_requested": bool(requested),
            "background_subtracted": bool(actual),
            "background_profile_path": (str(p) if p is not None else None),
            "background_profile_file": (p.name if p is not None else None),
            "background_profile_source_path": info.get("background_profile_source_path"),
            "background_profile_sha256": info.get("background_profile_sha256"),
        }

    def _recording_sidecar_path(self, npy_path: Path) -> Path:
        return Path(npy_path).with_suffix(".json")

    def _write_recording_sidecar(
        self,
        npy_path: Path,
        *,
        recording_type: str,
        requested: Optional[dict] = None,
        actual: Optional[dict] = None,
        roi: Optional[dict] = None,
        rod_location: Optional[dict] = None,
        background: Optional[dict] = None,
        sound: Optional[dict] = None,
        extra: Optional[dict] = None,
    ) -> Path:
        p = Path(npy_path)
        sound = dict(sound or self._sound_metadata())
        payload = {
            "schema_version": 2,
            "conditions": dict(sound.get("conditions_at_start", {})),
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "recording_type": str(recording_type),
            "npy_file": p.name,
            "npy_path": str(p),
            "sound": sound,
            "requested": dict(requested or {}),
            "actual": dict(actual or {}),
            "background": dict(background or self._background_metadata(False, actual=False, profile_path=None)),
            "roi": dict(roi or {}),
            "rod_location": dict(rod_location or {}),
        }
        if extra:
            payload.update(dict(extra))
        out = self._recording_sidecar_path(p)
        self._write_json_atomic(out, payload)
        return out

    def _strip_phase_marker_frame(
        self,
        arr: np.ndarray,
        roi_meta: Optional[dict] = None,
    ) -> np.ndarray:
        return strip_phase_marker(np.asarray(arr), roi_meta=roi_meta)

    def _active_theta_medium_key(self) -> str:
        variable = getattr(self, "_intensity_medium_var", None)
        key = variable.get() if variable is not None else "water"
        return key if key in self.THETA_RECON_MODELS else "water"

    def _theta_recon_lut(self, medium_key: str) -> dict:
        # Retain the caller API; reconstruction now uses ABC directly, no LUT.
        key = str(medium_key).strip().lower()
        cached = self._theta_recon_lut_cache.get(key)
        if cached is not None:
            return cached
        model = dict(self.THETA_RECON_MODELS.get(key, self.THETA_RECON_MODELS["water"]))
        self._theta_recon_lut_cache[key] = model
        return model

    def _theta_from_cutout_model(self, r_value: float, medium_key: str) -> Optional[float]:
        try:
            r = float(r_value)
            if not np.isfinite(r) or r < 0.0:
                return None
            lut = self._theta_recon_lut(medium_key)
            th = float(theta_from_radius(r, lut["A"], lut["B"], lut["C"]))
            return th if np.isfinite(th) else None
        except Exception:
            return None

    def _theta_models_from_r(self, r_value: float) -> dict:
        th_water = self._theta_from_cutout_model(r_value, "water")
        th_gly = self._theta_from_cutout_model(r_value, "glycerol50")
        active_key = self._active_theta_medium_key()
        active_label = str(self.THETA_RECON_MODELS.get(active_key, {}).get("label", active_key))
        active_th = th_gly if active_key == "glycerol50" else th_water
        other_key = "water" if active_key == "glycerol50" else "glycerol50"
        other_label = str(self.THETA_RECON_MODELS.get(other_key, {}).get("label", other_key))
        other_th = th_water if active_key == "glycerol50" else th_gly
        return {
            "theta_water_rad": th_water,
            "theta_water_deg": (float(np.degrees(th_water)) if th_water is not None else None),
            "theta_glycerol50_rad": th_gly,
            "theta_glycerol50_deg": (float(np.degrees(th_gly)) if th_gly is not None else None),
            "theta_active_key": active_key,
            "theta_active_label": active_label,
            "theta_active_rad": active_th,
            "theta_active_deg": (float(np.degrees(active_th)) if active_th is not None else None),
            "theta_other_key": other_key,
            "theta_other_label": other_label,
            "theta_other_rad": other_th,
            "theta_other_deg": (float(np.degrees(other_th)) if other_th is not None else None),
            "theta_optical_models": {key: dict(value) for key, value in self.THETA_RECON_MODELS.items()},
            "theta_invalid_policy": "Nonfinite/negative or above model r_max => no angle",
        }

    def _theta_deg_text(self, theta_deg: Optional[float]) -> str:
        try:
            if theta_deg is None:
                return "invalid"
            t = float(theta_deg)
            if not np.isfinite(t):
                return "invalid"
            return f"{t:.1f}"
        except Exception:
            return "invalid"

    def _refresh_live_theta_label(self) -> None:
        return

    def _render_live_hist_image(self, crop_arr: np.ndarray) -> Optional[ImageTk.PhotoImage]:
        try:
            arr = np.asarray(crop_arr)
            if arr.ndim != 2 or arr.size <= 0:
                return None
            vals = arr.astype(np.float64, copy=False).ravel()
            vmax = 255
            bins = 64
            hist, _ = np.histogram(vals, bins=bins, range=(0, vmax + 1))
            w = int(self._live_zoom_output_px)
            h = 90
            img = Image.new("RGB", (w, h), "white")
            draw = ImageDraw.Draw(img)
            pad_l, pad_r, pad_t, pad_b = 8, 8, 6, 16
            x0 = pad_l
            y0 = pad_t
            x1 = max(x0 + 1, w - pad_r)
            y1 = max(y0 + 1, h - pad_b)
            draw.rectangle([x0, y0, x1, y1], outline=(160, 160, 160), width=1)
            hmax = int(np.max(hist)) if hist.size else 0
            if hmax > 0:
                bw = max(1.0, float(x1 - x0) / float(bins))
                for i, count in enumerate(hist):
                    bar_h = int(round((float(count) / float(hmax)) * max(1, y1 - y0 - 1)))
                    bx0 = int(round(x0 + i * bw))
                    bx1 = int(round(x0 + (i + 1) * bw))
                    bx1 = max(bx0 + 1, bx1)
                    by0 = y1 - bar_h
                    draw.rectangle([bx0, by0, bx1, y1], fill=(70, 120, 220), outline=None)
            draw.text((x0, y1 + 2), "0", fill=(0, 0, 0))
            draw.text((max(x0, x1 - 42), y1 + 2), str(vmax), fill=(0, 0, 0))
            return ImageTk.PhotoImage(img)
        except Exception:
            return None

    def _on_live_display_stretch_toggle(self) -> None:
        self._live_display_stretch_enabled = bool(self._live_display_stretch_var.get())
        self._update_live_display_stretch_widgets()

    def _update_live_display_stretch_widgets(self) -> None:
        state = tk.NORMAL if bool(getattr(self, "_live_display_stretch_enabled", False)) else tk.DISABLED
        try:
            if self._live_display_stretch_lo_scale is not None:
                self._live_display_stretch_lo_scale.configure(state=state)
            if self._live_display_stretch_hi_scale is not None:
                self._live_display_stretch_hi_scale.configure(state=state)
        except Exception:
            pass

    def _on_live_display_stretch_change(self, _value: object = None) -> None:
        try:
            lo = int(self._live_display_stretch_lo_var.get())
            hi = int(self._live_display_stretch_hi_var.get())
        except Exception:
            return
        lo = max(0, min(255, lo))
        hi = max(0, min(255, hi))
        if hi <= lo:
            hi = min(255, lo + 1)
            lo = max(0, hi - 1)
            self._live_display_stretch_lo_var.set(lo)
            self._live_display_stretch_hi_var.set(hi)

    def _apply_live_display_stretch(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame)
        if arr.ndim != 2 or arr.size <= 0:
            return np.array(arr, copy=True)
        if not bool(getattr(self, "_live_display_stretch_enabled", False)):
            return np.array(arr, copy=True)
        try:
            lo = int(self._live_display_stretch_lo_var.get())
            hi = int(self._live_display_stretch_hi_var.get())
        except Exception:
            return np.array(arr, copy=True)
        lo = max(0, min(255, lo))
        hi = max(lo + 1, min(255, hi))
        work = arr.astype(np.float32, copy=False)
        work = (work - float(lo)) * (255.0 / float(hi - lo))
        work = np.clip(work, 0.0, 255.0)
        return work.astype(np.uint8, copy=False)


    def _xy_phi_stats_from_channel_windows(
        self,
        a0: np.ndarray,
        a45: np.ndarray,
        a135: np.ndarray,
        a90: np.ndarray,
    ) -> tuple[float, float, float, float]:
        eps = 1e-6
        if (
            a0.size <= 0
            or a45.size <= 0
            or a135.size <= 0
            or a90.size <= 0
        ):
            return (0.0, 0.0, 0.0, 0.0)
        h = min(int(a0.shape[0]), int(a45.shape[0]), int(a135.shape[0]), int(a90.shape[0]))
        w = min(int(a0.shape[1]), int(a45.shape[1]), int(a135.shape[1]), int(a90.shape[1]))
        if h <= 0 or w <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        a0 = np.asarray(a0[:h, :w], dtype=np.float32)
        a45 = np.asarray(a45[:h, :w], dtype=np.float32)
        a135 = np.asarray(a135[:h, :w], dtype=np.float32)
        a90 = np.asarray(a90[:h, :w], dtype=np.float32)
        finite = np.isfinite(a0) & np.isfinite(a45) & np.isfinite(a135) & np.isfinite(a90)
        pass_fraction = float(np.mean(finite)) if finite.size else 0.0
        if not np.any(finite):
            return (0.0, 0.0, 0.0, pass_fraction)

        m0 = float(np.mean(a0[finite]))
        m90 = float(np.mean(a90[finite]))
        m45 = float(np.mean(a45[finite]))
        m135 = float(np.mean(a135[finite]))
        x = (m0 - m90) / (m0 + m90 + eps)
        y = (m45 - m135) / (m45 + m135 + eps)
        phi = float(0.5 * np.arctan2(y, x))
        return (float(x), float(y), phi, pass_fraction)

    def _xy_phi_from_channel_windows(
        self,
        a0: np.ndarray,
        a45: np.ndarray,
        a135: np.ndarray,
        a90: np.ndarray,
    ) -> tuple[float, float, float]:
        x, y, phi, _ = self._xy_phi_stats_from_channel_windows(
            a0=a0, a45=a45, a135=a135, a90=a90
        )
        return (x, y, phi)

    def _xy_phi_stats_from_raw_window(
        self,
        raw_win: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
    ) -> tuple[float, float, float, float]:
        g = np.asarray(raw_win)
        if g.ndim != 2:
            return (0.0, 0.0, 0.0, 0.0)
        h, w = int(g.shape[0]), int(g.shape[1])
        if h < 2 or w < 2:
            return (0.0, 0.0, 0.0, 0.0)
        gf = np.asarray(g, dtype=np.float32)
        px = int(origin_x) % 2
        py = int(origin_y) % 2
        I90 = gf[py::2, px::2]
        I45 = gf[py::2, (1 - px) :: 2]
        I135 = gf[(1 - py) :: 2, px::2]
        I0 = gf[(1 - py) :: 2, (1 - px) :: 2]
        return self._xy_phi_stats_from_channel_windows(
            a0=I0,
            a45=I45,
            a135=I135,
            a90=I90,
        )

    def _xy_phi_from_frame(
        self,
        gray: np.ndarray,
        roi_meta: Optional[dict],
        win_raw: int,
        center: Optional[tuple[float, float]] = None,
    ) -> tuple[float, float, float]:
        # Shared reduction path for live preview and spot recording.
        x, y, phi, _ = self._xy_phi_stats_from_frame(
            gray=gray, roi_meta=roi_meta, win_raw=win_raw, center=center
        )
        return (x, y, phi)

    def _xy_phi_stats_from_frame(
        self,
        gray: np.ndarray,
        roi_meta: Optional[dict],
        win_raw: int,
        center: Optional[tuple[float, float]] = None,
    ) -> tuple[float, float, float, float]:
        if gray.ndim != 2:
            g = gray[..., 0]
        else:
            g = gray

        x0, y0, x1, y1 = self._frame_extraction_bounds(g.shape, roi_meta, win_raw, center)
        raw_win = np.asarray(g[y0:y1, x0:x1])
        return self._xy_phi_stats_from_raw_window(raw_win, origin_x=int(x0), origin_y=int(y0))

    @staticmethod
    def _frame_extraction_bounds(shape, roi_meta, win_raw, center=None):
        """The same sensor-pixel window for analysis and the recording preview."""
        gh, gw = int(shape[0]), int(shape[1])
        win_raw = max(2, int(win_raw))
        if (win_raw % 2) != 0:
            win_raw -= 1

        cx = (gw - 1) / 2.0
        cy = (gh - 1) / 2.0
        if center is not None:
            try:
                cx = float(center[0])
                cy = float(center[1])
            except Exception:
                pass
        elif roi_meta is not None:
            try:
                cx = float(roi_meta["cx"]) - float(roi_meta["x"])
                cy = float(roi_meta["cy"]) - float(roi_meta["y"])
            except Exception:
                pass

        x0 = int(round(cx)) - (win_raw // 2)
        y0 = int(round(cy)) - (win_raw // 2)
        x1 = x0 + win_raw
        y1 = y0 + win_raw
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(gw, x1)
        y1 = min(gh, y1)
        return x0, y0, x1, y1

    def _live_theta_text_for_center(self, gray: np.ndarray, center: tuple[float, float]) -> str:
        try:
            gray_arr = np.asarray(gray)
            max_px_text = ""
            try:
                src_h, src_w = gray_arr.shape[:2]
                out_sz = int(self._live_zoom_output_px)
                zoom = max(1.0, float(self._live_zoom_var.get()))
                win = max(8, int(round(float(out_sz) / float(zoom))))
                win = min(win, int(src_w), int(src_h))
                win = max(1, int(win))
                cx = float(center[0])
                cy = float(center[1])
                half = win // 2
                x0 = int(round(cx)) - half
                y0 = int(round(cy)) - half
                x0 = max(0, min(int(src_w) - win, x0))
                y0 = max(0, min(int(src_h) - win, y0))
                x1 = x0 + win
                y1 = y0 + win
                crop = gray_arr[y0:y1, x0:x1]
                if crop.size:
                    max_px_text = f"\nmax px={float(np.max(crop)):.0f}"
            except Exception:
                max_px_text = ""
            xv, yv, phi = self._xy_phi_from_frame(
                gray=gray_arr,
                roi_meta=None,
                win_raw=int(self.ROI_SIZE_DEFAULT),
                center=center,
            )
            r_val = float(np.hypot(xv, yv))
            th = self._theta_models_from_r(r_val)
            t_active = th.get("theta_active_deg")
            t_other = th.get("theta_other_deg")
            active_label = str(th.get("theta_active_label") or "active")
            other_label = str(th.get("theta_other_label") or "other")
            phi_deg = float(np.degrees(phi))
            return (
                f"Theta: {self._theta_deg_text(t_active)} deg ({active_label})"
                f" | {other_label} {self._theta_deg_text(t_other)} deg"
                f" | r={r_val:.3f} | phi={phi_deg:.1f} deg{max_px_text}"
            )
        except Exception:
            return "Theta: invalid | r=nan | phi=nan deg"


    def _roi_from_target_center(self, center: tuple[float, float], roi_raw: int) -> dict:
        # Shared camera-ROI placement rule for the live analyser and spot recording.
        cx, cy = center
        roi_raw = max(2, int(roi_raw))
        if (roi_raw % 2) != 0:
            roi_raw -= 1
        w_cam = int(roi_raw)
        h_cam = int(roi_raw)
        x = int(round(float(cx))) - (w_cam // 2)
        y = int(round(float(cy))) - (h_cam // 2)
        if (x % 2) != 0:
            x -= 1
        if (y % 2) != 0:
            y -= 1
        x = max(0, x)
        y = max(0, y)
        return {
            "x": int(x),
            "y": int(y),
            "w": int(w_cam),
            "h": int(h_cam),
            "roi_raw": int(roi_raw),
            "cx": float(cx),
            "cy": float(cy),
            "phase_x": int(x) % 2,
            "phase_y": int(y) % 2,
        }


    def _reset_live_tracking(self, keep_shift: bool = False) -> None:
        self._live_track_prev = None
        self._live_track_resp = 0.0
        self._live_track_counter = 0
        if not keep_shift:
            self._live_track_shift = (0.0, 0.0)

    def _prepare_tracking_frame(self, frame8: np.ndarray) -> np.ndarray:
        h, w = int(frame8.shape[0]), int(frame8.shape[1])
        if h <= 0 or w <= 0:
            return np.zeros((1, 1), dtype=np.uint8)
        img = np.asarray(frame8, dtype=np.uint8)
        # Remove smooth illumination profile so static shading does not dominate matching.
        try:
            bg_sigma = float(getattr(self, "_live_track_bg_sigma", 8.0))
            if bg_sigma > 0.01:
                bg = cv2.GaussianBlur(img, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma, borderType=cv2.BORDER_REPLICATE)
                img = cv2.subtract(img, bg)
        except Exception:
            pass
        sigma = float(getattr(self, "_live_track_blur_sigma", 0.0))
        if sigma > 0.01:
            try:
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
            except Exception:
                pass
        # Keep only the brightest spikes (e.g., 97th percentile and above).
        try:
            bright_pct = float(getattr(self, "_live_track_bright_pct", 97.0))
            bright_pct = max(80.0, min(99.9, bright_pct))
            thr = float(np.percentile(img, bright_pct))
            mask = (img >= thr).astype(np.uint8) * 255
            # Ensure non-trivial support for matching.
            nnz = int(np.count_nonzero(mask))
            min_nnz = max(16, int(0.0002 * float(mask.size)))
            if nnz < min_nnz:
                thr2 = float(np.percentile(img, max(80.0, bright_pct - 2.0)))
                mask = (img >= thr2).astype(np.uint8) * 255
            return mask
        except Exception:
            return img

    def _update_live_tracking(self, frame8: np.ndarray) -> None:
        if frame8 is None or getattr(frame8, "ndim", 0) != 2:
            return
        selected_center = self._get_selected_spot_center(tracked=False)
        if selected_center is None:
            self._reset_live_tracking(keep_shift=False)
            return
        interval = max(1, int(self._live_track_interval))
        self._live_track_counter = (int(self._live_track_counter) + 1) % interval
        if self._live_track_counter != 0:
            return
        try:
            h, w = int(frame8.shape[0]), int(frame8.shape[1])
            roi = int(getattr(self, "_live_track_roi_size", 400))
            tpl = int(getattr(self, "_live_track_template_size", 100))
            roi = max(64, min(roi, h - 4, w - 4))
            if roi % 2 != 0:
                roi -= 1
            tpl = max(24, min(tpl, roi - 8))
            if tpl % 2 != 0:
                tpl += 1
            tpl = min(tpl, roi - 4)
            cx = w // 2
            cy = h // 2
            half_r = roi // 2
            rx0 = max(0, min(w - roi, cx - half_r))
            ry0 = max(0, min(h - roi, cy - half_r))
            cur_roi_raw = frame8[ry0 : ry0 + roi, rx0 : rx0 + roi]
            cur = self._prepare_tracking_frame(cur_roi_raw)
            prev = self._live_track_prev
            if prev is not None and prev.shape == cur.shape:
                half_t = tpl // 2
                tx0 = max(0, min(roi - tpl, (roi // 2) - half_t))
                ty0 = max(0, min(roi - tpl, (roi // 2) - half_t))
                prev_tpl = prev[ty0 : ty0 + tpl, tx0 : tx0 + tpl]
                if prev_tpl.size > 0 and cur.size >= prev_tpl.size:
                    # Overlap score for sparse bright spikes.
                    res = cv2.matchTemplate(cur, prev_tpl, cv2.TM_CCORR_NORMED)
                    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
                    center_r = 0.5 * float(roi)
                    match_cx = float(max_loc[0]) + (0.5 * float(tpl))
                    match_cy = float(max_loc[1]) + (0.5 * float(tpl))
                    dx = float(match_cx - center_r)
                    dy = float(match_cy - center_r)
                    if bool(getattr(self, "_live_track_axis_lock", True)):
                        # Stage moves only along one axis per frame: keep dominant axis.
                        if abs(dx) >= abs(dy):
                            dy = 0.0
                        else:
                            dx = 0.0
                    max_step = max(8.0, (0.5 * float(roi - tpl)) - 2.0)
                    min_step = max(0.0, float(getattr(self, "_live_track_min_axis_step", 0.25)))
                    if (
                        np.isfinite(dx)
                        and np.isfinite(dy)
                        and np.isfinite(max_val)
                        and float(max_val) >= float(getattr(self, "_live_track_score_min", 0.08))
                        and (abs(dx) >= min_step or abs(dy) >= min_step)
                        and abs(dx) <= max_step
                        and abs(dy) <= max_step
                    ):
                        sx, sy = self._live_track_shift
                        self._live_track_shift = (float(sx) + dx, float(sy) + dy)
                        self._live_track_resp = float(max_val)
            self._live_track_prev = cur
        except Exception:
            return

    def _get_selected_spot_center(self, tracked: bool = True) -> Optional[tuple[float, float]]:
        if self._moving_result is not None and self._selected_center_override is None:
            # Historical moving-field positions are not current camera targets.
            return None
        if self._selected_center_override is not None:
            cx, cy = self._selected_center_override
        else:
            if not self._spot_centers:
                return None
            idx = max(0, min(int(self._spot_idx), len(self._spot_centers) - 1))
            cx, cy = self._spot_centers[idx]
        cx = float(cx)
        cy = float(cy)
        if tracked:
            dx, dy = self._live_track_shift
            cx += float(dx)
            cy += float(dy)
        shape = None
        if self._live_last_frame is not None and getattr(self._live_last_frame, "ndim", 0) == 2:
            shape = self._live_last_frame.shape
        elif self._source_shape is not None:
            shape = self._source_shape
        if shape is not None:
            h, w = int(shape[0]), int(shape[1])
            if w > 0 and h > 0:
                cx = max(0.0, min(float(w - 1), cx))
                cy = max(0.0, min(float(h - 1), cy))
        return (cx, cy)

    def _live_on_error(self, message: object) -> None:
        self._live_camera_error = str(message)

    def _live_report_failure(self, message: object) -> None:
        status = f"Live feed unavailable: {message}"
        self._stop_live_feed()
        self._live_status_var.set(status)
        # Keep the original camera error visible when troubleshooting from a terminal.
        print(status, file=sys.stderr)

    def _live_on_frame(self, arr_obj: object) -> None:
        if not self._live_running:
            return
        try:
            frame16 = np.asarray(arr_obj, dtype=np.uint16, copy=False)
        except Exception:
            return
        try:
            self._live_queue.put_nowait(frame16)
        except queue.Full:
            try:
                self._live_queue.get_nowait()
            except queue.Empty:
                return
            try:
                self._live_queue.put_nowait(frame16)
            except queue.Full:
                pass

    def _apply_live_settings(self) -> None:
        if self._live_intensity_running:
            self._apply_magnifier_roi()
            return
        if not self._live_controller:
            return
        exp_ms = self._parse_float(self._live_exp_ms_var.get())
        gain = self._parse_float(self._live_gain_var.get())
        if exp_ms is not None and exp_ms > 0.0:
            self._live_controller.set_timing(10.0, float(exp_ms))
        if gain is not None:
            self._live_controller.set_gains(float(gain), None)

    def _set_live_capture_busy(self, busy: bool) -> None:
        if self._live_capture_btn is not None:
            self._live_capture_btn.configure(state=(tk.DISABLED if busy else tk.NORMAL))
        if self._live_background_capture_btn is not None:
            self._live_background_capture_btn.configure(state=(tk.DISABLED if busy else tk.NORMAL))
        for button in (self._live_start_btn, self._live_intensity_start_btn, self._live_background_select_btn):
            if button is not None:
                button.configure(state=(tk.DISABLED if busy else tk.NORMAL))

    def _live_capture_parse_config(self) -> Optional[dict]:
        exp_ms = self._parse_float(self._live_capture_exp_ms_var.get())
        fps_req = self._parse_float(self._live_capture_fps_var.get())
        gain_analog = self._parse_float(self._live_capture_gain_analog_var.get())
        gain_digital = self._parse_float(self._live_capture_gain_digital_var.get())
        frames_f = self._parse_float(self._live_capture_frames_var.get())
        roi_f = self._parse_float(self._live_capture_roi_var.get())

        if exp_ms is None or exp_ms <= 0.0:
            messagebox.showerror("ROI analyser", "ROI analyser exposure must be > 0 ms.")
            return None
        if fps_req is None or fps_req <= 0.0:
            messagebox.showerror("ROI analyser", "ROI analyser FPS request must be > 0.")
            return None
        if gain_analog is None or gain_analog < 0.0:
            messagebox.showerror("ROI analyser", "ROI analyser analog gain must be >= 0.")
            return None
        if gain_digital is None or gain_digital < 0.0:
            messagebox.showerror("ROI analyser", "ROI analyser digital gain must be >= 0.")
            return None
        if frames_f is None or frames_f < 1.0:
            messagebox.showerror("ROI analyser", "ROI analyser frames must be >= 1.")
            return None
        if roi_f is None or roi_f < 1.0:
            messagebox.showerror("ROI analyser", "ROI analyser ROI must be >= 1.")
            return None

        n_frames = max(1, int(round(float(frames_f))))
        roi_raw = max(2, int(round(float(roi_f))))
        if (roi_raw % 2) != 0:
            roi_raw -= 1
        duration_s = float(n_frames) / float(fps_req)
        return {
            "exp_ms": float(exp_ms),
            "fps_req": float(fps_req),
            "gain_analog": float(gain_analog),
            "gain_digital": float(gain_digital),
            "n_frames": int(n_frames),
            "roi_raw": int(roi_raw),
            "duration_s": float(duration_s),
        }

    def _live_reset_xy_preview(self) -> None:
        self._live_xy_series = []
        self._live_xy_center_last = None
        self._live_xy_update_counter = 0
        self._live_xy_frozen_active = False
        self._live_xy_frozen_center = None
        if self._live_xy_label is not None:
            try:
                img = self._make_xy_scatter_image([])
                self._live_xy_ref = ImageTk.PhotoImage(img)
                self._live_xy_label.configure(image=self._live_xy_ref)
            except Exception:
                pass

    def _live_show_xy_series(self, series: list[tuple[float, float]]) -> None:
        if self._live_xy_label is None:
            return
        try:
            xy_img = self._make_xy_scatter_image(series)
            self._live_xy_ref = ImageTk.PhotoImage(xy_img)
            self._live_xy_label.configure(image=self._live_xy_ref)
        except Exception:
            pass

    def _live_set_captured_xy_freeze(
        self,
        xy_series: list[tuple[float, float]],
        center: tuple[float, float],
    ) -> None:
        self._live_xy_frozen_active = True
        self._live_xy_frozen_center = (float(center[0]), float(center[1]))
        self._live_xy_series = [(float(a), float(b)) for (a, b) in xy_series]
        self._live_xy_center_last = self._live_xy_frozen_center
        self._live_show_xy_series(self._live_xy_series)

    def _live_clear_captured_xy_freeze(self) -> None:
        self._live_xy_frozen_active = False
        self._live_xy_frozen_center = None
        self._live_xy_series = []
        self._live_xy_center_last = None
        self._live_xy_update_counter = 0

    def _live_update_xy_preview(self, frame: np.ndarray, center: tuple[float, float]) -> None:
        if self._live_xy_frozen_active:
            fr = self._live_xy_frozen_center
            if fr is not None:
                if abs(float(center[0]) - float(fr[0])) <= 2.0 and abs(float(center[1]) - float(fr[1])) <= 2.0:
                    return
            self._live_clear_captured_xy_freeze()

        self._live_xy_update_counter = int(self._live_xy_update_counter) + 1
        if int(self._live_xy_update_counter) < int(max(1, self._live_xy_update_every)):
            return
        self._live_xy_update_counter = 0

        cx, cy = float(center[0]), float(center[1])
        prev = self._live_xy_center_last
        if prev is not None:
            if abs(cx - float(prev[0])) > 2.0 or abs(cy - float(prev[1])) > 2.0:
                self._live_xy_series = []
        self._live_xy_center_last = (cx, cy)

        try:
            x0, y0, x1, y1 = self._live_roi_bounds(frame.shape, (cx, cy))
            channels = roi_channel_means(frame[y0:y1, x0:x1], x0 % 2, y0 % 2)
            i0, i90, i45, i135 = [float(np.mean(c, dtype=np.float64)) if c.size else np.nan for c in channels]
            xv = (i0 - i90) / (i0 + i90) if i0 + i90 > 0 else np.nan
            yv = (i45 - i135) / (i45 + i135) if i45 + i135 > 0 else np.nan
        except Exception:
            return
        if not np.isfinite([xv, yv]).all():
            return
        self._live_xy_mode_var.set("Live XY · selected ROI · preview frames")
        self._live_xy_series.append((float(xv), float(yv)))
        maxlen = max(20, int(self._live_xy_series_maxlen))
        if len(self._live_xy_series) > maxlen:
            self._live_xy_series = self._live_xy_series[-maxlen:]
        self._live_show_xy_series(self._live_xy_series)

    def _live_roi_bounds(self, shape, center) -> tuple[int, int, int, int]:
        size = self._normalised_roi_size(self._live_capture_roi_var.get())
        roi = self._roi_from_target_center(center, size)
        h, w = shape[:2]
        x = max(0, min(roi["x"], w - size))
        y = max(0, min(roi["y"], h - size))
        x -= x % 2
        y -= y % 2
        return x, y, min(x + size, w), min(y + size, h)

    def _live_intensity_current_center_and_roi(self) -> Optional[tuple[tuple[float, float], int]]:
        frame = self._live_last_frame
        if frame is None or getattr(frame, "ndim", 0) != 2:
            messagebox.showerror("Live intensity", "Start live feed and select a magnifier region first.")
            return None
        src_h, src_w = frame.shape
        if self._live_zoom_center is not None:
            cx = float(self._live_zoom_center[0])
            cy = float(self._live_zoom_center[1])
        else:
            cx = float(src_w) / 2.0
            cy = float(src_h) / 2.0
        cx = max(0.0, min(float(src_w - 1), cx))
        cy = max(0.0, min(float(src_h - 1), cy))
        roi_f = self._parse_float(self._live_capture_roi_var.get())
        roi_raw = max(2, int(round(float(roi_f if roi_f is not None else self.ROI_SIZE_DEFAULT))))
        if (roi_raw % 2) != 0:
            roi_raw -= 1
        return (float(cx), float(cy)), int(roi_raw)

    def _start_live_intensity_analysis(self) -> None:
        if self._live_capture_running or self._fetch_busy:
            messagebox.showinfo("ROI analyser", "Finish the current capture before starting the analyser.")
            return
        if self._live_intensity_running:
            return
        if self._spotrec_running or self._spotrec_proc is not None:
            messagebox.showerror("Live intensity", "Stop the spot recording before live intensity analysis.")
            return
        cfg = self._live_capture_parse_config()
        if cfg is None:
            return
        center_roi = self._live_intensity_current_center_and_roi()
        if center_roi is None:
            return
        center, roi_raw = center_roi
        exp_ms = float(cfg["exp_ms"])
        fps_req = float(cfg["fps_req"])
        gain_analog = float(cfg["gain_analog"])
        gain_digital = float(cfg["gain_digital"])
        roi_req = self._roi_from_target_center(center=center, roi_raw=roi_raw)

        resume_live_on_error = self._live_running
        if self._live_running:
            self._stop_live_feed()

        self._live_intensity_controller = CameraProcessController()
        self._live_intensity_app = self._live_intensity_controller
        self._live_intensity_buffer = deque()
        self._live_intensity_preview_queue = queue.Queue(maxsize=1)
        self._live_intensity_frame_i = 0
        self._live_intensity_fps = float(fps_req)
        self._live_intensity_started_at = time.perf_counter()
        self._live_intensity_last_received_at = None
        self._live_intensity_timing_snapshot = None
        self._live_analyser_timing_var.set("Actual FPS: waiting for camera readback")
        self._live_intensity_gains_snapshot = None
        self._live_intensity_roi_snapshot = None
        self._live_intensity_frame_shape = None
        self._live_intensity_error = None
        self._intensity_tuner.reset()
        self._intensity_tuning_status_var.set("New camera session: record a reference")
        self._live_intensity_last_plot_ts = 0.0
        self._live_intensity_last_preview_ts = 0.0
        self._prepare_live_intensity_background()
        self._live_intensity_roi_meta = {
            "x": int(roi_req["x"]),
            "y": int(roi_req["y"]),
            "w": int(roi_req["w"]),
            "h": int(roi_req["h"]),
            "cx": float(roi_req["cx"]),
            "cy": float(roi_req["cy"]),
            "win_raw": int(roi_req["roi_raw"]),
            "phase_x": int(roi_req["phase_x"]),
            "phase_y": int(roi_req["phase_y"]),
        }

        def _on_timing(payload: object) -> None:
            try:
                d = dict(payload or {})
                self._live_intensity_timing_snapshot = d
                self._refresh_interference_timing()
                rf = d.get("resulting_fps") or d.get("fps")
                if rf is not None and float(rf) > 0.0:
                    self._live_intensity_fps = float(rf)
                    self._live_analyser_timing_var.set(f"Actual FPS: {float(rf):.1f}")
                self._mark_intensity_diagnostic("Timing readback")
            except Exception:
                return

        def _on_roi(payload: object) -> None:
            try:
                d = dict(payload or {})
                self._live_intensity_roi_snapshot = d
                meta = self._live_intensity_roi_meta
                if not isinstance(meta, dict):
                    return
                rx = d.get("OffsetX", d.get("x"))
                ry = d.get("OffsetY", d.get("y"))
                rw = d.get("Width", d.get("w"))
                rh = d.get("Height", d.get("h"))
                if rx is not None:
                    meta["x"] = int(round(float(rx)))
                if ry is not None:
                    meta["y"] = int(round(float(ry)))
                if rw is not None:
                    meta["w"] = int(round(float(rw)))
                if rh is not None:
                    meta["h"] = int(round(float(rh)))
                meta["phase_x"] = int(meta.get("x", 0)) % 2
                meta["phase_y"] = int(meta.get("y", 0)) % 2
                self._mark_intensity_diagnostic("ROI readback")
            except Exception:
                return

        def _on_gains(payload: object) -> None:
            self._live_intensity_gains_snapshot = dict(payload or {})
            self._mark_intensity_diagnostic("Gain readback")

        def _on_error(message: str) -> None:
            self._live_intensity_error = str(message)
            self._mark_intensity_diagnostic(f"Camera error: {message}")

        self._live_intensity_timing_cb = _on_timing
        self._live_intensity_roi_cb = _on_roi
        self._live_intensity_gains_cb = _on_gains
        self._live_intensity_error_cb = _on_error
        try:
            ctl = self._live_intensity_controller
            ctl.cam.timing.connect(_on_timing)
            ctl.cam.roi.connect(_on_roi)
            ctl.cam.gains.connect(_on_gains)
            ctl.cam.error.connect(_on_error)
            ctl.cam.frame_timed.connect(self._live_intensity_on_frame)
            ctl.cam.frame_packet.connect(self._live_strobe_on_frame)
            ctl.open()
            if self._live_intensity_error:
                raise RuntimeError(self._live_intensity_error)
            ctl.set_roi(
                float(roi_req["w"]),
                float(roi_req["h"]),
                float(roi_req["x"]),
                float(roi_req["y"]),
            )
            try:
                ctl.refresh_roi()
            except Exception:
                pass
            ctl.set_timing(float(fps_req), float(exp_ms))
            try:
                ctl.set_gains(float(gain_analog), float(gain_digital))
            except Exception:
                ctl.set_gains(float(gain_analog), None)
            try:
                ctl.refresh_timing()
                ctl.refresh_gains()
            except Exception:
                pass
            ctl.start()
        except Exception as e:
            self._stop_live_intensity_analysis()
            messagebox.showerror("Live intensity", f"Could not start live intensity analysis: {e}")
            if resume_live_on_error:
                self._start_live_feed(preserve_zoom=True)
            return

        self._set_live_zoom_center(center, reset_xy=True)
        self._live_mag_enabled_var.set(True)
        self._live_intensity_running = True
        self._live_xy_mode_var.set("XY · high-speed ROI analyser · last 10 s")
        self._live_show_xy_series([])
        self._live_status_var.set("Full view paused · ROI analyser running")
        self._live_analyser_source_var.set(
            f"ROI {roi_raw} × {roi_raw} at ({center[0]:.0f}, {center[1]:.0f}). "
            "All plots use this ROI; full view is paused.")
        if self._live_intensity_start_btn is not None:
            self._live_intensity_start_btn.state(["disabled"])
        if self._live_intensity_stop_btn is not None:
            self._live_intensity_stop_btn.state(["!disabled"])
        if self._live_analyser_apply_btn is not None:
            self._live_analyser_apply_btn.state(["!disabled"])
        if self._live_start_btn is not None:
            self._live_start_btn.state(["disabled"])
        self._live_intensity_status_var.set(
            f"Analysing ROI {int(roi_req['w'])}x{int(roi_req['h'])} at requested {fps_req:.1f} fps"
        )
        self._live_render_intensity_plot(force=True)
        self._live_intensity_tick()

    def _on_stop_live_intensity_analysis(self) -> None:
        was_active = self._live_intensity_running or self._live_intensity_controller is not None
        self._stop_live_intensity_analysis()
        if not was_active or self._notebook.select() != str(self._live_tab):
            return
        if self._spotrec_running or self._spotrec_proc is not None:
            return
        if self._live_capture_running or self._fetch_busy:
            return
        self._live_mag_enabled_var.set(True)
        self._start_live_feed(preserve_zoom=True)

    def _stop_live_intensity_analysis(self) -> None:
        if self._strobe_test is not None:
            reason = self._live_intensity_error or "ROI analyser stopped"
            self._strobe_test.finish(reason)
        self._finish_intensity_diagnostic("analyser_stopped")
        if self._live_intensity_after_id is not None:
            try:
                self.root.after_cancel(self._live_intensity_after_id)
            except Exception:
                pass
            self._live_intensity_after_id = None
        self._live_intensity_running = False
        self._intensity_tuner.reset()
        self._refresh_interference_timing()
        self._intensity_tuning_status_var.set("Analyser stopped; record a new reference after restart")
        ctl = self._live_intensity_controller
        if ctl is not None:
            try:
                ctl.cam.frame_timed.disconnect(self._live_intensity_on_frame)
                ctl.cam.frame_packet.disconnect(self._live_strobe_on_frame)
            except Exception:
                pass
            try:
                cb = getattr(self, "_live_intensity_timing_cb", None)
                if cb is not None:
                    ctl.cam.timing.disconnect(cb)
            except Exception:
                pass
            try:
                cb = getattr(self, "_live_intensity_roi_cb", None)
                if cb is not None:
                    ctl.cam.roi.disconnect(cb)
            except Exception:
                pass
            for signal, callback in ((ctl.cam.gains, self._live_intensity_gains_cb), (ctl.cam.error, self._live_intensity_error_cb)):
                if callback is not None:
                    try:
                        signal.disconnect(callback)
                    except Exception:
                        pass
            try:
                ctl.stop()
            except Exception:
                pass
            try:
                ctl.close()
            except Exception:
                pass
        self._live_intensity_controller = None
        try:
            while True:
                self._live_intensity_preview_queue.get_nowait()
        except Exception:
            pass
        if self._live_intensity_start_btn is not None:
            self._live_intensity_start_btn.state(["!disabled"])
        if self._live_intensity_stop_btn is not None:
            self._live_intensity_stop_btn.state(["disabled"])
        if self._live_analyser_apply_btn is not None:
            self._live_analyser_apply_btn.state(["disabled"])
        if self._live_start_btn is not None and not self._live_running:
            self._live_start_btn.state(["!disabled"])
        self._live_intensity_status_var.set("Analyser stopped.")
        if self._live_intensity_buffer:
            self._live_analyser_source_var.set("Stopped · showing the previous ROI acquisition.")
        else:
            self._live_analyser_source_var.set("Select a region in the full view, then start.")
        self._live_intensity_timing_cb = None
        self._live_intensity_roi_cb = None
        self._live_intensity_gains_cb = None
        self._live_intensity_error_cb = None
        self._update_intensity_tuning()

    def _prepare_live_intensity_background(self) -> None:
        self._live_intensity_background = (
            self._load_background_profile(base_dir=Path.cwd())
            if self._live_background_subtract_enabled else None
        )
        self._live_intensity_background_crop = None
        self._live_intensity_background_key = None
        with self._live_intensity_lock:
            self._live_intensity_buffer.clear()
        self._intensity_tuner.reset()
        self._intensity_tuning_status_var.set("Background state changed; new reference required")
        self._mark_intensity_diagnostic("Background state changed")

    def _open_intensity_tuning(self) -> None:
        if self._intensity_tuning_window is not None and self._intensity_tuning_window.winfo_exists():
            self._intensity_tuning_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Interference tuning")
        window.geometry("800x920")
        window.minsize(730, 860)
        self._intensity_tuning_window = window
        window.columnconfigure(0, weight=1)
        window.rowconfigure(8, weight=1)
        fields = ttk.Frame(window, padding=10)
        fields.grid(row=0, column=0, sticky="ew")
        fields.columnconfigure(1, weight=1)
        ttk.Label(fields, text="Trial / Vpp label").grid(row=0, column=0, sticky="w")
        ttk.Entry(fields, textvariable=self._intensity_tuning_label_var, width=25).grid(row=0, column=1, sticky="ew", padx=(8, 16))
        ttk.Label(fields, text="Window (s)").grid(row=0, column=2)
        ttk.Spinbox(fields, from_=2, to=30, textvariable=self._intensity_tuning_duration_var, width=6).grid(row=0, column=3, padx=6)
        ttk.Label(fields, text="Target (x)").grid(row=0, column=4)
        ttk.Spinbox(fields, from_=2, to=100, textvariable=self._intensity_tuning_target_var, width=6).grid(row=0, column=5, padx=6)
        ttk.Label(fields, text="Drive setup note").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(fields, textvariable=self._intensity_tuning_drive_var).grid(row=1, column=1, columnspan=5, sticky="ew", padx=(8, 0), pady=(8, 0))
        ttk.Checkbutton(window, text="Comparable Z sweeps; amplitude held fixed for this trial", variable=self._intensity_tuning_confirm_var).grid(row=1, column=0, sticky="w", padx=10)
        commands = ttk.Frame(window, padding=10)
        commands.grid(row=2, column=0, sticky="ew")
        actions = (
            ("start", "Start analysing", self._start_live_intensity_analysis),
            ("stop", "Stop analysing", self._on_stop_live_intensity_analysis),
            ("reference", "Record reference", lambda: self._begin_intensity_trial("reference")),
            ("test", "Test amplitude", lambda: self._begin_intensity_trial("test")),
            ("cancel", "Cancel trial", self._cancel_intensity_trial),
            ("save", "Save trials", self._save_intensity_trials),
            ("clear", "Clear trials", self._clear_intensity_trials),
        )
        for key, text, command in actions:
            button = ttk.Button(commands, text=text, command=command)
            button.pack(side=tk.LEFT, padx=(0, 6))
            self._intensity_tuning_buttons[key] = button
        ttk.Progressbar(window, maximum=100, variable=self._intensity_tuning_progress).grid(row=3, column=0, sticky="ew", padx=10)
        result = ttk.Frame(window, padding=10)
        result.grid(row=4, column=0, sticky="ew")
        for variable in (self._intensity_tuning_status_var, self._intensity_tuning_reference_var, self._intensity_tuning_best_var):
            ttk.Label(result, textvariable=variable, wraplength=710, justify=tk.LEFT).pack(side=tk.TOP, anchor="w", pady=3)
        ttk.Label(window, textvariable=self._intensity_tuning_settings_var, wraplength=710, justify=tk.LEFT).grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 8))
        xy_frame = ttk.LabelFrame(window, text="Residual XY locus (detrended: reference grey, latest trial colour)", padding=6)
        xy_frame.grid(row=6, column=0, sticky="ew", padx=10, pady=(0, 8))
        xy_frame.columnconfigure(0, weight=1)
        self._intensity_xy_label = ttk.Label(xy_frame, anchor="center")
        self._intensity_xy_label.grid(row=0, column=0, sticky="ew")
        self._intensity_xy_image_ref = None
        self._intensity_xy_last_trial_key = None
        diagnostics = ttk.LabelFrame(window, text="Intensity diagnostic", padding=8)
        diagnostics.grid(row=7, column=0, sticky="ew", padx=10, pady=(0, 8))
        ttk.Label(diagnostics, text="Duration (s)").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(diagnostics, from_=10, to=120, textvariable=self._intensity_diagnostic_duration_var, width=5).grid(row=0, column=1, padx=6)
        for column, (key, text, command) in enumerate((
            ("diagnostic_start", "Record diagnostic", self._begin_intensity_diagnostic),
            ("diagnostic_stop", "Stop and save", self._finish_intensity_diagnostic),
            ("diagnostic_mark", "Mark event", self._mark_intensity_diagnostic),
            ("diagnostic_save", "Retry save", self._save_intensity_diagnostic),
        ), start=2):
            button = ttk.Button(diagnostics, text=text, command=command)
            button.grid(row=0, column=column, padx=(0, 6))
            self._intensity_tuning_buttons[key] = button
        ttk.Label(diagnostics, textvariable=self._intensity_diagnostic_status_var, wraplength=670, justify=tk.LEFT).grid(row=1, column=0, columnspan=6, sticky="w", pady=(8, 0))
        table = ttk.Frame(window, padding=(10, 0, 10, 10))
        table.grid(row=8, column=0, sticky="nsew")
        columns = ("kind", "label", "span", "ratio", "relative", "xy_extent", "xy_ratio", "state")
        tree = ttk.Treeview(table, columns=columns, show="headings", height=8)
        for key, title, width in zip(columns, ("Type", "Trial", "Span (DN)", "Reduction", "Normalized", "XY extent", "XY red.", "Result"), (60, 110, 75, 75, 75, 70, 60, 180)):
            tree.heading(key, text=title)
            tree.column(key, width=width, minwidth=55)
        scrollbar = ttk.Scrollbar(table, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._intensity_tuning_tree = tree
        window.protocol("WM_DELETE_WINDOW", self._close_intensity_tuning)
        self._refresh_intensity_trial_table()
        self._update_intensity_tuning()

    def _close_intensity_tuning(self) -> None:
        self._finish_intensity_diagnostic("window_closed")
        if not self._intensity_diagnostic_saved:
            self._show_error("Unsaved diagnostic", "The diagnostic is still in memory. Resolve the save error and use Retry save before closing.")
            return
        self._cancel_intensity_trial()
        self._intensity_tuning_window.destroy()
        self._intensity_tuning_window = None
        self._intensity_tuning_tree = None
        self._intensity_tuning_buttons = {}

    def _intensity_tuning_context(self) -> dict:
        if not self._live_intensity_running:
            raise ValueError("Start magnifier analysis first")
        if self._live_intensity_error:
            raise ValueError(f"Camera error: {self._live_intensity_error}")
        if self._live_background_subtract_enabled:
            raise ValueError("Turn background subtraction off for interference tuning")
        timing = self._live_intensity_timing_snapshot or {}
        gains = self._live_intensity_gains_snapshot or {}
        roi = self._live_intensity_roi_meta or {}
        readback = self._live_intensity_roi_snapshot or {}
        if any(readback.get(key) is None for key in ("Width", "Height", "OffsetX", "OffsetY")):
            raise ValueError("Waiting for actual ROI readback")
        try:
            context = {
                "fps": float(timing.get("resulting_fps") or timing.get("fps")),
                "exposure_us": float(timing.get("exposure_us")),
                "gain_analog": float((gains.get("analog") or {}).get("val")),
                "gain_digital": float((gains.get("digital") or {}).get("val")),
            }
        except (TypeError, ValueError):
            raise ValueError("Waiting for actual timing and gain readbacks") from None
        if not all(np.isfinite(value) for value in context.values()) or context["fps"] <= 0.0 or context["exposure_us"] <= 0.0:
            raise ValueError("Invalid camera readback")
        if self._live_intensity_last_received_at is None or self._live_intensity_frame_shape is None:
            raise ValueError("Waiting for timestamped camera frames")
        if time.perf_counter() - self._live_intensity_last_received_at > 0.5:
            raise ValueError("No recent camera frame; check stream or GUI backlog")
        context["roi"] = {key: roi.get(key) for key in ("x", "y", "w", "h", "cx", "cy", "win_raw")}
        context["frame_shape"] = list(self._live_intensity_frame_shape)
        context["pixel_format"] = "Mono12 in uint16 (backend contract)"
        context["background_subtracted"] = False
        context["drive_note_manual"] = self._intensity_tuning_drive_var.get().strip()
        return context

    def _begin_intensity_trial(self, kind: str) -> None:
        try:
            if not self._intensity_tuning_confirm_var.get():
                raise ValueError("Confirm comparable Z sweeps and fixed trial amplitude")
            context = self._intensity_tuning_context()
            self._intensity_tuner.begin(
                kind, self._intensity_tuning_label_var.get(), context, time.perf_counter(),
                duration=float(self._intensity_tuning_duration_var.get()),
                target=float(self._intensity_tuning_target_var.get()),
            )
            self._intensity_tuner.active["operator_confirmed_comparable_sweep"] = True
            self._intensity_tuning_confirm_var.set(False)
            self._update_intensity_tuning()
        except ValueError as exc:
            self._intensity_tuning_status_var.set(str(exc))

    def _cancel_intensity_trial(self) -> None:
        if self._intensity_tuner.active is not None:
            self._intensity_tuner.active = None
            self._intensity_tuner.last = None
            self._intensity_tuning_status_var.set("Trial cancelled; incomplete data not retained")
        self._intensity_tuning_progress.set(0.0)

    def _clear_intensity_trials(self) -> None:
        self._intensity_tuner.reset()
        self._intensity_tuner.trials.clear()
        self._intensity_tuning_status_var.set("No reference recorded")
        self._intensity_tuning_progress.set(0.0)
        self._intensity_tuning_reference_var.set("Reference: -")
        self._intensity_tuning_best_var.set("Best completed trial: -")
        self._refresh_intensity_trial_table()

    def _update_intensity_tuning(self) -> None:
        diagnostic = self._intensity_diagnostic
        if diagnostic.active:
            elapsed = time.perf_counter() - diagnostic.started_at
            if elapsed >= diagnostic.duration + 0.25:
                self._finish_intensity_diagnostic("duration")
            else:
                self._intensity_diagnostic_status_var.set(
                    f"Recording {min(elapsed, diagnostic.duration):.1f}/{diagnostic.duration:g} s | {diagnostic.count} samples\n{self._intensity_diagnostic_path}"
                )
        elif not self._intensity_diagnostic_saved and not self._intensity_diagnostic_save_attempted and diagnostic.metadata.get("stop_reason") == "sample_limit":
            self._save_intensity_diagnostic()
        tuner = self._intensity_tuner
        try:
            context = self._intensity_tuning_context()
            self._intensity_tuning_settings_var.set(
                f"Actual: {context['exposure_us'] / 1000:.3f} ms | {context['fps']:.1f} fps | "
                f"gain A/D {context['gain_analog']:.3g}/{context['gain_digital']:.3g} | "
                f"delivery age {1000 * self._live_intensity_frame_age:.0f} ms"
            )
            source = tuner.active or tuner.reference
            if source is not None and source["context"] != context:
                raise ValueError("Camera/ROI/drive setup changed; record a new reference")
        except ValueError as exc:
            if tuner.active is not None or tuner.reference is not None:
                tuner.reset()
                self._intensity_tuning_status_var.set(str(exc))
            self._intensity_tuning_settings_var.set(str(exc))
        before = len(tuner.trials)
        result = tuner.update(time.perf_counter())
        if result is not None:
            stats = result["stats"]
            prefix = "Complete" if result["complete"] else f"Collecting {result['elapsed_s']:.1f}/{result['duration_s']:g} s"
            if result["elapsed_s"] == 0.0:
                prefix = "Settling (0.5 s)"
            self._intensity_tuning_progress.set(100 * result["elapsed_s"] / result["duration_s"])
            parts = [prefix]
            if stats is not None:
                parts.append(f"span {stats['span']:.2f} DN; mean {stats['mean']:.1f} DN")
            comparison = result["comparison"]
            if comparison is not None:
                parts.append(f"{self._tuning_ratio_text(comparison['reduction'])} reduction; {self._tuning_ratio_text(comparison['relative_reduction'])} normalized")
                if comparison.get("extent_reduction") is not None:
                    parts.append(f"{self._tuning_ratio_text(comparison['extent_reduction'])} XY reduction")
                if comparison["target_reached"]:
                    parts.append(f">= {result['target']:g}x observed target")
            if result["warnings"]:
                parts.append("; ".join(result["warnings"]))
            self._intensity_tuning_status_var.set(" | ".join(parts))
            if result["complete"]:
                self._update_intensity_xy_plot(result)
        reference = tuner.reference
        self._intensity_tuning_reference_var.set(
            f"Reference: {reference['label']} | span {reference['stats']['span']:.2f} DN | mean {reference['stats']['mean']:.1f} DN"
            if reference is not None else "Reference: -"
        )
        eligible = [trial for trial in tuner.trials if reference is not None and trial["reference_id"] == reference["id"] and not trial["warnings"] and trial["comparison"] is not None]
        best = max(eligible, key=lambda trial: trial["comparison"]["relative_reduction"], default=None)
        self._intensity_tuning_best_var.set(
            f"Best completed trial: {best['label']} | {self._tuning_ratio_text(best['comparison']['reduction'])} reduction; {self._tuning_ratio_text(best['comparison']['relative_reduction'])} normalized"
            if best is not None else "Best completed trial: -"
        )
        for key, button in self._intensity_tuning_buttons.items():
            enabled = {
                "start": not self._live_intensity_running and self._notebook.select() == str(self._live_tab),
                "stop": self._live_intensity_running,
                "reference": self._live_intensity_running and tuner.active is None,
                "test": self._live_intensity_running and reference is not None and tuner.active is None,
                "cancel": tuner.active is not None,
                "save": bool(tuner.trials) and tuner.active is None,
                "clear": tuner.active is None,
                "diagnostic_start": self._live_intensity_running and not diagnostic.active and self._intensity_diagnostic_saved,
                "diagnostic_stop": diagnostic.active,
                "diagnostic_mark": diagnostic.active,
                "diagnostic_save": not diagnostic.active and not self._intensity_diagnostic_saved,
            }[key]
            button.configure(state=tk.NORMAL if enabled else tk.DISABLED)
        if len(tuner.trials) != before:
            self._refresh_intensity_trial_table()

    @staticmethod
    def _tuning_ratio_text(value: Optional[float]) -> str:
        return f"{value:.2f}x" if value is not None and np.isfinite(value) else "n/a"

    def _refresh_intensity_trial_table(self) -> None:
        tree = self._intensity_tuning_tree
        if tree is None:
            return
        for item in tree.get_children():
            tree.delete(item)
        for trial in self._intensity_tuner.trials:
            stats = trial["stats"] or {}
            comparison = trial["comparison"] or {}
            xy = trial.get("xy") or {}
            state = "; ".join(trial["warnings"]) or ("Target reached" if comparison.get("target_reached") else "Measured")
            tree.insert("", tk.END, values=(
                trial["kind"], trial["label"], f"{stats['span']:.2f}" if stats else "-",
                self._tuning_ratio_text(comparison.get("reduction")),
                self._tuning_ratio_text(comparison.get("relative_reduction")),
                f"{xy['extent']:.4f}" if xy.get("extent") else "-",
                self._tuning_ratio_text(comparison.get("extent_reduction")),
                state,
            ))

    def _update_intensity_xy_plot(self, result: dict) -> None:
        """Render the detrended residual locus of the latest trial plus the
        per-trial extent summary, following the offscreen Agg -> PIL pattern."""
        label = getattr(self, "_intensity_xy_label", None)
        if label is None or not label.winfo_exists():
            return
        key = (result["id"], result["kind"], result["label"])
        if key == self._intensity_xy_last_trial_key:
            return
        self._intensity_xy_last_trial_key = key
        if Figure is None or FigureCanvas is None:
            return
        reference = self._intensity_tuner.reference
        trials = self._intensity_tuner.trials
        fig = Figure(figsize=(7.0, 2.1), dpi=100)
        FigureCanvas(fig)
        axis_xy = fig.add_subplot(1, 2, 1)
        axis_bar = fig.add_subplot(1, 2, 2)
        plotted = False
        if reference is not None and reference.get("xy"):
            xy = reference["xy"]
            axis_xy.plot(xy["plot_ax"], xy["plot_ay"], ".", ms=1, color="0.62", alpha=0.5,
                         label=f"reference {reference['label']}")
            plotted = True
        if result.get("xy") and result["id"] != (reference or {}).get("id"):
            xy = result["xy"]
            axis_xy.plot(xy["plot_ax"], xy["plot_ay"], ".", ms=1, color="#0b4f8a", alpha=0.55,
                         label=f"trial {result['id']}: {result['label']}")
            plotted = True
        axis_xy.set_aspect("equal", adjustable="datalim")
        axis_xy.axhline(0.0, color="0.8", lw=0.5)
        axis_xy.axvline(0.0, color="0.8", lw=0.5)
        axis_xy.set_xlabel("ax", fontsize=7)
        axis_xy.set_ylabel("ay", fontsize=7)
        axis_xy.tick_params(labelsize=6)
        axis_xy.set_title("Detrended residual locus (open arc = wobble too small)", fontsize=7)
        if plotted:
            axis_xy.legend(fontsize=6, loc="upper right")
        ids, extents, colors = [], [], []
        reference_extent = None
        for trial in trials:
            xy = trial.get("xy")
            if not xy or not xy.get("extent"):
                continue
            ids.append(trial["id"])
            extents.append(xy["extent"])
            if trial["kind"] == "reference":
                colors.append("0.62")
                reference_extent = xy["extent"]
            else:
                colors.append("#0b4f8a")
        if ids:
            axis_bar.bar(range(len(ids)), extents, color=colors)
            axis_bar.set_xticks(range(len(ids)))
            axis_bar.set_xticklabels([str(trial_id) for trial_id in ids], fontsize=6)
            if reference_extent and reference_extent > 0.0 and result.get("target"):
                axis_bar.axhline(reference_extent / float(result["target"]), color="#b45309", lw=0.9, ls="--")
                axis_bar.text(0.02, reference_extent / float(result["target"]), "target",
                              fontsize=6, color="#b45309", va="bottom")
            axis_bar.set_ylabel("XY extent", fontsize=7)
            axis_bar.set_xlabel("trial id", fontsize=7)
            axis_bar.tick_params(labelsize=6)
            axis_bar.set_title("Residual extent per trial (lower = better)", fontsize=7)
        else:
            axis_bar.text(0.5, 0.5, "No XY extents yet", ha="center", va="center", fontsize=7, transform=axis_bar.transAxes)
        fig.tight_layout()
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
        photo = ImageTk.PhotoImage(img)
        self._intensity_xy_image_ref = photo
        label.configure(image=photo, text="")

    def _save_intensity_trials(self) -> None:
        if not self._intensity_tuner.trials or self._intensity_tuner.active is not None:
            return
        path = filedialog.asksaveasfilename(
            title="Save interference trials", initialdir=str(Path.cwd()),
            initialfile=f"interference_trials_{time.strftime('%Y%m%d-%H%M%S')}.json",
            defaultextension=".json", filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        try:
            saved_trials = []
            for trial in self._intensity_tuner.trials:
                trimmed = {key: value for key, value in trial.items() if key != "channels"}
                saved_trials.append(trimmed)
            self._write_json_atomic(Path(path), {
                "schema_version": 2,
                "metric": "reference P98-P2 / test P98-P2 span; plus detrended anisotropy XY extent and its reduction (drift-immune; see INTERFERENCE_TUNING.md)",
                "timestamp_basis": "host perf_counter at SDK buffer receipt; not sensor exposure timestamps",
                "measurement": "native Mono12 ROI mean intensity; no background subtraction; no measurement thinning; full-rate channel means retained in trial records only in-session",
                "interpretation": "Observed intensity and anisotropy modulation under manually confirmed comparable Z sweeps; check the XY locus is a closed loop before reading the extent reduction as suppression",
                "trials": saved_trials,
            })
            self._intensity_tuning_status_var.set(f"Saved {len(self._intensity_tuner.trials)} trials: {Path(path).name}")
        except Exception as exc:
            self._show_error("Save tuning trials", str(exc))

    def _open_stroboscopic_test(self) -> None:
        if self._strobe_test is None:
            from polarcam.live.stroboscopic_window import StroboscopicWindow
            self._strobe_test = StroboscopicWindow(self)
        self._strobe_test.show()

    def _live_strobe_on_frame(self, frame, packet) -> None:
        test = self._strobe_test
        if test is None or not test.active or not self._live_intensity_running:
            return
        meta = self._live_intensity_roi_meta or {}
        x0, y0, width = self._live_intensity_bounds(frame.shape)
        origin = (int(meta.get("x", 0)) + x0, int(meta.get("y", 0)) + y0)
        context = {"timing": self._live_intensity_timing_snapshot,
                   "gains": self._live_intensity_gains_snapshot,
                   "roi": self._live_intensity_roi_snapshot,
                   "analysis_roi": dict(meta)}
        test.observe(frame[y0:y0 + width, x0:x0 + width], packet, origin, context)

    def _intensity_diagnostic_settings(self) -> dict:
        return json.loads(json.dumps({
            "timing_readback": self._live_intensity_timing_snapshot,
            "gains_readback": self._live_intensity_gains_snapshot,
            "roi_readback": self._live_intensity_roi_snapshot,
            "analysis_roi": self._live_intensity_roi_meta,
            "frame_shape": self._live_intensity_frame_shape,
            "background_requested": self._live_background_subtract_enabled,
            "background_loaded": self._live_intensity_background is not None,
            "background_crop_available": self._live_intensity_background_crop is not None,
            "background_profile_path": str(self._background_profile_path) if self._background_profile_path is not None else None,
            "camera_error": self._live_intensity_error,
            "label_manual": self._intensity_tuning_label_var.get(),
            "drive_note_manual": self._intensity_tuning_drive_var.get(),
            "sound_on_manual": bool(self._sound_on_var.get()),
        }))

    def _begin_intensity_diagnostic(self) -> None:
        if not self._live_intensity_running:
            self._intensity_diagnostic_status_var.set("Start magnifier analysis first")
            return
        if self._intensity_diagnostic.active or not self._intensity_diagnostic_saved:
            self._intensity_diagnostic_status_var.set("Stop or save the previous diagnostic first")
            return
        try:
            duration = float(self._intensity_diagnostic_duration_var.get())
            if not np.isfinite(duration) or not 10.0 <= duration <= 120.0:
                raise ValueError("Diagnostic duration must be 10 to 120 seconds")
            path = filedialog.asksaveasfilename(
                parent=self._intensity_tuning_window, title="Record intensity diagnostic",
                initialdir=str(Path.cwd()), initialfile=f"intensity_diagnostic_{time.strftime('%Y%m%d-%H%M%S')}.npz",
                defaultextension=".npz", filetypes=[("NumPy diagnostic", "*.npz")],
            )
            if not path:
                return
            settings = self._intensity_diagnostic_settings()
            settings["created_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._intensity_diagnostic.begin(time.perf_counter(), duration, settings)
            self._intensity_diagnostic_path = Path(path)
            self._intensity_diagnostic_saved = False
            self._intensity_diagnostic_save_attempted = False
            self._update_intensity_tuning()
        except (ValueError, OSError) as exc:
            self._intensity_diagnostic_status_var.set(f"Diagnostic start failed: {exc}")

    def _mark_intensity_diagnostic(self, label: Optional[str] = None) -> None:
        if not self._intensity_diagnostic.active:
            return
        self._intensity_diagnostic.mark(
            time.perf_counter(), label if label is not None else self._intensity_tuning_label_var.get(),
            self._intensity_diagnostic_settings(),
        )

    def _finish_intensity_diagnostic(self, reason: str = "manual_stop") -> None:
        if not self._intensity_diagnostic.active:
            return
        self._mark_intensity_diagnostic(f"Stop: {reason}")
        self._intensity_diagnostic.finish(time.perf_counter(), reason)
        self._save_intensity_diagnostic()

    def _save_intensity_diagnostic(self) -> None:
        if self._intensity_diagnostic.active or self._intensity_diagnostic_path is None:
            return
        self._intensity_diagnostic_save_attempted = True
        try:
            self._intensity_diagnostic.save(self._intensity_diagnostic_path)
            self._intensity_diagnostic_saved = True
            self._intensity_diagnostic_status_var.set(
                f"Saved {self._intensity_diagnostic.count} samples ({self._intensity_diagnostic.metadata.get('stop_reason')})\n{self._intensity_diagnostic_path}"
            )
        except (OSError, ValueError, TypeError) as exc:
            self._intensity_diagnostic_status_var.set(f"Save failed; diagnostic retained in memory: {exc}")
            self._show_error("Diagnostic save failed", str(exc))

    def _live_intensity_bounds(self, shape: tuple[int, int]) -> tuple[int, int, int]:
        meta = self._live_intensity_roi_meta if isinstance(self._live_intensity_roi_meta, dict) else {}
        win_raw = int(meta.get("win_raw", min(shape)))
        win_raw = max(1, min(win_raw, int(shape[0]), int(shape[1])))
        cx_rel = float(meta.get("cx", 0.5 * float(shape[1] - 1))) - float(meta.get("x", 0))
        cy_rel = float(meta.get("cy", 0.5 * float(shape[0] - 1))) - float(meta.get("y", 0))
        half = int(win_raw) // 2
        x0 = int(round(cx_rel)) - half
        y0 = int(round(cy_rel)) - half
        x0 = max(0, min(int(shape[1]) - win_raw, x0))
        y0 = max(0, min(int(shape[0]) - win_raw, y0))
        return x0, y0, win_raw

    def _live_intensity_square_region(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame)
        if arr.ndim != 2 or arr.size == 0:
            return arr
        x0, y0, win_raw = self._live_intensity_bounds(arr.shape)
        return arr[y0:y0 + win_raw, x0:x0 + win_raw]

    def _live_intensity_on_frame(self, arr_obj: object, received_at: Optional[float] = None) -> None:
        if not self._live_intensity_running:
            return
        try:
            frame16 = np.asarray(arr_obj, dtype=np.uint16, copy=False)
            roi_meta = self._live_intensity_roi_meta or {}
            square = self._live_intensity_square_region(frame16)
            raw_square = square
            shape_changed = self._live_intensity_frame_shape != frame16.shape
            self._live_intensity_frame_shape = frame16.shape
            if shape_changed:
                self._mark_intensity_diagnostic("Frame shape changed")
            clipped = bool(square.size and (np.min(square) <= 0 or np.max(square) >= 4095)) if self._intensity_tuner.active is not None else False
            profile = self._live_intensity_background
            if self._live_background_subtract_enabled and profile is not None:
                key = (frame16.shape, roi_meta.get("x"), roi_meta.get("y"), roi_meta.get("cx"), roi_meta.get("cy"), roi_meta.get("win_raw"))
                if key != self._live_intensity_background_key:
                    crop = self._crop_background_profile(frame16.shape, roi=roi_meta, profile=profile)
                    self._live_intensity_background_crop = self._live_intensity_square_region(crop) if crop is not None else None
                    self._live_intensity_background_key = key
                background = self._live_intensity_background_crop
                if background is not None:
                    square = self._subtract_background_frame(square, profile=background)
            val = float(np.mean(square, dtype=np.float64)) if square.size else float("nan")
            now = time.perf_counter()
            if received_at is None:
                received_at = now
                if self._intensity_diagnostic.active:
                    self._intensity_diagnostic.metadata["receipt_timestamp_fallback_used"] = True
            x0, y0, _ = self._live_intensity_bounds(frame16.shape)
            origin = (int(roi_meta.get("x", 0)) + x0, int(roi_meta.get("y", 0)) + y0)
            if self._intensity_diagnostic.active:
                self._intensity_diagnostic.add(raw_square, val, float(received_at), now, self._live_intensity_frame_i, origin)
            if not np.isfinite(val):
                return
            self._live_intensity_last_received_at = float(received_at)
            self._live_intensity_frame_age = max(0.0, now - float(received_at))
            channel_means = None
            if raw_square.ndim == 2 and min(raw_square.shape) >= 2:
                channel_grids = roi_channel_means(raw_square, origin[0] % 2, origin[1] % 2)
                channel_means = tuple(float(np.mean(grid, dtype=np.float64)) for grid in channel_grids)
            self._intensity_tuner.add(val, float(received_at), now, clipped=clipped, channels=channel_means)
            if self._live_intensity_started_at is None:
                self._live_intensity_started_at = float(received_at)
            t_s = float(received_at) - self._live_intensity_started_at
            self._live_intensity_frame_i += 1
            cutoff = t_s - float(self._live_intensity_window_s)
            grids = roi_channel_means(square, origin[0] % 2, origin[1] % 2)
            c0, c90, c45, c135 = [float(np.mean(g, dtype=np.float64)) for g in grids]
            ax = (c0-c90)/(c0+c90) if c0+c90 > 0 else float("nan")
            ay = (c45-c135)/(c45+c135) if c45+c135 > 0 else float("nan")
            with self._live_intensity_lock:
                self._live_intensity_buffer.append((t_s, val, ax, ay))
                while self._live_intensity_buffer and float(self._live_intensity_buffer[0][0]) < cutoff:
                    self._live_intensity_buffer.popleft()
            if (now - float(self._live_intensity_last_preview_ts)) >= float(
                self._live_intensity_preview_interval_s
            ):
                self._live_intensity_last_preview_ts = now
                preview = preview_u8(square)
                try:
                    self._live_intensity_preview_queue.put_nowait(preview)
                except queue.Full:
                    try:
                        self._live_intensity_preview_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._live_intensity_preview_queue.put_nowait(preview)
                    except queue.Full:
                        pass
        except Exception as exc:
            self._mark_intensity_diagnostic(f"Frame callback error: {type(exc).__name__}: {exc}")
            return

    def _live_update_intensity_preview(self, frame8: np.ndarray) -> None:
        if self._live_zoom_label is None:
            return
        try:
            arr = np.asarray(frame8)
            if arr.ndim != 2 or arr.size == 0:
                return
            crop_display = self._apply_live_display_stretch(arr.astype(np.uint8, copy=False))
            img = Image.fromarray(crop_display)
            try:
                resample = Image.Resampling.NEAREST
            except Exception:
                resample = Image.NEAREST
            img = img.resize((int(self._live_zoom_output_px), int(self._live_zoom_output_px)), resample=resample)
            photo = ImageTk.PhotoImage(img)
            self._live_zoom_label.configure(image=photo)
            self._live_zoom_label.image = photo
            self._live_mag_max_var.set(f"Magnifier max pixel: {float(np.max(arr)):.0f}")
            self._update_live_histogram(arr, "Analysed ROI")
        except Exception:
            pass

    def _update_live_histogram(self, pixels: np.ndarray, scope: str) -> None:
        # Store pre-stretch preview values; only draw the optional histogram when open.
        self._live_hist_pixels = pixels
        self._live_hist_scope_var.set(scope)
        now = time.perf_counter()
        if (self._live_hist_visible_var.get()
                and now - self._live_hist_last_update_ts >= self._live_hist_update_interval_s):
            self._refresh_live_histogram()

    def _refresh_live_histogram(self) -> None:
        if self._live_hist_pixels is None:
            return
        photo = self._render_live_hist_image(self._live_hist_pixels)
        if photo is not None:
            self._live_hist_label.configure(image=photo)
            self._live_hist_ref = photo
            self._live_hist_last_update_ts = time.perf_counter()

    def _live_intensity_tick(self) -> None:
        if not self._live_intensity_running:
            return
        try:
            if self._live_intensity_app is not None:
                _dispatch_camera_events()
        except Exception:
            pass
        if self._live_intensity_error:
            status = f"Analyser stopped: {self._live_intensity_error}"
            self._stop_live_intensity_analysis()
            self._live_intensity_status_var.set(status)
            self._live_status_var.set(status)
            print(status, file=sys.stderr)
            return
        if not self._live_intensity_running:
            return
        preview = None
        try:
            while True:
                preview = self._live_intensity_preview_queue.get_nowait()
        except queue.Empty:
            pass
        if preview is not None:
            self._live_update_intensity_preview(preview)
        now = time.perf_counter()
        if (now - float(self._live_intensity_last_plot_ts)) >= float(self._live_intensity_plot_interval_s):
            self._live_intensity_last_plot_ts = now
            with self._live_intensity_lock:
                xy = [(p[2], p[3]) for p in self._live_intensity_buffer if np.isfinite(p[2:4]).all()]
            self._live_show_xy_series(xy)
            if self._interference_timing_visible_var.get():
                self._refresh_interference_timing()
            self._update_intensity_tuning()
            self._live_render_intensity_plot(force=False)
        self._live_intensity_after_id = self.root.after(5, self._live_intensity_tick)

    def _live_render_intensity_plot(self, force: bool = False) -> None:
        if self._live_intensity_plot_label is None:
            return
        try:
            with self._live_intensity_lock:
                data = list(self._live_intensity_buffer)
            if not data:
                self._live_intensity_plot_label.configure(
                    image="", text="Start the analyser to plot the selected ROI.")
                self._live_intensity_plot_ref = None
                return
            self._live_intensity_plot_label.configure(text="")
            if self._live_trace_mode_var.get() == "XY scatter":
                xy = np.asarray([p[2:4] for p in data if len(p) >= 4], dtype=np.float64).reshape(-1, 2)
                xy = xy[np.isfinite(xy).all(axis=1)]
                photo = ImageTk.PhotoImage(self._make_xy_scatter_image(xy))
                self._live_intensity_plot_label.configure(image=photo)
                self._live_intensity_plot_ref = photo
                self._live_intensity_status_var.set(f"{len(xy)} valid XY samples · last 10 s")
                return
            if data and self._live_trace_mode_var.get() == "X + Y anisotropy":
                self._render_live_xy_traces(data)
                return
            width, height = 300, 170
            if not data:
                img = Image.new("RGB", (width, height), "white")
                draw = ImageDraw.Draw(img)
                draw.rectangle([35, 15, width - 10, height - 30], outline=(160, 160, 160))
                draw.text((45, 70), "No intensity data", fill=(80, 80, 80))
            else:
                t = np.asarray([p[0] for p in data], dtype=np.float64)
                mode = self._live_trace_mode_var.get()
                column = {"Mean intensity": 1, "X anisotropy": 2, "Y anisotropy": 3}[mode]
                y = np.asarray([p[column] for p in data], dtype=np.float64)
                units = "DN" if column == 1 else "dimensionless"
                if not np.isfinite(y).any():
                    self._live_intensity_status_var.set("No valid channel pair sums for this trace.")
                    return
                if Figure is not None and FigureCanvas is not None:
                    if self._live_intensity_figure is None:
                        self._live_intensity_figure = Figure(figsize=(3.0, 1.7), dpi=100)
                        self._live_intensity_canvas = FigureCanvas(self._live_intensity_figure)
                        self._live_intensity_axis = self._live_intensity_figure.add_subplot(111)
                        self._live_intensity_line, = self._live_intensity_axis.plot([], [], color="#0b4f8a", lw=0.9)
                        self._live_intensity_axis.set_xlim(-float(self._live_intensity_window_s), 0.0)
                        self._live_intensity_axis.set_xlabel("Time from now (s)", fontsize=7)
                        self._live_intensity_axis.set_ylabel("Mean intensity (DN)", fontsize=7)
                        self._live_intensity_axis.set_title("Live intensity, last 10 s", fontsize=8)
                        self._live_intensity_axis.tick_params(labelsize=7)
                        self._live_intensity_axis.grid(alpha=0.25)
                        self._live_intensity_figure.subplots_adjust(left=0.21, bottom=0.26, right=0.96, top=0.83)
                    ax = self._live_intensity_axis
                    ax.set_ylabel(f"{mode} ({units})", fontsize=7)
                    ax.set_title(f"{mode}, last 10 s", fontsize=8)
                    self._live_intensity_line.set_data(*display_envelope(t - float(t[-1]), y, columns=300))
                    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
                    if column == 1 and self._intensity_tuner.reference is not None:
                        reference_stats = self._intensity_tuner.reference["stats"]
                        ymin, ymax = reference_stats["p02"], reference_stats["p98"]
                    if ymax <= ymin:
                        ymin -= 1.0
                        ymax += 1.0
                    pad = 0.08 * max(1.0, ymax - ymin)
                    ax.set_ylim(ymin - pad, ymax + pad)
                    self._live_intensity_canvas.draw()
                    img = Image.fromarray(np.asarray(self._live_intensity_canvas.buffer_rgba()).copy())
                else:
                    img = Image.new("RGB", (width, height), "white")
                    draw = ImageDraw.Draw(img)
                    plot = (35, 15, width - 10, height - 30)
                    draw.rectangle(plot, outline=(160, 160, 160))
                    x = t - float(t[-1])
                    xmin, xmax = -float(self._live_intensity_window_s), 0.0
                    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
                    if ymax <= ymin:
                        ymin -= 1.0
                        ymax += 1.0
                    pts = []
                    for xv, yv in zip(x, y):
                        px = plot[0] + (float(xv) - xmin) / max(1e-9, xmax - xmin) * (plot[2] - plot[0])
                        py = plot[3] - (float(yv) - ymin) / max(1e-9, ymax - ymin) * (plot[3] - plot[1])
                        pts.append((int(round(px)), int(round(py))))
                    if len(pts) >= 2:
                        draw.line(pts, fill=(11, 79, 138), width=1)
                    draw.text((45, 2), "Live intensity, last 10 s", fill=(0, 0, 0))
                if y.size >= 2:
                    p2, p98 = np.nanpercentile(y, [2, 98])
                    fps = float(self._live_intensity_fps) if self._live_intensity_fps else 0.0
                    self._live_intensity_status_var.set(
                        f"{len(y)} samples | fps {fps:.1f} | p98-p2 {float(p98 - p2):.3f} {units}"
                    )
            photo = ImageTk.PhotoImage(img)
            self._live_intensity_plot_label.configure(image=photo)
            self._live_intensity_plot_ref = photo
        except Exception:
            if force:
                self._live_intensity_status_var.set("Intensity plot unavailable.")

    def _render_live_xy_traces(self, data) -> None:
        if Figure is None or FigureCanvas is None:
            self._live_intensity_status_var.set('Matplotlib is required for combined X/Y traces.')
            return
        if not hasattr(self,'_live_xy_trace_figure'):
            fig=Figure(figsize=(3.0,2.8),dpi=100)
            axes=fig.subplots(2,1,sharex=True)
            self._live_xy_trace_figure=fig
            self._live_xy_trace_axes=axes
            self._live_xy_trace_canvas=FigureCanvas(fig)
            self._live_xy_trace_lines=[ax.plot([],[],lw=.7,color=color)[0] for ax,color in zip(axes,('#147d99','#bc622c'))]
            for ax,name in zip(axes,('X','Y')):
                ax.set_ylabel(name,fontsize=8);ax.tick_params(labelsize=7);ax.grid(alpha=.2)
            axes[-1].set_xlabel('Time from now (s)',fontsize=7)
            fig.subplots_adjust(left=.23,right=.96,bottom=.16,top=.94,hspace=.18)
        times=np.array([p[0] for p in data],float)
        summaries=[]
        for j,(ax,line) in enumerate(zip(self._live_xy_trace_axes,self._live_xy_trace_lines)):
            values=np.array([p[j+2] if len(p)>j+2 else np.nan for p in data],float)
            valid=np.isfinite(values)
            line.set_data(*display_envelope(times-times[-1],values,columns=300))
            ax.set_xlim(-self._live_intensity_window_s,0)
            if valid.any():
                lo,hi=float(values[valid].min()),float(values[valid].max())
                pad=max(.01,.08*(hi-lo));ax.set_ylim(lo-pad,hi+pad)
                summaries.append(f"{('X','Y')[j]} SD {values[valid].std():.4f}")
        self._live_xy_trace_canvas.draw()
        self._live_intensity_plot_ref=ImageTk.PhotoImage(Image.fromarray(np.asarray(self._live_xy_trace_canvas.buffer_rgba()).copy()))
        self._live_intensity_plot_label.configure(image=self._live_intensity_plot_ref)
        self._live_intensity_status_var.set(f"{len(data)} native samples · "+' · '.join(summaries))


    def _set_live_zoom_center(
        self, center: Optional[tuple[float, float]], reset_xy: bool = False
    ) -> None:
        if center is None:
            self._update_live_zoom_center_label(None)
            return
        cx, cy = center
        new_center = (float(cx), float(cy))
        old_center = self._live_zoom_center
        self._live_zoom_center = new_center
        self._update_live_zoom_center_label(new_center)
        if reset_xy:
            changed = (
                old_center is None
                or abs(float(old_center[0]) - new_center[0]) > 0.5
                or abs(float(old_center[1]) - new_center[1]) > 0.5
            )
            if changed:
                self._live_xy_series = []
                self._live_xy_center_last = new_center

    def _sync_live_zoom_center_to_selected_spot(self, reset_xy: bool = False) -> bool:
        center = self._get_selected_spot_center(tracked=False)
        if center is None:
            self._update_live_zoom_center_label(self._live_zoom_center)
            return False
        self._set_live_zoom_center(center, reset_xy=reset_xy)
        return True

    def _update_live_zoom_center_label(self, center: Optional[tuple[float, float]] = None) -> None:
        if not hasattr(self, "_live_zoom_center_var"):
            return
        if center is None:
            self._live_zoom_center_var.set("Centre pixel: -")
            return
        try:
            cx, cy = center
            self._live_zoom_center_var.set(f"Centre pixel: x={float(cx):.1f}, y={float(cy):.1f}")
        except Exception:
            self._live_zoom_center_var.set("Centre pixel: -")

    def _start_live_feed(self, *, preserve_zoom: bool = False) -> None:
        if self._live_capture_running or self._fetch_busy or self._spotrec_running or self._spotrec_proc is not None:
            return
        if self._live_running or self._live_intensity_running:
            return
        exp_ms = self._parse_float(self._live_exp_ms_var.get())
        gain = self._parse_float(self._live_gain_var.get())
        if exp_ms is None or exp_ms <= 0.0:
            messagebox.showerror("Live feed", "Exposure time must be > 0 ms.")
            return
        if gain is None:
            gain = 0.0

        self._reset_live_tracking(keep_shift=False)
        if not preserve_zoom:
            self._sync_live_zoom_center_to_selected_spot(reset_xy=True)
        self._live_app = None
        self._live_queue = queue.Queue(maxsize=2)
        self._live_camera_error = None
        self._live_connections = []
        try:
            self.root.update_idletasks()
        except Exception:
            pass
        if self._live_left_frame is not None:
            try:
                w = max(100, int(self._live_left_frame.winfo_width()))
                h = max(100, int(self._live_left_frame.winfo_height()))
                self._live_left_frame.configure(width=w, height=h)
                self._live_left_frame.grid_propagate(False)
            except Exception:
                pass
        try:
            self._live_controller = CameraProcessController()
            self._live_app = self._live_controller
            error_signal, error_callback = self._live_controller.cam.error, self._live_on_error
            error_signal.connect(error_callback)
            self._live_connections.append((error_signal, error_callback))
            self._live_controller.open()
            if self._live_camera_error:
                raise RuntimeError(self._live_camera_error)
            self._live_controller.full_sensor()
            self._live_controller.set_timing(10.0, float(exp_ms))
            self._live_controller.set_gains(float(gain), None)
            self._live_controller.start()
            if self._live_camera_error:
                raise RuntimeError(self._live_camera_error)
            frame_signal, frame_callback = self._live_controller.cam.frame, self._live_on_frame
            frame_signal.connect(frame_callback)
            self._live_connections.append((frame_signal, frame_callback))
        except Exception as e:
            self._live_report_failure(e)
            return

        self._live_running = True
        if self._live_start_btn is not None:
            self._live_start_btn.state(["disabled"])
        if self._live_stop_btn is not None:
            self._live_stop_btn.state(["!disabled"])
        self._live_status_var.set("Waiting for camera frames…")
        self._live_tick()

    def _stop_live_feed(self) -> None:
        if not self._live_running and self._live_controller is None:
            if self._live_start_btn is not None:
                self._live_start_btn.state(["!disabled"])
            if self._live_stop_btn is not None:
                self._live_stop_btn.state(["disabled"])
            self._live_status_var.set("Live feed stopped")
            return

        self._live_running = False
        if self._live_after_id is not None:
            try:
                self.root.after_cancel(self._live_after_id)
            except Exception:
                pass
            self._live_after_id = None
        if self._live_controller is not None:
            # A failed open/start may never have connected the frame signal.
            # PySide warns (rather than raises) when disconnecting an absent slot.
            connections, self._live_connections = self._live_connections, []
            for signal, callback in reversed(connections):
                try:
                    signal.disconnect(callback)
                except Exception:
                    pass
            try:
                self._live_controller.stop()
            except Exception:
                pass
            try:
                self._live_controller.close()
            except Exception:
                pass
        self._live_controller = None
        if self._live_start_btn is not None:
            self._live_start_btn.state(["!disabled"])
        if self._live_stop_btn is not None:
            self._live_stop_btn.state(["disabled"])
        self._live_status_var.set("Live feed stopped")
        self._live_reset_xy_preview()
        if self._live_hist_label is not None and self._live_hist_blank_ref is not None:
            self._live_hist_label.configure(image=self._live_hist_blank_ref)
            self._live_hist_ref = self._live_hist_blank_ref
        self._live_hist_last_update_ts = 0.0
        self._live_hist_pixels = None
        self._live_mag_max_var.set("Magnifier max pixel: -")
        self._live_hist_mean_var.set("Image-wide mean: -")

    def _live_tick(self) -> None:
        if not self._live_running:
            return
        try:
            if self._live_app is not None:
                _dispatch_camera_events()
        except Exception:
            pass

        if not self._live_running:
            return

        if self._live_camera_error:
            self._live_report_failure(self._live_camera_error)
            return

        frame = None
        try:
            while True:
                frame = self._live_queue.get_nowait()
        except queue.Empty:
            pass

        if frame is not None and self._live_img_label is not None:
            self._live_status_var.set("Live frames received (10 fps requested)")
            try:
                if bool(getattr(self, "_live_background_subtract_enabled", False)):
                    frame = self._subtract_background_frame(frame, roi=None, base_dir=Path.cwd())
                # Compute XY before reducing camera precision or stretching the display.
                if self._live_zoom_center is not None:
                    self._live_update_xy_preview(frame, self._live_zoom_center)
                frame = preview_u8(frame)
                self._live_last_frame = frame
                self._update_live_tracking(frame)
                frame_display = self._apply_live_display_stretch(frame)
                frame_mean = float(np.mean(frame, dtype=np.float64)) if frame.size else float("nan")
                if np.isfinite(frame_mean):
                    self._live_hist_mean_var.set(f"Image-wide mean: {frame_mean:.2f} (8-bit)")
                else:
                    self._live_hist_mean_var.set("Image-wide mean: -")
                img = Image.fromarray(frame_display)
                try:
                    resample = Image.Resampling.BILINEAR
                    zoom_resample = Image.Resampling.NEAREST
                except Exception:
                    resample = Image.BILINEAR
                    zoom_resample = Image.NEAREST
                w = int(self._live_img_label.winfo_width())
                h = int(self._live_img_label.winfo_height())
                if w > 10 and h > 10:
                    src_w, src_h = img.size
                    scale = min(float(w) / float(src_w), float(h) / float(src_h))
                    disp_w = max(1, int(round(src_w * scale)))
                    disp_h = max(1, int(round(src_h * scale)))
                    img = img.resize((disp_w, disp_h), resample=resample)
                    self._live_disp_scale = scale
                    off_x = max(0, int((w - disp_w) // 2))
                    off_y = max(0, int((h - disp_h) // 2))
                    self._live_disp_offset = (off_x, off_y)

                    mag_on = bool(self._live_mag_enabled_var.get())
                    # Keep an RGB canvas so we can always draw spot overlays in color.
                    canvas_mode = "RGB"
                    canvas = Image.new(canvas_mode, (w, h), 0)
                    canvas.paste(img.convert("RGB"), (off_x, off_y))
                    draw = ImageDraw.Draw(canvas)
                    if self._live_zoom_center is not None:
                        try:
                            sel_x = int(round(float(off_x) + float(self._live_zoom_center[0]) * float(scale)))
                            sel_y = int(round(float(off_y) + float(self._live_zoom_center[1]) * float(scale)))
                            r_sel = 9
                            draw.ellipse(
                                [sel_x - r_sel, sel_y - r_sel, sel_x + r_sel, sel_y + r_sel],
                                outline=(0, 255, 0),
                                width=3,
                            )
                            bx0, by0, bx1, by1 = self._live_roi_bounds(frame.shape, self._live_zoom_center)
                            draw.rectangle([off_x + bx0 * scale, off_y + by0 * scale,
                                            off_x + bx1 * scale, off_y + by1 * scale],
                                           outline=(0, 220, 255), width=2)
                        except Exception:
                            pass
                    if mag_on:
                        z = self._parse_float(self._live_zoom_var.get())
                        zoom = float(z) if z and z > 0.1 else 1.0
                        zoom = max(1.0, zoom)
                        out_sz = int(self._live_zoom_output_px)
                        win = max(8, int(round(float(out_sz) / float(zoom))))
                        try:
                            win = max(win, self._normalised_roi_size(self._live_capture_roi_var.get()) + 8)
                        except (ValueError, OverflowError):
                            pass
                        win = min(win, int(src_w), int(src_h))
                        win = max(1, int(win))
                        cx, cy = None, None
                        if self._live_zoom_center is not None:
                            cx, cy = self._live_zoom_center
                        if cx is None or cy is None:
                            cx = src_w / 2.0
                            cy = src_h / 2.0
                        self._update_live_zoom_center_label((float(cx), float(cy)))
                        half = win // 2
                        x0 = int(round(cx)) - half
                        y0 = int(round(cy)) - half
                        x0 = max(0, min(int(src_w) - win, x0))
                        y0 = max(0, min(int(src_h) - win, y0))
                        x1 = x0 + win
                        y1 = y0 + win

                        draw = ImageDraw.Draw(canvas)
                        dx0 = int(round(off_x + x0 * scale))
                        dy0 = int(round(off_y + y0 * scale))
                        dx1 = int(round(off_x + x1 * scale))
                        dy1 = int(round(off_y + y1 * scale))
                        draw.rectangle([dx0, dy0, dx1, dy1], outline=(255, 0, 0), width=2)

                        if self._live_zoom_label is not None:
                            crop_arr = frame[y0:y1, x0:x1]
                            try:
                                crop_max = float(np.max(crop_arr)) if crop_arr.size else float("nan")
                            except Exception:
                                crop_max = float("nan")
                            if np.isfinite(crop_max):
                                self._live_mag_max_var.set(f"Magnifier max pixel: {crop_max:.0f}")
                            else:
                                self._live_mag_max_var.set("Magnifier max pixel: -")
                            crop_display = frame_display[y0:y1, x0:x1]
                            crop = Image.fromarray(crop_display).convert("RGB")
                            zoom_img = crop.resize((out_sz, out_sz), resample=zoom_resample)
                            try:
                                marker_x = ((float(cx) - float(x0)) / max(1.0, float(win))) * float(out_sz)
                                marker_y = ((float(cy) - float(y0)) / max(1.0, float(win))) * float(out_sz)
                                zx = int(round(marker_x))
                                zy = int(round(marker_y))
                                draw_zoom = ImageDraw.Draw(zoom_img)
                                bx0, by0, bx1, by1 = self._live_roi_bounds(frame.shape, (cx, cy))
                                roi_scale = float(out_sz) / win
                                draw_zoom.rectangle([(bx0-x0)*roi_scale, (by0-y0)*roi_scale,
                                                     (bx1-x0)*roi_scale, (by1-y0)*roi_scale],
                                                    outline=(0, 220, 255), width=2)
                                cross_r = 4
                                draw_zoom.line(
                                    [(zx - cross_r, zy), (zx + cross_r, zy)],
                                    fill=(255, 0, 0),
                                    width=1,
                                )
                                draw_zoom.line(
                                    [(zx, zy - cross_r), (zx, zy + cross_r)],
                                    fill=(255, 0, 0),
                                    width=1,
                                )
                            except Exception:
                                pass
                            zoom_photo = ImageTk.PhotoImage(zoom_img)
                            self._live_zoom_label.configure(image=zoom_photo)
                            self._live_zoom_label.image = zoom_photo
                            self._update_live_histogram(crop_arr, "Magnified image")
                    else:
                        if self._live_zoom_label is not None and self._live_zoom_blank_ref is not None:
                            self._live_zoom_label.configure(image=self._live_zoom_blank_ref)
                        if self._live_hist_label is not None and self._live_hist_blank_ref is not None:
                            self._live_hist_label.configure(image=self._live_hist_blank_ref)
                            self._live_hist_ref = self._live_hist_blank_ref
                            self._live_hist_last_update_ts = 0.0
                        self._live_mag_max_var.set("Magnifier max pixel: -")
                        self._live_hist_mean_var.set("Image-wide mean: -")

                    img = canvas

                photo = ImageTk.PhotoImage(img)
                self._live_img_label.configure(image=photo)
                self._live_img_ref = photo
            except Exception:
                pass

        self._live_after_id = self.root.after(50, self._live_tick)

    def _on_live_click(self, event) -> None:
        if self._live_intensity_running:
            self.bottom_var.set("Stop the analyser before selecting another region in the full view.")
            return
        if self._live_last_frame is None:
            return
        try:
            off_x, off_y = self._live_disp_offset
            scale = float(self._live_disp_scale) if self._live_disp_scale else 1.0
            x = float(event.x) - float(off_x)
            y = float(event.y) - float(off_y)
            if x < 0 or y < 0:
                return
            src_h, src_w = self._live_last_frame.shape
            fx = x / scale
            fy = y / scale
            if fx < 0 or fy < 0 or fx >= src_w or fy >= src_h:
                return
            if self._live_xy_frozen_active and self._live_xy_frozen_center is not None:
                fcx, fcy = self._live_xy_frozen_center
                if abs(float(fx) - float(fcx)) > 2.0 or abs(float(fy) - float(fcy)) > 2.0:
                    self._live_clear_captured_xy_freeze()
            self._set_live_zoom_center((float(fx), float(fy)), reset_xy=True)
            self._set_selected_center_override((float(fx), float(fy)), source="manual live")
            self._spotrec_center_offset = (0, 0)
            self._update_spotrec_label()
        except Exception:
            return

    def _update_spotrec_label(self) -> None:
        center = self._get_selected_spot_center(tracked=False)
        if center is None:
            self._spotrec_spot_var.set("Spot - / -")
            if self._spotrec_start_btn is not None and not self._spotrec_running:
                self._spotrec_start_btn.state(["disabled"])
            self._spotrec_update_preview()
            return

        if self._spot_centers:
            n = len(self._spot_centers)
            idx = max(0, min(int(self._spot_idx), n - 1))
            self._spotrec_spot_var.set(f"Spot {idx + 1} / {n}")
        else:
            self._spotrec_spot_var.set("Spot selected")

        if self._spotrec_start_btn is not None and not self._spotrec_running:
            self._spotrec_start_btn.state(["!disabled"])
        self._spotrec_update_preview()

    def _start_spotrec_preview_loop(self) -> None:
        if self._spotrec_preview_after_id is not None:
            return
        self._spotrec_preview_tick()

    def _stop_spotrec_preview_loop(self) -> None:
        if self._spotrec_preview_after_id is None:
            return
        try:
            self.root.after_cancel(self._spotrec_preview_after_id)
        except Exception:
            pass
        self._spotrec_preview_after_id = None

    def _spotrec_preview_tick(self) -> None:
        self._spotrec_preview_after_id = None
        try:
            if hasattr(self, "_notebook"):
                current = self._notebook.select()
                if current != str(getattr(self, "_spotrec_tab", "")):
                    return
        except Exception:
            return

        frame = None
        if self._spotrec_running and self._spotrec_preview_path is not None:
            try:
                p = Path(self._spotrec_preview_path)
                if p.exists():
                    mtime = p.stat().st_mtime
                    if self._spotrec_preview_mtime != mtime:
                        status_path = p.with_suffix(".json")
                        if status_path.exists():
                            self._spotrec_update_readback(json.loads(status_path.read_text(encoding="utf-8")))
                        arr = np.load(p, allow_pickle=False)
                        if arr is not None and getattr(arr, "ndim", 0) >= 2:
                            frame = np.asarray(arr)
                            self._spotrec_preview_mtime = mtime
                            self._spotrec_preview_last_frame = frame
            except Exception:
                pass
            if frame is None and self._spotrec_preview_last_frame is not None:
                frame = self._spotrec_preview_last_frame
        if frame is None and (not self._spotrec_running) and self._live_running and self._live_last_frame is not None:
            frame = self._live_last_frame
        if frame is None:
            self._spotrec_preview_label.configure(image="")
            self._spotrec_preview_after_id = self.root.after(
                int(self._spotrec_preview_interval_ms),
                self._spotrec_preview_tick,
            )
            return
        self._spotrec_update_preview(gray_frame=frame)
        self._spotrec_preview_after_id = self.root.after(
            int(self._spotrec_preview_interval_ms),
            self._spotrec_preview_tick,
        )

    def _spotrec_update_preview(self, gray_frame: Optional[np.ndarray] = None) -> None:
        if self._spotrec_preview_label is None:
            return
        center = self._get_selected_spot_center(tracked=False)
        source = gray_frame
        if source is None and not self._spotrec_running:
            source = self._live_last_frame if self._live_running else self._intensity_mean_frame
        if source is None and not self._spotrec_running and self.npy_frames is not None:
            source = self.npy_frames[0] if self.npy_has_frames_dim else self.npy_frames
        if center is None or source is None:
            self._spotrec_preview_label.configure(image="")
            return
        try:
            source = np.asarray(source)
            if source.ndim != 2:
                return
            if self._spotrec_running:
                # Hardware can widen a requested 14x14 ROI to e.g. 256x14.
                # Enlarge the exact analysis window, not the entire strip.
                meta = self._spotrec_roi_meta or {}
                size = int(meta.get("win_raw", 14))
                x0, y0, x1, y1 = self._frame_extraction_bounds(source.shape, meta, size)
                window = source[y0:y1, x0:x1]
                if window.size == 0:
                    return
                box = (0, 0, window.shape[1]-1, window.shape[0]-1)
                self._spotrec_preview_origin = None
                self._spotrec_preview_caption_var.set(
                    f"Recorded analysis window · {window.shape[1]} × {window.shape[0]} px\n"
                    "ROI locked during recording")
            else:
                self._spotrec_preview_caption_var.set("Click preview to move the ROI centre\n(shared with Live view)")
                size = self._normalised_roi_size(self._spotrec_size_var.get())
                win = max(31, size + 16)
                cx, cy = center
                x0, y0 = int(round(cx))-win//2, int(round(cy))-win//2
                window = self._extract_window(source, cx, cy, win)
                off_x, off_y = self._spotrec_center_offset
                request = self._roi_from_target_center((cx+off_x, cy+off_y), size)
                box = (request["x"]-x0, request["y"]-y0,
                       request["x"]-x0+request["w"]-1, request["y"]-y0+request["h"]-1)
                self._spotrec_preview_origin = (x0, y0)
            u8 = detect_spinners.to_u8_preview(window, lo_pct=0, hi_pct=99.5)
            display_size = 300
            scale = display_size / max(window.shape)
            image = Image.fromarray(u8).convert("RGB")
            image = image.resize((max(1, round(window.shape[1]*scale)), max(1, round(window.shape[0]*scale))), Image.Resampling.NEAREST)
            ImageDraw.Draw(image).rectangle(tuple(v*scale for v in box), outline=(0, 220, 255), width=2)
            self._spotrec_preview_display_scale = scale
            photo = ImageTk.PhotoImage(image)
            self._spotrec_preview_label.configure(image=photo)
            self._spotrec_preview_label.image = photo
        except (ValueError, OverflowError):
            self._spotrec_status_var.set("ROI must be 2–1024 sensor px; odd sizes round down.")

    def _set_spot_playback_enabled(self, enabled: bool) -> None:
        if self._spot_play_btn is None:
            return
        if enabled:
            self._spot_play_btn.configure(state=tk.NORMAL)
        else:
            self._spot_play_btn.configure(state=tk.DISABLED)

    def _on_spotrec_preview_click(self, event) -> None:
        if self._spotrec_running or self._spotrec_proc is not None:
            self._spotrec_status_var.set("Stop recording before moving its ROI; changes apply to the next recording.")
            return
        if self._get_selected_spot_center(tracked=False) is None:
            return
        scale = getattr(self, "_spotrec_preview_display_scale", 0)
        origin = getattr(self, "_spotrec_preview_origin", None)
        if scale <= 0 or origin is None:
            return
        center = (float(round(origin[0] + event.x/scale)), float(round(origin[1] + event.y/scale)))
        self._set_selected_center_override(center, source="manual live")
        # Apply the same sensor bounds used by Live view, then share the centre.
        center = self._get_selected_spot_center(tracked=False)
        self._set_selected_center_override(center, source="manual live")
        self._spotrec_center_offset = (0, 0)
        self._set_live_zoom_center(center, reset_xy=True)
        self._update_spotrec_label()

    def _spotrec_update_readback(self, data: dict) -> None:
        """Consume recorder readbacks without replacing the user's FPS request."""
        actual_fps = data.get("actual_fps")
        if actual_fps is not None:
            fps = float(actual_fps)
            if np.isfinite(fps) and fps > 0:
                self._spotrec_actual_fps = fps
                self._spotrec_timing_var.set(f"Actual FPS (camera): {fps:.1f}")
        roi = data.get("roi")
        meta = self._spotrec_roi_meta
        if isinstance(roi, dict) and isinstance(meta, dict):
            for key, camera_key in (("x", "OffsetX"), ("y", "OffsetY"), ("w", "Width"), ("h", "Height")):
                value = roi.get(camera_key, roi.get(key))
                if value is not None:
                    meta[key] = int(round(float(value)))
            meta["phase_x"] = int(meta.get("x", 0)) % 2
            meta["phase_y"] = int(meta.get("y", 0)) % 2
            self._spotrec_roi_info_var.set(
                f"Camera ROI: {meta.get('w', '?')} × {meta.get('h', '?')} px · "
                f"Analysis window: {meta.get('win_raw', '?')} × {meta.get('win_raw', '?')} px")
        count = data.get("count")
        if count is not None and self._spotrec_running:
            self._spotrec_status_var.set(f"Recording… frames={int(count):,}")

    def _spotrec_on_frame(self, arr_obj: object) -> None:
        if not self._spotrec_running:
            return
        try:
            frame16 = np.asarray(arr_obj, dtype=np.uint16, copy=True)
        except Exception:
            return
        # No frame dropping: record every frame.
        self._spotrec_frames.append(frame16)
        x, y, phi, intensity = self._spotrec_measure_frame(frame16)
        self._spotrec_xy_series.append((x, y))
        self._spotrec_phi_series.append(phi)
        self._spotrec_intensity_series.append(intensity)

    def _spotrec_on_timing(self, payload: object) -> None:
        try:
            d = dict(payload or {})
            rf = d.get("resulting_fps")
            if rf is None:
                rf = d.get("fps")
            if rf is not None:
                self._spotrec_update_readback({"actual_fps": rf})
        except Exception:
            return

    def _spotrec_compute_xy_phi(self, gray: np.ndarray) -> tuple[float, float, float]:
        meta = getattr(self, "_spotrec_roi_meta", None)
        win_raw = (meta or {}).get("win_raw", self._normalised_roi_size(self._spotrec_size_var.get()))
        return self._xy_phi_from_frame(gray=np.asarray(gray), roi_meta=meta, win_raw=int(win_raw))

    def _spotrec_measure_frame(self, gray):
        meta = self._spotrec_roi_meta or {}
        size = int(meta.get("win_raw", 14))
        x0, y0, x1, y1 = self._frame_extraction_bounds(gray.shape, meta, size)
        window = np.asarray(gray[y0:y1, x0:x1])
        mean = float(np.mean(window, dtype=np.float64)) if window.size else np.nan
        # Empty or completely dark channel pairs have no measurable anisotropy.
        grids = roi_channel_means(window, x0 % 2, y0 % 2)
        if any(not grid.size for grid in grids):
            return np.nan, np.nan, np.nan, mean
        i0, i90, i45, i135 = (np.mean(grid, dtype=np.float64) for grid in grids)
        if not np.isfinite([i0, i90, i45, i135]).all() or min(i0+i90, i45+i135) <= 0:
            return np.nan, np.nan, np.nan, mean
        x, y, phi = self._spotrec_compute_xy_phi(gray)
        return x, y, phi, mean

    def _spotrec_tick(self) -> None:
        if not self._spotrec_running:
            return
        try:
            if self._spotrec_app is not None:
                _dispatch_camera_events()
        except Exception:
            pass

        self._spotrec_status_var.set(f"Recording... frames={len(self._spotrec_phi_series)}")
        self._spotrec_after_id = self.root.after(30, self._spotrec_tick)

    def _start_spotrec(self) -> None:
        if self._live_capture_running or self._fetch_busy:
            messagebox.showinfo("Spot recording", "Finish the current capture before recording a spot.")
            return
        if self._spotrec_running or self._spotrec_proc is not None:
            return
        try:
            requested_roi = self._normalised_roi_size(self._spotrec_size_var.get())
        except (ValueError, OverflowError):
            messagebox.showerror("Spot recording", "ROI must be 2–1024 sensor pixels; odd sizes round down.")
            return
        center = self._get_selected_spot_center(tracked=False)
        if center is None:
            messagebox.showerror("Spot recording", "No spot selected.")
            return
        fps = self._parse_float(self._spotrec_fps_var.get())
        exp_ms = self._parse_float(self._spotrec_exp_ms_var.get())
        gain_analog = self._parse_float(self._spotrec_gain_analog_var.get())
        subtract_background = bool(self._spotrec_background_subtract_var.get())
        if fps is None or fps <= 0.0:
            messagebox.showerror("Spot recording", "Frame rate must be > 0.")
            return
        if exp_ms is None or exp_ms <= 0.0:
            messagebox.showerror("Spot recording", "Exposure time must be > 0 ms.")
            return
        if gain_analog is None or gain_analog < 0.0:
            messagebox.showerror("Spot recording", "Analogue gain must be >= 0.")
            return

        cx, cy = center
        # Ensure live feed is stopped so the camera is free.
        self._stop_live_intensity_analysis()
        self._stop_live_feed()
        preview_every = int(max(1, int(self._spotrec_preview_every)))
        off_x, off_y = self._spotrec_center_offset
        w_user = requested_roi
        self._spotrec_size_var.set(str(w_user))
        cx2 = float(cx) + float(off_x)
        cy2 = float(cy) + float(off_y)
        roi_req = self._roi_from_target_center(center=(cx2, cy2), roi_raw=int(w_user))
        x = int(roi_req["x"])
        y = int(roi_req["y"])
        w_cam = int(roi_req["w"])
        h_cam = int(roi_req["h"])
        w_user = int(roi_req["roi_raw"])

        out_dir = self._spotrec_save_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        out_path = capture_path(out_dir, "spotrec", self._capture_conditions_cache.get("filename_label", ""), timestamp=ts)
        preview_path = out_path.with_name(out_path.stem + "_preview.npy")
        stop_flag = out_path.with_suffix(".stop")
        try:
            stop_flag.unlink(missing_ok=True)
        except Exception:
            pass

        script = Path(__file__).resolve().parent / "fetch_frames.py"
        args = [
            sys.executable,
            str(script),
            "--out-dir",
            str(out_dir),
            "--out-path",
            str(out_path),
            "--roi",
            str(x),
            str(y),
            str(w_cam),
            str(h_cam),
            "--fps",
            str(float(fps)),
            "--exp-ms",
            str(float(exp_ms)),
            "--gain-analog",
            str(float(gain_analog)),
            "--stop-flag",
            str(stop_flag),
            "--preview-path",
            str(preview_path),
            "--preview-every",
            str(int(preview_every)),
            "--json",
            "--n-frames",
            "1000000",
        ]
        try:
            if subtract_background:
                args.extend(self._background_capture_args())
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as e:
            messagebox.showerror("Spot recording", f"Could not start recording: {e}")
            return

        self._spotrec_proc = proc
        self._spotrec_stop_flag = stop_flag
        self._spotrec_out_path = out_path
        self._spotrec_preview_path = preview_path
        self._spotrec_sound_meta = self._sound_metadata()
        self._spotrec_requested_meta = {
            "fps": float(fps),
            "exp_ms": float(exp_ms),
            "gain_analog": float(gain_analog),
            "gain_digital": 1.0,
            "roi_raw": int(w_user),
            "preview_every": int(preview_every),
            "background_subtract_requested": bool(subtract_background),
        }
        self._spotrec_preview_mtime = None
        self._spotrec_preview_every = int(preview_every)
        self._spotrec_preview_last_frame = None
        self._spotrec_roi_meta = {
            "x": int(x),
            "y": int(y),
            "w": int(w_cam),
            "h": int(h_cam),
            "cx": float(cx2),
            "cy": float(cy2),
            "off_x_start": int(off_x),
            "off_y_start": int(off_y),
            "win_raw": int(w_user),
            "phase_x": int(x) % 2,
            "phase_y": int(y) % 2,
        }
        self._spotrec_xy_series = []
        self._spotrec_phi_series = []
        self._spotrec_intensity_series = []
        self._spotrec_clear_plots("Recording… plots update after Stop recording.")
        self._spotrec_frames = []
        self._spotrec_actual_fps = None
        self._spotrec_timing_var.set("Actual FPS (camera): waiting for readback…")
        self._spotrec_roi_info_var.set("Camera ROI: waiting for readback…")
        self._spotrec_tmp_path = None
        if self._spotrec_discard_btn is not None:
            self._spotrec_discard_btn.state(["disabled"])

        self._spotrec_running = True
        if self._spotrec_start_btn is not None:
            self._spotrec_start_btn.state(["disabled"])
        if self._spotrec_stop_btn is not None:
            self._spotrec_stop_btn.state(["!disabled"])
        self._spotrec_status_var.set("Recording...")
        self._spotrec_progress_var.set("")

    def _stop_spotrec(self) -> None:
        if not self._spotrec_running:
            if self._spotrec_proc is None:
                if self._spotrec_start_btn is not None:
                    self._spotrec_start_btn.state(["!disabled"])
                if self._spotrec_stop_btn is not None:
                    self._spotrec_stop_btn.state(["disabled"])
            return

        self._spotrec_running = False
        if self._spotrec_stop_flag is not None:
            try:
                Path(self._spotrec_stop_flag).write_text("stop")
            except Exception:
                pass

        if self._spotrec_stop_btn is not None:
            self._spotrec_stop_btn.state(["disabled"])
        self._spotrec_status_var.set("Stopping...")

        proc = self._spotrec_proc
        stop_flag = self._spotrec_stop_flag

        def _clear_preview():
            # Keep the process reference until communicate() has confirmed exit;
            # it also prevents another acquisition opening the camera too early.
            self._spotrec_proc = None
            p = self._spotrec_preview_path
            self._spotrec_preview_path = None
            self._spotrec_preview_mtime = None
            self._spotrec_preview_last_frame = None
            if p:
                try:
                    Path(p).unlink(missing_ok=True)
                    Path(p).with_suffix(".json").unlink(missing_ok=True)
                except Exception:
                    pass

        def _wait_and_process():
            if proc is None:
                return
            try:
                out, err = proc.communicate()
            except Exception as e:
                self._ui_call(messagebox.showerror, "Spot recording", str(e))
                _clear_preview()
                return
            finally:
                # Do not remove the request while the recorder may still need
                # to read it. Also handles children that failed before capture.
                if stop_flag is not None and proc.poll() is not None:
                    try:
                        Path(stop_flag).unlink(missing_ok=True)
                    except OSError as e:
                        print(f"Could not remove stop flag {stop_flag}: {e}", file=sys.stderr)
                    self._spotrec_stop_flag = None
            if proc.returncode != 0:
                msg = _capture_error_message(err or out or "Recording failed.")
                self._ui_call(messagebox.showerror, "Spot recording", msg)
                self._ui_call(self._spotrec_status_var.set, "Recording failed.")
                self._ui_call(self._spotrec_progress_var.set, "")
                self._ui_call(self._update_spotrec_label)
                if self._spotrec_start_btn is not None:
                    self._ui_call(self._spotrec_start_btn.state, ["!disabled"])
                _clear_preview()
                return

            payload = (out or "").strip().splitlines()
            if not payload:
                self._ui_call(messagebox.showerror, "Spot recording", "No output from recorder.")
                if self._spotrec_start_btn is not None:
                    self._ui_call(self._spotrec_start_btn.state, ["!disabled"])
                _clear_preview()
                return
            try:
                data = json.loads(payload[-1])
                path = Path(str(data.get("path", "")))
                actual_fps = data.get("actual_fps")
                actual_fps = float(actual_fps) if actual_fps is not None else None
                roi = data.get("roi")
            except Exception as e:
                self._ui_call(messagebox.showerror, "Spot recording", f"Bad output: {e}")
                if self._spotrec_start_btn is not None:
                    self._ui_call(self._spotrec_start_btn.state, ["!disabled"])
                _clear_preview()
                return
            if not path.exists():
                self._ui_call(messagebox.showerror, "Spot recording", "Recording file missing.")
                if self._spotrec_start_btn is not None:
                    self._ui_call(self._spotrec_start_btn.state, ["!disabled"])
                _clear_preview()
                return

            try:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
            except Exception as e:
                self._ui_call(messagebox.showerror, "Spot recording", f"Could not load: {e}")
                if self._spotrec_start_btn is not None:
                    self._ui_call(self._spotrec_start_btn.state, ["!disabled"])
                _clear_preview()
                return

            def _apply_results():
                self._spotrec_update_readback({"actual_fps": actual_fps, "roi": roi})
                if self._spotrec_actual_fps is None:
                    self._spotrec_timing_var.set("Actual FPS unavailable · plot timing uses requested FPS")
                arr_use = self._strip_phase_marker_frame(arr, roi_meta=self._spotrec_roi_meta)
                xy_series = []
                phi_series = []
                intensity_series = []
                total = int(arr_use.shape[0]) if getattr(arr_use, "ndim", 0) >= 3 else 0
                step = max(1, total // 20) if total else 1
                for i in range(total):
                    frame = arr_use[i]
                    x, y, phi, intensity = self._spotrec_measure_frame(frame)
                    xy_series.append((x, y))
                    phi_series.append(phi)
                    intensity_series.append(intensity)
                    if (i + 1) % step == 0 or (i + 1) == total:
                        self._spotrec_progress_var.set(f"Analyzing {i+1}/{total}")
                        self.root.update_idletasks()
                self._spotrec_progress_var.set("Analysis complete")
                self._spotrec_status_var.set(f"Stopped. frames={total}")
                self._spotrec_xy_series = xy_series
                self._spotrec_phi_series = phi_series
                self._spotrec_intensity_series = intensity_series
                self._spotrec_background_applied = bool(data.get("background_subtracted", False))
                self._spotrec_tmp_path = path
                requested_meta = dict(getattr(self, "_spotrec_requested_meta", {}) or {})
                bg_meta = self._background_metadata(
                    bool(requested_meta.get("background_subtract_requested", False)),
                    actual=data.get("background_subtracted"),
                    profile_path=data.get("background_profile_path"),
                    profile_info=data,
                )
                self._write_recording_sidecar(
                    path,
                    recording_type="spotrec_magnified_roi",
                    requested=requested_meta,
                    actual={
                        "fps": actual_fps,
                        "frames": total,
                        "timing": data.get("timing"),
                        "gains": data.get("gains"),
                        "max_raw_value": data.get("max_raw_value"),
                        "max_saved_value": data.get("max_saved_value"),
                        "phase_marker_appended": data.get("phase_marker_appended"),
                    },
                    roi=dict(self._spotrec_roi_meta or {}),
                    rod_location={
                        "center_px": {
                            "x": float((self._spotrec_roi_meta or {}).get("cx", 0.0)),
                            "y": float((self._spotrec_roi_meta or {}).get("cy", 0.0)),
                        }
                    },
                    background=bg_meta,
                    sound=dict(getattr(self, "_spotrec_sound_meta", {}) or {}),
                    extra={
                        "xy_series_summary": recording_diagnostics.xy_summary(xy_series),
                        "diagnostic_plot_model": self._theta_models_from_r(0.0),
                        "diagnostic_plot_units": {"intensity": "mean saved ROI pixel; display = DN * 255/4095",
                                                  "angles": "degrees", "time": "frame index / camera FPS readback"},
                        "fetch_frames_output": data,
                        "source_frame_stack": self.video_path,
                    },
                )
                _clear_preview()
                if self._spotrec_discard_btn is not None:
                    self._spotrec_discard_btn.state(["!disabled"])
                self._spotrec_refresh_plots()
                self._update_spotrec_label()
                if self._spotrec_start_btn is not None:
                    self._spotrec_start_btn.state(["!disabled"])
                # Resume the live camera stream after spot recording completes.
                self._start_live_feed()
            self._ui_call(_apply_results)

        t = threading.Thread(target=_wait_and_process, daemon=True)
        t.start()

    def _spotrec_refresh_plots(self) -> None:
        if not len(self._spotrec_xy_series):
            return
        if self._spotrec_running or self._spotrec_proc is not None:
            return
        fps = self._spotrec_actual_fps
        if not fps or fps <= 0.0:
            fps = self._parse_float(self._spotrec_fps_var.get()) or 1.0
        model = self._theta_recon_lut(self._active_theta_medium_key())
        figures = recording_diagnostics.make_figures(
            self._spotrec_xy_series, self._spotrec_intensity_series, fps, model,
            spectrum_source=self._spotrec_spectrum_source_var.get(),
            background_subtracted=self._spotrec_background_applied)
        for key, figure in figures.items():
            photo = ImageTk.PhotoImage(self._mpl_fig_to_image(figure))
            self._spotrec_plot_labels[key].configure(image=photo)
            self._spotrec_plot_refs[key] = photo
            figure.clear()
        basis = "camera readback" if self._spotrec_actual_fps else "requested FPS fallback — timing unverified"
        self._spotrec_plot_info_var.set(
            f"{len(self._spotrec_xy_series):,} exposures · time = frame index / {fps:.3f} FPS ({basis}).\n"
            f"θ: {model['label']}, NA {model['na_hole']:.2f}–{model['na_out']:.2f}; r limit {model['r_max']:.3f}.\n"
            "Above-limit r is retained in r/XY; θ has gaps. Intensity uses the saved pixels in the same ROI.\n"
            "These plots do not automatically exclude sensor saturation; inspect recording quality before interpreting angles.")

    def _spotrec_clear_plots(self, message="No recording loaded."):
        for label in self._spotrec_plot_labels.values():
            label.configure(image="")
        self._spotrec_plot_refs.clear()
        self._spotrec_plot_info_var.set(message)

    def _spotrec_discard(self) -> None:
        if self._spotrec_tmp_path is None:
            return
        kept_name = Path(self._spotrec_tmp_path).name
        self._spotrec_tmp_path = None
        self._spotrec_xy_series = []
        self._spotrec_phi_series = []
        self._spotrec_intensity_series = []
        self._spotrec_clear_plots("Recording closed; saved file retained.")
        if self._spotrec_discard_btn is not None:
            self._spotrec_discard_btn.state(["disabled"])
        self._spotrec_status_var.set(f"Plots cleared; saved file kept: {kept_name}")

    def _on_smap_click(self, event) -> None:
        """
        Click a spot ring on the S-map overview to jump to that spot.
        Uses nearest-center selection with a radius gate.
        """
        if self._smap_canvas is None:
            return

        # Convert to canvas coordinates (accounts for scrolling).
        x = float(self._smap_canvas.canvasx(event.x))
        y = float(self._smap_canvas.canvasy(event.y))
        scale = self._smap_display_scale()
        if scale <= 0.0:
            return
        fx = x / scale
        fy = y / scale

        if self._manual_add_armed:
            self._manual_add_armed = False
            self._edit_manual_spot((fx, fy), remove=False)
            return
        centers = np.asarray(self._spot_centers, dtype=np.float32)
        if centers.ndim != 2 or centers.shape[1] != 2:
            return

        dx = centers[:, 0] - fx
        dy = centers[:, 1] - fy
        d2 = dx * dx + dy * dy
        i = int(np.argmin(d2))
        # Require click reasonably close to the ring (in full-res pixels).
        gate = float(self.S_MAP_RING_R) * 1.4
        if float(d2[i]) > gate * gate:
            return

        self._set_selected_center_override(None, source="analysis")
        self._spot_idx = i
        self._update_spot_view()
        self._rebuild_smap_overlay()

    @staticmethod
    def _normalised_roi_size(value) -> int:
        size = int(float(value))
        if not 2 <= size <= 1024:
            raise ValueError("ROI must be between 2 and 1024 sensor pixels.")
        return size - size % 2

    def _on_shared_roi_changed(self, *_args) -> None:
        if self._spotrec_running or self._spotrec_proc is not None:
            return  # The acquisition and its preview use the frozen start settings.
        if not self._live_intensity_running:
            self._live_reset_xy_preview()
        self._spotrec_update_preview(gray_frame=self._live_last_frame)

    def _apply_analyser_settings(self) -> None:
        if self._live_intensity_running:
            self._apply_magnifier_roi()

    def _apply_magnifier_roi(self) -> None:
        if self._spotrec_running or self._spotrec_proc is not None or self._live_capture_running:
            messagebox.showinfo("ROI", "Finish the current recording before changing ROI/settings.")
            return
        if (self._intensity_diagnostic.active or self._intensity_tuner.active is not None
                or (self._strobe_test is not None and self._strobe_test.active)):
            messagebox.showinfo("ROI", "Finish the diagnostic/tuning trial before changing ROI/settings.")
            return
        try:
            size = self._normalised_roi_size(self._live_capture_roi_var.get())
        except (ValueError, OverflowError):
            messagebox.showerror("ROI", "Enter an ROI size from 2 to 1024 sensor pixels; odd sizes round down.")
            return
        self._live_capture_roi_var.set(str(size))
        restart = self._live_intensity_running
        if restart:
            self._stop_live_intensity_analysis()
        self._live_clear_captured_xy_freeze()
        if restart:
            self._start_live_intensity_analysis()
        else:
            self._apply_live_settings()

    def _use_live_spot(self) -> None:
        if self._live_zoom_center is None:
            messagebox.showinfo("Spot", "Click a rod in the live image first.")
            return
        try:
            roi = self._normalised_roi_size(self._live_capture_roi_var.get())
        except (ValueError, OverflowError):
            messagebox.showerror("Spot", "Enter a valid ROI size before opening Spot recording.")
            return
        self._spotrec_size_var.set(str(roi))
        self._set_selected_center_override(self._live_zoom_center, source="manual live")
        self._spotrec_center_offset = (0, 0)
        self._update_spotrec_label()
        self._notebook.select(self._spotrec_tab)

    def _arm_add_spot(self) -> None:
        if self._analysis_detection_mode == moving_spots.MODE_NAME:
            messagebox.showinfo("Moving sample", "Inspect track candidates and adjust the motion settings. Manual fixed-centre additions are not used in this mode.")
            return
        self._manual_add_armed = not self._manual_add_armed
        self.bottom_var.set("Click the map to add a spot; press Add again to cancel." if self._manual_add_armed else "Add cancelled.")

    def _remove_manual_spot(self) -> None:
        if self._analysis_detection_mode == moving_spots.MODE_NAME:
            messagebox.showinfo("Moving sample", "Track exclusions are listed in Inspect stage / tracks. Change the motion settings and update analysis.")
            return
        if self._spot_centers:
            self._edit_manual_spot(self._spot_centers[self._spot_idx], remove=True)

    def _edit_manual_spot(self, point, remove: bool) -> None:
        if self._acquisition_busy() or not self._analysis_finished:
            messagebox.showinfo("Spots", "Wait until acquisition and loaded-file analysis finish before editing spots.")
            return
        if self._s_map is None or not self.video_path:
            return
        x, y = map(float, point)
        h, w = self._s_map.shape
        if not (0 <= x < w and 0 <= y < h):
            return
        path = self.video_path
        if not self._close_video():
            return
        edits = self._manual_spot_edits.setdefault(str(path), {"added": [], "removed": []})
        key, opposite = ("removed", "added") if remove else ("added", "removed")
        edits[opposite] = [p for p in edits[opposite] if np.hypot(x-p[0], y-p[1]) >= 3]
        if not any(np.hypot(x-p[0], y-p[1]) < 3 for p in edits[key]):
            edits[key].append((x, y))
        # Reuse the background analysis pipeline so channel arrays, ROI bounds,
        # plots and filtered lists are rebuilt together, never edited out of sync.
        self._load_source(path)
        self.bottom_var.set("Manual spot edit applied; rebuilding analysis. Edits last for this app session.")

    def _smap_preview_u8(self, s_map: np.ndarray) -> np.ndarray:
        """
        Display-oriented stretch for the overview S-map:
        percentile clip + mild gamma, to make faint dots visible without the full log stretch.
        """
        x = s_map.astype(np.float32, copy=False)
        finite = np.isfinite(x)
        if not finite.any():
            return np.zeros_like(x, dtype=np.uint8)

        # Treat exact zeros as background for visibility.
        nz = (x != 0.0) & finite
        vals = x[nz] if nz.any() else x[finite]
        if vals.size == 0:
            return np.zeros_like(x, dtype=np.uint8)

        # Narrower window to avoid over-stretching on-screen (keeps noise down).
        lo = float(np.percentile(vals, 15.0))
        hi = float(np.percentile(vals, 99.5))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.min(vals))
            hi = float(np.max(vals))
        if hi <= lo:
            return np.zeros_like(x, dtype=np.uint8)

        y = (x - lo) / (hi - lo)
        y = np.clip(y, 0.0, 1.0)
        gamma = float(self.S_MAP_DISPLAY_GAMMA)
        if gamma > 0.0 and gamma != 1.0:
            y = np.power(y, gamma)
        u8 = (y * 255.0 + 0.5).astype(np.uint8)
        u8[~finite] = 0
        u8[x == 0.0] = 0
        return u8

    def _smap_display_scale(self) -> float:
        # Small imported/synthetic fields should remain inspectable. Keep the
        # image, markers and click-to-sensor conversion on the identical scale.
        if self._s_map is None:
            return float(self.S_MAP_DISPLAY_SCALE)
        return max(float(self.S_MAP_DISPLAY_SCALE), min(2.0, 640.0 / max(self._s_map.shape)))

    def _set_smap_background(self) -> None:
        if self._smap_canvas is None or self._s_map is None:
            return
        u8 = self._smap_preview_u8(self._s_map)
        h, w = u8.shape
        scale = self._smap_display_scale()
        out_w = max(1, int(round(w * scale)))
        out_h = max(1, int(round(h * scale)))
        img = Image.fromarray(u8).resize((out_w, out_h), resample=Image.BILINEAR).convert("RGB")
        self._smap_bg_ref = ImageTk.PhotoImage(img)
        if self._smap_canvas_img_id is None:
            self._smap_canvas_img_id = self._smap_canvas.create_image(
                0, 0, anchor="nw", image=self._smap_bg_ref
            )
        else:
            self._smap_canvas.itemconfigure(self._smap_canvas_img_id, image=self._smap_bg_ref)
        self._smap_canvas.configure(scrollregion=(0, 0, out_w, out_h))

    def _rebuild_smap_overlay(self) -> None:
        if self._smap_canvas is None:
            return
        if self._smap_overlay_after_id is not None:
            try:
                self.root.after_cancel(self._smap_overlay_after_id)
            except Exception:
                pass
            self._smap_overlay_after_id = None
        # Clear old overlay items (keep background).
        for item_id in self._smap_spot_ring_ids:
            self._smap_canvas.delete(item_id)
        for item_id in self._smap_spot_text_ids:
            self._smap_canvas.delete(item_id)
        self._smap_spot_ring_ids = []
        self._smap_spot_text_ids = []

        if not self._spot_centers:
            return

        scale = self._smap_display_scale()
        r = float(self.S_MAP_RING_R) * scale
        # Build overlay incrementally to avoid UI freezes on many candidates.
        # Pop from the end for O(1) per element (order doesn't matter for rings).
        self._smap_overlay_pending = list(enumerate(self._spot_centers))

        def _tick():
            if self._smap_canvas is None:
                self._smap_overlay_after_id = None
                return
            batch = 100
            for _ in range(batch):
                if not self._smap_overlay_pending:
                    self._smap_overlay_after_id = None
                    return
                i, (cx, cy) = self._smap_overlay_pending.pop()
                x = float(cx) * scale
                y = float(cy) * scale
                color = "#00cc44" if i == int(self._spot_idx) else "#ff3333"
                ring_id = self._smap_canvas.create_oval(
                    x - r, y - r, x + r, y + r, outline=color, width=2
                )
                self._smap_spot_ring_ids.append(ring_id)
            self._smap_overlay_after_id = self.root.after(1, _tick)

        self._smap_overlay_after_id = self.root.after(1, _tick)

    def _extract_window(self, img: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
        if img.ndim != 2:
            raise ValueError("Expected 2D image for window extraction.")
        h, w = img.shape
        half = size // 2
        x = int(round(cx))
        y = int(round(cy))
        x0 = x - half
        x1 = x0 + size
        y0 = y - half
        y1 = y0 + size

        window = np.zeros((size, size), dtype=img.dtype)

        src_x0 = max(0, x0)
        src_x1 = min(w, x1)
        src_y0 = max(0, y0)
        src_y1 = min(h, y1)

        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return window

        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        window[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
        return window

    def _update_spot_bounds_intensity(self, raw_shape: tuple[int, int]) -> None:
        # Raw-window bounds for full-resolution local X/Y reconstruction.
        h, w = raw_shape
        win = max(2, int(round(self._spot_window_size)))
        if win % 2 != 0:
            win -= 1
        half = win // 2

        bounds: list[tuple[int, int, int, int]] = []
        for cx, cy in self._spot_centers_all:
            ix = int(round(cx))
            iy = int(round(cy))
            x0 = max(0, ix - half)
            y0 = max(0, iy - half)
            x1 = min(w, x0 + win)
            y1 = min(h, y0 + win)
            bounds.append((x0, x1, y0, y1))
        self._spot_bounds_int_all = bounds

    def _spot_xy_range_score(self, series: list[tuple[float, float]]) -> float:
        if not series:
            return float("-inf")
        arr = np.asarray(series, dtype=np.float32)
        if arr.size == 0:
            return float("-inf")
        x = arr[:, 0]
        y = arr[:, 1]
        range_x = float(np.max(x) - np.min(x))
        range_y = float(np.max(y) - np.min(y))
        return (range_x * range_x) + (range_y * range_y)

    def _spot_xy_max_axis_range(self, series: list[tuple[float, float]]) -> float:
        if not series:
            return float("-inf")
        arr = np.asarray(series, dtype=np.float32)
        if arr.size == 0:
            return float("-inf")
        x = arr[:, 0]
        y = arr[:, 1]
        range_x = float(np.max(x) - np.min(x))
        range_y = float(np.max(y) - np.min(y))
        return max(range_x, range_y)

    def _spot_center_key(self, center: tuple[float, float]) -> tuple[int, int]:
        cx, cy = center
        return (int(round(float(cx))), int(round(float(cy))))

    def _capture_auto_spot_series(
        self,
        center: tuple[float, float],
        n_frames: int,
        roi_raw: int,
        exp_ms: Optional[float],
    ) -> tuple[list[tuple[float, float]], list[float], Optional[float], int]:
        cx, cy = center
        roi_raw = max(2, int(roi_raw))
        if roi_raw % 2 != 0:
            roi_raw -= 1

        # Fixed FOV for auto inspection.
        w_cam = int(roi_raw)
        h_cam = int(roi_raw)
        x = int(round(float(cx))) - (w_cam // 2)
        y = int(round(float(cy))) - (h_cam // 2)
        if (x % 2) != 0:
            x -= 1
        if (y % 2) != 0:
            y -= 1
        x = max(0, x)
        y = max(0, y)

        out_dir = self._spotrec_save_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        token = f"{time.strftime('%Y%m%d-%H%M%S')}_{time.time_ns()}"
        key = self._spot_center_key(center)
        out_path = out_dir / f"auto_spot_{key[0]}_{key[1]}_{token}.npy"
        n_frames = max(1, int(n_frames))

        script = Path(__file__).resolve().parent / "fetch_frames.py"
        args = [
            sys.executable,
            str(script),
            "--out-dir",
            str(out_dir),
            "--out-path",
            str(out_path),
            "--roi",
            str(x),
            str(y),
            str(w_cam),
            str(h_cam),
            "--json",
            "--n-frames",
            str(n_frames),
            "--stop-after",
            str(n_frames),
            "--fps",
            str(float(self.AUTO_INSPECT_FPS)),
        ]
        # Use a fixed auto-inspection frame rate.
        if exp_ms is not None and float(exp_ms) > 0.0:
            args.extend(["--exp-ms", str(float(exp_ms))])

        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out, err = proc.communicate(timeout=300.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise RuntimeError((err or out or "Auto inspect capture timed out.").strip())

        if proc.returncode != 0:
            raise RuntimeError((err or out or "Auto inspect capture failed.").strip())

        payload = (out or "").strip().splitlines()
        if not payload:
            raise RuntimeError("Auto inspect recorder produced no output.")
        try:
            data = json.loads(payload[-1])
            path = Path(str(data.get("path", "")))
            actual_fps = data.get("actual_fps")
            actual_fps = float(actual_fps) if actual_fps is not None else None
            roi = data.get("roi")
        except Exception as e:
            raise RuntimeError(f"Auto inspect output parse failed: {e}")
        if not path.exists():
            raise RuntimeError("Auto inspect recording file missing.")

        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as e:
            raise RuntimeError(f"Auto inspect could not load capture: {e}")

        total = int(arr.shape[0]) if arr.ndim >= 3 else 0
        if total <= 0:
            return ([], [], actual_fps, 0)

        roi_meta = {
            "x": int(x),
            "y": int(y),
            "w": int(w_cam),
            "h": int(h_cam),
            "cx": float(cx),
            "cy": float(cy),
            "win_raw": int(roi_raw),
            "phase_x": int(x) % 2,
            "phase_y": int(y) % 2,
        }
        if isinstance(roi, dict):
            try:
                rx = roi.get("OffsetX", roi.get("x"))
                ry = roi.get("OffsetY", roi.get("y"))
                rw = roi.get("Width", roi.get("w"))
                rh = roi.get("Height", roi.get("h"))
                if rx is not None:
                    roi_meta["x"] = int(round(float(rx)))
                if ry is not None:
                    roi_meta["y"] = int(round(float(ry)))
                if rw is not None:
                    roi_meta["w"] = int(round(float(rw)))
                if rh is not None:
                    roi_meta["h"] = int(round(float(rh)))
                roi_meta["phase_x"] = int(roi_meta.get("x", 0)) % 2
                roi_meta["phase_y"] = int(roi_meta.get("y", 0)) % 2
            except Exception:
                pass

        arr = self._strip_phase_marker_frame(arr, roi_meta=roi_meta)
        total = int(arr.shape[0]) if getattr(arr, "ndim", 0) >= 3 else 0
        xy_series: list[tuple[float, float]] = []
        phi_series: list[float] = []
        win_raw = int(roi_meta.get("win_raw", roi_raw))
        win_raw = max(1, int(win_raw))
        win = max(1, int(round(win_raw / 2.0)))
        if win % 2 == 0:
            win += 1
        half = win // 2
        px = int(roi_meta.get("phase_x", int(roi_meta.get("x", 0)) % 2)) % 2
        py = int(roi_meta.get("phase_y", int(roi_meta.get("y", 0)) % 2)) % 2
        cx_rel = float(roi_meta.get("cx", cx)) - float(roi_meta.get("x", x))
        cy_rel = float(roi_meta.get("cy", cy)) - float(roi_meta.get("y", y))
        cx_i = int(round(cx_rel / 2.0))
        cy_i = int(round(cy_rel / 2.0))

        for i in range(total):
            g = arr[i]
            if g.ndim != 2:
                g = g[..., 0]
            I90 = g[py::2, px::2]
            I45 = g[py::2, (1 - px) :: 2]
            I135 = g[(1 - py) :: 2, px::2]
            I0 = g[(1 - py) :: 2, (1 - px) :: 2]

            ih, iw = I0.shape
            if ih <= 0 or iw <= 0:
                continue
            x0 = max(0, cx_i - half)
            x1 = min(iw, cx_i + half + 1)
            y0 = max(0, cy_i - half)
            y1 = min(ih, cy_i + half + 1)

            a0 = I0[y0:y1, x0:x1]
            a90 = I90[y0:y1, x0:x1]
            a45 = I45[y0:y1, x0:x1]
            a135 = I135[y0:y1, x0:x1]
            x_v, y_v, phi_v = self._xy_phi_from_channel_windows(
                a0=a0, a45=a45, a135=a135, a90=a90
            )
            xy_series.append((float(x_v), float(y_v)))
            phi_series.append(float(phi_v))

        return (xy_series, phi_series, actual_fps, len(phi_series))

    def _auto_inspect_top_spots(self) -> int:
        with self._analysis_lock:
            spots = list(self._spot_centers[: int(self.AUTO_INSPECT_TOP_N)])
        if not spots:
            return 0

        exp_ms = float(self.ROI_EXPOSURE_MS_DEFAULT)
        n_frames = int(self.AUTO_INSPECT_FRAMES)
        roi_raw = int(self.AUTO_INSPECT_ROI_RAW)
        total = len(spots)
        updated = 0
        self._ui_call(
            self.bottom_var.set,
            f"Auto inspect: {total} spot(s), {n_frames} frame(s) each, ROI {roi_raw}x{roi_raw}.",
        )

        for i, center in enumerate(spots, start=1):
            self._ui_call(self.bottom_var.set, f"Auto inspect {i}/{total} in progress...")
            try:
                xy, phi, fps, n = self._capture_auto_spot_series(
                    center=center,
                    n_frames=n_frames,
                    roi_raw=roi_raw,
                    exp_ms=exp_ms,
                )
            except Exception as e:
                _append_timing_log(f"[SpotAnalysis] Auto inspect spot {i}/{total} failed: {e}")
                continue
            if not xy or not phi or n <= 0:
                continue
            key = self._spot_center_key(center)
            with self._analysis_lock:
                self._spot_inspect_overrides[key] = {
                    "xy": list(xy),
                    "phi": list(phi),
                    "fps": float(fps) if fps is not None and fps > 0.0 else None,
                }
                # Invalidate cached plots so UI redraw picks up improved series immediately.
                self._spot_view_cache = []
            updated += 1
            if fps is not None and fps > 0.0:
                msg = f"Auto inspect {i}/{total}: {n} frames at {float(fps):.1f} fps."
            else:
                msg = f"Auto inspect {i}/{total}: {n} frames."
            self._ui_call(self.bottom_var.set, msg)
            self._ui_call(self._update_spot_view)

        if updated > 0:
            self._ui_call(self.bottom_var.set, f"Auto inspect complete: updated {updated}/{total} spots.")
        else:
            self._ui_call(self.bottom_var.set, "Auto inspect complete: no spots updated.")
        return updated

    def _start_auto_inspect_async(self) -> bool:
        with self._auto_inspect_start_lock:
            if self._auto_inspect_running:
                self._ui_call(self.bottom_var.set, "Auto inspect already running.")
                return False
            with self._analysis_lock:
                has_spots = bool(self._spot_centers)
            if not has_spots:
                self._ui_call(self.bottom_var.set, "Auto inspect: no spots available.")
                return False
            self._auto_inspect_running = True

        def _worker():
            t_auto = time.perf_counter()
            try:
                self._auto_inspect_top_spots()
            finally:
                _append_timing_log(f"[SpotAnalysis] Auto inspect: {time.perf_counter() - t_auto:.3f}s")
                with self._auto_inspect_start_lock:
                    self._auto_inspect_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def _sort_spots_by_xy_range(self) -> None:
        if not self._spot_centers or not self._spot_xy_series:
            return
        scores = [self._spot_xy_range_score(series) for series in self._spot_xy_series]
        if all(score == float("-inf") for score in scores):
            return
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        self._spot_centers = [self._spot_centers[i] for i in indices]
        self._spot_xy_series = [self._spot_xy_series[i] for i in indices]
        if self._spot_phi_series:
            self._spot_phi_series = [self._spot_phi_series[i] for i in indices]
        self._spot_idx = 0
        # Reset caches since ordering changed.
        self._spot_window_cache = [None for _ in self._spot_centers]
        self._spot_window_cache_size = int(self._spot_window_size)
        self._spot_view_cache = [
            {
                "spot_u8": None,
                "spot_win": None,
                "phi_len": None,
                "xy_len": None,
                "fft": None,
                "phi": None,
                "xy": None,
                "dir_len": None,
                "dir_psd": None,
                "dir_hand": None,
                "dir_B": None,
            }
            for _ in self._spot_centers
        ]

    def _append_xy_from_frame(self, gray: np.ndarray) -> None:
        # Compute per-spot X/Y using full-resolution sliding 2x2 reconstruction.
        if (not self._spot_bounds_int_all) or (
            len(self._spot_bounds_int_all) != len(self._spot_centers_all)
        ):
            self._update_spot_bounds_intensity(gray.shape)

        for i, (x0, x1, y0, y1) in enumerate(self._spot_bounds_int_all):
            try:
                raw_win = np.asarray(gray[y0:y1, x0:x1])
                x, y, phi, _ = self._xy_phi_stats_from_raw_window(
                    raw_win, origin_x=int(x0), origin_y=int(y0)
                )
                self._spot_xy_series_all[i].append((float(x), float(y)))
                self._spot_phi_series_all[i].append(float(phi))
            except Exception:
                continue

    def _append_xy_frame(self, gray: np.ndarray, frame_idx: int) -> None:
        # Compute per-frame XY/phi for all candidates, but avoid holding the analysis lock
        # across the expensive per-spot mean computations (this can freeze the UI).
        with self._analysis_lock:
            if not self._spot_centers_all:
                return
            if self._xy_frames_processed >= frame_idx:
                return
            if (not self._spot_bounds_int_all) or (
                len(self._spot_bounds_int_all) != len(self._spot_centers_all)
            ):
                self._update_spot_bounds_intensity(gray.shape)
            bounds = list(self._spot_bounds_int_all)
            xy_series_all = self._spot_xy_series_all
            phi_series_all = self._spot_phi_series_all

        vals: list[tuple[float, float, float]] = []
        for (x0, x1, y0, y1) in bounds:
            try:
                raw_win = np.asarray(gray[y0:y1, x0:x1])
                x, y, phi, _ = self._xy_phi_stats_from_raw_window(
                    raw_win, origin_x=int(x0), origin_y=int(y0)
                )
                vals.append((float(x), float(y), phi))
            except Exception:
                vals.append((0.0, 0.0, 0.0))

        with self._analysis_lock:
            # If analysis was reset while we were computing, drop this frame's update.
            if self._spot_xy_series_all is not xy_series_all:
                return
            if self._xy_frames_processed >= frame_idx:
                return
            n = min(len(vals), len(xy_series_all), len(phi_series_all))
            for i in range(n):
                x, y, phi = vals[i]
                xy_series_all[i].append((x, y))
                phi_series_all[i].append(phi)
            self._xy_frames_processed = frame_idx
            self._phi_frames_processed = frame_idx

    def _init_spot_analysis(
        self,
        s_map_full: np.ndarray,
        s_map_int: np.ndarray,
        centers_full: list[tuple[float, float]],
        seed_frames: bool = True,
        sort_centers: bool = True,
    ) -> None:
        # Sort spots by S value (descending) so "Spot 1" is the strongest candidate.
        if sort_centers and s_map_int is not None and centers_full:
            scored: list[tuple[float, tuple[float, float]]] = []
            h_int, w_int = s_map_int.shape
            h_full, w_full = s_map_full.shape
            sx = (float(w_int - 1) / float(max(1, w_full - 1))) if w_int > 1 else 0.0
            sy = (float(h_int - 1) / float(max(1, h_full - 1))) if h_int > 1 else 0.0
            for cx, cy in centers_full:
                ix = int(round(float(cx) * sx))
                iy = int(round(float(cy) * sy))
                if 0 <= ix < w_int and 0 <= iy < h_int:
                    s_val = float(s_map_int[iy, ix])
                else:
                    s_val = float("-inf")
                scored.append((s_val, (cx, cy)))
            scored.sort(key=lambda t: t[0], reverse=True)
            centers_full = [c for _s, c in scored]

        self._s_map = s_map_full
        self._s_map_int = s_map_int
        self._spot_centers_all = centers_full
        self._spot_centers = list(centers_full)
        self._spot_inspect_overrides = {}
        self._spot_idx = 0
        self._spot_window_cache = [None for _ in centers_full]
        self._spot_window_cache_size = int(self._spot_window_size)
        self._spot_view_cache = [
            {
                "spot_u8": None,
                "spot_win": None,
                "phi_len": None,
                "xy_len": None,
                "fft": None,
                "phi": None,
                "xy": None,
                "dir_len": None,
                "dir_psd": None,
                "dir_hand": None,
                "dir_B": None,
            }
            for _ in centers_full
        ]
        with self._analysis_lock:
            self._spot_phi_series_all = [[] for _ in centers_full]
            self._spot_phi_series = list(self._spot_phi_series_all)
            self._phi_frames_processed = 0
            self._spot_xy_series_all = [[] for _ in centers_full]
            self._spot_xy_series = list(self._spot_xy_series_all)
            self._xy_frames_processed = 0

        # Seed XY+phi using already-available frames.
        # - AVI: from cached decoded frames.
        # - NPY: replay the first S-map frames from the on-disk array (no caching).
        with self._gray_lock:
            gray_frames = list(self._gray_frames)

        seed_kind = None
        seed_count = 0
        if seed_frames and centers_full and gray_frames:
            seed_kind = "list"
            seed_count = len(gray_frames)
        elif seed_frames and centers_full and (self.source_kind == "npy") and self.npy_frames is not None and self.npy_has_frames_dim:
            seed_kind = "npy"
            seed_count = int(min(int(self._st2_frames), int(self.frame_count)))

        if centers_full and seed_kind and seed_count > 0:
            raw_shape = gray_frames[0].shape if gray_frames else self._source_shape
            if raw_shape is None:
                return
            with self._analysis_lock:
                self._spot_xy_series_all = [[] for _ in centers_full]
                self._spot_xy_series = list(self._spot_xy_series_all)
                self._xy_frames_processed = 0
                self._spot_phi_series_all = [[] for _ in centers_full]
                self._spot_phi_series = list(self._spot_phi_series_all)
                self._phi_frames_processed = 0
                self._update_spot_bounds_intensity(tuple(raw_shape))

                used = 0
                if seed_kind == "list":
                    for t in range(seed_count):
                        if self.stop_event.is_set():
                            return
                        try:
                            self._append_xy_from_frame(gray_frames[t])
                        except Exception:
                            continue
                        used += 1
                else:
                    # NPY replay (first seed_count frames)
                    for t in range(seed_count):
                        if self.stop_event.is_set():
                            return
                        gray = _to_gray_u8(self.npy_frames[t])
                        if gray is None:
                            break
                        try:
                            self._append_xy_from_frame(gray)
                        except Exception:
                            continue
                        used += 1

                self._xy_frames_processed = used
                self._phi_frames_processed = used

        if self._analysis_detection_mode == "Time variation":
            self._sort_spots_by_xy_range()
        # Refresh the overview image + overlay on the UI thread.
        self._ui_call(self._set_smap_background)
        self._ui_call(self._rebuild_smap_overlay)


    def _make_fft_image(self, phi_series: list[float], fps: float) -> Image.Image:
        width = 300
        height = self._spot_window_size * self._spot_scale
        margin_left = 36
        margin_right = 10
        margin_top = 10
        margin_bottom = 28
        plot_w = max(1, width - margin_left - margin_right)
        plot_h = max(1, height - margin_top - margin_bottom)
        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        x0 = margin_left
        y0 = margin_top
        x1 = margin_left + plot_w - 1
        y1 = margin_top + plot_h - 1
        draw.line([(x0, y1), (x1, y1)], fill=(0, 0, 0))
        draw.line([(x0, y0), (x0, y1)], fill=(0, 0, 0))

        use_fps = float(fps) if fps and fps > 0.0 else 1.0
        unit_label = "Hz" if fps and fps > 0.0 else "cycles/frame"

        if len(phi_series) < 2:
            draw.text((margin_left + 4, margin_top + 4), "Waiting for frames", fill=(0, 0, 0))
            draw.text((margin_left + 4, height - margin_bottom + 6), f"freq ({unit_label})", fill=(0, 0, 0))
            draw.text((4, margin_top), "amp", fill=(0, 0, 0))
            return img

        arr = np.array(phi_series, dtype=np.float32)
        arr = arr - float(arr.mean())
        mag = np.abs(np.fft.rfft(arr))
        if mag.size == 0:
            return img
        mag[0] = 0.0
        max_mag = float(np.max(mag))
        if max_mag <= 0.0:
            return img
        mag = mag / max_mag

        freqs = np.fft.rfftfreq(arr.size, d=1.0 / use_fps)
        f_max = float(freqs[-1]) if freqs.size else 0.0

        last = None
        for x in range(plot_w):
            if mag.size == 1:
                idx = 0
            else:
                idx = int(round(x * (mag.size - 1) / (plot_w - 1)))
            y = y1 - int(mag[idx] * (plot_h - 1))
            pt = (x0 + x, y)
            if last is not None:
                draw.line([last, pt], fill=(0, 0, 0))
            last = pt

        ticks = [0.0, f_max * 0.5, f_max]
        for f in ticks:
            if f_max > 0.0:
                tx = x0 + int(round((f / f_max) * (plot_w - 1)))
            else:
                tx = x0
            draw.line([(tx, y1), (tx, y1 + 4)], fill=(0, 0, 0))
            draw.text((tx - 6, y1 + 6), f"{f:.2f}", fill=(0, 0, 0))

        draw.text((margin_left + 4, height - margin_bottom + 6), f"freq ({unit_label})", fill=(0, 0, 0))
        draw.text((4, margin_top), "amp", fill=(0, 0, 0))
        return img

    def _make_phi_plot_image(self, phi_series: list[float], fps: float) -> Image.Image:
        width = 300
        height = 140
        margin_left = 36
        margin_right = 10
        margin_top = 10
        margin_bottom = 28
        plot_w = max(1, width - margin_left - margin_right)
        plot_h = max(1, height - margin_top - margin_bottom)
        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        x0 = margin_left
        y0 = margin_top
        x1 = margin_left + plot_w - 1
        y1 = margin_top + plot_h - 1
        draw.line([(x0, y1), (x1, y1)], fill=(0, 0, 0))
        draw.line([(x0, y0), (x0, y1)], fill=(0, 0, 0))

        use_fps = float(fps) if fps and fps > 0.0 else 1.0
        unit_label = "s" if fps and fps > 0.0 else "frames"

        if len(phi_series) < 2:
            draw.text((margin_left + 4, margin_top + 4), "Waiting for frames", fill=(0, 0, 0))
            draw.text((margin_left + 4, height - margin_bottom + 6), f"time ({unit_label})", fill=(0, 0, 0))
            draw.text((4, margin_top), "phi (rad)", fill=(0, 0, 0))
            return img

        arr = np.array(phi_series, dtype=np.float32)
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        if max_v == min_v:
            max_v = min_v + 1.0

        last = None
        n = arr.size
        for x in range(plot_w):
            if n == 1:
                idx = 0
            else:
                idx = int(round(x * (n - 1) / (plot_w - 1)))
            val = arr[idx]
            y = y1 - int(((val - min_v) / (max_v - min_v)) * (plot_h - 1))
            pt = (x0 + x, y)
            if last is not None:
                draw.line([last, pt], fill=(0, 0, 0))
            last = pt

        t_max = (n - 1) / use_fps
        ticks = [0.0, t_max * 0.5, t_max]
        for t in ticks:
            if t_max > 0.0:
                tx = x0 + int(round((t / t_max) * (plot_w - 1)))
            else:
                tx = x0
            draw.line([(tx, y1), (tx, y1 + 4)], fill=(0, 0, 0))
            draw.text((tx - 6, y1 + 6), f"{t:.2f}", fill=(0, 0, 0))

        for val in (min_v, max_v):
            if max_v > min_v:
                ty = y1 - int(((val - min_v) / (max_v - min_v)) * (plot_h - 1))
            else:
                ty = y1
            draw.line([(x0 - 4, ty), (x0, ty)], fill=(0, 0, 0))
            draw.text((2, ty - 6), f"{val:.2f}", fill=(0, 0, 0))

        draw.text((margin_left + 4, height - margin_bottom + 6), f"time ({unit_label})", fill=(0, 0, 0))
        draw.text((4, margin_top), "phi (rad)", fill=(0, 0, 0))
        return img

    def _make_xy_scatter_image(
        self,
        xy_series: list[tuple[float, float]],
        ring_score: Optional[float] = None,
        ring_thr: Optional[float] = None,
    ) -> Image.Image:
        width = 300
        height = 300
        margin_left = 36
        margin_right = 10
        margin_top = 20
        margin_bottom = 28
        plot_w = max(1, width - margin_left - margin_right)
        plot_h = max(1, height - margin_top - margin_bottom)
        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        x0 = margin_left
        y0 = margin_top
        x1 = margin_left + plot_w - 1
        y1 = margin_top + plot_h - 1
        draw.line([(x0, y1), (x1, y1)], fill=(0, 0, 0))
        draw.line([(x0, y0), (x0, y1)], fill=(0, 0, 0))

        title = "X=(I0-I90)/(I0+I90)  Y=(I45-I135)/(I45+I135)"
        if ring_score is not None and ring_thr is not None:
            title = f"{title}  ring={ring_score:.2f} (min {ring_thr:.2f})"
        draw.text((margin_left, 2), title, fill=(0, 0, 0))

        # Axis range is naturally [-1, 1] for normalized differences.
        def px(v: float) -> int:
            vv = max(-1.0, min(1.0, float(v)))
            return x0 + int(round(((vv + 1.0) / 2.0) * (plot_w - 1)))

        def py(v: float) -> int:
            vv = max(-1.0, min(1.0, float(v)))
            return y1 - int(round(((vv + 1.0) / 2.0) * (plot_h - 1)))

        # Draw axes at 0.
        zx = px(0.0)
        zy = py(0.0)
        draw.line([(zx, y0), (zx, y1)], fill=(210, 210, 210))
        draw.line([(x0, zy), (x1, zy)], fill=(210, 210, 210))

        for (xv, yv) in xy_series:
            draw.point((px(xv), py(yv)), fill=(0, 0, 0))

        # Tick labels
        draw.text((x0 - 10, y1 + 6), "-1", fill=(0, 0, 0))
        draw.text((zx - 6, y1 + 6), "0", fill=(0, 0, 0))
        draw.text((x1 - 12, y1 + 6), "1", fill=(0, 0, 0))

        draw.text((2, y1 - 6), "-1", fill=(0, 0, 0))
        draw.text((2, zy - 6), "0", fill=(0, 0, 0))
        draw.text((2, y0 - 6), "1", fill=(0, 0, 0))

        draw.text((margin_left + plot_w // 2 - 6, height - margin_bottom + 6), "X", fill=(0, 0, 0))
        draw.text((4, margin_top + plot_h // 2 - 6), "Y", fill=(0, 0, 0))

        return img

    def _mpl_fig_to_image(self, fig: "Figure") -> Image.Image:
        canvas = FigureCanvas(fig)
        canvas.draw()
        w, h = canvas.get_width_height()
        if hasattr(canvas, "tostring_rgb"):
            raw = canvas.tostring_rgb()
            buf = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        else:
            raw = canvas.buffer_rgba()
            buf = np.asarray(raw, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
        return Image.fromarray(buf)

    def _spotrec_brownian_metrics(self, phi_series: list[float], fs: float) -> Optional[dict]:
        # Kept for callers; the diagnostic no longer assigns a Brownian verdict.
        return recording_diagnostics.angular_msd(phi_series, fs)

    def _directionality_metrics(
        self, xy_series: list[tuple[float, float]], fps: float
    ) -> Optional[dict]:
        """
        Compute two-sided PSD of Z=X+iY and directionality index B.
        Integration bounds are symmetric:
          P- = sum_{f<0} PSD(f)
          P+ = sum_{f>0} PSD(f)
        i.e. (-inf..0) and (0..inf) within Welch's available band.
        Returns None if the series is too short or PSD cannot be computed.
        """
        if len(xy_series) < int(self.MIN_DIR_FRAMES):
            return None

        arr = np.asarray(xy_series, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            return None

        x = arr[:, 0]
        y = arr[:, 1]
        z = x.astype(np.complex64) + 1j * y.astype(np.complex64)

        fs = float(fps) if fps and fps > 0.0 else 1.0
        nperseg = int(min(256, len(z)))
        if nperseg < 8:
            return None
        noverlap = nperseg // 2

        freqs, psd = _safe_welch(z, fs=fs, nperseg=nperseg, noverlap=noverlap)
        freqs = np.asarray(freqs, dtype=np.float64)
        psd = np.asarray(psd, dtype=np.float64)
        if freqs.size == 0 or psd.size == 0:
            return None

        # Sort by frequency for plotting/band selection.
        order = np.argsort(freqs)
        freqs = freqs[order]
        psd = psd[order]

        # Rotation frequency estimate: peak on positive side excluding DC region.
        dc_ex = float(getattr(self, "DIR_EXCLUDE_DC_HZ", 0.0))
        mpos = (freqs > max(0.0, dc_ex)) & np.isfinite(psd)
        if not np.any(mpos):
            mpos = (freqs > 0.0) & np.isfinite(psd)
        f0 = None
        if np.any(mpos):
            idxs = np.where(mpos)[0]
            i_peak = int(idxs[np.argmax(psd[idxs])])
            f0 = float(freqs[i_peak])

        p_plus = float(np.sum(psd[(freqs > 0.0) & np.isfinite(psd)]))
        p_minus = float(np.sum(psd[(freqs < 0.0) & np.isfinite(psd)]))

        eps = 1e-18
        b = (p_plus - p_minus) / (p_plus + p_minus + eps)

        # Optional handedness spectrum via cross spectral density.
        try:
            freqs_xy, pxy = _safe_csd(x, y, fs=fs, nperseg=nperseg, noverlap=noverlap)
            freqs_xy = np.asarray(freqs_xy, dtype=np.float64)
            pxy = np.asarray(pxy, dtype=np.complex128)
            order2 = np.argsort(freqs_xy)
            freqs_xy = freqs_xy[order2]
            hand = np.imag(pxy[order2])
        except Exception:
            freqs_xy = np.asarray([], dtype=np.float64)
            hand = np.asarray([], dtype=np.float64)

        return {
            "fs": fs,
            "nperseg": nperseg,
            "freqs": freqs,
            "psd": psd,
            "f0": float(f0) if f0 is not None else None,
            "freq_limit_pos": float(np.max(freqs[freqs > 0.0])) if np.any(freqs > 0.0) else 0.0,
            "freq_limit_neg": float(np.max(np.abs(freqs[freqs < 0.0]))) if np.any(freqs < 0.0) else 0.0,
            "p_plus": p_plus,
            "p_minus": p_minus,
            "B": float(b),
            "freqs_xy": freqs_xy,
            "hand": hand,
        }

    def _directionality_B_only(self, xy_series: list[tuple[float, float]], fps: float) -> Optional[float]:
        """
        Fast directionality score B using only Welch(Z) + two-sided integration.
        Returns None if insufficient data or PSD cannot be computed.
        """
        if len(xy_series) < int(self.MIN_DIR_FRAMES):
            return None

        arr = np.asarray(xy_series, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            return None
        x = arr[:, 0]
        y = arr[:, 1]
        z = x.astype(np.complex64) + 1j * y.astype(np.complex64)

        fs = float(fps) if fps and fps > 0.0 else 1.0
        nperseg = int(min(256, len(z)))
        if nperseg < 8:
            return None
        noverlap = nperseg // 2

        freqs, psd = _safe_welch(z, fs=fs, nperseg=nperseg, noverlap=noverlap)
        freqs = np.asarray(freqs, dtype=np.float64)
        psd = np.asarray(psd, dtype=np.float64)
        order = np.argsort(freqs)
        freqs = freqs[order]
        psd = psd[order]

        p_plus = float(np.sum(psd[(freqs > 0.0) & np.isfinite(psd)]))
        p_minus = float(np.sum(psd[(freqs < 0.0) & np.isfinite(psd)]))
        eps = 1e-18
        b = (p_plus - p_minus) / (p_plus + p_minus + eps)
        return float(b)

    def _apply_directionality_filter(self, force: bool = False) -> None:
        """
        Optional final filter: keep only spots whose directionality score B exceeds threshold.
        Operates on the current (post-DoG + post-hollowness) list.
        """
        enabled = bool(getattr(self, "_dir_filter_enabled", False))
        bmin = float(self.DIR_FILTER_B_MIN)

        with self._analysis_lock:
            base_centers, base_xy, base_phi = self._dir_filter_base if self._dir_filter_base else ([], [], [])
            # Prefer the saved "post-hollowness" list; fall back to current list if missing.
            centers = list(base_centers) if base_centers else list(self._spot_centers)
            xy_series = list(base_xy) if base_xy else (list(self._spot_xy_series) if self._spot_xy_series else [])
            phi_series = list(base_phi) if base_phi else (list(self._spot_phi_series) if self._spot_phi_series else [])

        if (not enabled) or (not centers) or (not xy_series):
            return

        keep = []
        for i, series in enumerate(xy_series):
            b = self._directionality_B_only(series, self.source_fps)
            if b is None:
                continue
            if abs(float(b)) >= bmin:
                keep.append(i)

        manual = self._manual_spot_edits.get(str(self.video_path), {}).get("added", [])
        keep = sorted(set(keep) | {i for i, p in enumerate(centers)
                                  if any(np.hypot(p[0]-q[0], p[1]-q[1]) < 3 for q in manual)})
        if not keep:
            msg = f"Dir filter kept 0/{len(centers)} (|B|>{bmin:.2f})."
            self._ui_call(self.bottom_var.set, msg)
            if not force:
                return
            with self._analysis_lock:
                self._spot_centers = []
                self._spot_xy_series = []
                self._spot_phi_series = []
                self._spot_idx = 0
                self._spot_window_cache = []
                self._spot_window_cache_size = None
                self._spot_view_cache = []
            self._ui_call(self._rebuild_smap_overlay)
            self._ui_call(self._update_spot_view)
            return

        filt_centers = [centers[i] for i in keep]
        filt_xy = [xy_series[i] for i in keep]
        filt_phi = [phi_series[i] for i in keep] if phi_series else []

        with self._analysis_lock:
            self._spot_centers = filt_centers
            self._spot_xy_series = filt_xy
            self._spot_phi_series = filt_phi
            self._spot_idx = 0
            self._spot_window_cache = [None for _ in self._spot_centers]
            self._spot_window_cache_size = int(self._spot_window_size)
            self._spot_view_cache = []

        msg = f"Dir filter kept {len(keep)}/{len(centers)} (|B|>{bmin:.2f})."
        self._ui_call(self.bottom_var.set, msg)
        self._ui_call(self._rebuild_smap_overlay)
        self._ui_call(self._update_spot_view)


    def _make_directionality_psd_image(self, m: dict) -> Image.Image:
        if Figure is None or FigureCanvas is None:
            return Image.new("RGB", (300, 220), color=(255, 255, 255))
        fig = Figure(figsize=(3.2, 2.3), dpi=100)
        ax = fig.add_subplot(111)
        freqs = np.asarray(m.get("freqs", []), dtype=np.float64)
        psd = np.asarray(m.get("psd", []), dtype=np.float64)
        f0_raw = m.get("f0", None)
        f0 = float(f0_raw) if f0_raw is not None else None
        b = float(m["B"])
        if freqs.size == 0 or psd.size == 0:
            ax.set_title("Two-sided PSD of Z=X+iY  B=n/a  f0=n/a", fontsize=9)
            ax.set_xlabel("freq (Hz)")
            ax.set_ylabel("PSD")
            ax.tick_params(labelsize=8)
            fig.tight_layout(pad=0.6)
            return self._mpl_fig_to_image(fig)
        limit_pos = float(m.get("freq_limit_pos", freqs[-1]))
        limit_neg = float(m.get("freq_limit_neg", abs(freqs[0])))
        # Decimate for speed if needed.
        if freqs.size > 3000:
            step = int(np.ceil(freqs.size / 3000))
            freqs_p = freqs[::step]
            psd_p = psd[::step]
        else:
            freqs_p = freqs
            psd_p = psd
        ax.plot(freqs_p, psd_p, lw=1.0)
        ax.axvline(0.0, color="k", lw=0.8, alpha=0.6)
        span_pos = min(limit_pos, float(freqs[-1]))
        span_neg = min(limit_neg, float(abs(freqs[0])))
        if np.isfinite(span_pos) and span_pos > 0.0:
            try:
                ax.axvspan(0.0, span_pos, color="tab:green", alpha=0.15)
            except Exception:
                pass
        if np.isfinite(span_neg) and span_neg > 0.0:
            try:
                ax.axvspan(-span_neg, 0.0, color="tab:green", alpha=0.15)
            except Exception:
                pass
        if f0 is None:
            f0_label = "n/a"
        else:
            f0_label = f"{abs(f0):.2f}Hz"
        ax.set_title(f"Two-sided PSD of Z=X+iY  B={b:.2f}  f0={f0_label}", fontsize=9)
        ax.set_xlabel("freq (Hz)")
        ax.set_ylabel("PSD")
        ax.tick_params(labelsize=8)
        fig.tight_layout(pad=0.6)
        return self._mpl_fig_to_image(fig)

    def _make_handedness_image(self, m: dict) -> Image.Image:
        if Figure is None or FigureCanvas is None:
            return Image.new("RGB", (300, 220), color=(255, 255, 255))
        fig = Figure(figsize=(3.2, 2.3), dpi=100)
        ax = fig.add_subplot(111)
        freqs = m["freqs_xy"]
        hand = m["hand"]
        if freqs is None or hand is None or len(freqs) == 0 or len(hand) == 0:
            ax.set_title("Handedness spectrum: Im{CSD(X,Y)}", fontsize=9)
            ax.set_xlabel("freq (Hz)")
            ax.set_ylabel("Im(Sxy)")
            ax.tick_params(labelsize=8)
            fig.tight_layout(pad=0.6)
            return self._mpl_fig_to_image(fig)
        if freqs.size > 3000:
            step = int(np.ceil(freqs.size / 3000))
            freqs_p = freqs[::step]
            hand_p = hand[::step]
        else:
            freqs_p = freqs
            hand_p = hand
        ax.plot(freqs_p, hand_p, lw=1.0)
        ax.axhline(0.0, color="k", lw=0.8, alpha=0.6)
        ax.axvline(0.0, color="k", lw=0.8, alpha=0.6)
        ax.set_title("Handedness spectrum: Im{CSD(X,Y)}", fontsize=9)
        ax.set_xlabel("freq (Hz)")
        ax.set_ylabel("Im(Sxy)")
        ax.tick_params(labelsize=8)
        fig.tight_layout(pad=0.6)
        return self._mpl_fig_to_image(fig)

    def _recompute_xy_series(self, gray_frames=None, centers=None) -> None:
        if gray_frames is None:
            if self.source_kind == "avi":
                with self._gray_lock:
                    gray_frames = list(self._gray_frames)
            else:
                gray_frames = []
        with self._analysis_lock:
            if centers is not None:
                self._spot_centers_all = centers
            self._spot_xy_series_all = [[] for _ in self._spot_centers_all]
            self._spot_phi_series_all = [[] for _ in self._spot_centers_all]
            # Start with unfiltered view = all candidates.
            self._spot_centers = list(self._spot_centers_all)
            self._spot_xy_series = list(self._spot_xy_series_all)
            self._spot_phi_series = list(self._spot_phi_series_all)
            used = 0
            if gray_frames:
                self._update_spot_bounds_intensity(gray_frames[0].shape)
                for g in gray_frames:
                    self._append_xy_from_frame(g)
                    used += 1
            elif self.source_kind == "npy" and self.npy_frames is not None:
                raw_shape = self._source_shape
                if raw_shape is not None:
                    self._update_spot_bounds_intensity(raw_shape)
                if self.npy_has_frames_dim:
                    n = int(self._playback_frame_count())
                    for i in range(n):
                        g = _to_gray_u8(self.npy_frames[i])
                        if g is None:
                            break
                        self._append_xy_from_frame(g)
                        used += 1
                else:
                    g = _to_gray_u8(self.npy_frames)
                    if g is not None:
                        self._append_xy_from_frame(g)
                        used = 1
            self._xy_frames_processed = used
            self._phi_frames_processed = used

    def _apply_spot_params(self) -> None:
        try:
            k_std = float(self._dog_k_var.get())
            win = int(self._spot_win_var.get())
            ring_score_min = float(self._ring_score_min_var.get())
        except ValueError:
            messagebox.showerror(
                "Frame stacks",
                "DoG k / ring score must be numbers and window must be an integer.",
            )
            return

        if k_std < 0.0:
            messagebox.showerror("Spot detection", "DoG k must be >= 0.")
            return
        if win < 3:
            messagebox.showerror("Spot detection", "Spot window must be >= 3.")
            return
        if win % 2 == 0:
            messagebox.showerror("Spot detection", "Spot window must be an odd integer (e.g. 19).")
            return
        if not (0.0 <= ring_score_min <= 1.0):
            messagebox.showerror("Spot detection", "Min XY ring score must be between 0 and 1.")
            return

        k_std = float(k_std)
        ring_score_min = float(ring_score_min)
        recompute_needed = (
            k_std != float(self._dog_k_std) or win != int(self._spot_window_size)
        )
        self._dog_k_std = k_std
        self._spot_window_size = win
        self._ring_score_min = ring_score_min
        self._dog_k_var.set(f"{self._dog_k_std:.2f}")
        self._spot_win_var.set(str(win))
        self._ring_score_min_var.set(f"{ring_score_min:.2f}")
        self._spot_window_cache = []
        self._spot_window_cache_size = None
        self._spot_view_cache = []

        if self._detection_mode_var.get() != "Time variation" or self._analysis_detection_mode != "Time variation":
            path = self.video_path
            if path and self._close_video():
                self._load_source(path)
            return

        if self._s_map is None:
            messagebox.showinfo("Spot detection", "S_map is not ready yet.")
            return

        if not recompute_needed and self._spot_centers:
            # Only ring score changed; re-apply ring filter to current candidates.
            self._apply_ring_filter(force=True)
            self._update_spot_view()
            return

        centers = self._find_centers_on_s_map(self._s_map)
        self._set_selected_center_override(None, source="analysis")
        self._spot_idx = 0
        self._spot_inspect_overrides = {}
        self._recompute_xy_series(centers=centers)
        self._apply_ring_filter(force=True)
        self._show_st2_popup(self._s_map)
        self._update_spot_view()
        self._refresh_spot_brightness()

    def _update_spot_view(self) -> None:
        if not self._spot_centers or self._s_map is None:
            self._spot_status_var.set("Spot 0 / 0")
            self._spot_variation_var.set("No spot selected.")
            self.spot_prev_btn.configure(state=tk.DISABLED)
            self.spot_next_btn.configure(state=tk.DISABLED)
            self._spot_img_label.configure(image="")
            self._fft_img_label.configure(image="")
            self._phi_img_label.configure(image="")
            self._theta_img_label.configure(image="")
            self._xy_img_label.configure(image="")
            if hasattr(self, "_dir_var"):
                self._dir_var.set("B: -")
            if getattr(self, "_dir_psd_label", None) is not None:
                self._dir_psd_label.configure(image="")
            if getattr(self, "_dir_hand_label", None) is not None:
                self._dir_hand_label.configure(image="")
            self._spot_img_ref = None
            self._fft_img_ref = None
            self._phi_img_ref = None
            self._theta_img_ref = None
            self._xy_img_ref = None
            self._dir_psd_ref = None
            self._dir_hand_ref = None
            self._update_spotrec_label()
            return

        n = len(self._spot_centers)
        self.spot_prev_btn.configure(state=tk.NORMAL)
        self.spot_next_btn.configure(state=tk.NORMAL)
        self._set_spot_playback_enabled(True)
        self._spot_idx = max(0, min(self._spot_idx, n - 1))
        cx, cy = self._spot_centers[self._spot_idx]
        self._set_live_zoom_center((cx, cy), reset_xy=bool(self._live_running))
        self._update_spotrec_label()

        cache_ok = (
            self._spot_window_cache_size == int(self._spot_window_size)
            and len(self._spot_window_cache) == n
        )
        if not cache_ok:
            self._spot_window_cache = [None for _ in range(n)]
            self._spot_window_cache_size = int(self._spot_window_size)
            cache_ok = True
        u8 = None
        cache_entry = None
        if self._spot_view_cache and len(self._spot_view_cache) == n:
            cache_entry = self._spot_view_cache[self._spot_idx]
        if cache_entry and cache_entry.get("spot_win") == int(self._spot_window_size):
            u8 = cache_entry.get("spot_u8")
        if u8 is None and cache_ok:
            u8 = self._spot_window_cache[self._spot_idx]
        if u8 is None:
            window = self._extract_window(self._s_map, cx, cy, self._spot_window_size)
            u8 = detect_spinners.to_u8_preview(window, lo_pct=0.0, hi_pct=100.0)
            if cache_ok:
                self._spot_window_cache[self._spot_idx] = u8
            if cache_entry is not None:
                cache_entry["spot_u8"] = u8
                cache_entry["spot_win"] = int(self._spot_window_size)
        size_px = self._spot_window_size * self._spot_scale
        spot_img = Image.fromarray(u8).resize(
            (size_px, size_px), resample=Image.NEAREST
        )
        spot_img = spot_img.convert("RGB")

        spot_img_tk = ImageTk.PhotoImage(spot_img)
        self._spot_img_label.configure(image=spot_img_tk)
        self._spot_img_ref = spot_img_tk

        spot_key = self._spot_center_key((cx, cy))
        plot_fps = float(self.source_fps)
        with self._analysis_lock:
            phi_series = list(self._spot_phi_series[self._spot_idx]) if self._spot_phi_series else []
            xy_series = list(self._spot_xy_series[self._spot_idx]) if self._spot_xy_series else []
            over = self._spot_inspect_overrides.get(spot_key)
            if isinstance(over, dict):
                over_phi = over.get("phi")
                over_xy = over.get("xy")
                over_fps = over.get("fps")
                if isinstance(over_phi, list):
                    phi_series = list(over_phi)
                if isinstance(over_xy, list):
                    xy_series = list(over_xy)
                if over_fps is not None:
                    try:
                        of = float(over_fps)
                        if of > 0.0:
                            plot_fps = of
                    except Exception:
                        pass
        cache_entry = None
        if self._spot_view_cache and len(self._spot_view_cache) == n:
            cache_entry = self._spot_view_cache[self._spot_idx]
        summary = recording_diagnostics.xy_summary(xy_series)
        if self._moving_result is not None and len(self._moving_result['selected_indices']):
            j = self._moving_result['selected_indices'][self._spot_idx]
            track = self._moving_result['tracks'][j]
            self._moving_status_var.set(
                f"Track {track['id']}: {track['detections']}/{self._moving_result['count']} detections; "
                f"median match error {track['error']:.2f} px.\n"
                "Map coordinates refer to frame 1. Reselect in Live view before recording.")
        if summary["n_valid"]:
            self._spot_variation_var.set(
                f"{summary['n_valid']}/{summary['n_frames']} finite X/Y samples · "
                f"mean r {summary['r_mean']:.3f} · r SD {summary['r_std']:.3f}\n"
                f"XY spread (p86−p14): X {summary['xy_p14_p86_spread_x']:.3f}, "
                f"Y {summary['xy_p14_p86_spread_y']:.3f}\n"
                "Measured variation; includes noise and background.")
        else:
            self._spot_variation_var.set("No valid X/Y samples.")
        fps_key = round(float(plot_fps), 6) if plot_fps and plot_fps > 0.0 else 0.0
        self._theta_img_ref = ImageTk.PhotoImage(self._make_theta_plot_image(xy_series, plot_fps))
        self._theta_img_label.configure(image=self._theta_img_ref)
        if self._analysis_detection_mode != "Time variation":
            self._render_intensity_spot_series(xy_series, phi_series, plot_fps)
            self._spot_status_var.set(f"Spot {self._spot_idx + 1} / {n}")
            return
        phi_len = len(phi_series)
        fft_img = None
        if (
            cache_entry is not None
            and cache_entry.get("phi_len") == phi_len
            and cache_entry.get("phi_fps") == fps_key
        ):
            fft_img = cache_entry.get("fft")
        if fft_img is None:
            fft_img = self._make_fft_image(phi_series, plot_fps)
            if cache_entry is not None:
                cache_entry["fft"] = fft_img
                cache_entry["phi_len"] = phi_len
                cache_entry["phi_fps"] = fps_key
        fft_img_tk = ImageTk.PhotoImage(fft_img)
        self._fft_img_label.configure(image=fft_img_tk)
        self._fft_img_ref = fft_img_tk

        phi_img = None
        if (
            cache_entry is not None
            and cache_entry.get("phi_len") == phi_len
            and cache_entry.get("phi_fps") == fps_key
        ):
            phi_img = cache_entry.get("phi")
        if phi_img is None:
            phi_img = self._make_phi_plot_image(phi_series, plot_fps)
            if cache_entry is not None:
                cache_entry["phi"] = phi_img
                cache_entry["phi_len"] = phi_len
                cache_entry["phi_fps"] = fps_key
        phi_img_tk = ImageTk.PhotoImage(phi_img)
        self._phi_img_label.configure(image=phi_img_tk)
        self._phi_img_ref = phi_img_tk

        ring_score = self._ring_likeness_score(xy_series) if xy_series else 0.0
        xy_len = len(xy_series)
        xy_img = None
        if cache_entry is not None and cache_entry.get("xy_len") == xy_len:
            xy_img = cache_entry.get("xy")
        if xy_img is None:
            xy_img = self._make_xy_scatter_image(
                xy_series, ring_score=ring_score, ring_thr=self._ring_score_min
            )
            if cache_entry is not None:
                cache_entry["xy"] = xy_img
                cache_entry["xy_len"] = xy_len
        xy_img_tk = ImageTk.PhotoImage(xy_img)
        self._xy_img_label.configure(image=xy_img_tk)
        self._xy_img_ref = xy_img_tk

        # Directionality analysis (unidirectional rotation vs back-and-forth)
        if self._dir_psd_label is None or self._dir_hand_label is None:
            self._dir_psd_ref = None
            self._dir_hand_ref = None
            self._spot_status_var.set(f"Spot {self._spot_idx + 1} / {n}")
            return
        try:
            if Figure is None or FigureCanvas is None:
                self._dir_var.set("B: - (install matplotlib)")
                if hasattr(self, "_dir_psd_label"):
                    self._dir_psd_label.configure(image="")
                if hasattr(self, "_dir_hand_label"):
                    self._dir_hand_label.configure(image="")
                self._dir_psd_ref = None
                self._dir_hand_ref = None
            else:
                dir_img = None
                hand_img = None
                b_val = None
                if (
                    cache_entry is not None
                    and cache_entry.get("dir_len") == xy_len
                    and cache_entry.get("dir_fps") == fps_key
                ):
                    dir_img = cache_entry.get("dir_psd")
                    hand_img = cache_entry.get("dir_hand")
                    b_val = cache_entry.get("dir_B")
                if dir_img is None or hand_img is None or b_val is None:
                    m = self._directionality_metrics(xy_series, plot_fps)
                    if m is None:
                        self._dir_var.set("B: - (waiting for frames)")
                        if hasattr(self, "_dir_psd_label"):
                            self._dir_psd_label.configure(image="")
                        if hasattr(self, "_dir_hand_label"):
                            self._dir_hand_label.configure(image="")
                        self._dir_psd_ref = None
                        self._dir_hand_ref = None
                    else:
                        b_val = float(m["B"])
                        dir_img = self._make_directionality_psd_image(m)
                        hand_img = self._make_handedness_image(m)
                        if cache_entry is not None:
                            cache_entry["dir_len"] = xy_len
                            cache_entry["dir_fps"] = fps_key
                            cache_entry["dir_psd"] = dir_img
                            cache_entry["dir_hand"] = hand_img
                            cache_entry["dir_B"] = b_val
                if dir_img is not None and hand_img is not None and b_val is not None:
                    self._dir_var.set(f"B: {b_val:+.3f}   (+1 => +f, -1 => -f)")
                    dir_tk = ImageTk.PhotoImage(dir_img)
                    hand_tk = ImageTk.PhotoImage(hand_img)
                    self._dir_psd_label.configure(image=dir_tk)
                    self._dir_hand_label.configure(image=hand_tk)
                    self._dir_psd_ref = dir_tk
                    self._dir_hand_ref = hand_tk
        except Exception as exc:
            err = f"{exc.__class__.__name__}: {exc}"
            if getattr(self, "_dir_error_last", None) != err:
                self._dir_error_last = err
                if hasattr(self, "bottom_var"):
                    self.bottom_var.set(f"Dir plot error: {err}")
                traceback.print_exc()
            self._dir_var.set("B: - (dir plot error)")
            if hasattr(self, "_dir_psd_label"):
                self._dir_psd_label.configure(image="")
            if hasattr(self, "_dir_hand_label"):
                self._dir_hand_label.configure(image="")
            self._dir_psd_ref = None
            self._dir_hand_ref = None

        self._spot_status_var.set(f"Spot {self._spot_idx + 1} / {n}")

    def _prev_spot(self) -> None:
        if not self._spot_centers:
            return
        self._set_selected_center_override(None, source="analysis")
        self._spot_idx = (self._spot_idx - 1) % len(self._spot_centers)
        self._update_spot_view()
        self._rebuild_smap_overlay()

    def _next_spot(self) -> None:
        if not self._spot_centers:
            return
        self._set_selected_center_override(None, source="analysis")
        self._spot_idx = (self._spot_idx + 1) % len(self._spot_centers)
        self._update_spot_view()
        self._rebuild_smap_overlay()

    def _stop_spot_playback(self) -> None:
        self._play_running = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except Exception:
                pass
        self._play_after_id = None

    def _close_spot_playback(self) -> None:
        self._stop_spot_playback()
        if self._play_popup is not None:
            try:
                self._play_popup.destroy()
            except Exception:
                pass
        self._play_popup = None
        self._play_raw_label = None
        self._play_s_label = None
        self._play_raw_ref = None
        self._play_s_ref = None
        # Keep playback caches to avoid GC spikes that slow spot flipping.
        # They will be reused if the popout is opened again.

    def _playback_frame_count(self) -> int:
        # AVI: play only what has been decoded so far.
        if self.source_kind == "avi":
            with self._gray_lock:
                return int(len(self._gray_frames))
        # NPY: do not cache frames; read from the array on-demand.
        if self.source_kind == "npy":
            if self.npy_frames is None:
                return 0
            if self.npy_has_frames_dim:
                if self.decode_done:
                    return int(self.frame_count)
                return int(max(0, min(int(self.proc_done), int(self.frame_count))))
            return 1
        return 0

    def _get_playback_gray_frame(self, i: int) -> Optional[np.ndarray]:
        if self.source_kind == "avi":
            with self._gray_lock:
                if 0 <= i < len(self._gray_frames):
                    return self._gray_frames[i]
            return None
        if self.source_kind == "npy":
            if self.npy_frames is None:
                return None
            if self.npy_has_frames_dim:
                n = int(self.frame_count)
                if n <= 0:
                    return None
                frame = self.npy_frames[int(i) % n]
            else:
                frame = self.npy_frames
            gray = _to_gray_u8(frame)
            if gray is None:
                return None
            if self._source_shape is not None and tuple(gray.shape) != tuple(self._source_shape):
                return None
            return self._apply_flat_field(gray, base_dir=Path(self.video_path).parent if self.video_path else None)
        return None

    def _spot_playback_windows(
        self, gray: np.ndarray, cx: float, cy: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (raw_window_u8, s_window_u8) for the current spot and frame.

        - raw_window: extracted directly from the raw mosaic frame (full-res).
        - s_window: per-frame anisotropy energy in "S-map space":
              S_inst = X_sm^2 + Y_sm^2 where X=I0-I90, Y=I45-I135,
          smoothed with the same box filter used for the S-map range tracking.
        """
        win = int(self._spot_window_size)
        raw_win = self._extract_window(gray, cx, cy, win).astype(np.uint8, copy=False)

        # Intensity-plane computations (half-res), then expand back to full-res.
        I90 = gray[0::2, 0::2]
        I45 = gray[0::2, 1::2]
        I135 = gray[1::2, 0::2]
        I0 = gray[1::2, 1::2]

        ix = int(round(cx / 2.0))
        iy = int(round(cy / 2.0))
        win_int = max(1, int(round(win / 2.0)))
        if win_int % 2 == 0:
            win_int += 1
        half = win_int // 2
        h_int, w_int = I0.shape
        x0 = max(0, ix - half)
        x1 = min(w_int, ix + half + 1)
        y0 = max(0, iy - half)
        y1 = min(h_int, iy + half + 1)

        a0 = I0[y0:y1, x0:x1].astype(np.float32, copy=False)
        a90 = I90[y0:y1, x0:x1].astype(np.float32, copy=False)
        a45 = I45[y0:y1, x0:x1].astype(np.float32, copy=False)
        a135 = I135[y0:y1, x0:x1].astype(np.float32, copy=False)

        X = a0 - a90
        Y = a45 - a135

        if self.S_MAP_SMOOTH_K > 1:
            X = cv2.boxFilter(
                X,
                ddepth=-1,
                ksize=(self.S_MAP_SMOOTH_K, self.S_MAP_SMOOTH_K),
                normalize=True,
                borderType=cv2.BORDER_REPLICATE,
            )
            Y = cv2.boxFilter(
                Y,
                ddepth=-1,
                ksize=(self.S_MAP_SMOOTH_K, self.S_MAP_SMOOTH_K),
                normalize=True,
                borderType=cv2.BORDER_REPLICATE,
            )

        s_int = (X * X) + (Y * Y)
        s_full = np.repeat(np.repeat(s_int, 2, axis=0), 2, axis=1)

        # Center-crop/pad to match the raw window size.
        sh, sw = s_full.shape
        if sh < win or sw < win:
            # Pad with zeros if we hit the borders in intensity space.
            pad_y = max(0, win - sh)
            pad_x = max(0, win - sw)
            s_full = np.pad(
                s_full,
                ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)),
                mode="constant",
                constant_values=0.0,
            )
            sh, sw = s_full.shape
        sy0 = (sh - win) // 2
        sx0 = (sw - win) // 2
        s_win = s_full[sy0 : sy0 + win, sx0 : sx0 + win]
        s_u8 = detect_spinners.to_u8_preview(
            s_win.astype(np.float32, copy=False), lo_pct=0.0, hi_pct=100.0
        )

        return (raw_win, s_u8)

    def _build_spot_playback_cache(self) -> None:
        if not self._spot_centers:
            self._play_raw_u8 = []
            self._play_s_u8 = []
            return
        with self._gray_lock:
            gray_frames = list(self._gray_frames)
        if not gray_frames:
            self._play_raw_u8 = []
            self._play_s_u8 = []
            return

        cx, cy = self._spot_centers[self._spot_idx]
        raw_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        for g in gray_frames:
            raw_u8, s_u8 = self._spot_playback_windows(g, cx, cy)
            raw_list.append(raw_u8)
            s_list.append(s_u8)

        self._play_raw_u8 = raw_list
        self._play_s_u8 = s_list
        self._play_frame_i = 0

    def _render_spot_playback_frame(self) -> None:
        if self._play_popup is None or self._play_raw_label is None or self._play_s_label is None:
            return
        total = self._playback_frame_count()
        if total <= 0:
            return

        i = int(self._play_frame_i) % int(total)
        gray = self._get_playback_gray_frame(i)
        if gray is None or not self._spot_centers:
            return
        cx, cy = self._spot_centers[self._spot_idx]
        if self._moving_result is not None:
            cx, cy = np.array([cx, cy])+self._moving_result['pose'][i]
        raw_u8, s_u8 = self._spot_playback_windows(gray, cx, cy)

        size_px = int(self._spot_window_size) * int(self._spot_scale)
        raw_img = Image.fromarray(raw_u8).resize((size_px, size_px), resample=Image.NEAREST).convert("RGB")
        s_img = Image.fromarray(s_u8).resize((size_px, size_px), resample=Image.NEAREST).convert("RGB")

        raw_tk = ImageTk.PhotoImage(raw_img)
        s_tk = ImageTk.PhotoImage(s_img)
        self._play_raw_label.configure(image=raw_tk)
        self._play_s_label.configure(image=s_tk)
        self._play_raw_ref = raw_tk
        self._play_s_ref = s_tk
        self._play_status_var.set(f"Frame {i + 1}/{total}")
        if raw_u8.size:
            self._play_raw_max_var.set(f"Peak saved pixel (0–255 display): {int(raw_u8.max())}")
        else:
            self._play_raw_max_var.set("Peak saved pixel: -")

    def _spot_playback_tick(self) -> None:
        if not self._play_running:
            return
        if self._play_popup is None:
            self._stop_spot_playback()
            return
        total = self._playback_frame_count()
        if total <= 0:
            self._stop_spot_playback()
            return

        self._render_spot_playback_frame()
        self._play_frame_i = (int(self._play_frame_i) + 1) % int(total)
        delay_ms = int(round(1000.0 / max(1.0, float(self.PLAYBACK_FPS))))
        self._play_after_id = self.root.after(delay_ms, self._spot_playback_tick)

    def _toggle_spot_playback(self) -> None:
        if self._play_popup is None:
            return
        if self._play_running:
            self._stop_spot_playback()
            self._play_status_var.set("Paused")
            return
        if self._playback_frame_count() <= 0:
            self._play_status_var.set("No frames available yet")
            return
        self._play_running = True
        self._spot_playback_tick()

    def _on_dir_filter_toggle(self) -> None:
        enabled = bool(self._dir_filter_enabled_var.get())
        self._dir_filter_enabled = enabled
        if not enabled:
            # Restore the base list (post-DoG + post-hollowness) if available.
            centers, xy, phi = self._dir_filter_base if self._dir_filter_base else ([], [], [])
            with self._analysis_lock:
                self._spot_centers = list(centers)
                self._spot_xy_series = list(xy) if xy else []
                self._spot_phi_series = list(phi) if phi else []
                self._spot_idx = 0
                self._spot_window_cache = [None for _ in self._spot_centers]
                self._spot_window_cache_size = int(self._spot_window_size)
                self._spot_view_cache = []
            self._rebuild_smap_overlay()
            self._update_spot_view()
            self.bottom_var.set("Dir filter disabled")
            return
        # Apply filtering on demand.
        self._apply_directionality_filter(force=True)

    def _on_abs_range_filter_toggle(self) -> None:
        self._abs_range_filter_enabled = bool(self._abs_range_filter_enabled_var.get())
        if not self._spot_centers_all:
            return
        self._apply_ring_filter(force=True)
        self._update_spot_view()

    def _on_auto_inspect_toggle(self) -> None:
        self._auto_inspect_enabled = bool(self._auto_inspect_enabled_var.get())
        if not self._auto_inspect_enabled:
            return
        # If initial analysis already finished, start inspection immediately
        # without rerunning the main analysis pipeline.
        if bool(getattr(self, "_analysis_finished", False)):
            self._start_auto_inspect_async()

    def _refresh_spot_playback_if_open(self) -> None:
        if self._play_popup is None:
            return
        # Do not rebuild the playback cache here; it is expensive and can stall
        # spot-to-spot flipping. Leave the cache to be built on-demand when the
        # user hits Play in the popout.
        self._stop_spot_playback()
        self._play_raw_u8 = []
        self._play_s_u8 = []
        self._play_frame_i = 0
        if self._play_raw_label is not None:
            self._play_raw_label.configure(image="")
        if self._play_s_label is not None:
            self._play_s_label.configure(image="")
        self._play_raw_ref = None
        self._play_s_ref = None
        self._play_status_var.set("Spot changed - press Play to load")
        self._play_raw_max_var.set("")

    def _open_spot_playback(self) -> None:
        if not self._spot_centers:
            messagebox.showinfo("Spot playback", "No detected spots yet.")
            return

        if self._play_popup is not None:
            try:
                self._play_popup.lift()
                self._play_popup.focus_force()
            except Exception:
                pass
            self._refresh_spot_playback_if_open()
            return

        if self.source_kind == "avi":
            with self._gray_lock:
                have_frames = bool(self._gray_frames)
            if not have_frames:
                messagebox.showinfo("Spot playback", "No decoded frames available yet.")
                return
        elif self.source_kind == "npy":
            if self.npy_frames is None:
                messagebox.showinfo("Spot playback", "No NPY frames loaded.")
                return
        else:
            messagebox.showinfo("Spot playback", "No source loaded.")
            return

        pop = tk.Toplevel(self.root)
        pop.title("Spot crop replay (saved pixels + polarization contrast)")
        pop.protocol("WM_DELETE_WINDOW", self._close_spot_playback)
        self._play_popup = pop

        top = ttk.Frame(pop, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(top, text="Play/Pause", command=self._toggle_spot_playback).pack(side=tk.LEFT)
        ttk.Button(top, text="Close", command=self._close_spot_playback).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(top, textvariable=self._play_status_var).pack(side=tk.LEFT, padx=(10, 0))

        body = ttk.Frame(pop, padding=8)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(left, text="Saved pixels (analyser mosaic)").pack(side=tk.TOP, anchor="w")
        ttk.Label(right, text="Polarization contrast (per-frame, scaled display)").pack(side=tk.TOP, anchor="w")

        self._play_raw_label = ttk.Label(left)
        self._play_raw_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        ttk.Label(left, textvariable=self._play_raw_max_var).pack(side=tk.TOP, anchor="w", pady=(4, 0))
        self._play_s_label = ttk.Label(right)
        self._play_s_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._render_spot_playback_frame()
        self._play_running = True
        self._spot_playback_tick()

    def _accumulate_brightness(self, frame) -> None:
        native = np.asarray(frame)
        if native.ndim == 3:
            native = native[..., 0]
        if self._brightness_peak is None:
            self._brightness_peak = native.copy()
        else:
            np.maximum(self._brightness_peak, native, out=self._brightness_peak)
        self._brightness_frames += 1

    def _refresh_spot_brightness(self) -> None:
        if self._moving_result is not None:
            self._refresh_moving_brightness()
            return
        peak = self._brightness_peak
        for item in self._brightness_table.get_children():
            self._brightness_table.delete(item)
        if peak is None:
            return
        peak, scale, raw, source = brightness_source(
            Path(self.video_path), getattr(self, "_source_recording_metadata", {}), peak, self._brightness_frames)
        self._update_spot_bounds_intensity(peak.shape)
        result = spot_brightness(peak, self._spot_bounds_int_all, scale)
        clipping = str(result["clipped"]) if raw else "unknown (saved pixels only)"
        self._brightness_summary_var.set(
            f"{result['total']} detected spots, before motion/shape filters; {self._brightness_frames} frames. "
            f"Brightest pixel in each {max(2, self._spot_window_size // 2 * 2)} px window.\n"
            f"{source}. Near limit (≥250): {result['near']} including clipped. Sensor clipping: {clipping}.")
        for i, count in enumerate(result["counts"]):
            lo, hi = BRIGHTNESS_EDGES[i:i+2]
            interval = f"{lo:g}–<{hi:g}" if i < 10 else "250–255 (inclusive)"
            self._brightness_table.insert("", "end", values=(interval, count))

    def _show_finished(self, show: bool):
        if show:
            self._refresh_spot_brightness()
        else:
            self._brightness_summary_var.set("Load or capture frames to measure spot brightness.")
            for item in self._brightness_table.get_children():
                self._brightness_table.delete(item)
        if not show:
            self._analysis_finished = False
            if self._auto_inspect_chk is not None:
                self._auto_inspect_chk.state(["disabled"])
            self.bottom_var.set("")
            return
        self._analysis_finished = True
        if self._analysis_detection_mode == moving_spots.MODE_NAME:
            self._auto_inspect_chk.state(["disabled"])
            self.bottom_var.set(self._moving_result['message'] if self._moving_result else "Moving sample analysis incomplete.")
            return
        if self._analysis_detection_mode == "Intensity":
            self._auto_inspect_chk.state(["disabled"])
            self.bottom_var.set(f"Intensity analysis complete: {len(self._spot_centers)} spots, {self.proc_done} frames")
            return
        if self._auto_inspect_chk is not None:
            self._auto_inspect_chk.state(["!disabled"])
        if bool(getattr(self, "_auto_inspect_enabled", False)):
            self._start_auto_inspect_async()
        cur = self.bottom_var.get()
        if cur:
            # Preserve any warning/status message the analysis already set.
            return
        self.bottom_var.set("Processing finished")

    def open_video(self):
        path = filedialog.askopenfilename(
            title="Select AVI or NPY file",
            filetypes=[
                ("AVI or NumPy", "*.avi *.npy"),
                ("AVI files", "*.avi"),
                ("NumPy files", "*.npy"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        if not self._close_video():
            return
        if not self._load_source(path):
            return

    def _load_source(self, path: str) -> bool:
        suffix = Path(path).suffix.lower()
        if suffix == ".npy":
            return self._load_npy_source(path)
        return self._load_avi_source(path)

    def _load_avi_source(self, path: str) -> bool:
        if self._detection_mode_var.get() == moving_spots.MODE_NAME:
            messagebox.showerror("Moving sample", "Use a native grayscale NPY frame stack for this experimental mode.")
            return False
        cap = cv2.VideoCapture(path, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Error", f"Could not open: {path}")
            return False

        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            cap.release()
            messagebox.showerror("Error", "Could not read first frame.")
            return False

        gray0 = _to_gray_u8(frame0)
        if gray0 is None:
            cap.release()
            messagebox.showerror("Error", "Could not convert first frame to grayscale.")
            return False
        gray0 = self._apply_flat_field(gray0, base_dir=Path(path).parent)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.cap = cap
        self.npy_frames = None
        self.npy_has_frames_dim = False
        self.source_kind = "avi"
        self.video_path = path
        self._source_recording_metadata = read_recording_metadata(Path(path))
        self._source_phase = {}

        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 0.0
        self.source_fps = fps if fps > 1.0 else 30.0

        return self._start_after_load(gray0) is not False

    def _load_npy_source(self, path: str) -> bool:
        # Detect Git LFS pointer files early so we can give a clear error.
        try:
            with open(path, "rb") as f:
                head = f.read(200)
            if b"version https://git-lfs.github.com/spec/v1" in head:
                messagebox.showerror(
                    "Error",
                    "This .npy is a Git LFS pointer, not the real data. Run `git lfs pull` to download it.",
                )
                return False
        except Exception:
            pass

        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=True)
            metadata = read_recording_metadata(Path(path))
        except Exception as e:
            messagebox.showerror("Error", f"Could not load NPY: {e}")
            return False

        if arr.dtype == object:
            messagebox.showerror("Error", "Unsupported NPY: object arrays are not supported.")
            return False

        if arr.ndim < 2 or arr.ndim > 4:
            messagebox.showerror(
                "Error",
                "Unsupported NPY shape. Expected (H,W), (H,W,C), (N,H,W), or (N,H,W,C).",
            )
            return False

        if arr.ndim == 2:
            frame0 = arr
            frame_count = 1
            has_frames_dim = False
        elif arr.ndim == 3:
            # Disambiguate (H,W,C) single-frame from (N,H,W) frame stacks.
            # Heuristic: if the last axis looks like channels, treat as a single frame.
            if int(arr.shape[-1]) in (1, 3, 4) and int(arr.shape[0]) > 4 and int(arr.shape[1]) > 4:
                frame0 = arr
                frame_count = 1
                has_frames_dim = False
            else:
                if arr.shape[0] < 1:
                    messagebox.showerror("Error", "NPY file has no frames.")
                    return False
                frame0 = arr[0]
                frame_count = int(arr.shape[0])
                has_frames_dim = True
        else:
            if arr.shape[0] < 1:
                messagebox.showerror("Error", "NPY file has no frames.")
                return False
            frame0 = arr[0]
            frame_count = int(arr.shape[0])
            has_frames_dim = True

        phase_meta = {}
        if has_frames_dim:
            try:
                arr = strip_phase_marker(arr, marker_appended=recording_phase_marker(metadata), roi_meta=phase_meta)
            except ValueError as exc:
                messagebox.showerror("Error", str(exc))
                return False
            frame_count = int(arr.shape[0])

        fps = recording_fps(metadata)
        if fps is None:
            fps = simpledialog.askfloat(
                "Recording frame rate",
                f"No recorded FPS found for {Path(path).name}.\nEnter the acquisition FPS for the time and frequency axes:",
                parent=self.root,
                minvalue=1e-9,
            )
            if fps is None:
                return False
            if not np.isfinite(fps) or fps <= 0.0:
                messagebox.showerror("Error", "Frame rate must be finite and > 0.")
                return False

        gray0 = _to_gray_u8(frame0)
        if gray0 is None:
            messagebox.showerror("Error", "Could not convert first frame to grayscale.")
            return False
        gray0 = self._apply_flat_field(gray0, base_dir=Path(path).parent)

        self.cap = None
        self.npy_frames = arr
        self.npy_has_frames_dim = has_frames_dim
        self.source_kind = "npy"
        self.video_path = path
        self.frame_count = frame_count
        self.source_fps = float(fps)
        self._source_recording_metadata = metadata
        self._source_phase = phase_meta

        return self._start_after_load(gray0) is not False

    def _start_after_load(self, gray0: np.ndarray) -> None:
        self._brightness_peak = None
        self._brightness_frames = 0
        self._analysis_detection_mode = self._detection_mode_var.get()
        self._close_moving_inspector()
        self._moving_result = None
        if self._analysis_detection_mode == moving_spots.MODE_NAME:
            try:
                display_window = int(self._spot_win_var.get())
                if display_window < 3 or display_window % 2 == 0:
                    raise ValueError("Spot window must be an odd number of sensor pixels, at least 3.")
                self._moving_settings = moving_spots.Settings(k=float(self._moving_k_var.get()),
                    min_frames=int(self._moving_min_frames_var.get()), tolerance=float(self._moving_tolerance_var.get()),
                    require_positive=self._moving_positive_var.get(), window=display_window-1)
                self._moving_settings.validate()
                if self.source_kind != "npy" or self.npy_frames.ndim != 3 or not self.npy_has_frames_dim:
                    raise ValueError("Use a native grayscale NPY frame stack (frame, y, x).")
            except ValueError as exc:
                self._show_error("Moving sample", str(exc))
                return False
            self._spot_window_size = display_window
            self._manual_add_armed = False
            self._moving_status_var.set("Estimating stage motion…")
        else:
            self._moving_status_var.set("For a deliberately translated sample; NPY stacks only.")
        for widget in (self._ring_score_entry, self._motion_range_checkbox):
            widget.state(["disabled"] if self._analysis_detection_mode != "Time variation" else ["!disabled"])
        self._intensity_channels = None
        self._intensity_mean_frame = None
        if self._intensity_distribution_window is not None:
            self._intensity_distribution_window.destroy()
            self._intensity_distribution_window = None
        self._show_finished(False)
        self._analysis_finished = False

        if gray0 is None or gray0.ndim != 2:
            messagebox.showerror("Error", "Source frames must be 2D grayscale.")
            return
        if (gray0.shape[0] % 2) != 0 or (gray0.shape[1] % 2) != 0:
            messagebox.showerror(
                "Error",
                f"Frame shape must be even (polar mosaic). Got {gray0.shape}.",
            )
            return

        self._source_shape = tuple(gray0.shape)
        self._cache_gray_frames = bool(self.source_kind == "avi")
        if self.source_kind == "avi":
            self._source_recording_metadata = {}
        self.current_idx = 0
        self.last_frame_gray = gray0
        self._overlay_base_frame = gray0.copy()

        # Reset state
        self.proc_done = 0
        self.decode_done = False
        self._clear_queue()
        self.stop_event.clear()

        # Reset spinner popup buffers/state
        self._q_buf = []
        self._u_buf = []
        self._st2_frames = max(2, int(detect_spinners.S_MAP_FRAMES))
        self._st_popup_done = False
        self._st_popup_img_ref = None
        self._st_popup_label = None
        with self._gray_lock:
            self._gray_frames = []
        self._s_map = None
        self._s_map_int = None
        self._spot_centers_all = []
        self._spot_centers = []
        self._spot_phi_series_all = []
        self._spot_phi_series = []
        self._spot_xy_series_all = []
        self._spot_xy_series = []
        self._spot_bounds_int_all = []
        self._spot_inspect_overrides = {}
        self._spot_window_cache = []
        self._spot_window_cache_size = None
        self._spot_view_cache = []
        self._xy_frames_processed = 0
        self._phi_frames_processed = 0
        self._spot_idx = 0
        self._set_selected_center_override(None, source="analysis")
        self._spotrec_preview_frame_i = 0
        self._reset_live_tracking(keep_shift=False)
        self._update_spot_view()

        # Start recon thread (consumes queue, processes EVERY frame)
        H, W = gray0.shape
        self.recon_thread = threading.Thread(target=self._recon_worker, args=((H, W),), daemon=True)
        self.recon_thread.start()

        # Start decode thread (produces queue, BLOCKING puts, no drops)
        decode_target = self._decode_worker
        if self.source_kind == "npy":
            decode_target = self._decode_worker_npy
        self.decode_thread = threading.Thread(target=decode_target, daemon=True)
        self.decode_thread.start()

        name = self.video_path.split("/")[-1]
        self.status_var.set(
            f"Loaded: {name}  src≈{self.source_fps:.2f}fps  Q/U: 0%"
        )

        self._status_tick()

    def _status_tick(self):
        if not self.video_path:
            return

        if self.frame_count > 0:
            pct = 100.0 * (self.proc_done / float(self.frame_count))
            pct = max(10.0, min(100.0, pct))
        else:
            pct = 0.0

        name = self.video_path.split("/")[-1]
        self.status_var.set(
            f"Loaded: {name}  src≈{self.source_fps:.2f}fps  Q/U: {pct:.1f}%"
        )
        self.root.after(200, self._status_tick)

    def _decode_worker(self):
        idx = 0
        try:
            while not self.stop_event.is_set() and self.cap is not None:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    break

                self._accumulate_brightness(frame)
                gray = self._analysis_frame(frame)
                if gray is None:
                    break
                gray = self._apply_flat_field(gray, base_dir=Path(self.video_path).parent if self.video_path else None)

                idx += 1
                self.current_idx = idx
                self.last_frame_gray = gray
                if self._cache_gray_frames:
                    with self._gray_lock:
                        self._gray_frames.append(gray)

                # BLOCK until recon consumes enough space -> guarantees no dropped frames
                while not self.stop_event.is_set():
                    try:
                        self.frame_q.put(gray, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self.stop_event.set()
            self._ui_call(self._show_error, "Frame decoding", str(exc))
        finally:
            self.decode_done = True

    def _decode_worker_npy(self):
        idx = 0
        try:
            if self.npy_frames is None:
                return

            expected = self._source_shape
            if self.npy_has_frames_dim:
                total = int(self.frame_count)
                for i in range(total):
                    if self.stop_event.is_set():
                        break
                    frame = self.npy_frames[i]
                    self._accumulate_brightness(frame)
                    gray = self._analysis_frame(frame)
                    if gray is None:
                        break
                    gray = self._apply_flat_field(
                        gray, base_dir=Path(self.video_path).parent if self.video_path else None
                    )
                    if expected is not None and tuple(gray.shape) != tuple(expected):
                        msg = f"NPY frame shape changed from {expected} to {gray.shape}."
                        self._ui_call(self._show_error, "Error", msg)
                        break
                    idx += 1
                    self.current_idx = idx
                    self.last_frame_gray = gray
                    if self._cache_gray_frames:
                        with self._gray_lock:
                            self._gray_frames.append(gray)
                    while not self.stop_event.is_set():
                        try:
                            self.frame_q.put(gray, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            else:
                if not self.stop_event.is_set():
                    self._accumulate_brightness(self.npy_frames)
                    gray = self._analysis_frame(self.npy_frames)
                    if gray is not None:
                        gray = self._apply_flat_field(
                            gray, base_dir=Path(self.video_path).parent if self.video_path else None
                        )
                        if expected is not None and tuple(gray.shape) != tuple(expected):
                            msg = f"NPY frame shape changed from {expected} to {gray.shape}."
                            self._ui_call(self._show_error, "Error", msg)
                            return
                        idx = 1
                        self.current_idx = idx
                        self.last_frame_gray = gray
                        if self._cache_gray_frames:
                            with self._gray_lock:
                                self._gray_frames.append(gray)
                        while not self.stop_event.is_set():
                            try:
                                self.frame_q.put(gray, timeout=0.1)
                                break
                            except queue.Full:
                                continue
        except Exception as exc:
            self.stop_event.set()
            self._ui_call(self._show_error, "Frame decoding", str(exc))
        finally:
            self.decode_done = True

    def _make_theta_plot_image(self, xy_series, fps):
        if Figure is None or FigureCanvas is None:
            image = Image.new("RGB", (330, 200), "white")
            ImageDraw.Draw(image).text((12, 80), "Theta plot requires matplotlib", fill="black")
            return image
        model = self._intensity_medium_var.get()
        xy = np.asarray(xy_series, dtype=np.float64).reshape(-1, 2)
        vectors = intensity_spots.unit_vectors(xy, self._theta_recon_lut(model))
        theta = np.degrees(np.arccos(np.clip(vectors[:, 2], -1.0, 1.0)))
        rate = float(fps) if fps and np.isfinite(fps) and fps > 0 else None
        figure = Figure(figsize=(3.3, 2.0), dpi=100)
        axis = figure.add_subplot(111)
        axis.plot(np.arange(len(theta)) / (rate or 1.0), theta, linewidth=.7, marker=".", markersize=2)
        axis.set(
            xlabel="Time (s)" if rate is not None else "Frame index", ylabel="Theta (deg)",
            ylim=(0, 90), title=self.THETA_RECON_MODELS[model]["label"],
        )
        axis.title.set_fontsize(9)
        if not np.isfinite(theta).any():
            axis.text(.5, .5, "No valid theta samples" if len(theta) else "Waiting for frames",
                      ha="center", transform=axis.transAxes, fontsize=8)
        figure.tight_layout(pad=.7)
        canvas = FigureCanvas(figure)
        canvas.draw()
        return Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())

    def _render_intensity_spot_series(self, xy_series, phi_series, fps):
        if Figure is None or FigureCanvas is None:
            return
        xy = np.asarray(xy_series, dtype=float).reshape(-1, 2)
        phi = np.asarray(phi_series, dtype=float)
        rate = float(fps) if fps and fps > 0 else 1.0
        for kind, label, reference in (("xy", self._xy_img_label, "_xy_img_ref"),
                                       ("phi", self._phi_img_label, "_phi_img_ref"),
                                       ("fft", self._fft_img_label, "_fft_img_ref")):
            figure = Figure(figsize=(3.3, 2.0), dpi=100)
            axis = figure.add_subplot(111)
            if kind == "xy":
                axis.scatter(xy[:, 0], xy[:, 1], s=3)
                axis.set(xlabel="X", ylabel="Y", xlim=(-1, 1), ylim=(-1, 1))
            elif kind == "phi":
                axis.plot(np.arange(len(phi))/rate, np.degrees(phi), linewidth=.7)
                axis.set(xlabel="Time (s)", ylabel="Phi (deg)", ylim=(0, 180))
            else:
                if len(phi) > 1 and np.isfinite(phi).all():
                    continuous = np.unwrap(2*phi)/2
                    axis.plot(np.fft.rfftfreq(len(phi), 1/rate),
                              np.abs(np.fft.rfft(continuous-continuous.mean())), linewidth=.7)
                else:
                    axis.text(.5, .5, "No continuous valid trace", ha="center", transform=axis.transAxes, fontsize=8)
                axis.set(xlabel="Frequency (Hz)", ylabel="Phi amplitude")
            figure.tight_layout(pad=.7)
            canvas = FigureCanvas(figure)
            canvas.draw()
            image = ImageTk.PhotoImage(Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()))
            label.configure(image=image)
            setattr(self, reference, image)

    def _sync_intensity_average_control(self, *_args):
        self._intensity_average_combo.configure(
            state="readonly" if self._intensity_window_var.get() == "All" else "disabled")

    def _intensity_distribution_data(self):
        if self._moving_result is not None and not self._moving_result['reliable']:
            raise ValueError(self._moving_result['message'])
        if self._analysis_detection_mode == "Time variation" or not self._analysis_finished or self._intensity_channels is None:
            raise ValueError("Complete an Intensity or Moving sample analysis first.")
        if self._intensity_channels.shape[1] == 0:
            raise ValueError("No eligible spots. Inspect the detection settings / track exclusions and update analysis.")
        mode = self._intensity_window_var.get()
        if mode not in ("1", "All"):
            raise ValueError("Choose Each frame (1) or All frames.")
        individual = mode == "1"
        window = 1 if individual else None
        frame_count, spot_count, _ = self._intensity_channels.shape
        if ((frame_count-1)//(window or frame_count)+1)*spot_count > 100_000:
            raise ValueError("More than 100,000 spot-frame measurements. Choose All frames or open a shorter recording.")
        # With a single frame there is no averaging space: ignore the remembered
        # All-frames selection, and recover that frame's normalized X/Y directly.
        method = "Anisotropy X/Y" if individual else self._intensity_average_var.get()
        model = self._intensity_medium_var.get()
        if model not in self.THETA_RECON_MODELS:
            raise ValueError("Choose a listed theta model.")
        result = intensity_spots.average_directions(self._intensity_channels, self._theta_recon_lut(model), method, window)
        # Veto the entire rod if any extraction pixel clipped in any measured frame.
        # A verified raw peak (or exact BG add-back) is needed to certify the others.
        clipped = np.zeros(spot_count, dtype=bool)
        raw_verified = False
        clipping_source = "Raw clipping evidence unavailable"
        if self._analysis_detection_mode == moving_spots.MODE_NAME and self._moving_result is not None:
            raw_verified = self._moving_result['raw_verified']
            clipping_source = self._moving_result['clipping_source']
            clipped = np.array([self._moving_result['tracks'][j]['clipped']
                                for j in self._moving_result['selected_indices']], dtype=bool)
        elif self._brightness_peak is not None:
            peak, full_scale, raw_verified, clipping_source = brightness_source(
                Path(self.video_path), self._source_recording_metadata,
                self._brightness_peak, self._brightness_frames)
            for index, (left, right, top, bottom) in enumerate(self._spot_bounds_int_all):
                crop = peak[top:bottom, left:right]
                clipped[index] = bool(crop.size and np.any(crop >= full_scale))
        result["directions"][:, clipped] = np.nan
        result["projected"][:, clipped] = np.nan
        result["spot_clipped"] = clipped
        result.update(intensity_spots.theta_distribution(result["directions"]))
        density, x_edges, y_edges = intensity_spots.projected_density(result["projected"])
        result.update(density=density, density_x_edges=x_edges, density_y_edges=y_edges)
        metadata = {
            "schema_version": 2, "source_stack": str(Path(self.video_path).resolve()),
            "source_metadata": self._source_recording_metadata, "fps": self.source_fps,
            "detector": "DoG on full-stack mean of four-polarizer cell intensity",
            "dog_k": self._dog_k_std, "dog_sigma_small": detect_spinners.DOG_SIGMA_SMALL,
            "dog_sigma_large": detect_spinners.DOG_SIGMA_LARGE,
            "dog_min_area": self._spot_min_area, "dog_max_area": self._spot_max_area,
            "spot_window_raw_pixels": max(2, self._spot_window_size//2*2),
            "channel_order": ["I0", "I90", "I45", "I135"],
            "channel_values": "Mean saved DN; no additional background subtraction or display stretching",
            "sensor_origin": list(self._intensity_origin), "origin_source": self._intensity_origin_source,
            "averaging": "None (individual frames)" if individual else method,
            "frame_mode": "each" if individual else "all",
            "window_frames": window or frame_count, "partial_last_window": "included",
            "manual_spot_edits": self._manual_spot_edits.get(str(self.video_path), {}),
            "theta_model_key": model, "theta_model": dict(self.THETA_RECON_MODELS[model]),
            "calibration_status": "Fresnel + BFP + circular hole theory; no APD matrix applied; not sample-validated",
            "orientation_convention": "theta 0..90 deg; continuous doubled-azimuth branch before Cartesian averaging; final phi folded modulo 180 deg",
            "ambiguity": "No unique 3D polarity/tilt-sign recovery; continuity assumes no unresolved azimuth jumps above 90 deg between valid samples",
            "projection": "(nx,ny)/(1+nz), folded upper half disk",
            "density_measure": "Probability per projected-plane area; equal weight per valid rod/window, not solid-angle density",
            "theta_measure": "5 degree bin counts; one orientation per valid spot/frame with Each frame, one mean per spot with All",
            "theta_solid_angle": "pi*(cos(theta_low)-cos(theta_high)); phi range 0..pi; probability per steradian, geometry only",
            "clipping_source": clipping_source, "raw_clipping_verified": bool(raw_verified),
            "excluded_clipped_spots": int(clipped.sum()),
            "clipping_policy": "Exclude whole spot if any extraction pixel reaches full scale in any measured frame; unverified BG-subtracted data remain provisional",
            "invalid_policy": "Nonfinite/negative channels or nonpositive pair sums excluded; out-of-model reconstructed radii and vanishing Cartesian resultants not projected",
            "valid_averages": int(np.isfinite(result["projected"]).all(axis=-1).sum()),
            "total_averages": int(np.prod(result["projected"].shape[:2])),
        }
        if self._analysis_detection_mode == moving_spots.MODE_NAME:
            moving = self._moving_result
            metadata.update(detector="Per-frame DoG peaks linked by verified sample translation (experimental)",
                dog_k=moving['settings']['k'], dog_min_area=None, dog_max_area=None,
                moving_settings=moving['settings'], stage_pairs=moving['pairs'],
                stage_reference="Frame 1; translation only; temporal minimum for registration only",
                exported_image="reference_frame: first saved exposure, without temporal averaging",
                exported_bounds="Frame-1 bounds only; recompute tracked bounds from centers + stage_pose with moving_settings.window",
                selection="Repeated detections, motion better than fixed position, full aperture in every frame; saturation and overlapping apertures excluded",
                track_records=moving['tracks'], manual_spot_edits={},
                excluded_candidate_tracks=len(moving['tracks'])-len(moving['selected_indices']))
            result.update(stage_pose=moving['pose'], accepted_track_indices=moving['selected_indices'],
                          track_centers=moving['centers'], track_match_errors=moving['match_errors'])
        return result, metadata

    def _save_intensity_distribution(self, result, metadata):
        selected = filedialog.asksaveasfilename(parent=self._intensity_distribution_window or self.root,
            title="Save intensity orientation analysis", defaultextension=".npz", filetypes=[("NumPy archive", "*.npz")],
            initialfile=f"{Path(metadata['source_stack']).stem}_intensity_analysis.npz")
        if not selected:
            return
        path = Path(selected)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            image_key = "reference_frame" if "moving_settings" in metadata else "mean_frame"
            with temporary.open("wb") as output:
                np.savez(output, **result, channels=self._intensity_channels,
                         centers=np.asarray(self._spot_centers_all), bounds=np.asarray(self._spot_bounds_int_all),
                         **{image_key: self._intensity_mean_frame},
                         metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))
            temporary.replace(path)
            self.bottom_var.set(f"Saved intensity analysis: {path}")
        except Exception as exc:
            self._show_error("Save intensity analysis", str(exc))
        finally:
            if temporary.exists():
                temporary.unlink()

    def _open_intensity_distribution(self):
        try:
            result, metadata = self._intensity_distribution_data()
            if Figure is None or FigureCanvas is None:
                raise ValueError("Matplotlib is required for the distribution view.")
        except (ValueError, TypeError) as exc:
            self._show_error("Intensity orientation", str(exc))
            return
        if self._intensity_distribution_window is not None:
            self._intensity_distribution_window.destroy()
        popup = tk.Toplevel(self.root)
        self._intensity_distribution_window = popup
        popup.title(f"Orientation: {Path(self.video_path).name}")
        popup.geometry("1040x640")
        popup.minsize(860, 540)
        def close():
            popup.destroy()
            self._intensity_distribution_window = None
        popup.protocol("WM_DELETE_WINDOW", close)
        toolbar = ttk.Frame(popup, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Save analysis", command=lambda: self._save_intensity_distribution(result, metadata)).pack(side=tk.LEFT)
        ttk.Label(toolbar, text=f"{len(self._spot_centers_all)} detected spots | {metadata['valid_averages']}/{metadata['total_averages']} valid orientations | {metadata['averaging']}").pack(side=tk.LEFT, padx=12)
        frame_description = "Each frame separately" if metadata["frame_mode"] == "each" else f"All {metadata['window_frames']} frames averaged per spot"
        ttk.Label(popup, text=f"{self.THETA_RECON_MODELS[metadata['theta_model_key']]['label']} | {frame_description} | phi mod 180 deg, +z representative",
                  padding=(8, 0, 8, 4)).pack(anchor="w")
        source = next((entry for entry in self._source_recording_metadata if "conditions" in entry), {})
        condition = source.get("conditions", {})
        background = source.get("background", {}).get("background_subtracted", "Unknown")
        ttk.Label(popup, text=f"{condition.get('recording_role', 'Unknown recording')} | Interference drive: {condition.get('interference_drive', 'Unknown')} | Saved background subtraction: {background}",
                  padding=(8, 0, 8, 4)).pack(anchor="w")
        clipping_note = "Raw clipping checked" if metadata["raw_clipping_verified"] else "PROVISIONAL: raw clipping unknown"
        ttk.Label(popup, text=f"{clipping_note} | {metadata['excluded_clipped_spots']} clipped candidates excluded in full",
                  padding=(8, 0, 8, 4)).pack(anchor="w")
        tabs = ttk.Notebook(popup)
        tabs.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        theta_tab, projection_tab = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(theta_tab, text="Theta distribution")
        tabs.add(projection_tab, text="Sphere / projection")
        unit = "spot-frame measurements" if metadata["frame_mode"] == "each" else "spot means"
        ttk.Label(theta_tab, text=("One orientation per spot per frame; repeated frames are not independent rods" if metadata["frame_mode"] == "each" else
                  "One mean orientation per detected spot") +
                  " | theta: 0° = optical axis; 90° = coverslip plane",
                  padding=8).pack(anchor="w")
        theta_figure = Figure(figsize=(10, 4), dpi=110)
        count_axis, solid_axis = theta_figure.subplots(1, 2)
        edges = result["theta_bin_edges_deg"]
        count_axis.bar(edges[:-1], result["theta_counts"], width=np.diff(edges), align="edge",
                       color="#167c65", edgecolor="white")
        count_axis.set(title=f"Theta distribution: {metadata['valid_averages']} {unit}", ylabel=f"Number of {unit}")
        solid_axis.bar(edges[:-1], result["theta_density_per_sr"], width=np.diff(edges), align="edge",
                       color="#327da8", edgecolor="white")
        solid_axis.set(title="Corrected for spherical bin area", ylabel="Probability per steradian")
        solid_axis.axhline(1/np.pi, color="0.4", ls="--", lw=1, label="Uniform orientations (reference)")
        solid_axis.legend(fontsize=8)
        for axis in (count_axis, solid_axis):
            axis.set(xlabel="Theta (degrees)", xlim=(0, 90), xticks=np.arange(0, 91, 15))
        theta_figure.tight_layout(pad=1.5)
        ttk.Label(theta_tab, text="5° bins; no smoothing. Fresnel + BFP + hole model, not sample-validated. Invalid orientations omitted.\n"
                  "Spherical-area correction does not correct detection bias. All shows mean directions; 1 shows individual frames.",
                  padding=(8, 0)).pack(anchor="w")
        figure = Figure(figsize=(10, 4.5), dpi=110)
        sphere = figure.add_subplot(131, projection="3d")
        scatter = figure.add_subplot(132)
        density_axis = figure.add_subplot(133)
        azimuth, polar = np.meshgrid(np.linspace(0, np.pi, 19), np.linspace(0, np.pi/2, 10))
        sphere.plot_wireframe(np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar),
                              color="0.8", linewidth=.4)
        directions = result["directions"].reshape(-1, 3)
        valid = np.isfinite(directions).all(axis=1)
        sphere.scatter(*directions[valid].T, s=9, color="#167c65")
        sphere.set(xlabel="nx", ylabel="ny", zlabel="nz", title="Unit sphere", xlim=(-1, 1), ylim=(0, 1), zlim=(0, 1))
        sphere.set_box_aspect((2, 1, 1))
        points = result["projected"].reshape(-1, 2)
        scatter.scatter(points[:, 0], points[:, 1], s=10, alpha=.65, color="#167c65")
        scatter.set_title("Stereographic projection")
        image = density_axis.imshow(result["density"].T, origin="lower", extent=(-1, 1, 0, 1), interpolation="nearest", cmap="viridis")
        density_axis.set_title("Projected density")
        figure.colorbar(image, ax=density_axis, orientation="horizontal", pad=.2, label="Probability / projected area")
        arc = np.linspace(0, np.pi, 181)
        for axis in (scatter, density_axis):
            axis.plot(np.cos(arc), np.sin(arc), color="0.4", linewidth=.7)
            axis.set(xlabel="nx / (1+nz)", ylabel="ny / (1+nz)", xlim=(-1, 1), ylim=(0, 1))
            axis.set_aspect("equal")
        figure.tight_layout(pad=1.5)
        def add_plot(parent, plot):
            canvas = FigureCanvas(plot)
            canvas.draw()
            original = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
            label = ttk.Label(parent)
            label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
            def resize(event):
                resized = original.copy()
                resized.thumbnail((max(1, event.width), max(1, event.height)), Image.Resampling.LANCZOS)
                label.image = ImageTk.PhotoImage(resized)
                label.configure(image=label.image)
            label.bind("<Configure>", resize)
        add_plot(theta_tab, theta_figure)
        add_plot(projection_tab, figure)

    def _analysis_frame(self, frame):
        if self._analysis_detection_mode == "Time variation":
            return _to_gray_u8(frame)
        values = np.asarray(frame)
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values[..., 0]
        elif values.ndim == 3 and values.shape[-1] in (3, 4):
            values = cv2.cvtColor(values, cv2.COLOR_BGRA2GRAY if values.shape[-1] == 4 else cv2.COLOR_BGR2GRAY)
        if values.ndim != 2 or not np.issubdtype(values.dtype, np.number):
            raise ValueError("Intensity analysis requires numeric grayscale polarization frames.")
        return values

    def _recorded_intensity_origin(self):
        for payload in self._source_recording_metadata:
            roi = payload.get("roi") or payload.get("roi_meta") or {}
            for x_key, y_key in (("OffsetX", "OffsetY"), ("x", "y"), ("phase_x", "phase_y")):
                if x_key in roi and y_key in roi:
                    return (int(roi[x_key]), int(roi[y_key])), "recording_metadata"
        if self._source_phase:
            return (self._source_phase["phase_x"], self._source_phase["phase_y"]), "phase_marker"
        return (0, 0), "assumed_full_frame"

    def _sync_moving_controls(self, *_args):
        active = self._detection_mode_var.get() == moving_spots.MODE_NAME
        if active:
            self._moving_controls.pack(fill=tk.X, pady=(8, 0), before=self._spot_update_btn)
        else:
            self._moving_controls.pack_forget()
        self._dog_k_entry.state(["disabled"] if active else ["!disabled"])
        for button in (self._add_spot_btn, self._remove_spot_btn):
            button.state(["disabled"] if active else ["!disabled"])
        if active:
            self._manual_add_armed = False

    def _close_moving_inspector(self):
        if self._moving_window is not None:
            try:
                self._moving_window.destroy()
            except tk.TclError:
                pass
        self._moving_window = None

    def _open_moving_inspector(self):
        if self._moving_result is None:
            messagebox.showinfo("Moving sample", "Load a moving NPY stack in Moving sample mode and complete analysis first.")
            return
        from polarcam.live.moving_spot_view import open_inspector
        self._close_moving_inspector()
        frames = self.npy_frames
        self._moving_window = open_inspector(self.root, self._moving_result,
            lambda i: frames[i], float(self.source_fps), str(self.video_path))

    def _refresh_moving_brightness(self):
        for item in self._brightness_table.get_children():
            self._brightness_table.delete(item)
        result = self._moving_result
        tracks = result['tracks']
        scale = result.get('full_scale', 4095.)
        values = np.clip(np.array([t['peak'] for t in tracks])*255/scale, 0, 255)
        counts, _ = np.histogram(values, BRIGHTNESS_EDGES)
        self._brightness_summary_var.set(
            f"{len(tracks)} candidate tracks; {len(result['selected_indices'])} accepted. "
            f"{sum(t['clipped'] for t in tracks)} at the recorded limit.\n"
            + result['clipping_source'])
        for i, count in enumerate(counts):
            lo, hi = BRIGHTNESS_EDGES[i:i+2]
            self._brightness_table.insert('', 'end', values=(f'{lo:g}–<{hi:g}' if i < 10 else '250–255 (inclusive)', int(count)))

    def _moving_recon_worker(self, shape):
        try:
            processed = 0
            while not self.stop_event.is_set():
                if self.decode_done and self.frame_q.empty():
                    break
                try:
                    self.frame_q.get(timeout=.1)
                except queue.Empty:
                    continue
                processed += 1
                self.proc_done = processed
            if self.stop_event.is_set():
                return
            frame_at = lambda i: self.npy_frames[i]
            origin, origin_source = self._recorded_intensity_origin()
            raw_at, raw_peak, scale, verified, clipping_source = moving_clipping_source(
                Path(self.video_path), self._source_recording_metadata, frame_at,
                self._brightness_peak, self._brightness_frames)
            last_update = [0.]
            def progress(message):
                now = time.monotonic()
                if now-last_update[0] >= .25:
                    last_update[0] = now
                    self._ui_call(self._moving_status_var.set, message)
            result = moving_spots.analyze(frame_at, processed, shape, self._moving_settings,
                origin=origin, raw_at=raw_at, raw_peak=raw_peak, full_scale=scale,
                raw_verified=verified, clipping_source=clipping_source,
                progress=progress, stopped=self.stop_event.is_set)
            if self.stop_event.is_set():
                return
            result['full_scale'] = scale
            chosen = result['selected_indices']
            centers = [tuple(c) for c in result['centers'][chosen]]
            first = np.asarray(frame_at(0), dtype=float)
            detection_map = detect_spinners.intensity_detection_map(first)
            self._moving_result = result
            self._init_spot_analysis(detection_map, detection_map, centers, seed_frames=False, sort_centers=False)
            self._update_spot_bounds_intensity(shape)
            channels = result['channels'][:, chosen]
            xy = intensity_spots.anisotropy(channels)
            with self._analysis_lock:
                self._spot_xy_series_all = [list(map(tuple, xy[:, j])) for j in range(len(chosen))]
                self._spot_phi_series_all = [(.5*np.arctan2(xy[:, j, 1], xy[:, j, 0])).tolist() for j in range(len(chosen))]
                self._spot_xy_series = list(self._spot_xy_series_all)
                self._spot_phi_series = list(self._spot_phi_series_all)
                self._xy_frames_processed = processed
                self._phi_frames_processed = processed
            self._intensity_channels = channels
            self._intensity_mean_frame = first  # Moving mode exports the reference frame, not a mean.
            self._intensity_origin, self._intensity_origin_source = origin, origin_source
            self._st_popup_done = True
            self._ui_call(self._update_spot_view)
            self._ui_call(self._show_finished, True)
            self._ui_call(self._moving_status_var.set, result['message'])
        except moving_spots.Cancelled:
            return
        except Exception as exc:
            self.stop_event.set()
            self._ui_call(self._moving_status_var.set, f"Moving sample failed: {exc}")
            self._ui_call(self._show_error, "Moving sample", str(exc))

    def _intensity_recon_worker(self, shape):
        total = np.zeros(shape, dtype=np.float64)
        processed = 0
        try:
            while not self.stop_event.is_set():
                if self.decode_done and self.frame_q.empty():
                    break
                try:
                    frame = self.frame_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                total += frame
                processed += 1
                self.proc_done = processed
            if self.stop_event.is_set() or not processed:
                return
            mean = total / processed
            detection_map = detect_spinners.intensity_detection_map(mean)
            centers = self._find_centers_on_s_map(detection_map)
            if processed * len(centers) * 4 * 8 > 256 * 1024**2:
                raise ValueError("Spot traces exceed 256 MiB. Increase DoG threshold or use a shorter stack.")
            self._init_spot_analysis(detection_map, detection_map, centers, seed_frames=False)
            self._update_spot_bounds_intensity(shape)
            origin, origin_source = self._recorded_intensity_origin()
            channels = np.empty((processed, len(self._spot_centers_all), 4), dtype=np.float64)
            with self._gray_lock:
                cached = list(self._gray_frames)
            for frame_index in range(processed):
                if self.stop_event.is_set():
                    return
                if self.source_kind == "npy":
                    frame = self.npy_frames[frame_index] if self.npy_has_frames_dim else self.npy_frames
                    frame = self._analysis_frame(frame)
                else:
                    frame = cached[frame_index]
                channels[frame_index] = intensity_spots.channel_means(frame, self._spot_bounds_int_all, origin)
            xy = intensity_spots.anisotropy(channels)
            with self._analysis_lock:
                self._spot_xy_series_all = [list(map(tuple, xy[:, index])) for index in range(len(centers))]
                self._spot_phi_series_all = [np.mod(.5*np.arctan2(xy[:, index, 1], xy[:, index, 0]), np.pi).tolist()
                                            for index in range(len(centers))]
                self._spot_xy_series = list(self._spot_xy_series_all)
                self._spot_phi_series = list(self._spot_phi_series_all)
                self._xy_frames_processed = processed
                self._phi_frames_processed = processed
            self._intensity_channels = channels
            self._intensity_mean_frame = mean
            self._intensity_origin = origin
            self._intensity_origin_source = origin_source
            self._st_popup_done = True
            self._ui_call(self._update_spot_view)
            self._ui_call(self._show_finished, True)
        except Exception as exc:
            self.stop_event.set()
            self._ui_call(self._show_error, "Intensity analysis", str(exc))

    def _recon_worker(self, shape: tuple[int, int]):
        if getattr(self, "_analysis_detection_mode", "Time variation") == moving_spots.MODE_NAME:
            self._moving_recon_worker(shape)
            return
        if getattr(self, "_analysis_detection_mode", "Time variation") == "Intensity":
            self._intensity_recon_worker(shape)
            return
        # For the initial S-map, track per-pixel *unnormalised* anisotropy ranges
        # over the first N frames in full-resolution intersection space.
        qu_recon = make_qu_reconstructor(shape, out_dtype=np.float32)
        t_recon_start = time.perf_counter()
        min_x_raw = max_x_raw = None
        min_y_raw = max_y_raw = None
        min_x_sm = max_x_sm = None
        min_y_sm = max_y_sm = None
        x_sm = y_sm = None
        smap_frames_seen = 0
        processed = 0

        try:
            while not self.stop_event.is_set():
                # exit condition: decoding finished and queue drained
                if self.decode_done and self.frame_q.empty():
                    break

                try:
                    gray = self.frame_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                # Buffer first N frames for initial S-map:
                # S = range(X)^2 + range(Y)^2 over time (per pixel),
                # where X/Y are Q/U on the intersection grid.
                if (not self._st_popup_done) and (smap_frames_seen < self._st2_frames):
                    X, Y = qu_recon(gray)
                    # Spatially average X and Y before range tracking (suppresses isolated noisy pixels).
                    if x_sm is None:
                        x_sm = np.empty_like(X)
                        y_sm = np.empty_like(Y)
                    cv2.boxFilter(
                        X,
                        ddepth=-1,
                        ksize=(self.S_MAP_SMOOTH_K, self.S_MAP_SMOOTH_K),
                        dst=x_sm,
                        normalize=True,
                        borderType=cv2.BORDER_REPLICATE,
                    )
                    cv2.boxFilter(
                        Y,
                        ddepth=-1,
                        ksize=(self.S_MAP_SMOOTH_K, self.S_MAP_SMOOTH_K),
                        dst=y_sm,
                        normalize=True,
                        borderType=cv2.BORDER_REPLICATE,
                    )

                    if min_x_raw is None:
                        min_x_raw = X.copy()
                        max_x_raw = X.copy()
                        min_y_raw = Y.copy()
                        max_y_raw = Y.copy()
                    else:
                        np.minimum(min_x_raw, X, out=min_x_raw)
                        np.maximum(max_x_raw, X, out=max_x_raw)
                        np.minimum(min_y_raw, Y, out=min_y_raw)
                        np.maximum(max_y_raw, Y, out=max_y_raw)

                    if min_x_sm is None:
                        min_x_sm = x_sm.copy()
                        max_x_sm = x_sm.copy()
                        min_y_sm = y_sm.copy()
                        max_y_sm = y_sm.copy()
                    else:
                        np.minimum(min_x_sm, x_sm, out=min_x_sm)
                        np.maximum(max_x_sm, x_sm, out=max_x_sm)
                        np.minimum(min_y_sm, y_sm, out=min_y_sm)
                        np.maximum(max_y_sm, y_sm, out=max_y_sm)

                    smap_frames_seen += 1

                    if smap_frames_seen == self._st2_frames:
                        try:
                            t_stage = time.perf_counter()
                            s_full_raw, _s_int_raw = self._anisotropy_range_s_map(
                                min_x_raw, max_x_raw, min_y_raw, max_y_raw, gray.shape
                            )
                            s_full, s_int = self._anisotropy_range_s_map(
                                min_x_sm, max_x_sm, min_y_sm, max_y_sm, gray.shape
                            )
                            _append_timing_log(f"[SpotAnalysis] S-map compute: {time.perf_counter() - t_stage:.3f}s")
                            # Diagnostics disabled: skip histogram + S-map variant saves.
                            t_centers = time.perf_counter()
                            centers = self._find_centers_on_s_map(s_full)
                            _append_timing_log(f"[SpotAnalysis] Find centers: {time.perf_counter() - t_centers:.3f}s")
                        except Exception as e:
                            self._ui_call(self._show_error, "Spinner detect error", str(e))
                        else:
                            if self.stop_event.is_set():
                                return
                            h, w = gray.shape
                            m = int(self.EDGE_EXCLUDE_PX)
                            centers = [
                                (cx, cy)
                                for (cx, cy) in centers
                                if (m <= cx <= (w - 1 - m)) and (m <= cy <= (h - 1 - m))
                            ]
                            t_init = time.perf_counter()
                            self._init_spot_analysis(s_full, s_int, centers)
                            _append_timing_log(f"[SpotAnalysis] Init analysis: {time.perf_counter() - t_init:.3f}s")
                            self._st_popup_done = True
                            self._ui_call(self._show_st2_popup, s_full)
                            self._ui_call(self._update_spot_view)

                frame_idx = processed + 1
                self._append_xy_frame(gray, frame_idx)

                processed += 1
                self.proc_done = processed
        except Exception as e:
            # If recon dies, decoder may be blocked on a full queue; stop it and surface the error.
            self.stop_event.set()
            self._ui_call(self._show_error, "Analysis error", str(e))
            return

        if self.stop_event.is_set():
            return

        if (not self._st_popup_done) and (smap_frames_seen >= 2) and (min_x_raw is not None):
            # Short clips: build S-map from whatever frames we got.
            try:
                t_stage = time.perf_counter()
                s_full_raw, _s_int_raw = self._anisotropy_range_s_map(
                    min_x_raw, max_x_raw, min_y_raw, max_y_raw, self.last_frame_gray.shape
                )
                s_full, s_int = self._anisotropy_range_s_map(
                    min_x_sm, max_x_sm, min_y_sm, max_y_sm, self.last_frame_gray.shape
                )
                _append_timing_log(
                    f"[SpotAnalysis] (short) S-map compute: {time.perf_counter() - t_stage:.3f}s"
                )
                # Diagnostics disabled: skip S-map variant saves.
                t_centers = time.perf_counter()
                centers = self._find_centers_on_s_map(s_full)
                _append_timing_log(
                    f"[SpotAnalysis] (short) Find centers: {time.perf_counter() - t_centers:.3f}s"
                )
            except Exception:
                centers = []
                s_full = self._s_map
                s_int = self._s_map_int
            h, w = self.last_frame_gray.shape
            m = int(self.EDGE_EXCLUDE_PX)
            centers = [
                (cx, cy)
                for (cx, cy) in centers
                if (m <= cx <= (w - 1 - m)) and (m <= cy <= (h - 1 - m))
            ]
            t_init = time.perf_counter()
            self._init_spot_analysis(s_full, s_int, centers)
            _append_timing_log(f"[SpotAnalysis] (short) Init analysis: {time.perf_counter() - t_init:.3f}s")
            self._st_popup_done = True
            self._ui_call(self._show_st2_popup, s_full)
            self._ui_call(self._update_spot_view)

        if self._spot_centers:
            t_ring = time.perf_counter()
            # Force one initial apply so default-checked filters are active
            # without requiring a manual untick/tick cycle.
            self._apply_ring_filter(force=True)
            _append_timing_log(f"[SpotAnalysis] Ring filter: {time.perf_counter() - t_ring:.3f}s")
            # Overwrite S_map_spots.png with filtered "rotators" view at the end.
            if self._s_map is not None:
                self._ui_call(self._show_st2_popup, self._s_map)
            self._ui_call(self._update_spot_view)
        self._ui_call(self._show_finished, True)
        _append_timing_log(f"[SpotAnalysis] Total analysis time: {time.perf_counter() - t_recon_start:.3f}s")

    def _clear_queue(self):
        try:
            while True:
                self.frame_q.get_nowait()
        except queue.Empty:
            pass

    def _stop_workers(self) -> bool:
        self.stop_event.set()
        self.decode_done = True

        workers = (self.decode_thread, self.recon_thread)
        deadline = time.monotonic() + 1.0
        for worker in workers:
            if worker is not None and worker.is_alive():
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(worker is not None and worker.is_alive() for worker in workers):
            return False
        self.decode_thread = None
        self.recon_thread = None

        self._clear_queue()
        return True

    def _close_video(self) -> bool:
        if not self._stop_workers():
            self.bottom_var.set("Previous analysis is still stopping. Please retry once it has finished.")
            return False

        self._close_moving_inspector()
        self._moving_result = None
        # New-source safety: drop all cached images/buffers so repeated opens don't slow down.
        self._clear_all_caches()
        self._show_finished(False)
        self._stop_spotrec_preview_loop()

        self._close_spot_playback()

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self.npy_frames is not None:
            try:
                base = getattr(self.npy_frames, "base", None)
                mm = getattr(base, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:
                pass
            try:
                mm_self = getattr(self.npy_frames, "_mmap", None)
                if mm_self is not None:
                    mm_self.close()
            except Exception:
                pass
        self.npy_frames = None
        self.npy_has_frames_dim = False
        self.source_kind = None

        self.video_path = None
        self.frame_count = 0
        self.source_fps = 30.0
        self.current_idx = 0
        self.last_frame_gray = None
        self._live_last_frame = None
        self.proc_done = 0
        self.decode_done = False
        self._reset_live_tracking(keep_shift=False)

        self.status_var.set("No frame stack or video loaded")
        self.bottom_var.set("")

        self._q_buf = []
        self._u_buf = []
        self._st_popup_done = False
        self._st_popup_img_ref = None
        self._st_popup_label = None
        self._s_map = None
        self._spot_centers_all = []
        self._spot_centers = []
        self._spot_phi_series_all = []
        self._spot_phi_series = []
        self._spot_xy_series_all = []
        self._spot_xy_series = []
        self._spot_bounds_int_all = []
        self._spot_inspect_overrides = {}
        self._spot_window_cache = []
        self._spot_window_cache_size = None
        self._spot_view_cache = []
        self._xy_frames_processed = 0
        self._phi_frames_processed = 0
        self._spot_idx = 0
        self._set_selected_center_override(None, source="analysis")
        with self._gray_lock:
            self._gray_frames = []
        self._update_spot_view()
        if self._smap_canvas is not None:
            self._smap_canvas.delete("all")
            self._smap_bg_ref = None
            self._smap_canvas_img_id = None
            self._smap_spot_ring_ids = []
            self._smap_spot_text_ids = []
            if self._smap_overlay_after_id is not None:
                try:
                    self.root.after_cancel(self._smap_overlay_after_id)
                except Exception:
                    pass
            self._smap_overlay_after_id = None
            self._smap_overlay_pending = []
        return True

    def on_close(self):
        self._stop_live_intensity_analysis()
        self._stop_live_feed()
        self._stop_spotrec()
        self._stop_spotrec_preview_loop()
        if getattr(self, "_strobe_test", None) is not None and self._strobe_test.unsaved:
            self._strobe_test.show()
            self._show_error("Unsaved stroboscopic test", "Data are still in memory. Use Save / retry in the test window before closing.")
            return
        if not getattr(self, "_intensity_diagnostic_saved", True):
            self._show_error("Unsaved diagnostic", "The diagnostic is still in memory. Resolve the save error and use Retry save in Interference tuning before closing.")
            return
        if self._close_video():
            pump_id = getattr(self, "_ui_pump_after_id", None)
            if pump_id is not None:
                self.root.after_cancel(pump_id)
                self._ui_pump_after_id = None
            self.root.destroy()

        
if __name__ == "__main__":
    root = tk.Tk()
    app = BasicVideoPlayer(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
