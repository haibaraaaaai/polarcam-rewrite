"""Tk-facing camera controller; Qt and IDS run only in a child process.

No Qt application/event pump is created in the Tk process. Frames keep their
native uint16 pixels and worker receipt timestamps. The bounded delivery queue
fails explicitly on overflow instead of silently dropping analyser samples.
Saved spot/frame-stack acquisitions still use fetch_frames.py directly.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from threading import Lock, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import uuid
import weakref


_ACTIVE = weakref.WeakSet()
_SIGNALS = (
    "opened", "started", "stopped", "closed", "frame", "frame_timed", "frame_packet",
    "error", "roi", "timing", "gains", "desaturated",
    "auto_desat_started", "auto_desat_finished",
)


class _Signal:
    """Small callback interface; emit is called exclusively by GUI polling."""

    def __init__(self):
        self._callbacks = []

    def connect(self, callback):
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def disconnect(self, callback):
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def emit(self, *args):
        for callback in tuple(self._callbacks):
            callback(*args)


def dispatch_camera_events():
    """Called by Tk's existing timers; never dispatch native Qt events here."""
    for controller in tuple(_ACTIVE):
        controller.poll()


class CameraProcessController:
    MAX_QUEUE_BYTES = 64 * 1024 * 1024
    MAX_QUEUE_ITEMS = 4096
    OPEN_TIMEOUT = 15.0
    CLOSE_TIMEOUT = 3.0

    def __init__(self):
        self.cam = SimpleNamespace(**{name: _Signal() for name in _SIGNALS})
        self._process = None
        self._reader = None
        self._queue = deque()
        self._queue_bytes = 0
        self._lock = Lock()
        self._failure = None
        self._failure_reported = False
        self._opened = False
        self._closing = False
        self.log_path = None

    def _command(self):
        return [sys.executable, "-u", "-m", "polarcam.live.camera_process"]

    def _fail(self, message):
        with self._lock:
            if not self._closing and self._failure is None:
                self._failure = str(message)

    def _receive(self):
        process = self._process
        try:
            while True:
                name, args = pickle.load(process.stdout)
                size = int(getattr(args[0], "nbytes", 0)) if name in ("frame_timed", "frame_packet") else 0
                with self._lock:
                    if self._closing:
                        continue
                    if (len(self._queue) >= self.MAX_QUEUE_ITEMS
                            or self._queue_bytes + size > self.MAX_QUEUE_BYTES):
                        self._failure = "Camera delivery cannot keep up; analyser stopped to avoid missing samples."
                        self._queue.clear()
                        self._queue_bytes = 0
                        return
                    self._queue.append((name, args, size))
                    self._queue_bytes += size
        except (EOFError, OSError, ValueError, pickle.UnpicklingError):
            try:
                code = process.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                code = "unknown"
            self._fail(f"Camera process ended unexpectedly (exit {code}). Log: {self.log_path}")
        except Exception as exc:
            self._fail(f"Camera delivery failed: {exc}. Log: {self.log_path}")

    def open(self):
        if self._process is not None:
            return
        self._closing = False
        self._failure = None
        self._failure_reported = False
        self._opened = False
        log_dir = Path(tempfile.gettempdir()) / "polarcam-camera"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"camera-{uuid.uuid4().hex}.log"
        with self.log_path.open("wb") as log:
            self._process = subprocess.Popen(
                self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self._reader = Thread(target=self._receive, name="camera-delivery", daemon=True)
        self._reader.start()
        _ACTIVE.add(self)
        try:
            self._send("open")
            deadline = monotonic() + self.OPEN_TIMEOUT
            while not self._opened and self._failure is None and monotonic() < deadline:
                self.poll()
                sleep(.005)
            if not self._opened or self._failure is not None:
                self._fail(f"Camera open timed out. Log: {self.log_path}")
                self.poll()
                raise RuntimeError(self._failure)
        except Exception:
            self.close()
            raise

    def poll(self):
        # A time budget keeps a large burst from monopolising Tk's event loop.
        deadline = monotonic() + .020
        while monotonic() < deadline:
            with self._lock:
                if self._closing or not self._queue:
                    break
                name, args, size = self._queue.popleft()
                self._queue_bytes -= size
            if name == "opened":
                self._opened = True
            elif name == "error":
                self._fail(args[0])
                break
            elif name in ("frame_timed", "frame_packet"):
                self.cam.frame.emit(args[0])
                if not self._closing:
                    stamp = args[1]["received_at"] if name == "frame_packet" else args[1]
                    self.cam.frame_timed.emit(args[0], stamp)
                if not self._closing and name == "frame_packet":
                    self.cam.frame_packet.emit(*args)
                continue
            if name in _SIGNALS:
                getattr(self.cam, name).emit(*args)
        if self._failure and not self._failure_reported and not self._closing:
            self._failure_reported = True
            self.cam.error.emit(self._failure)

    def _send(self, name, *args):
        if self._process is None:
            raise RuntimeError("Camera process is not open.")
        try:
            self._process.stdin.write((json.dumps([name, args]) + "\n").encode("utf-8"))
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            message = f"Camera process is unavailable. Log: {self.log_path}"
            self._fail(message)
            raise RuntimeError(message) from exc

    def start(self):
        self._send("start")

    def stop(self):
        if self._process is not None and self._process.poll() is None:
            self._send("stop")

    def close(self):
        process = self._process
        if process is None:
            return
        self._closing = True
        _ACTIVE.discard(self)
        try:
            if process.poll() is None:
                try:
                    self._send("close")
                    process.wait(timeout=self.CLOSE_TIMEOUT)
                except (RuntimeError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=self.CLOSE_TIMEOUT)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=self.CLOSE_TIMEOUT)
        finally:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                pass
            if self._reader is not None:
                self._reader.join(timeout=1.0)
            process.stdout.close()
            self._process = None
            self._reader = None
            self._opened = False
            with self._lock:
                self._queue.clear()
                self._queue_bytes = 0

    def full_sensor(self):
        self._send("full_sensor")

    def set_roi(self, w, h, x, y):
        self._send("set_roi", w, h, x, y)

    def set_timing(self, fps, exposure_ms):
        self._send("set_timing", fps, exposure_ms)

    def set_gains(self, analog, digital):
        self._send("set_gains", analog, digital)

    def refresh_roi(self):
        self._send("refresh_roi")

    def refresh_timing(self):
        self._send("refresh_timing")

    def refresh_gains(self):
        self._send("refresh_gains")

    def desaturate(self, target_frac=.85, max_iters=5):
        self._send("auto_desaturate", target_frac, max_iters)


def _run_camera_process():
    """Private subprocess entry point. No Tk imports or Tk event loop."""
    import faulthandler
    import queue
    faulthandler.enable()
    # Reserve the original stdout exclusively for the private binary protocol.
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    from PySide6.QtCore import QCoreApplication
    from polarcam.live.backend.ids_backend import IDSCamera

    app = QCoreApplication([])
    camera = IDSCamera()
    commands = queue.Queue()
    output_lock = Lock()

    def send(name, *args):
        with output_lock:
            pickle.dump((name, args), output, protocol=pickle.HIGHEST_PROTOCOL)
            output.flush()

    def read_commands():
        try:
            for line in sys.stdin.buffer:
                commands.put(json.loads(line))
        finally:
            commands.put(("close", []))

    # Transport pixels once; the parent also emits the legacy frame signals.
    for name in _SIGNALS:
        if name not in ("frame", "frame_timed"):
            getattr(camera, name).connect(lambda *args, key=name: send(key, *args))
    Thread(target=read_commands, name="camera-commands", daemon=True).start()
    methods = {name: getattr(camera, name) for name in (
        "open", "start", "stop", "full_sensor", "set_roi", "set_timing", "set_gains",
        "refresh_roi", "refresh_timing", "refresh_gains", "auto_desaturate",
    )}
    try:
        while True:
            # Process commands in order; never run SDK calls in the pipe reader.
            for _ in range(64):
                try:
                    name, args = commands.get_nowait()
                except queue.Empty:
                    break
                if name == "close":
                    return
                try:
                    methods[name](*args)
                except Exception as exc:
                    send("error", str(exc))
            app.processEvents()
            sleep(.001)
    finally:
        camera.stop()
        camera.close()


if __name__ == "__main__":
    _run_camera_process()
