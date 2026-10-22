"""Transport and native-failure containment, without accessing hardware."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest

import numpy as np

from polarcam import cli
from polarcam.live.camera_process import CameraProcessController, dispatch_camera_events


PROBE = Path(__file__).parent / "fixtures" / "camera_process_probe.py"


class ProbeController(CameraProcessController):
    mode = "frames"

    def _command(self):
        return [sys.executable, "-u", str(PROBE), self.mode]


class CameraProcessTests(unittest.TestCase):
    def controller(self, mode="frames"):
        controller = ProbeController()
        controller.mode = mode
        self.addCleanup(controller.close)
        errors = []
        controller.cam.error.connect(errors.append)
        controller.open()
        return controller, errors

    def pump_until(self, condition, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            dispatch_camera_events()
            time.sleep(.002)
        self.assertTrue(condition(), "Camera subprocess condition timed out")

    def test_native_pixels_timestamps_order_and_readbacks_survive_ipc(self):
        ctl, errors = self.controller()
        frames, timed, timing, roi, gains, packets = [], [], [], [], [], []
        parent_thread = threading.get_ident()
        ctl.cam.frame.connect(frames.append)
        ctl.cam.frame_packet.connect(lambda frame, metadata: packets.append((frame, metadata)))
        ctl.cam.frame_timed.connect(lambda frame, stamp: timed.append((frame, stamp, threading.get_ident())))
        ctl.cam.timing.connect(timing.append)
        ctl.cam.roi.connect(roi.append)
        ctl.cam.gains.connect(gains.append)
        ctl.set_roi(256, 14, 12, 20)
        ctl.set_timing(1000, .5)
        ctl.set_gains(20, 1)
        ctl.start()
        self.pump_until(lambda: len(timed) == 1000 or errors)
        self.assertEqual(errors, [])
        self.assertEqual(len(timed), 1000)
        for index, (frame, stamp, thread) in enumerate(timed):
            self.assertEqual(frame.dtype, np.uint16)
            self.assertEqual(frame.shape, (14, 256))
            self.assertTrue(np.all(frame == index))
            self.assertIs(frames[index], frame)
            self.assertEqual(stamp, index / 1000)
            self.assertEqual(thread, parent_thread)
            self.assertIs(packets[index][0], frame)
            self.assertEqual(packets[index][1]["timestamp_ns"], 10**18 + index * 1000000)
            self.assertEqual(packets[index][1]["frame_id"], index)
        self.assertEqual(timing, [{"resulting_fps": 1000, "exposure_us": 500}])
        self.assertEqual(roi[0]["OffsetX"], 12)
        self.assertEqual(gains[0]["analog"]["val"], 20)

    def test_child_crash_during_gains_or_start_reports_log_and_allows_restart(self):
        for mode in ("crash_gains", "crash_start"):
            with self.subTest(mode=mode):
                ctl, errors = self.controller(mode)
                if mode == "crash_gains":
                    ctl.set_gains(20, 1)
                else:
                    ctl.start()
                self.pump_until(lambda: bool(errors))
                self.assertIn("exit 23", errors[0])
                self.assertIn(str(ctl.log_path), errors[0])
                self.assertIn("Simulated native failure", ctl.log_path.read_text())
                ctl.close()
                ctl.mode = "frames"
                ctl.open()
                process = ctl._process
                ctl.close()
                self.assertIsNotNone(process.poll())
                self.assertIsNone(ctl._process)

    def test_open_failure_cleans_up_and_preserves_reason(self):
        ctl = ProbeController()
        ctl.mode = "open_error"
        self.addCleanup(ctl.close)
        with self.assertRaisesRegex(RuntimeError, "Simulated camera unavailable"):
            ctl.open()
        self.assertIsNone(ctl._process)

    def test_overflow_is_an_error_instead_of_a_silent_gap(self):
        ctl, errors = self.controller("overflow")
        ctl.MAX_QUEUE_ITEMS = 4
        ctl.start()
        deadline = time.monotonic() + 5
        # Intentionally stall the consumer so the bounded queue fills.
        while ctl._failure is None and time.monotonic() < deadline:
            time.sleep(.005)
        ctl.poll()
        self.assertEqual(len(errors), 1)
        self.assertIn("cannot keep up", errors[0])
        ctl.poll()
        self.assertEqual(len(errors), 1)

    def test_unresponsive_child_is_terminated_on_close(self):
        ctl, errors = self.controller("hang_close")
        process = ctl._process
        ctl.CLOSE_TIMEOUT = .2
        ctl.close()
        self.assertIsNotNone(process.poll())
        self.assertEqual(errors, [])
        ctl.close()

    def test_backend_close_interrupts_running_or_pending_start_without_state_callback(self):
        # A separate process bounds a regression that would otherwise deadlock
        # this test runner inside Qt's BlockingQueuedConnection.
        script = r'''
import threading, time
from unittest.mock import Mock
from PySide6.QtCore import QCoreApplication, QThread, QMetaObject, Qt
from polarcam.live.backend.ids_backend import IDSCamera, _StreamWorker
app = QCoreApplication([])
for pending in (False, True):
    camera = IDSCamera()
    worker = _StreamWorker(Mock(), Mock())
    worker._force_mono_format = Mock()
    worker._announce_and_queue = Mock(return_value=True)
    worker._clear_pool = Mock()
    def wait_buffer(timeout):
        time.sleep(.005)
        raise TimeoutError()
    worker._ds.WaitForFinishedBuffer.side_effect = wait_buffer
    started = threading.Event()
    worker.started.connect(started.set, Qt.DirectConnection)
    thread = QThread()
    worker.moveToThread(thread)
    camera._worker = worker
    camera._thread = thread
    camera._st.open = True
    # Deliberately leave acquiring False: the queued state callback can lag.
    if pending:
        # Close can arrive during SDK startup, after start()'s initial guard.
        worker._ds.StartAcquisition.side_effect = worker.prepare_close
    thread.start()
    QMetaObject.invokeMethod(worker, "start", Qt.QueuedConnection)
    assert started.wait(3)
    camera.close()
    assert worker._closed
    assert not thread.isRunning()
    assert not camera._st.open
print("Camera shutdown passed with stale acquisition state and during startup")
'''
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tk_receives_frames_without_any_qt_application_in_its_process(self):
        if sys.platform != "win32" and not os.environ.get("DISPLAY"):
            self.skipTest("Tk display unavailable")
        script = r'''
import sys, threading, tkinter as tk
from polarcam.live.camera_process import CameraProcessController, dispatch_camera_events
class Controller(CameraProcessController):
    def _command(self):
        return [sys.executable, "-u", sys.argv[1], "frames"]
root = tk.Tk()
root.withdraw()
ctl = Controller()
received, errors, heartbeats = [], [], []
main_thread = threading.get_ident()
status = tk.StringVar(root)
root.report_callback_exception = lambda *args: errors.append(str(args))
def frame(array, stamp):
    assert threading.get_ident() == main_thread
    assert array[0,0] == len(received)
    received.append(stamp)
    status.set(str(len(received)))
def tick():
    dispatch_camera_events()
    heartbeats.append(1)
    if len(received) == 1000:
        root.quit()
    else:
        root.after(1, tick)
ctl.cam.frame_timed.connect(frame)
ctl.cam.error.connect(errors.append)
try:
    ctl.open()
    ctl.start()
    root.after(0, tick)
    root.after(10000, root.quit)
    root.mainloop()
    assert len(received) == 1000, (len(received), errors)
    assert status.get() == "1000"
    assert not errors, errors
    assert not any(key.startswith("PySide6") for key in sys.modules)
    print("Delivered 1000 frames to Tk without Qt in the GUI process")
finally:
    ctl.close()
    root.destroy()
'''
        result = subprocess.run([sys.executable, "-c", script, str(PROBE)],
                                capture_output=True, text=True, timeout=20, env=cli._tk_environment())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Delivered 1000", result.stdout)


if __name__ == "__main__":
    unittest.main()
