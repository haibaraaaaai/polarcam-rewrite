"""Camera-free subprocess exercising the production Qt/IPC bridge."""
import os
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import Signal, Slot, Qt
from polarcam.live.backend import ids_backend
from polarcam.live.camera_process import _run_camera_process


MODE = sys.argv[1]


class ProbeCamera(ids_backend.IDSCamera):
    # Never call the real camera methods: this fixture needs no camera or SDK.
    @Slot()
    def open(self):
        if MODE == "open_error":
            self.error.emit("Simulated camera unavailable")
        else:
            self.opened.emit("test camera")

    def crash(self):
        print("Simulated native failure", file=sys.stderr, flush=True)
        os._exit(23)

    @Slot()
    def start(self):
        if MODE == "crash_start":
            self.crash()
        self.started.emit()
        if MODE == "frames":
            # Deliver from a producer thread, through the real queued Qt relay.
            self.producer = threading.Thread(target=self.produce)
            self.producer.start()
        elif MODE == "overflow":
            for index in range(100):
                self._publish_packet(np.full((14, 256), index, dtype=np.uint16), self.packet(index))

    def produce(self):
        for index in range(1000):
            self.incoming.emit(np.full((14, 256), index, dtype=np.uint16), self.packet(index))

    @staticmethod
    def packet(index):
        return {"received_at": index / 1000, "timestamp_ns": 10**18 + index * 1000000,
                "frame_id": index, "incomplete": False}

    @Slot()
    def stop(self):
        self.stopped.emit()

    @Slot()
    def close(self):
        if MODE == "hang_close":
            time.sleep(60)
        if hasattr(self, "producer"):
            self.producer.join(2)
        self.closed.emit()

    def set_timing(self, fps, exposure_ms):
        self.timing.emit({"resulting_fps": fps, "exposure_us": 1000 * exposure_ms})

    def set_gains(self, analog, digital):
        if MODE == "crash_gains":
            self.crash()
        self.gains.emit({"analog": {"val": analog}, "digital": {"val": digital}})

    def set_roi(self, w, h, x, y):
        self.roi.emit({"Width": w, "Height": h, "OffsetX": x, "OffsetY": y})

    def full_sensor(self):
        self.set_roi(256, 14, 0, 0)

    def refresh_roi(self):
        pass

    def refresh_timing(self):
        pass

    def refresh_gains(self):
        pass

    def auto_desaturate(self, *args):
        pass


class ThreadedProbeCamera(ProbeCamera):
    incoming = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.incoming.connect(self._publish_packet, Qt.QueuedConnection)


ids_backend.IDSCamera = ThreadedProbeCamera
_run_camera_process()
