"""Parking for the serial worker, with the interface of Scheduler."""
from contextlib import contextmanager
import threading
import time

from scheduler import HOLD_SECONDS, Busy


class SerialPower:
    def __init__(self, lock, writer, reader):
        self.lock = lock            # Held by whoever talks to the worker.
        self.writer = writer
        self.reader = reader
        self.power = "ready"        # Also parking, parked or loading.
        self.active = 0             # Requests running or waiting.
        self.count = threading.Lock()
        self.open = threading.Event()   # Clear while a hold keeps requests out.
        self.open.set()
        self.last_active = time.monotonic()

    def status(self):
        active = self.active
        idle = 0. if active else round(time.monotonic()-self.last_active, 1)
        return {"power": self.power, "active": active, "idle_seconds": idle}

    @contextmanager
    def request(self):
        """The worker for one request, with the experts loaded."""
        with self.count:
            self.active += 1
        try:
            if not self.open.wait(HOLD_SECONDS):
                self.open.set()
            with self.lock:
                self._move("ready")
                yield
        finally:
            with self.count:
                self.active -= 1
                self.last_active = time.monotonic()

    def set_power(self, target, hold=False):
        with self.count:
            if target == "parked" and self.active:
                raise Busy("worker has active requests")
            if hold:
                self.open.clear()
            else:
                self.open.set()
        with self.lock:
            # A request that came after a hold still waits for it to end.
            if target == "parked" and self.active and not hold:
                raise Busy("interrupted by another request")
            self._move(target)

    def _move(self, target):
        if self.power == target:
            return
        command, self.power = ("park", "parking") if target == "parked" else ("unpark", "loading")
        print(command, file=self.writer, flush=True)
        if self.reader.readline() != target+"\n":
            raise RuntimeError("power state mismatch")
        self.power = target
        self.last_active = time.monotonic()
