from __future__ import annotations

import bisect
import json
import math
import queue
import socket
import threading
from abc import ABC, abstractmethod
from dataclasses import fields
from typing import Iterable, List, Optional, Tuple

from core.io_schema import Measurement
from sim.replay import arrival_time


class MeasurementSource(ABC):
    name: str = ""
    clock: str = "SIM"
    open_ended: bool = False      # True for live sources (manual, socket, ROS) with no fixed end time

    @abstractmethod
    def reset(self) -> None:
        """Rewind playback cursor to the beginning."""

    @abstractmethod
    def poll(self, t_now_s: float) -> List[Measurement]:
        """Return undelivered measurements with arrival_time <= t_now_s in arrival order."""

    @abstractmethod
    def time_span(self) -> Optional[Tuple[float, float]]:
        """Return (first_arrival_s, last_arrival_s), or None if empty or open-ended."""

    def close(self) -> None:
        pass


class BufferedSource(MeasurementSource):
    """Arrival-ordered measurement buffer with playback cursor and thread-safe push()."""

    def __init__(self, measurements: Iterable[Measurement] = (), name: str = "", clock: str = "SIM",
                 open_ended: bool = False) -> None:
        self.name, self.clock, self.open_ended = name, clock, open_ended
        self._m: List[Measurement] = sorted(measurements, key=arrival_time)
        self._k = 0
        self._inbox: "queue.SimpleQueue[Measurement]" = queue.SimpleQueue()

    def push(self, m: Measurement) -> None:
        self._inbox.put(m)

    def _drain(self) -> None:
        while True:
            try:
                m = self._inbox.get_nowait()
            except queue.Empty:
                return
            i = bisect.bisect_right(self._m, arrival_time(m), key=arrival_time)
            # Ensure late-arriving messages still get delivered on the next poll
            self._m.insert(max(i, self._k), m)

    def __len__(self) -> int:
        return len(self._m)

    def reset(self) -> None:
        self._drain()
        self._k = 0

    def poll(self, t_now_s: float) -> List[Measurement]:
        self._drain()
        out: List[Measurement] = []
        while self._k < len(self._m) and arrival_time(self._m[self._k]) <= t_now_s:
            out.append(self._m[self._k])
            self._k += 1
        return out

    def time_span(self) -> Optional[Tuple[float, float]]:
        self._drain()
        if self.open_ended or not self._m:
            return None
        return arrival_time(self._m[0]), arrival_time(self._m[-1])

    def clear(self) -> None:
        self._drain()
        self._m, self._k = [], 0


_MEAS_FIELDS = {f.name for f in fields(Measurement)}


class UdpJsonSource(BufferedSource):
    """UDP listener parsing JSON objects/lists matching Measurement fields (t_meas_s required; unknown keys ignored)."""

    def __init__(self, host: str = "0.0.0.0", port: int = 9870, clock: str = "SIM") -> None:
        super().__init__(name=f"UDP {host}:{port}", clock=clock, open_ended=True)
        self.n_bad = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, name="udp-json-source", daemon=True)
        self._th.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            for obj in self._parse(data):
                try:
                    kw = {k: v for k, v in obj.items() if k in _MEAS_FIELDS}
                    kw.setdefault("clock", self.clock)
                    self.push(Measurement(**kw))
                except (TypeError, ValueError):
                    self.n_bad += 1

    def _parse(self, data: bytes) -> List[dict]:
        out: List[dict] = []
        for line in data.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                self.n_bad += 1
                continue
            out.extend(v if isinstance(v, list) else [v])
        return [o for o in out if isinstance(o, dict)]

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._th.join(timeout=1.0)


def first_arrival(src: MeasurementSource) -> float:
    span = src.time_span()
    return span[0] if span else math.nan
