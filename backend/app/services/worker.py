"""Isolated sequential benchmark worker process manager with live event streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

from tensorfit.config import get_settings
from tensorfit.persistence import Experiment, get_db_manager

logger = logging.getLogger("tensorfit.worker")


class EventHub:
    """In-memory pub/sub hub bridging worker progress to WebSocket clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[int, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}
        self._history: dict[int, deque[dict[str, Any]]] = {}

    def publish(self, experiment_id: int, event: dict[str, Any]) -> None:
        with self._lock:
            hist = self._history.setdefault(experiment_id, deque(maxlen=250))
            hist.append(event)
            subs = list(self._queues.get(experiment_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                continue

    def history(self, experiment_id: int) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history.get(experiment_id, ()))

    def subscribe(self, experiment_id: int, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        with self._lock:
            self._queues.setdefault(experiment_id, []).append((loop, q))
        return q

    def unsubscribe(self, experiment_id: int, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._queues.get(experiment_id, [])
            self._queues[experiment_id] = [(lp, item) for (lp, item) in subs if item is not q]


class BenchmarkWorkerManager:
    """Runs benchmark experiments sequentially in an isolated Python subprocess.

    Prevents concurrent benchmark jobs from competing for CPU caches or GPU memory.
    """

    def __init__(self) -> None:
        self.hub = EventHub()
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, dict[str, Any]]] = deque()
        self._active_id: int | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def enqueue(self, experiment_id: int, config: dict[str, Any]) -> int:
        with self._lock:
            self._queue.append((experiment_id, config))
            pos = len(self._queue)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run_loop, daemon=True, name="tf-bench-worker")
                self._thread.start()
        self.hub.publish(
            experiment_id,
            {"type": "queued", "experiment_id": experiment_id, "queue_position": pos, "ts": time.time()},
        )
        return pos

    def request_cancel(self, experiment_id: int) -> bool:
        db = get_db_manager()
        with db.session() as sess:
            exp = sess.get(Experiment, experiment_id)
            if exp is None:
                return False
            exp.cancel_requested = True
            if exp.status == "pending":
                exp.status = "cancelled"

        with self._lock:
            # Remove if still queued
            new_q = deque(item for item in self._queue if item[0] != experiment_id)
            removed = len(new_q) != len(self._queue)
            self._queue = new_q
            if self._active_id == experiment_id and self._active_proc is not None:
                self.hub.publish(
                    experiment_id,
                    {"type": "log", "message": "Cancellation requested; stopping active worker gracefully..."},
                )
        if removed:
            self.hub.publish(experiment_id, {"type": "cancelled", "experiment_id": experiment_id})
        return True

    def active_experiment_id(self) -> int | None:
        with self._lock:
            return self._active_id

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._active_id = None
                    self._active_proc = None
                    return
                exp_id, cfg = self._queue.popleft()
                self._active_id = exp_id

            self._execute_isolated(exp_id, cfg)

    def _execute_isolated(self, experiment_id: int, config: dict[str, Any]) -> None:
        settings = get_settings()
        cfg_file = settings.artifacts_dir / f"job_{experiment_id}_config.json"
        cfg_file.write_text(json.dumps(config), encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "backend.app.services.worker_runner",
            "--experiment-id",
            str(experiment_id),
            "--config-file",
            str(cfg_file),
            "--database-url",
            settings.database_url,
        ]
        self.hub.publish(
            experiment_id,
            {"type": "started", "experiment_id": experiment_id, "message": "Isolated benchmark worker started."},
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._active_proc = proc

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("TF_EVENT:"):
                    try:
                        payload = json.loads(line[len("TF_EVENT:"):])
                        self.hub.publish(experiment_id, payload)
                    except json.JSONDecodeError:
                        self.hub.publish(experiment_id, {"type": "log", "message": line})
                else:
                    self.hub.publish(experiment_id, {"type": "log", "message": line})

            rc = proc.wait()
            if rc != 0:
                logger.warning("Worker for experiment %s exited with rc=%s", experiment_id, rc)
                db = get_db_manager()
                with db.session() as sess:
                    exp = sess.get(Experiment, experiment_id)
                    if exp and exp.status == "running":
                        exp.status = "failed"
                        exp.error_message = f"Worker exited with code {rc}"
                self.hub.publish(
                    experiment_id,
                    {"type": "failed", "experiment_id": experiment_id, "exit_code": rc},
                )
        except Exception as exc:
            logger.exception("Failed running isolated worker for experiment %s", experiment_id)
            db = get_db_manager()
            with db.session() as sess:
                exp = sess.get(Experiment, experiment_id)
                if exp:
                    exp.status = "failed"
                    exp.error_message = str(exc)
            self.hub.publish(
                experiment_id,
                {"type": "failed", "experiment_id": experiment_id, "message": str(exc)},
            )
        finally:
            with self._lock:
                self._active_proc = None
                self._active_id = None


worker_manager = BenchmarkWorkerManager()
