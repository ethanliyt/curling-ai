"""Client for the in-game CurlingBridge (newline-delimited JSON over localhost TCP).

The bridge is the server (it starts with the game); the engine connects to it.
Messages from the game arrive on a background thread and are queued.
"""
from __future__ import annotations

import json
import queue
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_PORT = 47321


class BridgeClosed(RuntimeError):
    pass


class BridgeClient:
    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                 log_path: Optional[Path] = None):
        self.host, self.port = host, port
        self.sock: Optional[socket.socket] = None
        self.inbox: "queue.Queue[dict]" = queue.Queue()
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None
        self._log_lock = threading.Lock()

    # -- connection ---------------------------------------------------------------------
    def connect(self, timeout: float = 90.0) -> "BridgeClient":
        deadline = time.time() + timeout
        while True:
            try:
                self.sock = socket.create_connection((self.host, self.port), timeout=2.0)
                break
            except OSError:
                if time.time() > deadline:
                    raise TimeoutError(f"no bridge on {self.host}:{self.port}")
                time.sleep(0.5)
        self.sock.settimeout(None)
        threading.Thread(target=self._read_loop, daemon=True, name="bridge-reader").start()
        return self

    def close(self) -> None:
        if self.sock:
            try:        # the reader thread's file object keeps the connection open past close()
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
        if self._log:
            self._log.close()

    def _read_loop(self) -> None:
        assert self.sock is not None
        with self.sock.makefile("r", encoding="utf-8", newline="\n") as f:
            try:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._write_log("in", msg)
                    self.inbox.put(msg)
            except OSError:
                pass
        self.inbox.put({"type": "__closed"})

    def _write_log(self, direction: str, msg: dict) -> None:
        if not self._log:
            return
        with self._log_lock:
            self._log.write(json.dumps({"dir": direction, "t": round(time.time(), 3), "msg": msg}) + "\n")
            self._log.flush()

    # -- messaging ----------------------------------------------------------------------
    def send(self, cmd: str, **fields: Any) -> None:
        if self.sock is None:
            raise BridgeClosed("not connected")
        msg = {"cmd": cmd, **fields}
        self._write_log("out", msg)
        self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def recv(self, timeout: Optional[float] = None) -> dict:
        msg = self.inbox.get(timeout=timeout)
        if msg.get("type") == "__closed":
            raise BridgeClosed("bridge connection closed")
        return msg

    def wait_for(self, msg_type: str, timeout: float = 30.0,
                 pred: Optional[Callable[[dict], bool]] = None,
                 on_other: Optional[Callable[[dict], None]] = None) -> dict:
        """Wait for a message of a given type; other messages go to on_other (or are dropped)."""
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {msg_type}")
            try:
                msg = self.recv(timeout=remaining)
            except queue.Empty:
                continue
            if msg.get("type") == msg_type and (pred is None or pred(msg)):
                return msg
            if on_other:
                on_other(msg)
