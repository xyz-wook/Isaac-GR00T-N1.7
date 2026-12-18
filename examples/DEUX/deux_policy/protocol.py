"""Wire protocol between the DEUX ROS 2 adapter and a policy server.

It is the protocol of GR00T's PolicyServer (gr00t/policy/server_client.py), so the adapter can talk to
an Isaac-GR00T server and to the LeRobot server in this package without changes:

    request   msgpack {"endpoint": "get_action" | "reset" | "ping" | "kill", "data": {...}}
    get_action data    {"observation": obs, "options": None}
    get_action reply   [action, info]
    error reply        {"error": "<message>"}

Arrays travel as msgpack_numpy envelopes. GR00T's np.save envelope ({"__ndarray_class__": True,
"as_npy": ...}) is accepted too. Object-dtype arrays are refused in both directions, because decoding
them would run pickle on bytes from the network.

Observation (batch 1, one time step):
    video     {cam: uint8 [1, 1, H, W, 3] RGB}          cam in spec.CAMERAS, native resolution
    state     {part: float32 [1, 1, 7]}                 part in spec.PARTS, radians
    language  {"annotation.human.task_description": [[task]]}

Action reply:
    {part: float32 [1, T, 7]}                          absolute joint targets, one row per dataset frame
"""
from __future__ import annotations

import io
import time
import traceback
from typing import Any, Callable, Dict, Optional

import msgpack
import msgpack_numpy as mnp
import numpy as np


def _encode(obj):
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "O":
        raise TypeError(f"refusing to send an object-dtype array (shape {obj.shape})")
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return mnp.encode(obj)


def _decode(obj):
    if isinstance(obj, dict):
        if obj.get("__ndarray_class__") or obj.get(b"__ndarray_class__"):
            payload = obj.get("as_npy", obj.get(b"as_npy"))
            return np.load(io.BytesIO(payload), allow_pickle=False)
        nd, kind = obj.get(b"nd", obj.get("nd")), obj.get(b"kind", obj.get("kind"))
        if nd and kind in (b"O", "O"):
            raise ValueError("refusing to decode an object-dtype array (it would need pickle)")
    return mnp.decode(obj)


def pack(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_encode)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_decode, raw=False)


class PolicyClient:
    """ZMQ REQ client. Same calls as gr00t.policy.server_client.PolicyClient, without gr00t or torch."""

    def __init__(self, host: str = "localhost", port: int = 5555, timeout_ms: int = 2000):
        import zmq

        self._zmq = zmq
        self.context = zmq.Context()
        self.addr, self.timeout_ms = f"tcp://{host}:{port}", timeout_ms
        self._open()

    def _open(self):
        self.socket = self.context.socket(self._zmq.REQ)
        self.socket.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
        self.socket.setsockopt(self._zmq.LINGER, 0)
        self.socket.connect(self.addr)

    def call(self, endpoint: str, data: Optional[dict] = None, requires_input: bool = True):
        request: Dict[str, Any] = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        try:
            self.socket.send(pack(request))
            reply = self.socket.recv()
        except self._zmq.error.Again:
            self.socket.close()
            self._open()  # a REQ socket cannot be reused after a timeout
            raise TimeoutError(f"no reply from {self.addr} within {self.timeout_ms} ms")
        if reply == b"ERROR":
            raise RuntimeError("server error: is this a policy server?")
        response = unpack(reply)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"server error: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            self.call("ping", requires_input=False)
            return True
        except Exception:  # noqa: BLE001
            return False

    def get_action(self, observation: dict, options: Optional[dict] = None):
        return tuple(self.call("get_action", {"observation": observation, "options": options}))

    def reset(self, options: Optional[dict] = None):
        return self.call("reset", {"options": options})

    def close(self):
        self.socket.close()
        self.context.term()


def serve(policy, host: str, port: int, tag: str = "policy", log: Callable[[str], None] = print):
    """Serve ``policy`` (get_action(observation, options) -> (action, info), reset(options)) until "kill"."""
    import zmq

    endpoints = {
        "ping": (lambda: {"status": "ok", "message": f"{tag} server is running"}, False),
        "reset": (policy.reset, True),
        "get_modality_config": (getattr(policy, "get_modality_config", lambda: {}), False),
        "get_action": (policy.get_action, True),
    }
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://{host}:{port}")
    log(f"[{tag}] server ready on tcp://{host}:{port}")
    try:
        while True:
            try:
                req = unpack(sock.recv())
                ep = req.get("endpoint", "get_action")
                if ep == "kill":
                    sock.send(pack({"status": "ok"}))
                    break
                if ep not in endpoints:
                    raise ValueError(f"unknown endpoint {ep!r}")
                fn, needs_input = endpoints[ep]
                t0 = time.monotonic()
                res = fn(**(req.get("data") or {})) if needs_input else fn()
                if ep == "get_action" and isinstance(res, tuple):
                    res = list(res)
                reply = pack(res)
                if ep == "get_action" and getattr(policy, "calls", 0) % 50 == 1:
                    log(f"[{tag}] get_action #{policy.calls}: {1000 * (time.monotonic() - t0):.0f} ms")
                sock.send(reply)
            except Exception as e:  # noqa: BLE001  reply like the GR00T server does so the client sees the error
                traceback.print_exc()
                sock.send(pack({"error": f"{type(e).__name__}: {e}"}))
    finally:
        sock.close()
        ctx.term()
