"""Control-side logic of the ROS 2 adapter, kept free of ROS so it can be tested anywhere.

Chunk handling: the policy returns T absolute joint targets spaced 1/fps apart, starting at the time
the observation was taken. By the time the reply arrives part of the chunk is already in the past;
``build_schedule`` skips that part and resamples the rest at the control rate. Arm targets are smoothed
across the seam with the last command (``smooth_arms``) and limited per tick (``clamp_step``).

Moves to a fixed pose (start pose, park pose) are minimum-jerk segments whose duration keeps the peak
joint speed under a limit (``home_schedule``). With a reference path (``reference_vertices``) the arms
first fold back and then unfold onto the goal, which keeps the hands high over the table while moving.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .spec import ARM_DOF, ARM_PREFIX, HAND_DOF, PART_DIM, PARTS


# ---------------------------------------------------------------- messages -> vectors
def arm_vectors_from_joint_state(names: Sequence[str], positions: Sequence[float]) -> Optional[Dict[str, np.ndarray]]:
    """JointState -> {"left_arm": (7,), "right_arm": (7,)}: joints by prefix, sorted by joint number (as the converter)."""

    def joint_no(name: str) -> int:
        digits = "".join(c for c in name if c.isdigit())
        return int(digits) if digits else 0

    out = {}
    for side, prefix in ARM_PREFIX.items():
        idx = sorted((i for i, n in enumerate(names) if n.startswith(prefix)), key=lambda i: joint_no(names[i]))
        if len(idx) != ARM_DOF or max(idx) >= len(positions):
            return None
        out[f"{side}_arm"] = np.asarray([positions[i] for i in idx], np.float32)
    return out


def hand_vector_from_motors(motors) -> Optional[np.ndarray]:
    """HandCtlMessage.motors -> (7,) rad in message order (as the converter). None unless exactly 7 motors."""
    if len(motors) != HAND_DOF:
        return None
    return np.asarray([m.rad for m in motors], np.float32)


# ---------------------------------------------------------------- policy reply
def parse_action(action) -> Dict[str, np.ndarray]:
    """Server reply -> {part: (T, 7)}. Raises ValueError on a missing part, a wrong shape or a non-finite value."""
    if isinstance(action, dict) and "action" in action and len(action) == 1:
        action = action["action"]
    if not isinstance(action, dict):
        raise ValueError(f"action must be a dict, got {type(action).__name__}")
    missing = [k for k in PARTS if k not in action]
    if missing:
        raise ValueError(f"action is missing {missing} (got {list(action)})")
    parts, horizon = {}, None
    for key in PARTS:
        arr = np.asarray(action[key], np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != PART_DIM[key] or not np.isfinite(arr).all():
            raise ValueError(f"bad action {key}: shape {arr.shape} or NaN/inf")
        if horizon is not None and arr.shape[0] != horizon:
            raise ValueError("action parts have different horizons")
        horizon = arr.shape[0]
        parts[key] = arr
    return parts


def smooth_arms(parts: Dict[str, np.ndarray], window: int, polyorder: int,
                anchor: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Savitzky-Golay over the arm rows. The last published command (anchor) is prepended so the new chunk
    joins the old one smoothly. Hands are passed through."""
    out = {k: v.copy() for k, v in parts.items()}
    if window <= 1:
        return out
    from scipy.signal import savgol_filter

    for key in ("left_arm", "right_arm"):
        values = parts[key]
        pad = window // 2 if anchor is not None else 0
        if pad:
            values = np.concatenate([np.repeat(np.asarray(anchor[key], np.float32)[None, :], pad, axis=0), values])
        win = min(window, len(values))
        if win % 2 == 0:
            win -= 1
        if win >= 3 and win > polyorder:
            out[key] = savgol_filter(values, win, polyorder, axis=0, mode="nearest")[pad:].astype(np.float32)
    return out


def build_schedule(parts: Dict[str, np.ndarray], tau0: float, tau_end: float, fps: float, control_hz: float,
                   speed: float = 1.0) -> List[Dict[str, np.ndarray]]:
    """Resample a chunk (rows 1/fps apart, row 0 at the observation time) at the control rate.

    tau0: seconds of the chunk already past (the latency); tau_end: last chunk time to execute.
    Returns one {part: (7,)} per control tick; empty if the whole chunk is already past."""
    horizon = next(iter(parts.values())).shape[0]
    t_chunk = np.arange(horizon) / fps
    tau_end = min(tau_end, t_chunk[-1])
    if tau0 > tau_end:
        return []
    taus = np.arange(tau0, tau_end + 1e-9, speed / control_hz)
    steps: List[Dict[str, np.ndarray]] = [{} for _ in taus]
    for key, arr in parts.items():
        cols = np.stack([np.interp(taus, t_chunk, arr[:, d]) for d in range(arr.shape[1])], axis=1)
        for i in range(len(taus)):
            steps[i][key] = cols[i].astype(np.float32)
    return steps


def clamp_step(prev: np.ndarray, target: np.ndarray, max_delta: float) -> np.ndarray:
    """Limit each joint's change to +-max_delta (0 = no limit)."""
    if max_delta <= 0:
        return np.asarray(target, np.float32)
    return (prev + np.clip(target - prev, -max_delta, max_delta)).astype(np.float32)


# ---------------------------------------------------------------- moves to a fixed pose
def home_schedule(start: Dict[str, np.ndarray], goal: Dict[str, np.ndarray], control_hz: float,
                  arm_max_vel: float, hand_max_vel: float, min_time: float) -> Tuple[List[Dict[str, np.ndarray]], float]:
    """Minimum-jerk move start -> goal, one entry per control tick. The duration keeps the peak speed
    (1.875 x mean) under arm_max_vel / hand_max_vel. Parts missing from goal are left out of the steps."""
    peak = 1.875
    keys = [k for k in PARTS if k in goal]
    duration = min_time
    for key in keys:
        vmax = arm_max_vel if key.endswith("_arm") else hand_max_vel
        dist = float(np.max(np.abs(np.asarray(goal[key]) - np.asarray(start[key]))))
        duration = max(duration, peak * dist / vmax)
    n = max(1, int(np.ceil(duration * control_hz)))
    steps = []
    for i in range(1, n + 1):
        s = i / n
        w = 10 * s**3 - 15 * s**4 + 6 * s**5
        steps.append({k: (np.asarray(start[k]) + w * (np.asarray(goal[k]) - np.asarray(start[k]))).astype(np.float32)
                      for k in keys})
    return steps, duration


# Reference path from the park pose to the start pose (and back). j1 swings the arm back while j4 bends
# the elbow, so the arm stays folded; then j1 comes forward with the elbow bent; then the elbow opens.
J1_BACK_SIGN = {"left_arm": +1.0, "right_arm": -1.0}
J1_LIMIT = {"left_arm": (np.radians(-200.0), np.radians(80.0)), "right_arm": (np.radians(-80.0), np.radians(200.0))}
J1_LIMIT_MARGIN = 0.1
J4_BEND_SIGN = {"left_arm": +1.0, "right_arm": -1.0}
J4_LIMIT = {"left_arm": (-0.244346, 2.094395), "right_arm": (-2.094395, 0.244346)}  # URDF
J4_LIMIT_MARGIN = 0.05


def reference_vertices(park: Dict[str, Sequence[float]], goal: Dict[str, Sequence[float]], back: float,
                       tuck_j4: float = 0.0, follow: float = 1.0) -> Dict[str, List[np.ndarray]]:
    """Per-arm corner points of the reference path: [park, back, tuck, pre, goal].

    back: how far j1 swings back [rad]; tuck_j4: elbow bend at the tuck corner [rad] (0 = the simpler
    [park, tuck, goal] path); follow: share of the j1 swing the elbow bends along with it."""
    out = {}
    for key in ("left_arm", "right_arm"):
        p0 = np.asarray(park[key], np.float32)
        g = np.asarray(goal[key], np.float32)
        lo, hi = J1_LIMIT[key]
        b = p0.copy()
        b[0] = np.clip(p0[0] + J1_BACK_SIGN[key] * back, lo + J1_LIMIT_MARGIN, hi - J1_LIMIT_MARGIN)
        if tuck_j4 <= 0:
            if back <= 0:
                out[key] = [p0, g]
                continue
            b[3] = g[3]
            out[key] = [p0, b, g]
            continue
        j4lo, j4hi = J4_LIMIT[key]
        bend = float(np.clip(J4_BEND_SIGN[key] * max(tuck_j4, abs(float(g[3]))), j4lo + J4_LIMIT_MARGIN, j4hi - J4_LIMIT_MARGIN))
        b[3] = float(np.clip(J4_BEND_SIGN[key] * max(abs(float(p0[3])), min(follow * back, abs(bend))),
                             j4lo + J4_LIMIT_MARGIN, j4hi - J4_LIMIT_MARGIN))
        tuck = b.copy()
        tuck[3] = bend
        pre = g.copy()
        pre[3] = bend
        out[key] = [p0, b, tuck, pre, g] if back > 0 else [p0, tuck, pre, g]
    return out


def nearest_on_polyline(q: np.ndarray, verts: List[np.ndarray]) -> Tuple[int, np.ndarray, float]:
    """Closest point to q on the polyline: (segment i = verts[i] -> verts[i+1], point, distance). Ties go to the later segment."""
    best = None
    for i in range(len(verts) - 1):
        a, b = verts[i], verts[i + 1]
        ab = b - a
        l2 = float(ab @ ab)
        t = 0.0 if l2 < 1e-12 else float(np.clip((q - a) @ ab / l2, 0.0, 1.0))
        pt = (a + t * ab).astype(np.float32)
        dist = float(np.linalg.norm(q - pt))
        if best is None or dist <= best[2] + 1e-9:
            best = (i, pt, dist)
    return best


def reference_waypoints(start: Dict[str, np.ndarray], goal: Dict[str, np.ndarray],
                        verts: Dict[str, List[np.ndarray]], join_eps: float
                        ) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, float]]:
    """Waypoints current pose -> nearest point of each arm's reference path -> remaining corners -> goal,
    and each arm's join distance. A join shorter than join_eps is skipped. Hands (if in goal) go to the
    goal on the first segment; an arm with fewer waypoints waits at its goal."""
    seqs, join = {}, {}
    for key, vs in verts.items():
        i, pt, dist = nearest_on_polyline(np.asarray(start[key], np.float32), vs)
        seq = ([pt] if dist >= join_eps else []) + [v.copy() for v in vs[i + 1:]]
        dedup: List[np.ndarray] = []
        for v in seq:
            if not dedup or float(np.max(np.abs(v - dedup[-1]))) > 1e-4:
                dedup.append(v)
        seqs[key], join[key] = dedup, dist
    n = max(len(sq) for sq in seqs.values())
    wps = []
    for j in range(n):
        wp = {k: np.asarray(goal[k], np.float32).copy() for k in goal}
        for key, sq in seqs.items():
            wp[key] = sq[min(j, len(sq) - 1)]
        wps.append(wp)
    return wps, join


def move_steps(start: Dict[str, np.ndarray], goal: Dict[str, np.ndarray], control_hz: float, arm_max_vel: float,
               hand_max_vel: float, min_time: float, ref: Optional[Dict[str, List[np.ndarray]]] = None,
               join_eps: float = 0.02) -> Tuple[List[Dict[str, np.ndarray]], float, Dict[str, float]]:
    """Ticks for a move to goal, straight or along a reference path (stopping at each waypoint)."""
    if ref is None:
        steps, duration = home_schedule(start, goal, control_hz, arm_max_vel, hand_max_vel, min_time)
        return steps, duration, {}
    wps, join = reference_waypoints(start, goal, ref, join_eps)
    steps, duration, prev = [], 0.0, start
    for wp in wps:
        seg, dt = home_schedule(prev, wp, control_hz, arm_max_vel, hand_max_vel, min_time / 2)
        steps += seg
        duration += dt
        prev = wp
    return steps, duration, join
