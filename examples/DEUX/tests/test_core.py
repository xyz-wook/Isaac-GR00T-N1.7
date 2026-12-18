"""Unit tests for the pure parts: spec, wire protocol, control logic, image letterbox, dataset flattening."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deux_policy import control, protocol  # noqa: E402
from deux_policy.image import letterbox, letterbox_geometry  # noqa: E402
from deux_policy.spec import ARM_JOINT_NAMES, LAUNDRY_HOME, PARTS, STATE_DIM, join_parts, split_vector  # noqa: E402


def test_vector_roundtrip():
    v = np.arange(STATE_DIM, dtype=np.float32)
    parts = split_vector(v)
    assert list(parts) == list(PARTS) and parts["left_hand"][0] == 14
    assert np.array_equal(join_parts(parts), v)
    with pytest.raises(ValueError):
        split_vector(np.zeros(27))


def test_protocol_roundtrip_and_pickle_refusal():
    obs = {"video": {"ego": np.zeros((1, 1, 4, 5, 3), np.uint8)}, "state": {"left_arm": np.ones((1, 1, 7), np.float32)},
           "language": {"k": [["Fold the laundry"]]}}
    back = protocol.unpack(protocol.pack({"endpoint": "get_action", "data": {"observation": obs}}))
    o = back["data"]["observation"]
    assert o["video"]["ego"].dtype == np.uint8 and o["video"]["ego"].shape == (1, 1, 4, 5, 3)
    assert np.array_equal(o["state"]["left_arm"], obs["state"]["left_arm"])
    with pytest.raises(TypeError):
        protocol.pack({"x": np.array([object()], dtype=object)})
    import msgpack
    forged = msgpack.packb({b"nd": True, b"kind": b"O", b"type": "|O", b"shape": [1], b"data": b"x"})
    with pytest.raises(ValueError):
        protocol.unpack(forged)


def test_gr00t_npy_envelope_is_accepted():
    import io

    buf = io.BytesIO()
    np.save(buf, np.arange(3, dtype=np.float32), allow_pickle=False)
    import msgpack
    data = msgpack.packb({"a": {"__ndarray_class__": True, "as_npy": buf.getvalue()}})
    assert np.array_equal(protocol.unpack(data)["a"], np.arange(3, dtype=np.float32))


def test_arm_vectors_sorted_by_joint_number():
    names = list(reversed(ARM_JOINT_NAMES)) + ["lift_joint"]
    pos = list(range(len(names)))
    v = control.arm_vectors_from_joint_state(names, pos)
    assert v["left_arm"].tolist() == [13, 12, 11, 10, 9, 8, 7]
    assert control.arm_vectors_from_joint_state(names[:-3], pos) is None


def test_hand_vector_needs_seven_motors():
    motors = [SimpleNamespace(rad=float(i)) for i in range(7)]
    assert control.hand_vector_from_motors(motors).tolist() == list(range(7))
    assert control.hand_vector_from_motors(motors[:6]) is None


def test_parse_action_checks():
    good = {k: np.zeros((1, 30, 7), np.float32) for k in PARTS}
    assert control.parse_action(good)["left_arm"].shape == (30, 7)
    with pytest.raises(ValueError):
        control.parse_action({k: v for k, v in good.items() if k != "right_hand"})
    bad = dict(good, left_arm=np.full((1, 30, 7), np.nan, np.float32))
    with pytest.raises(ValueError):
        control.parse_action(bad)
    with pytest.raises(ValueError):
        control.parse_action(dict(good, left_hand=np.zeros((1, 20, 7), np.float32)))


def test_schedule_skips_latency_and_resamples():
    parts = {k: np.zeros((30, 7), np.float32) for k in PARTS}
    parts["left_arm"][:, 0] = np.arange(30) / 30.0  # 1 rad/s ramp at 30 fps
    steps = control.build_schedule(parts, tau0=0.2, tau_end=29 / 30, fps=30, control_hz=100)
    assert abs(steps[0]["left_arm"][0] - 0.2) < 1e-5  # first tick = 0.2 s into the chunk
    assert len(steps) == int(np.floor((29 / 30 - 0.2) * 100 + 1e-9)) + 1
    assert control.build_schedule(parts, tau0=1.5, tau_end=29 / 30, fps=30, control_hz=100) == []


def test_clamp_and_smooth():
    prev = np.zeros(7, np.float32)
    assert np.allclose(control.clamp_step(prev, np.full(7, 1.0, np.float32), 0.02), 0.02)
    parts = {k: np.zeros((30, 7), np.float32) for k in PARTS}
    parts["left_arm"] += 1.0
    anchor = {k: np.zeros(7, np.float32) for k in PARTS}
    sm = control.smooth_arms(parts, 11, 2, anchor)
    assert sm["left_arm"][0, 0] < 1.0 and abs(sm["left_arm"][-1, 0] - 1.0) < 1e-5  # seam softened toward the anchor
    assert np.array_equal(sm["left_hand"], parts["left_hand"])


def test_home_schedule_speed_and_endpoint():
    start = {k: np.zeros(7, np.float32) for k in PARTS}
    goal = {k: np.asarray(v, np.float32) for k, v in LAUNDRY_HOME.items()}
    steps, dur = control.home_schedule(start, goal, 100.0, 0.3, 1.0, 1.0)
    arr = np.stack([np.concatenate([s["left_arm"], s["right_arm"]]) for s in steps])
    assert np.allclose(arr[-1], np.concatenate([goal["left_arm"], goal["right_arm"]]))
    assert np.abs(np.diff(arr, axis=0)).max() <= 0.3 / 100 * 1.01


def test_reference_path_reaches_goal_and_respects_limits():
    park = {"left_arm": [0, 0, 0, 0.05, 0, 0, 0], "right_arm": [0, 0, 0, -0.05, 0, 0, 0]}
    goal = {k: np.asarray(v, np.float32) for k, v in LAUNDRY_HOME.items()}
    ref = control.reference_vertices(park, goal, 1.2, 2.0, 1.0)
    for key, vs in ref.items():
        assert np.allclose(vs[-1], goal[key])
        lo, hi = control.J4_LIMIT[key]
        assert all(lo <= v[3] <= hi for v in vs)
    start = {**{k: np.asarray(v, np.float32) for k, v in park.items()},
             "left_hand": np.zeros(7, np.float32), "right_hand": np.zeros(7, np.float32)}
    steps, dur, join = control.move_steps(start, goal, 100.0, 0.5, 1.0, 2.0, ref)
    assert np.allclose(steps[-1]["left_arm"], goal["left_arm"]) and join["left_arm"] < 1e-6


def test_letterbox():
    img = np.full((720, 1280, 3), 200, np.uint8)
    out = letterbox(img, (480, 640))
    assert out.shape == (480, 640, 3)
    nh, nw, top, left = letterbox_geometry((720, 1280), (480, 640))
    assert (nh, nw, top, left) == (360, 640, 60, 0)
    assert out[:60].max() == 0 and out[60:420].min() == 200 and out[420:].max() == 0


def test_flatten_stats_concat():
    sys.path.insert(0, str(ROOT / "tools"))
    import flatten_dataset as fd

    parts = [{"mean": [i] * 7, "std": [1] * 7, "count": [10]} for i in range(4)]
    out = fd.concat_stats(parts)
    assert len(out["mean"]) == 28 and out["mean"][7] == 1 and out["count"] == [10]
    st = {"mean": np.full((3, 1, 1), 0.5), "std": np.full((3, 1, 1), 0.1), "min": np.zeros((3, 1, 1)),
          "max": np.ones((3, 1, 1)), "q01": np.full((3, 1, 1), 0.2), "q50": np.full((3, 1, 1), 0.5),
          "q99": np.full((3, 1, 1), 0.8)}
    lb = fd.letterboxed_image_stats(st, 0.75)
    assert np.allclose(lb["mean"], 0.375) and np.allclose(lb["q01"], 0.0)
    # exact mean/std of a 75 % image + 25 % zero mix
    x = np.concatenate([np.random.default_rng(0).normal(0.5, 0.1, 30000), np.zeros(10000)])
    st2 = {"mean": np.full((3, 1, 1), x[:30000].mean()), "std": np.full((3, 1, 1), x[:30000].std())}
    lb2 = fd.letterboxed_image_stats(st2, 0.75)
    assert abs(np.asarray(lb2["std"]).ravel()[0] - x.std()) < 1e-3

