"""Unit tests for the pure parts: spec, wire protocol, control logic."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deux_policy import control, protocol  # noqa: E402
from deux_policy.spec import (  # noqa: E402
    ARM_JOINT_NAMES,
    LAUNDRY_HOME,
    PARTS,
    STATE_DIM,
    join_parts,
    split_vector,
)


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



def test_make_start_pose_picks_medoid(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    sys.path.insert(0, str(ROOT / "tools"))
    import make_start_pose

    base = join_parts(LAUNDRY_HOME)
    offsets = {0: 0.0, 1: 0.05, 2: 0.5}  # episode 1 is closest to both others
    rows = [{"episode_index": ep, "frame_index": f, "action": (base + off + 0.01 * f).tolist()}
            for ep, off in offsets.items() for f in range(3)]
    (tmp_path / "data").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "data" / "file-000.parquet")
    out = tmp_path / "pose.yaml"
    sys.argv = ["make_start_pose.py", "--dataset-root", str(tmp_path), "--out", str(out)]
    make_start_pose.main()
    import yaml

    pose = yaml.safe_load(out.read_text())
    assert np.allclose(join_parts(pose), base + 0.05, atol=1e-4)
