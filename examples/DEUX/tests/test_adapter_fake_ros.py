"""The ROS 2 adapter against a pretend robot and a real policy server on localhost.

ROS is replaced by tests/fake_ros (no DDS: nothing can reach a real robot). The pretend robot publishes
the cameras (30 Hz), arm joint states (100 Hz) and hand states (50 Hz) and follows the commands the
adapter publishes. The policy server is deux_policy.protocol.serve with a scripted policy, so the checks
are exact. Covered: refusing to start without state, go_home along the reference path, chunk execution
with latency, the arm speed limit, hand publish rate, stopping on a stale camera, enable false, go_zero.
"""
from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "fake_ros"

if importlib.util.find_spec("rclpy") is not None and "fake_ros" not in str(importlib.util.find_spec("rclpy").origin):
    pytest.skip("a real rclpy is importable: run this test in a shell without ROS", allow_module_level=True)

sys.path.insert(0, str(FAKE))
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from deux_policy.protocol import PolicyClient, serve  # noqa: E402
from deux_policy.spec import ARM_JOINT_NAMES, CAMERA_HW, CAMERA_TOPICS, LAUNDRY_HOME, PARTS  # noqa: E402

CONTROL_HZ = 100.0
ARM_MAX_VEL = 2.0
HOME_MAX_VEL = 1.5
PARK = {"left": [0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0]}
HANDS0 = {"left_hand": np.zeros(7, np.float32), "right_hand": np.zeros(7, np.float32)}


class ScriptedPolicy:
    """Chunk of 30 rows (1 s at 30 fps): left arm j1 ramps +0.3 rad from the observed state; the rest holds."""

    def __init__(self, latency=0.15):
        self.latency, self.calls, self.last_obs = latency, 0, None

    def reset(self, options=None):
        return {}

    def get_action(self, observation, options=None):
        time.sleep(self.latency)
        self.calls += 1
        self.last_obs = observation
        out = {}
        for k in PARTS:
            s = np.asarray(observation["state"][k], np.float32)[0, -1]
            rows = np.repeat(s[None], 30, 0)
            if k == "left_arm":
                rows[:, 0] += np.linspace(0.0, 0.3, 30, dtype=np.float32)
            out[k] = rows[None]
        return out, {}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Robot:
    """Publishes sensors at their rates and follows the adapter's commands."""

    def __init__(self, node):
        self.node = node
        self.arm = np.array(PARK["left"] + PARK["right"], np.float32)
        self.hand = {k: v.copy() for k, v in HANDS0.items()}
        self.cams_on = True
        self.jpeg = {}
        for cam, (h, w) in CAMERA_HW.items():
            img = np.full((h, w, 3), 90, np.uint8)
            cv2.putText(img, cam, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            self.jpeg[cam] = cv2.imencode(".jpg", img)[1].tobytes()
        self.next = {"cam": 0.0, "arm": 0.0, "hand": 0.0}
        self.seen = 0

    def follow(self):
        pubs = self.node.published
        for _, topic, msg in pubs[self.seen:]:
            if topic.endswith("joint_trajectory"):
                assert list(msg.joint_names) == ARM_JOINT_NAMES
                self.arm = np.asarray(msg.points[0].positions, np.float32)
            elif topic.endswith("/cmd"):
                side = "left_hand" if "/left/" in topic else "right_hand"
                self.hand[side] = np.asarray([m.rad for m in msg.motors], np.float32)
        self.seen = len(pubs)

    def run(self, seconds, until=None):
        from deux_hand_msgs.msg import HandCtlMessage, MotorData
        from sensor_msgs.msg import CompressedImage, JointState

        subs = self.node.subs
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= self.next["cam"]:
                self.next["cam"] = now + 1 / 30
                if self.cams_on:
                    for cam, topic in CAMERA_TOPICS.items():
                        subs[topic](CompressedImage(self.jpeg[cam]))
            if now >= self.next["arm"]:
                self.next["arm"] = now + 1 / 100
                subs["/arm/joint_states"](JointState(ARM_JOINT_NAMES[::-1], self.arm[::-1].tolist()))  # any order
            if now >= self.next["hand"]:
                self.next["hand"] = now + 1 / 50
                for side in ("left", "right"):
                    msg = HandCtlMessage()
                    msg.motors = [MotorData(i + 1, float(v)) for i, v in enumerate(self.hand[f"{side}_hand"])]
                    subs[f"/hand/{side}/info"](msg)
            self.node.fire_timers()
            self.follow()
            if until is not None and until():
                return True
            time.sleep(0.0005)
        return False


def arm_cmds(node, t0=0.0):
    return [(t, np.asarray(m.points[0].positions)) for t, topic, m in node.published
            if t >= t0 and topic.endswith("joint_trajectory")]


def hand_cmds(node, t0=0.0):
    return [t for t, topic, m in node.published if t >= t0 and topic == "/hand/left/cmd"]


def test_adapter_end_to_end(tmp_path):
    import rclpy

    port = free_port()
    policy = ScriptedPolicy()
    th = threading.Thread(target=serve, args=(policy, "127.0.0.1", port, "scripted", lambda *_: None), daemon=True)
    th.start()
    park_file = tmp_path / "park_pose.yaml"
    park_file.write_text(f"left: {PARK['left']}\nright: {PARK['right']}\n")
    rclpy.params = {"server_host": "127.0.0.1", "server_port": port, "park_pose_file": str(park_file),
                    "control_hz": CONTROL_HZ, "arm_max_vel": ARM_MAX_VEL, "home_max_vel": HOME_MAX_VEL,
                    "home_min_time": 1.0}
    results = {}

    def scenario(node):
        robot = Robot(node)
        # 1. refuse to start before any state
        results["early_enable"] = node.call("enable", True).success
        robot.run(0.3)
        # 2. go_home along the reference path
        t_home = time.monotonic()
        res = node.call("go_home")
        results["home_res"] = res.success, res.message
        results["home_arrived"] = robot.run(40.0, until=lambda: not node.moving)
        robot.run(0.1)
        results["home_cmds"] = arm_cmds(node, t_home)
        results["home_arm"] = robot.arm.copy()
        results["home_hand"] = {k: v.copy() for k, v in robot.hand.items()}
        # 3. run the policy
        t_run = time.monotonic()
        results["enable"] = node.call("enable", True).success
        results["enable_again"] = node.call("enable", True).message
        robot.run(3.0)
        results["run_cmds"] = arm_cmds(node, t_run)
        results["run_hand_times"] = hand_cmds(node, t_run)
        results["calls_run"] = policy.calls
        results["obs"] = policy.last_obs
        # 4. camera stops: requests stop, the robot holds once the chunk is used up
        robot.cams_on = False
        t_stale = time.monotonic()
        robot.run(2.5)
        results["calls_stale"] = policy.calls
        results["stale_cmds"] = arm_cmds(node, t_stale)
        robot.cams_on = True
        robot.run(0.5)
        # 5. stop
        results["disable"] = node.call("enable", False).success
        t_off = time.monotonic()
        robot.run(0.5)
        results["after_off"] = len(arm_cmds(node, t_off + 0.02))
        # 6. go_zero: arms to park, hands untouched
        t_zero = time.monotonic()
        results["zero_res"] = node.call("go_zero").success
        results["zero_arrived"] = robot.run(40.0, until=lambda: not node.moving)
        results["zero_arm"] = robot.arm.copy()
        results["zero_hand_msgs"] = len(hand_cmds(node, t_zero))
        results["log"] = list(node.get_logger().lines)

    rclpy.scenario = scenario
    sys.argv = ["deux_policy_adapter.py"]
    spec = importlib.util.spec_from_file_location("deux_policy_adapter", ROOT / "ros2" / "deux_policy_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # the module defines a dataclass
    spec.loader.exec_module(mod)
    mod.main()
    killer = PolicyClient("127.0.0.1", port)
    killer.call("kill", requires_input=False)
    killer.close()
    th.join(timeout=5)

    assert results["early_enable"] is False
    assert results["home_res"][0], results["home_res"]
    assert results["home_arrived"]
    home = np.concatenate([LAUNDRY_HOME["left_arm"], LAUNDRY_HOME["right_arm"]])
    assert np.allclose(results["home_arm"], home, atol=1e-4)
    for k in ("left_hand", "right_hand"):
        assert np.allclose(results["home_hand"][k], LAUNDRY_HOME[k], atol=1e-4)
    steps = np.diff(np.stack([c for _, c in results["home_cmds"]]), axis=0)
    assert np.abs(steps).max() <= HOME_MAX_VEL / CONTROL_HZ * 1.02  # peak speed under the limit

    assert results["enable"] and results["enable_again"] == "already running"
    obs = results["obs"]
    for cam, (h, w) in CAMERA_HW.items():
        assert obs["video"][cam].shape == (1, 1, h, w, 3) and obs["video"][cam].dtype == np.uint8
    for k in PARTS:
        assert obs["state"][k].shape == (1, 1, 7) and obs["state"][k].dtype == np.float32
    assert obs["language"]["annotation.human.task_description"] == [["Fold the laundry"]]
    run = np.stack([c for _, c in results["run_cmds"]])
    d = np.diff(run, axis=0)
    assert np.abs(d).max() <= ARM_MAX_VEL / CONTROL_HZ + 1e-6
    # j1 follows the scripted ramp (0.3 rad per second of chunk): it moves forward, no other joint drifts
    assert run[-1, 0] - run[0, 0] > 0.3
    assert np.abs(run[:, 1:] - run[0, 1:]).max() < 1e-4
    rate = len(results["run_hand_times"]) / (results["run_hand_times"][-1] - results["run_hand_times"][0])
    assert 40 < rate < 60, rate
    assert results["calls_run"] >= 3

    # stale camera: at most one request in flight when it stopped, then none; commands end with the chunk
    assert results["calls_stale"] - results["calls_run"] <= 1
    stale = results["stale_cmds"]
    assert stale and stale[-1][0] - stale[0][0] < 1.3
    assert any("head camera missing or old" in m for _, m in results["log"])

    assert results["disable"] and results["after_off"] == 0
    assert results["zero_res"] and results["zero_arrived"]
    assert np.allclose(results["zero_arm"], PARK["left"] + PARK["right"], atol=1e-4)
    assert results["zero_hand_msgs"] == 0
