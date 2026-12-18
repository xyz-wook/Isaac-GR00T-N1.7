#!/usr/bin/env python3
"""DEUX ROS 2 adapter: runs a learned policy on the robot through a policy server.

The adapter owns the robot side: it reads the cameras and joint states, sends an observation to the
policy server, receives an action chunk, and publishes arm and hand commands at the control rate. The
server owns the model. Any server that speaks the GR00T policy-server protocol works:

    GR00T N1.7         gr00t/eval/run_gr00t_server.py --modality-config-path examples/DEUX/deux_config.py
    LeRobot policies   python -m deux_policy.server --policy-path <checkpoint>   (ACT, Diffusion, SmolVLA, pi0.5 ...)

Topics (defaults match the DEUX bringup and the training data):

    in   /camera/image_transformed/compressed   head camera, 1280x720 JPEG (already rotated by the camera node)
    in   /hand/{left,right}/cam0/compressed     hand grasp cameras, 640x480 JPEG
    in   /arm/joint_states                      arm_l_joint1..7, arm_r_joint1..7
    in   /hand/{left,right}/info                deux_hand_msgs/HandCtlMessage, 7 motors
    out  /arm/deux_arm_controller/joint_trajectory   one point, 14 joints, executed at once
    out  /hand/{left,right}/cmd                 deux_hand_msgs/HandCtlMessage, 7 motor targets

Services (the node starts stopped):

    ~/go_home  (std_srvs/Trigger)  move to the task's start pose (minimum-jerk, along a folded-arm path)
    ~/enable   (std_srvs/SetBool)  true: start the policy from the current pose; false: stop, hold the last command
    ~/go_zero  (std_srvs/Trigger)  move the arms back to the park pose

Safety behaviour:
    - Nothing is published until ~/enable true or a move service is called.
    - Arm commands change by at most arm_max_vel/control_hz per tick and joint.
    - No inference on an observation older than max_obs_age or with streams more than max_sync_dt apart;
      when the chunk runs out the robot holds the last command.
    - ~/enable true is refused during a move and without arm/hand feedback; false aborts a move in place.
    - Do not run it together with teleoperation: both would command the same controllers.

Run (robot PC, DEUX workspace sourced):

    python3 ros2/deux_policy_adapter.py --ros-args -p server_host:=<GPU PC address>
    ros2 service call /deux_policy_adapter/go_home std_srvs/srv/Trigger
    ros2 service call /deux_policy_adapter/enable std_srvs/srv/SetBool "{data: true}"
    ros2 service call /deux_policy_adapter/enable std_srvs/srv/SetBool "{data: false}"
    ros2 service call /deux_policy_adapter/go_zero std_srvs/srv/Trigger
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.control import (  # noqa: E402
    arm_vectors_from_joint_state, build_schedule, clamp_step, hand_vector_from_motors, move_steps, parse_action,
    reference_vertices, smooth_arms,
)
from deux_policy.protocol import PolicyClient  # noqa: E402
from deux_policy.spec import (  # noqa: E402
    ARM_DOF, ARM_JOINT_NAMES, CAMERA_HW, CAMERA_TOPICS, CAMERAS, DATASET_FPS, GR00T_LANGUAGE_KEY, LAUNDRY_HOME, PARTS,
    SIDES, TASK,
)

# Park pose: the pose the leader bridge parks the arms in. Read from deux_control's park_pose.yaml (the file
# the bridge uses) so the two never disagree; give park_pose_file to use another file.
PARK_POSE_SHARE = ("deux_control", "config/follower/park_pose.yaml")


def load_park_pose(path: str = "") -> Dict[str, List[float]]:
    """park_pose.yaml -> {"left_arm": 7, "right_arm": 7}."""
    import yaml

    candidates = [os.path.expanduser(path)] if path else []
    if not path:
        try:
            from ament_index_python.packages import get_package_share_directory

            candidates.append(os.path.join(get_package_share_directory(PARK_POSE_SHARE[0]), PARK_POSE_SHARE[1]))
        except Exception:  # noqa: BLE001  deux_control not on the path
            pass
    for p in candidates:
        if os.path.isfile(p):
            d = yaml.safe_load(open(p))
            out = {f"{s}_arm": [float(v) for v in d[s]] for s in SIDES}
            for k, v in out.items():
                if len(v) != ARM_DOF:
                    raise ValueError(f"{p}: {k} needs {ARM_DOF} values, got {len(v)}")
            return out
    raise FileNotFoundError(f"park_pose.yaml not found (tried {candidates or 'deux_control share'}); set park_pose_file")


def load_start_pose(path: str) -> Dict[str, List[float]]:
    """Start pose for ~/go_home: LAUNDRY_HOME, or a JSON/YAML file with left_arm, right_arm, left_hand, right_hand."""
    if not path:
        return {k: list(v) for k, v in LAUNDRY_HOME.items()}
    text = Path(os.path.expanduser(path)).read_text()
    if path.endswith(".json"):
        d = json.loads(text)
    else:
        import yaml

        d = yaml.safe_load(text)
    out = {k: [float(x) for x in d[k]] for k in PARTS}
    for k, v in out.items():
        if len(v) != 7:
            raise ValueError(f"{path}: {k} needs 7 values, got {len(v)}")
    return out


@dataclass
class Stamped:
    t: float  # receive time (time.monotonic): robust to clock offsets between the robot's computers
    data: object


class Latest:
    """Latest messages of one stream with a short history; shared by the callback and inference threads."""

    def __init__(self, maxlen: int = 30):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, data):
        with self._lock:
            self._buf.append(Stamped(time.monotonic(), data))

    def latest(self) -> Optional[Stamped]:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def nearest(self, t_ref: float) -> Optional[Stamped]:
        with self._lock:
            return min(self._buf, key=lambda it: abs(it.t - t_ref)) if self._buf else None


def main():
    import cv2
    import rclpy
    from builtin_interfaces.msg import Duration
    from deux_hand_msgs.msg import HandCtlMessage, MotorData
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState
    from std_srvs.srv import SetBool, Trigger
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    class DeuxPolicyAdapter(Node):
        def __init__(self):
            super().__init__("deux_policy_adapter")
            p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731

            # ---------- server ----------
            host, port = str(p("server_host", "localhost")), int(p("server_port", 5555))
            self.client = PolicyClient(host, port, int(p("timeout_ms", 2000)))
            self.task = str(p("task", TASK))
            self.start_pose = load_start_pose(str(p("start_pose_file", "")))

            # ---------- execution ----------
            self.dataset_fps = float(p("dataset_fps", float(DATASET_FPS)))
            # 100 Hz like the arm controller and the leader bridge; at 50 Hz every other controller tick has
            # no new target and the arm moves in steps.
            self.control_hz = float(p("control_hz", 100.0))
            self.playback_speed = float(p("playback_speed", 1.0))  # 1 = the speed of the demonstrations
            self.max_execute_steps = int(p("max_execute_steps", 0))  # run only the first N chunk rows (0 = all)
            self.savgol_window = int(p("savgol_window", 11))  # odd; 1 = off
            self.savgol_polyorder = int(p("savgol_polyorder", 2))
            self.infer_time_alpha = float(p("infer_time_alpha", 0.7))
            self.latency_safety = float(p("latency_safety", 1.5))  # ask for a new chunk this many inference times early
            if self.control_hz <= 0 or self.dataset_fps <= 0 or self.playback_speed <= 0:
                raise ValueError("control_hz, dataset_fps and playback_speed must be positive")
            if self.savgol_window < 1 or self.savgol_window % 2 != 1:
                raise ValueError("savgol_window must be a positive odd number (1 = off)")

            # ---------- commands ----------
            self.arm_lookahead_s = float(p("arm_lookahead_s", 0.0))  # JTC time_from_start; 0 = go to the target now
            self.arm_max_vel = float(p("arm_max_vel", 2.0))  # rad/s per joint (0 = no limit)
            self.hand_velocity = float(p("hand_velocity", 2.1))  # MotorData defaults as recorded
            self.hand_goal_current = float(p("hand_goal_current", 300.0))
            self.hand_pub_every = max(1, round(self.control_hz / float(p("hand_pub_hz", 50.0))))
            self._tick_count = 0

            # ---------- moves (~/go_home, ~/go_zero) ----------
            self.home_max_vel = float(p("home_max_vel", 0.3))  # rad/s peak arm speed
            self.home_hand_max_vel = float(p("home_hand_max_vel", 1.0))
            self.home_min_time = float(p("home_min_time", 4.0))
            self.park_pose_file = str(p("park_pose_file", ""))
            self.home_tuck_j1 = float(p("home_tuck_j1", 1.2))  # j1 swing back on the reference path [rad]
            self.home_tuck_j4 = float(p("home_tuck_j4", 2.0))  # elbow bend while tucked [rad]; 0 = simpler path
            self.home_tuck_follow = float(p("home_tuck_follow", 1.0))
            self.home_join_eps = float(p("home_join_eps", 0.02))
            # Straight move to the start pose when no park pose is available (not checked for collisions).
            self.home_direct = bool(p("home_direct", False))
            if self.home_max_vel <= 0 or self.home_hand_max_vel <= 0:
                raise ValueError("home_max_vel and home_hand_max_vel must be positive")

            # ---------- observation ----------
            self.max_obs_age = float(p("max_obs_age", 0.3))
            self.max_sync_dt = float(p("max_sync_dt", 0.1))

            # ---------- topics ----------
            t_cam = {c: str(p(f"topic_{c}", CAMERA_TOPICS[c])) for c in CAMERAS}
            t_arm_state = str(p("topic_arm_state", "/arm/joint_states"))
            t_hand_info = {s: str(p(f"topic_{s}_hand_info", f"/hand/{s}/info")) for s in SIDES}
            t_arm_cmd = str(p("topic_arm_cmd", "/arm/deux_arm_controller/joint_trajectory"))
            t_hand_cmd = {s: str(p(f"topic_{s}_hand_cmd", f"/hand/{s}/cmd")) for s in SIDES}

            self.buf_img = {c: Latest() for c in CAMERAS}  # JPEG bytes, decoded in the inference thread
            self.buf_arm = Latest()
            self.buf_hand = {s: Latest() for s in SIDES}
            self._size_warned = set()
            self._cv2 = cv2

            # Hand cameras publish BEST_EFFORT; a RELIABLE subscription would silently never connect.
            for c in CAMERAS:
                self.create_subscription(CompressedImage, t_cam[c], lambda m, c=c: self.buf_img[c].push(bytes(m.data)),
                                         qos_profile_sensor_data)
            for s in SIDES:
                self.create_subscription(HandCtlMessage, t_hand_info[s], lambda m, s=s: self._on_hand(s, m), 10)
            self.create_subscription(JointState, t_arm_state, self._on_arm, 10)
            self.pub_arm = self.create_publisher(JointTrajectory, t_arm_cmd, 10)
            self.pub_hand = {s: self.create_publisher(HandCtlMessage, t_hand_cmd[s], QoSProfile(depth=15)) for s in SIDES}
            self.create_service(SetBool, "~/enable", self._srv_enable)
            self.create_service(Trigger, "~/go_home", self._srv_go_home)
            self.create_service(Trigger, "~/go_zero", self._srv_go_zero)
            self._msg = dict(JointTrajectory=JointTrajectory, JointTrajectoryPoint=JointTrajectoryPoint,
                             Duration=Duration, HandCtlMessage=HandCtlMessage, MotorData=MotorData)

            # ---------- state ----------
            self.enabled = False
            self.moving = False
            self._move_label = ""
            self._move_keys: Tuple[str, ...] = ()
            self.queue: deque = deque()  # one {part: (7,)} per control tick; replaced whole by the inference thread
            self.last_cmd: Optional[Dict[str, np.ndarray]] = None
            self.infer_time_ema: Optional[float] = None
            self._infer_running = False
            self._trigger = threading.Event()
            self._shutdown = threading.Event()
            self._warn_last = 0.0
            self._thread = threading.Thread(target=self._inference_loop, name="policy_inference", daemon=True)
            self._thread.start()
            self.create_timer(1.0 / self.control_hz, self.tick)

            self.get_logger().info(
                f"DEUX policy adapter -> {host}:{port}, task {self.task!r}, control {self.control_hz:g} Hz, "
                f"data {self.dataset_fps:g} fps, speed {self.playback_speed:g}, savgol {self.savgol_window}, "
                f"arm_max_vel {self.arm_max_vel:g} rad/s")
            name = self.get_fully_qualified_name()
            self.get_logger().info(f"stopped. Start pose: ros2 service call {name}/go_home std_srvs/srv/Trigger | "
                                   f"run: ros2 service call {name}/enable std_srvs/srv/SetBool \"{{data: true}}\"")

        # ------------------------------------------------------------ callbacks
        def _on_arm(self, msg):
            v = arm_vectors_from_joint_state(msg.name, msg.position)
            if v is not None:
                self.buf_arm.push(v)

        def _on_hand(self, side: str, msg):
            v = hand_vector_from_motors(msg.motors)
            if v is not None:
                self.buf_hand[side].push(v)

        def _warn(self, text: str, period: float = 1.0):
            now = time.monotonic()
            if now - self._warn_last >= period:
                self.get_logger().warn(text)
                self._warn_last = now

        # ------------------------------------------------------------ services
        def _srv_enable(self, req, res):
            if req.data and self.moving:
                res.success, res.message = False, "moving to a pose: start after it arrives"
                return res
            if req.data and self.enabled:
                res.success, res.message = True, "already running"
                return res
            if req.data:
                arm = self.buf_arm.latest()
                if arm is None or any(self.buf_hand[s].latest() is None for s in SIDES):
                    res.success, res.message = False, "no arm/hand state yet: not starting"
                    return res
                self.queue = deque()
                self.last_cmd = {**arm.data, **{f"{s}_hand": self.buf_hand[s].latest().data for s in SIDES}}
                self.infer_time_ema = None
                try:
                    self.client.reset()
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"policy reset failed (ignored): {e}")
                self.enabled = True
                res.success, res.message = True, "policy running"
            else:
                was_moving = self.moving
                self.enabled = False
                self.moving = False
                self.queue = deque()
                res.success, res.message = True, ("move aborted: holding here" if was_moving
                                                  else "stopped: holding the last command")
            self.get_logger().info(res.message)
            return res

        def _srv_go_home(self, req, res):
            goal = {k: np.asarray(v, np.float32) for k, v in self.start_pose.items()}
            try:
                park = load_park_pose(self.park_pose_file)
                ref = reference_vertices(park, goal, self.home_tuck_j1, self.home_tuck_j4, self.home_tuck_follow)
            except Exception as e:  # noqa: BLE001
                if not self.home_direct:
                    res.success, res.message = False, f"no park pose for the reference path ({e}); not moving (home_direct:=true moves straight)"
                    self.get_logger().error(res.message)
                    return res
                ref = None
            return self._move_to(goal, "start pose", res, ref)

        def _srv_go_zero(self, req, res):
            try:
                park = load_park_pose(self.park_pose_file)
            except Exception as e:  # noqa: BLE001
                res.success, res.message = False, f"cannot read the park pose: {e}"
                self.get_logger().error(res.message)
                return res
            home = {k: np.asarray(v, np.float32) for k, v in self.start_pose.items()}
            ref = reference_vertices(park, home, self.home_tuck_j1, self.home_tuck_j4, self.home_tuck_follow)
            ref = {k: vs[::-1] for k, vs in ref.items()}  # the go_home path backwards
            return self._move_to(park, "park pose", res, ref)

        def _move_to(self, pose: Dict[str, Sequence[float]], label: str, res, ref=None):
            now = time.monotonic()
            goal = {k: np.asarray(v, np.float32) for k, v in pose.items()}
            feeds = {"arm": self.buf_arm.latest(), **{s: self.buf_hand[s].latest() for s in SIDES if f"{s}_hand" in goal}}
            stale = [n for n, it in feeds.items() if it is None or now - it.t > 1.0]
            if stale:
                res.success, res.message = False, f"no recent state from {stale}: not moving"
                self.get_logger().warn(res.message)
                return res
            self.enabled = False  # keep the inference thread from replacing the queue
            start = {**feeds["arm"].data, **{f"{s}_hand": feeds[s].data for s in SIDES if s in feeds}}
            steps, duration, join = move_steps(start, goal, self.control_hz, self.home_max_vel, self.home_hand_max_vel,
                                               self.home_min_time, ref, self.home_join_eps)
            self.last_cmd = {**(self.last_cmd or {}), **{k: start[k].copy() for k in goal}}
            self.queue = deque(steps)
            self.moving = True
            self._move_label, self._move_keys = label, tuple(goal)
            arm_dist = max(float(np.max(np.abs(goal[k] - start[k]))) for k in ("left_arm", "right_arm"))
            res.success, res.message = True, (f"moving to the {label}: {duration:.1f} s, largest arm change {arm_dist:.2f} rad"
                                              + (", hands held" if "left_hand" not in goal else ""))
            self.get_logger().info(res.message)
            return res

        # ------------------------------------------------------------ observation
        def _decode(self, cam: str, jpeg: bytes) -> Optional[np.ndarray]:
            cv2 = self._cv2
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # training data is RGB
            if rgb.shape[:2] != CAMERA_HW[cam] and cam not in self._size_warned:
                self.get_logger().warn(f"{cam} is {rgb.shape[:2]}, training data {CAMERA_HW[cam]}: sent as is")
                self._size_warned.add(cam)
            return rgb

        def _build_observation(self) -> Optional[Tuple[dict, float]]:
            """Observation aligned to the newest head-camera frame; returns (obs, that frame's receive time)."""
            ego = self.buf_img["ego"].latest()
            now = time.monotonic()
            if ego is None or now - ego.t > self.max_obs_age:
                self._warn(f"head camera missing or old ({None if ego is None else round(now - ego.t, 2)} s)")
                return None
            t_ref = ego.t
            items = {"ego": ego}
            sources = {**{c: self.buf_img[c] for c in CAMERAS if c != "ego"}, "arm": self.buf_arm,
                       **{f"{s}_hand": self.buf_hand[s] for s in SIDES}}
            for name, buf in sources.items():
                it = buf.nearest(t_ref)
                if it is None or abs(it.t - t_ref) > self.max_sync_dt:
                    self._warn(f"{name} missing or out of sync ({None if it is None else round(it.t - t_ref, 3)} s)")
                    return None
                items[name] = it
            video = {}
            for cam in CAMERAS:
                img = self._decode(cam, items[cam].data)
                if img is None:
                    self._warn(f"{cam}: JPEG decode failed")
                    return None
                video[cam] = img[None, None]  # (1, 1, H, W, 3) uint8
            state = {**items["arm"].data, **{f"{s}_hand": items[f"{s}_hand"].data for s in SIDES}}
            obs = {"video": video,
                   "state": {k: np.asarray(state[k], np.float32)[None, None, :] for k in PARTS},
                   "language": {GR00T_LANGUAGE_KEY: [[self.task]]}}
            return obs, t_ref

        # ------------------------------------------------------------ inference thread
        def _inference_loop(self):
            while not self._shutdown.is_set():
                if not self._trigger.wait(timeout=1.0):
                    continue
                self._trigger.clear()
                if self._shutdown.is_set() or not self.enabled:
                    continue
                self._infer_running = True
                try:
                    self._run_inference()
                except Exception as e:  # noqa: BLE001
                    self._warn(f"inference error: {e}")
                finally:
                    self._infer_running = False

        def _run_inference(self):
            t0 = time.monotonic()
            built = self._build_observation()
            if built is None:
                return
            obs, t_obs = built  # chunk row 0 = this head-camera frame
            action, _ = self.client.get_action(obs)
            parts = smooth_arms(parse_action(action), self.savgol_window, self.savgol_polyorder, self.last_cmd)
            elapsed = time.monotonic() - t_obs  # this much of the chunk is already in the past
            infer = time.monotonic() - t0
            self.infer_time_ema = infer if self.infer_time_ema is None else (
                self.infer_time_alpha * infer + (1 - self.infer_time_alpha) * self.infer_time_ema)
            horizon = next(iter(parts.values())).shape[0]
            n_exec = horizon if self.max_execute_steps <= 0 else min(self.max_execute_steps, horizon)
            schedule = build_schedule(parts, elapsed * self.playback_speed, (n_exec - 1) / self.dataset_fps,
                                      self.dataset_fps, self.control_hz, self.playback_speed)
            if not schedule:
                self._warn(f"chunk expired: latency {elapsed * 1e3:.0f} ms is longer than the chunk")
                return
            if self.enabled:
                self.queue = deque(schedule)  # replace whole, so tick never sees a half-filled queue
            self.get_logger().info(f"chunk {horizon} rows -> {len(schedule)} ticks from {elapsed * 1e3:.0f} ms, "
                                   f"inference {infer * 1e3:.0f} ms (avg {self.infer_time_ema * 1e3:.0f})",
                                   throttle_duration_sec=1.0)

        # ------------------------------------------------------------ control loop
        def _refill_ticks(self) -> int:
            if self.infer_time_ema is None:
                return 0  # the first request waits for an empty queue
            return max(1, int(np.ceil(self.infer_time_ema * self.control_hz * self.latency_safety / self.playback_speed)))

        def tick(self):
            if self.moving:
                try:
                    self._publish(self.queue.popleft())
                except IndexError:
                    self.moving = False
                    self._publish_hands({k: self.last_cmd[k] for k in self._move_keys if k.endswith("_hand")})
                    self.get_logger().info(f"arrived at the {self._move_label}")
                return
            if not self.enabled:
                return
            try:
                self._publish(self.queue.popleft())
            except IndexError:
                pass
            if len(self.queue) <= self._refill_ticks() and not self._infer_running and not self._trigger.is_set():
                self._trigger.set()

        def _publish(self, step: Dict[str, np.ndarray]):
            max_delta = self.arm_max_vel / self.control_hz
            cmd = dict(step)
            for key in ("left_arm", "right_arm"):
                if key in cmd:
                    cmd[key] = clamp_step(self.last_cmd[key], cmd[key], max_delta)
            M = self._msg
            traj = M["JointTrajectory"]()
            traj.joint_names = list(ARM_JOINT_NAMES)  # header.stamp 0 = execute now
            pt = M["JointTrajectoryPoint"]()
            pt.positions = [float(x) for x in np.concatenate([cmd["left_arm"], cmd["right_arm"]])]
            pt.time_from_start = M["Duration"](sec=int(self.arm_lookahead_s),
                                               nanosec=int((self.arm_lookahead_s % 1.0) * 1e9))
            traj.points = [pt]
            self.pub_arm.publish(traj)
            self._tick_count += 1
            if self._tick_count % self.hand_pub_every == 0:
                self._publish_hands(cmd)
            self.last_cmd = {**self.last_cmd, **{k: v.copy() for k, v in cmd.items()}}

        def _publish_hands(self, cmd: Dict[str, np.ndarray]):
            M = self._msg
            for side in SIDES:
                if f"{side}_hand" not in cmd:  # arm-only move: the hand keeps its last command
                    continue
                msg = M["HandCtlMessage"]()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = side
                msg.side = side
                for i, rad in enumerate(cmd[f"{side}_hand"]):
                    m = M["MotorData"]()
                    m.id, m.torque, m.rad = i + 1, True, float(rad)
                    m.velocity, m.goal_current = self.hand_velocity, self.hand_goal_current
                    msg.motors.append(m)
                self.pub_hand[side].publish(msg)

        def destroy_node(self):
            self._shutdown.set()
            self._trigger.set()
            self._thread.join(timeout=2.0)
            self.client.close()
            super().destroy_node()

    rclpy.init()
    node = DeuxPolicyAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
