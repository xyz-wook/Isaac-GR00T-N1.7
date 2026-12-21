"""DEUX embodiment spec shared by the dataset tools, the evaluation tools and the ROS 2 adapter.

Everything that must agree between training data and the running robot lives here: the order of the
28-dim state/action vector, the camera names and resolutions, the dataset frame rate and the start pose
of the laundry task.

State and action are joint positions in radians:

    index  0..6   left_arm    arm_l_joint1..7   (/arm/joint_states, sorted by joint number)
    index  7..13  right_arm   arm_r_joint1..7
    index 14..20  left_hand   motor 1..7        (/hand/left/info, message order)
    index 21..27  right_hand  motor 1..7

Action is the command sent to the hardware, not the operator input: the arm joint target published on
/arm/deux_arm_controller/joint_trajectory and the hand motor target (/hand/{side}/cmd). Arm and hand
targets are absolute positions.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

ARM_DOF = 7
HAND_DOF = 7
SIDES = ("left", "right")
PARTS = ("left_arm", "right_arm", "left_hand", "right_hand")
PART_DIM = {"left_arm": ARM_DOF, "right_arm": ARM_DOF, "left_hand": HAND_DOF, "right_hand": HAND_DOF}
STATE_DIM = sum(PART_DIM.values())  # 28
ACTION_DIM = STATE_DIM

ARM_PREFIX = {"left": "arm_l_", "right": "arm_r_"}
ARM_JOINT_NAMES = [f"{ARM_PREFIX[s]}joint{i + 1}" for s in SIDES for i in range(ARM_DOF)]
VECTOR_NAMES = (
    [f"{ARM_PREFIX[s]}joint{i + 1}" for s in SIDES for i in range(ARM_DOF)]
    + [f"{s}_hand_motor{i + 1}_rad" for s in SIDES for i in range(HAND_DOF)]
)

# Cameras the laundry models use. The recorder also writes two hand side cameras (left/right_hand_side);
# they are not part of the released dataset or models.
CAMERAS = ("ego", "left_hand_grasp", "right_hand_grasp")
CAMERA_HW = {"ego": (720, 1280), "left_hand_grasp": (480, 640), "right_hand_grasp": (480, 640)}
CAMERA_TOPICS = {
    "ego": "/camera/image_transformed/compressed",  # already rotated 180 deg by the camera node
    "left_hand_grasp": "/hand/left/cam0/compressed",
    "right_hand_grasp": "/hand/right/cam0/compressed",
}

DATASET_FPS = 30
TASK = "Fold the laundry"

# Keys of the flat LeRobot dataset (the example dataset; DEUXLerobot flatten_dataset.py makes one)
OBS_STATE = "observation.state"
ACTION = "action"
IMAGE_KEY = {cam: f"observation.images.{cam}" for cam in CAMERAS}

# GR00T policy-server keys (examples/DEUX/deux_config.py)
GR00T_LANGUAGE_KEY = "annotation.human.task_description"

# Start pose of the laundry task: the first commanded frame of the demonstration whose start was the
# most typical among the 24 episodes that began with the left hand held high (fingers about 10 cm over
# the table). The demonstrations' start poses vary a lot (arm joint std up to 0.28 rad), so this is a
# representative pose, not an exact one.
LAUNDRY_HOME = {
    "left_arm": [+0.1353, -0.1244, -0.0190, +1.7623, +1.4886, +0.3028, +0.0113],
    "right_arm": [-0.1714, +0.2614, +0.1252, -1.7649, -1.2600, -0.2544, +0.1690],
    "left_hand": [+0.0000, +0.6283, -0.1571, -1.0210, +0.3927, +1.0210, -0.3927],
    "right_hand": [+0.0000, -0.6423, +0.1606, +1.0437, -0.4014, -1.0437, +0.4014],
}


def join_parts(parts: Mapping[str, Sequence[float]]) -> np.ndarray:
    """{part: (..., 7)} -> (..., 28) in PARTS order."""
    return np.concatenate([np.asarray(parts[k], np.float32) for k in PARTS], axis=-1)


def split_vector(vec) -> Dict[str, np.ndarray]:
    """(..., 28) -> {part: (..., 7)}."""
    vec = np.asarray(vec, np.float32)
    if vec.shape[-1] != STATE_DIM:
        raise ValueError(f"expected last dim {STATE_DIM}, got {vec.shape}")
    out, i = {}, 0
    for k in PARTS:
        out[k] = vec[..., i:i + PART_DIM[k]]
        i += PART_DIM[k]
    return out
