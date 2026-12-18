"""DEUX policy server for LeRobot checkpoints.

    python -m deux_policy.server --policy-path outputs/act_deux_laundry/checkpoints/last/pretrained_model
    python -m deux_policy.server --policy-path <hub repo id or folder> --device cuda --port 5555 --task "Fold the laundry"

The ROS 2 adapter (ros2/deux_policy_adapter.py) connects to it the same way it connects to an
Isaac-GR00T server, so the robot side does not change with the policy type.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from .protocol import serve
from .spec import CAMERA_HW, CAMERAS, GR00T_LANGUAGE_KEY, PARTS, PART_DIM, TASK


def blank_observation(task: str = TASK) -> dict:
    return {"video": {c: np.zeros((1, 1, *CAMERA_HW[c], 3), np.uint8) for c in CAMERAS},
            "state": {k: np.zeros((1, 1, PART_DIM[k]), np.float32) for k in PARTS},
            "language": {GR00T_LANGUAGE_KEY: [[task]]}}


def warmup(policy, n: int = 3) -> None:
    times = []
    for _ in range(n):
        t0 = time.monotonic()
        policy.get_action(blank_observation())
        times.append(1000 * (time.monotonic() - t0))
    policy.reset()
    policy.calls = 0
    logging.info("warm-up: %s ms", ", ".join(f"{t:.0f}" for t in times))


def resolve_path(path: str) -> str:
    """A local folder as is; otherwise a Hugging Face model repo id, downloaded once."""
    from pathlib import Path

    if Path(path).expanduser().exists():
        return str(Path(path).expanduser())
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=path, repo_type="model")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Serve a LeRobot checkpoint to the DEUX ROS 2 adapter")
    ap.add_argument("--policy-path", required=True, help="checkpoint folder (pretrained_model) or Hub repo id")
    ap.add_argument("--host", default="0.0.0.0", help="address to bind (use the robot network's interface)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--device", default="cuda", help="cuda, cpu, ...")
    ap.add_argument("--task", default="", help="fixed instruction; empty = what the adapter sends")
    ap.add_argument("--num-inference-steps", type=int, default=0, help="flow/diffusion steps (0 = checkpoint value)")
    ap.add_argument("--image-size", default=None, metavar="HxW",
                    help="letterbox every camera to this size before the model (default: the checkpoint's own rule)")
    ap.add_argument("--letterbox", choices=["auto", "on", "off"], default="auto",
                    help="auto: letterbox to the checkpoint's image size unless the policy resizes internally")
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from .lerobot_backend import LeRobotPolicy

    size = tuple(int(v) for v in a.image_size.lower().split("x")) if a.image_size else None
    policy = LeRobotPolicy(resolve_path(a.policy_path), device=a.device, task=a.task,
                           num_inference_steps=a.num_inference_steps, image_size=size,
                           letterbox_mode=a.letterbox)
    if not a.no_warmup:
        warmup(policy)
    serve(policy, a.host, a.port, tag=f"lerobot-{policy.kind}", log=logging.info)


if __name__ == "__main__":
    main()
