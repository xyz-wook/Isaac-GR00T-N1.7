"""LeRobot checkpoints served over the real wire protocol (server process + PolicyClient).

Needs checkpoints trained on a flat DEUX dataset; point DEUX_TEST_CKPTS at a folder holding
<name>/checkpoints/last/pretrained_model for any of act, diff1 (n_obs_steps=1), diff2, smolvla.
Each is served on CPU in a subprocess and asked for two chunks with native-resolution frames.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deux_policy.protocol import PolicyClient  # noqa: E402
from deux_policy.server import blank_observation  # noqa: E402
from deux_policy.spec import PARTS  # noqa: E402

CKPTS = Path(os.environ.get("DEUX_TEST_CKPTS", ROOT / "work" / "ckpt"))
NAMES = ["act", "diff1", "diff2", "smolvla"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("name", NAMES)
def test_serve_checkpoint(name):
    ckpt = CKPTS / name / "checkpoints" / "last" / "pretrained_model"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint {ckpt}")
    port = free_port()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    extra = ["--num-inference-steps", "5"] if name.startswith("diff") else []
    proc = subprocess.Popen([sys.executable, "-m", "deux_policy.server", "--policy-path", str(ckpt), "--device", "cpu",
                             "--host", "127.0.0.1", "--port", str(port), "--no-warmup", *extra],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    client = PolicyClient("127.0.0.1", port, timeout_ms=120000)
    try:
        deadline = time.time() + 300
        while not client.ping():
            assert proc.poll() is None, proc.stdout.read()
            assert time.time() < deadline, "server did not start"
            time.sleep(1)
        client.reset()
        obs = blank_observation()
        rng = np.random.default_rng(0)
        for k in PARTS:
            obs["state"][k] = rng.normal(0, 0.3, (1, 1, 7)).astype(np.float32)
        for _ in range(2):
            action, info = client.get_action(obs)
            horizons = {action[k].shape[1] for k in PARTS}
            assert len(horizons) == 1
            for k in PARTS:
                assert action[k].shape[0] == 1 and action[k].shape[2] == 7 and action[k].dtype == np.float32
                assert np.isfinite(action[k]).all()
    finally:
        try:
            client.call("kill", requires_input=False)
        except Exception:  # noqa: BLE001
            proc.kill()
        client.close()
        proc.wait(timeout=30)
