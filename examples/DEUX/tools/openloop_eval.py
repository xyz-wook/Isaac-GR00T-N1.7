#!/usr/bin/env python3
"""Open-loop evaluation without a robot: ask a policy server for chunks along recorded episodes.

For every --stride frames of an episode the recorded observation (cameras, joint state, task) is sent to
the server, exactly as the ROS 2 adapter would send it, and the returned chunk is compared with the
actions that were actually commanded in the demonstration over the same horizon. Works with any server
that speaks the GR00T policy-server protocol.

    python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path examples/DEUX/deux_config.py --port 5555 &
    python tools/openloop_eval.py --dataset-root data/deux_laundry --episodes 0 1 --out out/openloop

Writes, under --out:
    summary.json            mean absolute error per body part (arms in degrees, hands in radians)
    ep<N>.png               every joint: demonstration (grey) and the predicted chunks (colour)
    ep<N>_pred.npz          predicted chunks and the demonstration, for tools/replay_sim.py
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.protocol import PolicyClient  # noqa: E402
from deux_policy.spec import (  # noqa: E402
    ACTION, CAMERAS, GR00T_LANGUAGE_KEY, IMAGE_KEY, OBS_STATE, PARTS, VECTOR_NAMES, join_parts, split_vector,
)


def to_uint8_hwc(img) -> np.ndarray:
    arr = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
    return np.clip(np.round(np.transpose(arr, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)


def observation(frame: dict, task: str) -> dict:
    state = split_vector(frame[OBS_STATE].numpy())
    return {"video": {c: to_uint8_hwc(frame[IMAGE_KEY[c]])[None, None] for c in CAMERAS},
            "state": {k: v[None, None].astype(np.float32) for k, v in state.items()},
            "language": {GR00T_LANGUAGE_KEY: [[task]]}}


def plot_episode(path: Path, gt: np.ndarray, chunks: list, fps: float, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 7, figsize=(21, 10), sharex=True)
    t = np.arange(len(gt)) / fps
    for j in range(28):
        ax = axes[j // 7, j % 7]
        scale = np.degrees(1.0) if j < 14 else 1.0
        ax.plot(t, gt[:, j] * scale, color="0.55", lw=1.2)
        for start, chunk in chunks:
            tc = (start + np.arange(len(chunk))) / fps
            ax.plot(tc, chunk[:, j] * scale, lw=0.9)
        ax.set_title(VECTOR_NAMES[j] + (" [deg]" if j < 14 else " [rad]"), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("s", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-root", required=True, type=Path, help="flat DEUX dataset (like the example dataset; DEUXLerobot flatten_dataset.py)")
    ap.add_argument("--repo-id", default="deux/laundry")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0])
    ap.add_argument("--stride", type=int, default=30, help="frames between requests (30 = once a second)")
    ap.add_argument("--horizon", type=int, default=30, help="chunk rows compared with the demonstration")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--task", default="", help="instruction to send (default: the episode's task)")
    ap.add_argument("--out", type=Path, default=Path("out/openloop"))
    a = ap.parse_args()

    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(a.repo_id, root=a.dataset_root, episodes=a.episodes)
    client = PolicyClient(a.host, a.port, a.timeout_ms)
    if not client.ping():
        sys.exit(f"no policy server on {a.host}:{a.port}")
    a.out.mkdir(parents=True, exist_ok=True)
    fps = float(ds.fps)
    errors = {k: [] for k in PARTS}
    summary = {"episodes": {}, "stride": a.stride, "horizon": a.horizon}
    ep_index = np.asarray(ds.hf_dataset["episode_index"])
    latencies = []
    for ep in a.episodes:
        idx = np.nonzero(ep_index == ep)[0]
        if len(idx) == 0:
            print(f"episode {ep}: not in the dataset")
            continue
        gt = np.stack([np.asarray(ds.hf_dataset[int(i)][ACTION], np.float32) for i in idx])
        client.reset()
        chunks, ep_err = [], {k: [] for k in PARTS}
        for s in range(0, len(idx) - 1, a.stride):
            frame = ds[int(idx[s])]
            task = a.task or frame.get("task", "")
            t0 = time.perf_counter()
            act, _ = client.get_action(observation(frame, task))
            latencies.append(time.perf_counter() - t0)
            pred = join_parts({k: np.asarray(act[k], np.float32)[0] for k in PARTS})
            n = min(a.horizon, len(pred), len(gt) - s)
            chunks.append((s, pred[:n]))
            diff = split_vector(np.abs(pred[:n] - gt[s:s + n]))
            for k in PARTS:
                ep_err[k].append(diff[k].mean(axis=0))
        stats = {}
        for k in PARTS:
            e = np.mean(ep_err[k], axis=0)
            errors[k].append(e)
            stats[k] = round(float(np.degrees(e.mean()) if k.endswith("arm") else e.mean()), 4)
        summary["episodes"][str(ep)] = {"frames": int(len(idx)), "requests": len(chunks), "mae": stats}
        np.savez_compressed(a.out / f"ep{ep}_pred.npz", gt=gt, fps=fps,
                            starts=np.array([c[0] for c in chunks]),
                            chunks=np.array([np.pad(c[1], ((0, a.horizon - len(c[1])), (0, 0)), mode="edge")
                                             for c in chunks]))
        plot_episode(a.out / f"ep{ep}.png", gt, chunks, fps, f"episode {ep}: demonstration (grey) vs predicted chunks")
        print(f"episode {ep}: {len(chunks)} chunks, MAE arms {stats['left_arm']}/{stats['right_arm']} deg, "
              f"hands {stats['left_hand']}/{stats['right_hand']} rad")
    summary["mae"] = {k: round(float(np.degrees(np.mean(errors[k])) if k.endswith("arm") else np.mean(errors[k])), 4)
                      for k in PARTS if errors[k]}
    if len(latencies) > 1:
        lat = np.array(latencies[1:]) * 1e3  # the first call includes warm-up
        summary["latency_ms"] = {"first": round(latencies[0] * 1e3, 1), "median": round(float(np.median(lat)), 1),
                                 "p95": round(float(np.percentile(lat, 95)), 1), "requests": int(len(lat))}
        print(f"round trip per request: median {summary['latency_ms']['median']} ms, "
              f"p95 {summary['latency_ms']['p95']} ms (first {summary['latency_ms']['first']} ms)")
    summary["units"] = {"left_arm": "deg", "right_arm": "deg", "left_hand": "rad", "right_hand": "rad"}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mae"]))
    client.close()


if __name__ == "__main__":
    main()
