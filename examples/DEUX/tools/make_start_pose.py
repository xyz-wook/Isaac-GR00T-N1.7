#!/usr/bin/env python3
"""Make a start-pose file for the robot adapter (-p start_pose_file:=...) from recorded episodes.

The first frame of every chosen episode is collected, and the most typical one (the medoid: smallest
summed distance to the others) is written out. A real recorded pose is used rather than the mean, so the
hands keep a pose that actually occurred. Reads a LeRobot dataset with either one 28-dim vector
(observation.state / action) or one column per body part (observation.state.left_arm, ...).

    python tools/make_start_pose.py --dataset-root data/deux_laundry --out start_pose.yaml
    python tools/make_start_pose.py --dataset-root data/my_task --episodes 0 3 7 --out start_pose.yaml

The adapter then moves there with ~/go_home:

    python3 ros2/deux_policy_adapter.py --ros-args -p start_pose_file:=start_pose.yaml ...
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.spec import ACTION, OBS_STATE, PARTS, join_parts  # noqa: E402


def first_frames(root: Path, source: str) -> dict:
    """{episode_index: (28,) first frame of `source`} for every episode under root/data."""
    import pyarrow.parquet as pq

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    prefix = OBS_STATE if source == "state" else ACTION
    out = {}
    for f in files:
        names = pq.read_schema(f).names
        part_cols = [f"{prefix}.{k}" for k in PARTS]
        if prefix in names:
            cols = [prefix]
        elif all(c in names for c in part_cols):
            cols = part_cols
        else:
            raise KeyError(f"{f}: neither {prefix} nor {part_cols} found")
        t = pq.read_table(f, columns=["episode_index", "frame_index", *cols]).to_pandas()
        for ep, g in t.groupby("episode_index"):
            row = g.loc[g["frame_index"].idxmin()]
            if int(ep) in out and row["frame_index"] != 0:
                continue  # an episode split over files: keep the part that holds frame 0
            if len(cols) == 1:
                vec = np.asarray(row[cols[0]], np.float32)
            else:
                vec = join_parts({k: row[c] for k, c in zip(PARTS, cols)})
            out[int(ep)] = vec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--episodes", type=int, nargs="*", help="episodes to choose from (default: all)")
    ap.add_argument("--source", choices=["action", "state"], default="action",
                    help="first commanded frame (action, default) or first measured frame (state)")
    ap.add_argument("--out", type=Path, default=Path("start_pose.yaml"))
    args = ap.parse_args()

    frames = first_frames(args.dataset_root, args.source)
    eps = sorted(frames) if not args.episodes else args.episodes
    missing = [e for e in eps if e not in frames]
    if missing:
        sys.exit(f"episodes not in the dataset: {missing}")
    X = np.stack([frames[e] for e in eps])  # (N, 28)

    dist = np.abs(X[:, None, :] - X[None, :, :]).max(-1)  # largest joint difference between two starts
    best = int(np.argmin(dist.sum(1)))
    pose = X[best]

    lines = ["# Start pose for deux_policy_adapter (start_pose_file), made by tools/make_start_pose.py",
             f"# dataset: {args.dataset_root}, {args.source} at frame 0",
             f"# episode {eps[best]}: the most typical start of {len(eps)} episode(s)"]
    i = 0
    for k in PARTS:
        lines.append(f"{k}: [{', '.join(f'{v:+.4f}' for v in pose[i:i + 7])}]")
        i += 7
    args.out.write_text("\n".join(lines) + "\n")

    print(f"wrote {args.out}: episode {eps[best]} of {len(eps)}")
    if len(eps) > 1:
        std = X.std(0)
        print("spread of the starts (std):  " + "  ".join(
            f"{k} {np.degrees(std[i:i + 7].max()) if 'arm' in k else std[i:i + 7].max():.2f}{'°' if 'arm' in k else ' rad'}"
            for i, k in zip(range(0, 28, 7), PARTS)))
        far = [(eps[j], np.degrees(dist[best, j])) for j in np.argsort(-dist[best])[:3] if dist[best, j] > 0]
        print("farthest starts from it:      " + ", ".join(f"episode {e} ({d:.1f}°)" for e, d in far))


if __name__ == "__main__":
    main()
