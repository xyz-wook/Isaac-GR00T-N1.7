#!/usr/bin/env python3
"""DEUX LeRobot v3 dataset, per-part layout -> flat layout that LeRobot policies (ACT, Diffusion, SmolVLA, pi0.5 ...) train on.

The DEUX converter (DEUXLerobot, convert_to_lerobot_v3.py) writes one feature per body part:

    observation.state.{left_arm,right_arm,left_hand,right_hand}   float32 [7] each
    action.{left_arm,right_arm,left_hand,right_hand}              float32 [7] each
    observation.images.{ego,left_hand_grasp,left_hand_side,right_hand_grasp,right_hand_side}

LeRobot policies read exactly one ``observation.state`` and one ``action`` vector, and use every
``observation.images.*`` feature they find. This tool writes a copy with

    observation.state   float32 [28]   left_arm, right_arm, left_hand, right_hand (deux_policy/spec.py)
    action              float32 [28]   same order
    observation.images.{ego,left_hand_grasp,right_hand_grasp}   (the other cameras are dropped; --cameras)

A dataset that is already flat (the public sample) is accepted too: then only the camera selection and
--uniform-size apply.

Videos are not re-encoded: kept camera files are hard-linked (or copied with --copy-videos), and the
statistics are concatenated from the per-part ones, so the result is exact and fast.

    python tools/flatten_dataset.py <split dataset root> <output root>
    python tools/flatten_dataset.py in out --cameras ego,left_hand_grasp,right_hand_grasp --repo-id deux/laundry
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.spec import ACTION, CAMERAS, OBS_STATE, PARTS, VECTOR_NAMES  # noqa: E402

GROUPS = {OBS_STATE: [f"{OBS_STATE}.{p}" for p in PARTS], ACTION: [f"{ACTION}.{p}" for p in PARTS]}


def concat_stats(per_part: list[dict]) -> dict:
    """Stats of the concatenated vector from the parts' stats (all per-dimension except count)."""
    out = {}
    for key in per_part[0]:
        if key == "count":
            out[key] = per_part[0][key]
        else:
            out[key] = np.concatenate([np.asarray(s[key], np.float64).reshape(-1) for s in per_part]).tolist()
    return out


def is_flat(info: dict) -> bool:
    return OBS_STATE in info["features"] and ACTION in info["features"]


def select_info_cameras(info: dict, cameras: list[str]) -> dict:
    out = dict(info)
    out["features"] = {k: ft for k, ft in info["features"].items()
                       if not k.startswith("observation.images.") or k.split(".", 2)[2] in cameras}
    return out


def flatten_info(info: dict, cameras: list[str]) -> dict:
    feats = info["features"]
    for parts in GROUPS.values():
        missing = [p for p in parts if p not in feats]
        if missing:
            raise SystemExit(f"not a per-part DEUX dataset: missing {missing}")
    new = {}
    for key, ft in feats.items():
        if key.startswith("observation.images."):
            if key.split(".", 2)[2] in cameras:
                new[key] = ft
            continue
        if any(key in parts for parts in GROUPS.values()):
            continue
        new[key] = ft
    for flat in (OBS_STATE, ACTION):
        new[flat] = {"dtype": "float32", "shape": [len(VECTOR_NAMES)], "names": list(VECTOR_NAMES)}
    # keep a stable order: images, state, action, then the bookkeeping columns
    order = ([k for k in new if k.startswith("observation.images.")] + [OBS_STATE, ACTION]
             + [k for k in new if not k.startswith("observation.images.") and k not in (OBS_STATE, ACTION)])
    out = dict(info)
    out["features"] = {k: new[k] for k in order}
    return out


def flatten_data_file(src: Path, dst: Path) -> int:
    df = pd.read_parquet(src)
    for flat, parts in GROUPS.items():
        stacked = np.concatenate([np.stack(df[p].to_numpy()).astype(np.float32) for p in parts], axis=1)
        df = df.drop(columns=parts)
        df[flat] = list(stacked)
    cols = [OBS_STATE, ACTION] + [c for c in df.columns if c not in (OBS_STATE, ACTION)]
    df = df[cols]
    table = pa.Table.from_pandas(df, preserve_index=False)
    # list<float> columns: keep the fixed-size float32 lists LeRobot writes
    fields = []
    for f in table.schema:
        if f.name in (OBS_STATE, ACTION):
            fields.append(pa.field(f.name, pa.list_(pa.float32(), len(VECTOR_NAMES))))
        else:
            fields.append(f)
    table = table.cast(pa.schema(fields))
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    return len(df)


def flatten_episodes_file(src: Path, dst: Path, dropped_cams: list[str], merge_parts: bool = True) -> None:
    df = pd.read_parquet(src)
    for flat, parts in (GROUPS.items() if merge_parts else ()):
        stat_names = sorted({c.split("/")[-1] for c in df.columns if c.startswith(f"stats/{parts[0]}/")})
        for stat in stat_names:
            cols = [f"stats/{p}/{stat}" for p in parts]
            if stat == "count":
                df[f"stats/{flat}/{stat}"] = df[cols[0]]
            else:
                df[f"stats/{flat}/{stat}"] = [np.concatenate([np.asarray(row[c]).reshape(-1) for c in cols])
                                             for _, row in df[cols].iterrows()]
        df = df.drop(columns=[c for c in df.columns if any(c.startswith(f"stats/{p}/") for p in parts)])
    drop = [c for c in df.columns for cam in dropped_cams
            if c.startswith(f"videos/observation.images.{cam}/") or c.startswith(f"stats/observation.images.{cam}/")]
    df = df.drop(columns=drop)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)


QUANTILES = {"min": 0.0, "q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99, "max": 1.0}


def letterboxed_image_stats(st: dict, frac: float) -> dict:
    """Per-channel image stats after letterboxing: a share (1 - frac) of the pixels becomes black (0)."""
    out = dict(st)
    mean, std = np.asarray(st["mean"], np.float64), np.asarray(st["std"], np.float64)
    m2 = frac * (std**2 + mean**2)
    out["mean"] = (frac * mean).tolist()
    out["std"] = np.sqrt(np.maximum(m2 - (frac * mean) ** 2, 0.0)).tolist()
    known = [(p, np.asarray(st[k], np.float64)) for k, p in QUANTILES.items() if k in st]
    if "min" in out:
        out["min"] = np.minimum(np.asarray(st["min"], np.float64), 0.0).tolist()
    if len(known) < 2:
        return out
    ps = np.array([p for p, _ in known])
    vals = np.stack([v for _, v in known])  # (n, 3, 1, 1)
    for k, p in QUANTILES.items():
        if k not in st or k in ("max", "min"):
            continue
        if p <= 1.0 - frac:
            out[k] = np.zeros_like(vals[0]).tolist()
        else:
            q = (p - (1.0 - frac)) / frac
            flat = vals.reshape(len(ps), -1)
            out[k] = np.array([np.interp(q, ps, flat[:, j]) for j in range(flat.shape[1])]).reshape(vals[0].shape).tolist()
    return out


def _cell_to_array(cell) -> np.ndarray:
    """Nested object arrays from parquet ((3,) of (1,) of (1,)) -> float64 (3, 1, 1)."""
    return np.array([[np.asarray(c, np.float64) for c in row] for row in cell], np.float64)


def fix_episode_image_stats(ep_file: Path, key: str, frac: float) -> None:
    df = pd.read_parquet(ep_file)
    names = [c.split("/")[-1] for c in df.columns if c.startswith(f"stats/{key}/") and not c.endswith("/count")]
    new_cols = {n: [] for n in names}
    for i in range(len(df)):
        st = {n: _cell_to_array(df.iloc[i][f"stats/{key}/{n}"]) for n in names}
        fixed = letterboxed_image_stats(st, frac)
        for n in names:
            new_cols[n].append(np.asarray(fixed[n], np.float64).tolist())
    for n in names:
        df[f"stats/{key}/{n}"] = new_cols[n]
    df.to_parquet(ep_file, index=False)


def letterbox_video(src: Path, dst: Path, dst_hw: tuple[int, int], fps: int) -> int:
    """Re-encode one video file at dst_hw (letterboxed), same frames, same rate. Returns the frame count."""
    import av

    from deux_policy.image import letterbox

    dst.parent.mkdir(parents=True, exist_ok=True)
    codec = "libsvtav1" if "libsvtav1" in av.codecs_available else "libx264"
    n = 0
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height, stream.pix_fmt = dst_hw[1], dst_hw[0], "yuv420p"
        stream.options = {"g": "2", "crf": "30"} if codec == "libsvtav1" else {"g": "2", "crf": "23"}
        for frame in inp.decode(video=0):
            img = letterbox(frame.to_ndarray(format="rgb24"), dst_hw)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = n
            for pkt in stream.encode(vf):
                out.mux(pkt)
            n += 1
        for pkt in stream.encode():
            out.mux(pkt)
    return n


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path, help="per-part DEUX dataset root (has meta/info.json)")
    ap.add_argument("dst", type=Path, help="output root (must not exist unless --overwrite)")
    ap.add_argument("--cameras", default=",".join(CAMERAS), help="cameras to keep, comma-separated")
    ap.add_argument("--repo-id", default=None, help="not stored in v3 metadata; printed for the upload command")
    ap.add_argument("--uniform-size", default=None, metavar="HxW",
                    help="letterbox every kept camera to this size (re-encodes the cameras that differ). "
                         "Needed for LeRobot Diffusion, which wants all cameras at one resolution, e.g. 480x640")
    ap.add_argument("--copy-videos", action="store_true", help="copy video files instead of hard-linking")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    info = json.loads((a.src / "meta" / "info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        sys.exit(f"expected a LeRobot v3.0 dataset, got {info.get('codebase_version')}")
    cams = [c for c in a.cameras.split(",") if c]
    have = [k.split(".", 2)[2] for k in info["features"] if k.startswith("observation.images.")]
    if any(c not in have for c in cams):
        sys.exit(f"cameras {cams} not all in the dataset ({have})")
    dropped = [c for c in have if c not in cams]
    if a.dst.exists():
        if not a.overwrite:
            sys.exit(f"{a.dst} exists (--overwrite to replace)")
        shutil.rmtree(a.dst)

    flat_in = is_flat(info)
    new_info = select_info_cameras(info, cams) if flat_in else flatten_info(info, cams)
    frames = 0
    for f in sorted((a.src / "data").rglob("*.parquet")):
        if flat_in:
            (a.dst / f.relative_to(a.src)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, a.dst / f.relative_to(a.src))
            frames += pq.read_metadata(f).num_rows
        else:
            frames += flatten_data_file(f, a.dst / f.relative_to(a.src))
    for f in sorted((a.src / "meta" / "episodes").rglob("*.parquet")):
        flatten_episodes_file(f, a.dst / f.relative_to(a.src), dropped, merge_parts=not flat_in)
    shutil.copy2(a.src / "meta" / "tasks.parquet", a.dst / "meta" / "tasks.parquet")
    stats = json.loads((a.src / "meta" / "stats.json").read_text())
    if not flat_in:
        for flat, parts in GROUPS.items():
            stats[flat] = concat_stats([stats.pop(p) for p in parts])
    for cam in dropped:
        stats.pop(f"observation.images.{cam}", None)

    from deux_policy.image import padded_fraction

    target = tuple(int(v) for v in a.uniform_size.lower().split("x")) if a.uniform_size else None
    for cam in cams:
        key = f"observation.images.{cam}"
        ft = new_info["features"][key]
        src_hw = tuple(ft["shape"][:2])
        vdir = a.src / "videos" / key
        if target is None or src_hw == target:
            for f in sorted(vdir.rglob("*.mp4")):
                link_or_copy(f, a.dst / f.relative_to(a.src), a.copy_videos)
            continue
        n = 0
        for f in sorted(vdir.rglob("*.mp4")):
            print(f"re-encoding {key} {src_hw} -> {target}: {f.relative_to(a.src)}", flush=True)
            n += letterbox_video(f, a.dst / f.relative_to(a.src), target, info["fps"])
        if n != info["total_frames"]:
            sys.exit(f"{key}: re-encoded {n} frames, expected {info['total_frames']}")
        frac = padded_fraction(src_hw, target)
        ft["shape"] = [target[0], target[1], ft["shape"][2]]
        if "info" in ft:
            ft["info"] = {**ft["info"], "video.height": target[0], "video.width": target[1]}
        stats[key] = letterboxed_image_stats(stats[key], frac)
        for ep_file in sorted((a.dst / "meta" / "episodes").rglob("*.parquet")):
            fix_episode_image_stats(ep_file, key, frac)

    (a.dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=2))
    (a.dst / "meta" / "info.json").write_text(json.dumps(new_info, indent=4))
    for extra in ("README.md",):
        if (a.src / extra).exists():
            shutil.copy2(a.src / extra, a.dst / extra)

    if frames != info["total_frames"]:
        sys.exit(f"frame count changed: {info['total_frames']} -> {frames}")
    print(f"wrote {a.dst}: {info['total_episodes']} episodes, {frames} frames, cameras {cams}"
          + (f", dropped {dropped}" if dropped else ""))
    if a.repo_id:
        print(f"upload: hf upload {a.repo_id} {a.dst} --repo-type dataset")


if __name__ == "__main__":
    main()
