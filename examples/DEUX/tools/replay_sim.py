#!/usr/bin/env python3
"""Show what a policy does on a kinematic DEUX in MuJoCo: joints only, no cloth, no physics.

The robot model is set to joint targets frame by frame and rendered. Two sources:

  --npz out/openloop/ep0_pred.npz      from tools/openloop_eval.py: the demonstration (left panel) next to
                                       the policy's predicted chunks, stitched in time (right panel)
  --dataset-root data/deux_laundry --episode 0
                                       the recorded actions of an episode (one panel), optionally with
                                       the head camera beside it (--with-camera)

    MUJOCO_GL=egl python tools/replay_sim.py --urdf <deux_description>/urdf/deux/deux.urdf \
        --npz out/openloop/ep0_pred.npz --out out/openloop/ep0_replay.mp4

The hand motors map to the description's finger joints with the signs below (motor i -> joint i). The
table is drawn just under the lowest fingertip height of the replayed motion, for reference only.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.control import clamp_step, smooth_arms  # noqa: E402
from deux_policy.spec import ACTION, ARM_JOINT_NAMES, IMAGE_KEY, SIDES  # noqa: E402

FINGER_JOINTS = ("thumb_joint_1", "thumb_joint_2", "thumb_joint_3", "index_joint_1", "index_joint_2",
                 "third_joint_1", "third_joint_2")
# deux_description (2026-12) against the recorded motor angles: the thumb's second and third joints turn the
# other way. The motor values already carry the left/right mirroring.
FINGER_SIGN = (1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)


def load_model(urdf: Path, description_root: Path | None, lift: float):
    import mujoco

    text = urdf.read_text()
    root = description_root or urdf.resolve().parents[2]  # <root>/urdf/<variant>/x.urdf
    text = re.sub(r"package://[^/]+/", str(root).rstrip("/") + "/", text)
    text = text.replace("<robot ", '<robot ', 1)
    compiler = '<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false" balanceinertia="true"/></mujoco>'
    text = re.sub(r"(<robot[^>]*>)", r"\1" + compiler, text, count=1)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(text)
        tmp = f.name
    try:
        spec = mujoco.MjSpec.from_file(tmp)
    finally:
        os.unlink(tmp)
    spec.worldbody.add_light(pos=[1.5, 0.0, 3.0], dir=[-0.4, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    spec.worldbody.add_light(pos=[-1.0, 1.0, 2.5], dir=[0.3, -0.3, -1.0], diffuse=[0.4, 0.4, 0.4])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.82, 0.82, 0.8, 1])
    table = spec.worldbody.add_body(name="table", pos=[0.62, 0.0, 0.0], mocap=True)
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.32, 0.6, 0.01],
                   rgba=[0.55, 0.42, 0.3, 0.55], contype=0, conaffinity=0)
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 1920, 1080
    model.vis.headlight.ambient[:] = [0.35, 0.35, 0.35]
    model.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
    data = mujoco.MjData(model)
    qadr = {}
    for name in ARM_JOINT_NAMES + [f"{s}_hand_{j}" for s in SIDES for j in FINGER_JOINTS] + ["lift_joint"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            qadr[name] = model.jnt_qposadr[jid]
    missing = [n for n in ARM_JOINT_NAMES if n not in qadr]
    if missing:
        raise SystemExit(f"the URDF lacks arm joints {missing}")
    if "lift_joint" in qadr:
        data.qpos[qadr["lift_joint"]] = lift
    return model, data, qadr


def set_pose(model, data, qadr, vec28: np.ndarray) -> None:
    import mujoco

    for i, name in enumerate(ARM_JOINT_NAMES):
        data.qpos[qadr[name]] = vec28[i]
    for si, side in enumerate(SIDES):
        motors = vec28[14 + 7 * si: 21 + 7 * si]
        for j, (jn, sign) in enumerate(zip(FINGER_JOINTS, FINGER_SIGN)):
            key = f"{side}_hand_{jn}"
            if key in qadr:
                data.qpos[qadr[key]] = sign * motors[j]
    mujoco.mj_kinematics(model, data)


def fingertip_min_z(model, data, qadr, poses: np.ndarray) -> float:
    import mujoco

    bodies = [b for b in range(model.nbody) if re.search(r"hand_(thumb|index|third)", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
    z = []
    for v in poses[:: max(1, len(poses) // 200)]:
        set_pose(model, data, qadr, v)
        z.append(min(data.xpos[b][2] for b in bodies) if bodies else 0.0)
    return float(min(z))


def stitch(starts: np.ndarray, chunks: np.ndarray, n: int) -> np.ndarray:
    """Per frame, the row of the latest chunk that covers it (held after the last chunk ends)."""
    out = np.zeros((n, chunks.shape[2]), np.float32)
    for f in range(n):
        k = int(np.searchsorted(starts, f, side="right") - 1)
        k = max(k, 0)
        out[f] = chunks[k][min(f - starts[k], chunks.shape[1] - 1)] if f >= starts[k] else chunks[0][0]
    return out



def stitch_blend(starts: np.ndarray, chunks: np.ndarray, n: int, sigma: float = 2.0) -> np.ndarray:
    """Smooth each chunk over time (Gaussian, sigma in frames; the whole chunk is known when it arrives), then
    cross-fade overlapping chunks: from one chunk start to the next, move from the older chunk to the newer one
    with a smoothstep weight, so position and velocity stay continuous. Uses only chunks already received at each
    frame. Needs chunks at least twice as long as the request interval (30-step chunks every 15 frames)."""
    from scipy.ndimage import gaussian_filter1d

    if sigma > 0:
        chunks = gaussian_filter1d(chunks.astype(np.float32), sigma, axis=1, mode="nearest")
    out = stitch(starts, chunks, n)
    horizon = chunks.shape[1]
    for k in range(1, len(starts)):
        s, prev = int(starts[k]), int(starts[k - 1])
        end = int(starts[k + 1]) if k + 1 < len(starts) else min(n, s + horizon)
        span = end - s
        for f in range(s, min(end, n)):
            j_old = f - prev
            if j_old >= horizon:  # the older chunk has run out: nothing to fade from
                break
            t = (f - s + 0.5) / span
            w = t * t * (3 - 2 * t)
            out[f] = (1 - w) * chunks[k - 1][j_old] + w * chunks[k][f - s]
    return out

PART_SLICES = {"left_arm": slice(0, 7), "right_arm": slice(7, 14), "left_hand": slice(14, 21), "right_hand": slice(21, 28)}


def stitch_like_adapter(starts: np.ndarray, chunks: np.ndarray, n: int, fps: float, savgol_window: int = 11,
                        savgol_polyorder: int = 2, arm_max_vel: float = 2.0) -> np.ndarray:
    """Join the chunks the way the ROS 2 adapter does on the robot (no latency): each new chunk's arm rows are
    smoothed together with the last command (Savitzky-Golay), and arm joints move at most arm_max_vel.
    Hands are passed through, as in the adapter."""
    out = np.zeros((n, chunks.shape[2]), np.float32)
    horizon = chunks.shape[1]
    last = None
    for k, s in enumerate(starts):
        s = int(s)
        end = int(starts[k + 1]) if k + 1 < len(starts) else n
        parts = {key: chunks[k][:, sl] for key, sl in PART_SLICES.items()}
        anchor = None if last is None else {key: last[PART_SLICES[key]] for key in ("left_arm", "right_arm")}
        sm = smooth_arms(parts, savgol_window, savgol_polyorder, anchor)
        rows = np.concatenate([sm[key] for key in PART_SLICES], axis=1)
        for f in range(s, min(end, n)):
            target = rows[min(f - s, horizon - 1)].copy()
            if last is not None:
                target[:14] = clamp_step(last[:14], target[:14], arm_max_vel / fps)
            out[f] = last = target
    if len(starts) and starts[0] > 0:
        out[: int(starts[0])] = out[int(starts[0])]
    return out


def label(img: np.ndarray, text: str) -> np.ndarray:
    import cv2

    img = img.copy()
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def decode_video(path: Path, n: int, max_side: int = 960) -> list:
    """All frames of a video as RGB uint8 (downscaled so the long side is at most max_side)."""
    import av
    import cv2

    frames = []
    with av.open(str(path)) as c:
        for fr in c.decode(video=0):
            img = fr.to_ndarray(format="rgb24")
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            frames.append(img)
    if len(frames) < n:
        sys.exit(f"{path}: {len(frames)} frames, the episode has {n}")
    return frames[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--urdf", required=True, type=Path, help="deux_description/urdf/deux/deux.urdf")
    ap.add_argument("--description-root", type=Path, default=None, help="folder that package:// paths point to")
    ap.add_argument("--npz", type=Path, help="openloop_eval.py output (demonstration + predicted chunks)")
    ap.add_argument("--dataset-root", type=Path, help="flat DEUX dataset, to replay an episode's actions")
    ap.add_argument("--repo-id", default="deux/laundry")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--with-camera", action="store_true", help="put the recorded head camera beside the robot")
    ap.add_argument("--camera-video", type=Path, default=None,
                    help="head camera video of the same episode (e.g. a LeRobot v2.1 episode mp4) to show beside the robot")
    ap.add_argument("--lift", type=float, default=-0.35, help="lift_joint position [m] (the bags have no lift reading)")
    ap.add_argument("--view", choices=["head", "side", "both"], default="head",
                    help="head: from the head camera; side: oblique from the front left; both: one row each")
    ap.add_argument("--join", choices=["blend", "adapter", "raw"], default="blend",
                    help="blend: smooth each chunk and cross-fade overlapping chunks; adapter: the robot adapter's seam smoothing and arm "
                         "speed limit; raw: switch to each new chunk as it is")
    ap.add_argument("--size", default="640x480", help="panel WxH")
    ap.add_argument("--fps", type=float, default=0.0, help="video rate (default: the data's)")
    ap.add_argument("--every", type=int, default=1, help="render every Nth frame")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    import av
    import mujoco

    frames_cam = None
    if a.npz is not None:
        z = np.load(a.npz)
        demo = z["gt"].astype(np.float32)
        fps = float(z["fps"])
        if a.join == "blend":
            pred = stitch_blend(z["starts"], z["chunks"], len(demo))
        elif a.join == "adapter":
            pred = stitch_like_adapter(z["starts"], z["chunks"], len(demo), fps)
        else:
            pred = stitch(z["starts"], z["chunks"], len(demo))
        panels = [("demonstration", demo), ("policy (open loop)", pred)]
        if a.camera_video is not None:
            frames_cam = ("video", decode_video(a.camera_video, len(demo)))
        elif a.with_camera:
            if a.dataset_root is None:
                sys.exit("--with-camera with --npz needs --dataset-root and --episode of the evaluated episode")
            from lerobot.datasets import LeRobotDataset

            ds = LeRobotDataset(a.repo_id, root=a.dataset_root, episodes=[a.episode])
            idx = np.nonzero(np.asarray(ds.hf_dataset["episode_index"]) == a.episode)[0]
            if len(idx) != len(demo):
                sys.exit(f"episode {a.episode} has {len(idx)} frames, the npz has {len(demo)}")
            frames_cam = (ds, idx)
    elif a.dataset_root is not None:
        from lerobot.datasets import LeRobotDataset

        ds = LeRobotDataset(a.repo_id, root=a.dataset_root, episodes=[a.episode])
        idx = np.nonzero(np.asarray(ds.hf_dataset["episode_index"]) == a.episode)[0]
        demo = np.stack([np.asarray(ds.hf_dataset[int(i)][ACTION], np.float32) for i in idx])
        fps = float(ds.fps)
        panels = [(f"episode {a.episode}: recorded actions", demo)]
        if a.with_camera:
            frames_cam = (ds, idx)
    else:
        sys.exit("give --npz or --dataset-root")

    w, h = (int(v) for v in a.size.lower().split("x"))
    model, data, qadr = load_model(a.urdf, a.description_root, a.lift)
    low = min(fingertip_min_z(model, data, qadr, p) for _, p in panels)
    data.mocap_pos[0] = [0.62, 0.0, low - 0.016]
    renderer = mujoco.Renderer(model, h, w)
    default_fovy = float(model.vis.global_.fovy)

    def make_view(name):
        cam = mujoco.MjvCamera()
        if name == "head":
            # from the head camera's place, looking forward and down with a wide field of view, like the ego camera
            hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_camera_pose")
            head = data.xpos[hid].copy() if hid >= 0 else np.array([0.2, 0.0, low + 0.4])
            target = np.array([head[0] + 0.38, 0.0, low])
            vec = target - head
            cam.lookat[:] = target
            cam.distance = float(np.linalg.norm(vec))
            cam.azimuth, cam.elevation = 0.0, float(np.degrees(np.arctan2(vec[2], np.hypot(vec[0], vec[1]))))
            return cam, 95.0
        # from the front left of the robot, across the table, looking down at the arms
        cam.lookat[:] = [0.3, 0.0, low + 0.25]
        cam.distance, cam.azimuth, cam.elevation = 1.35, -140.0, -22.0
        return cam, default_fovy

    views = [(v, *make_view(v)) for v in (["head", "side"] if a.view == "both" else [a.view])]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out_fps = a.fps or fps / a.every
    with av.open(str(a.out), "w") as container:
        n_panels = len(panels) + (1 if frames_cam else 0)
        stream = container.add_stream("libx264", rate=round(out_fps))
        cam_w = w * len(views) if frames_cam else 0  # the camera panel keeps the panel aspect, scaled to all rows
        stream.width, stream.height, stream.pix_fmt = w * len(panels) + cam_w, h * len(views), "yuv420p"
        n = len(panels[0][1])
        for f in range(0, n, a.every):
            rows = []
            for vname, cam, fovy in views:
                model.vis.global_.fovy = fovy
                row = []
                for title, poses in panels:
                    set_pose(model, data, qadr, poses[f])
                    renderer.update_scene(data, camera=cam)
                    tag = f" ({vname})" if len(views) > 1 else ""
                    row.append(label(renderer.render(), f"{title}{tag}  {f / fps:5.1f} s"))
                rows.append(np.concatenate(row, axis=1))
            grid = np.concatenate(rows, axis=0)
            if frames_cam:
                import cv2

                if frames_cam[0] == "video":
                    img = frames_cam[1][f]
                else:
                    ds, idx = frames_cam
                    img = ds[int(idx[f])][IMAGE_KEY["ego"]].numpy()
                    img = (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)
                # one camera panel at the left, as tall as all the view rows
                grid = np.concatenate([label(cv2.resize(img, (cam_w, h * len(views))), "head camera"), grid], axis=1)
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(grid), format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    print(f"wrote {a.out} ({n // a.every} frames, {n_panels} panel(s) x {len(views)} view(s), table top at {low - 0.006:.3f} m)")


if __name__ == "__main__":
    main()
