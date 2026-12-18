"""Serve a LeRobot checkpoint (ACT, Diffusion, SmolVLA, pi0, pi0.5, ...) over the DEUX policy protocol.

The checkpoint must have been trained on a flat DEUX dataset (tools/flatten_dataset.py): one 28-dim
``observation.state``, one 28-dim ``action`` and the cameras in spec.CAMERAS. The server turns the
adapter's observation into a LeRobot batch, runs the checkpoint's own pre/post processors (normalization,
tokenization, device) and returns the action chunk split into the four body parts.

Chunk prediction goes through LeRobot's own chunk contract (``policy.chunk_inference_spec()`` and
``lerobot.inference.prediction.predict_chunk``). Policies whose configuration that contract rejects
(for example Diffusion with ``n_obs_steps=2``) are run the way LeRobot's older async server ran them:
reset the policy's observation queues, fill them with the current observation and predict a chunk.
Train Diffusion with ``--policy.n_obs_steps=1`` to stay on the contract path.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .image import letterbox
from .spec import ACTION_DIM, CAMERAS, GR00T_LANGUAGE_KEY, IMAGE_KEY, OBS_STATE, PARTS, STATE_DIM, TASK, split_vector

log = logging.getLogger("deux_policy")

# Policy types that resize camera frames inside the model, so the server sends native frames.
SELF_RESIZING = {"smolvla", "pi0", "pi05", "pi0_fast", "groot", "xvla", "wall_x"}


def read_rename_map(path: str) -> Dict[str, str]:
    """rename_map of the checkpoint's preprocessor (set by lerobot-train --rename_map), or {}."""
    f = Path(path) / "policy_preprocessor.json"
    if not f.exists():
        return {}
    for step in json.loads(f.read_text()).get("steps", []):
        if "rename" in str(step.get("registry_name", "")):
            return dict((step.get("config") or {}).get("rename_map") or {})
    return {}


class LeRobotPolicy:
    def __init__(self, path: str, device: str = "cuda", task: str = "", num_inference_steps: int = 0,
                 image_size: Optional[Tuple[int, int]] = None, letterbox_mode: str = "auto"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        path = str(Path(path).expanduser())
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        self.kind = cfg.type
        policy_cls = get_policy_class(cfg.type)
        self.policy = policy_cls.from_pretrained(path, config=cfg).to(device).eval()
        if num_inference_steps > 0 and hasattr(self.policy.config, "num_inference_steps"):
            self.policy.config.num_inference_steps = num_inference_steps
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}})
        self.device = device
        self.task = task
        self.calls = 0
        self._check_features(path, image_size, letterbox_mode)
        try:
            self.spec = self.policy.chunk_inference_spec()
            self.mode = "contract"
        except Exception as e:  # noqa: BLE001  e.g. Diffusion with observation history
            self.spec = None
            self.mode = "queues"
            log.warning("LeRobot chunk contract rejected this checkpoint (%s); using the queue fallback", e)
        log.info("%s from %s on %s, chunk mode %s, cameras %s", self.kind, path, device, self.mode, self.cameras)

    def _check_features(self, path: str, image_size: Optional[Tuple[int, int]], letterbox_mode: str):
        cfg = self.policy.config
        feats = cfg.input_features or {}
        state = feats.get(OBS_STATE)
        if state is None:
            raise ValueError(f"checkpoint has no {OBS_STATE} input; train on a flat DEUX dataset (tools/flatten_dataset.py)")
        if tuple(state.shape) != (STATE_DIM,):
            # Fine-tuned VLAs (SmolVLA, pi0.5) keep the base model's feature metadata and pad the state themselves.
            if getattr(cfg, "max_state_dim", 0) >= STATE_DIM:
                log.info("checkpoint metadata lists %s %s (base model); the model pads to max_state_dim %d",
                         OBS_STATE, tuple(state.shape), cfg.max_state_dim)
            else:
                raise ValueError(f"checkpoint input {OBS_STATE} is {tuple(state.shape)}, DEUX sends [{STATE_DIM}]")
        act = (cfg.output_features or {}).get("action")
        if act is None or tuple(act.shape) != (ACTION_DIM,):
            raise ValueError(f"checkpoint output must be action [{ACTION_DIM}] (got {act})")

        # Cameras: dataset keys, renamed by the checkpoint's preprocessor when it was trained with --rename_map.
        rename = read_rename_map(path)
        policy_to_cam = {}
        for cam in CAMERAS:
            policy_key = rename.get(IMAGE_KEY[cam], IMAGE_KEY[cam])
            if policy_key in feats:
                policy_to_cam[policy_key] = cam
        image_keys = [k for k in feats if k.startswith("observation.images.")]
        unknown = [k for k in image_keys if k not in policy_to_cam]
        if unknown:
            raise ValueError(f"checkpoint expects cameras the adapter does not send: {unknown} "
                             f"(rename map {rename or 'none'})")
        self.cameras = [c for c in CAMERAS if c in policy_to_cam.values()]

        # Image size. Policies trained from scratch (ACT, Diffusion) take the dataset's size, which their
        # config records; frames of another size are letterboxed to it. VLAs resize inside the model and
        # their config may still carry the base model's size, so they get the native frames.
        self.image_hw = {}
        resize = letterbox_mode == "on" or (letterbox_mode == "auto" and self.kind not in SELF_RESIZING)
        for policy_key, cam in policy_to_cam.items():
            if image_size is not None:
                self.image_hw[cam] = tuple(image_size)
            elif resize:
                self.image_hw[cam] = tuple(feats[policy_key].shape[-2:])

    # ------------------------------------------------------------ protocol endpoints
    def reset(self, options: Optional[dict] = None):
        self.policy.reset()
        for proc in (self.pre, self.post):
            if hasattr(proc, "reset"):
                proc.reset()
        return {}

    def get_modality_config(self):
        return {"type": self.kind, "cameras": self.cameras, "state_dim": STATE_DIM, "action_dim": ACTION_DIM}

    def get_action(self, observation: dict, options: Optional[dict] = None):
        torch = self.torch
        t0 = time.monotonic()
        batch = {}
        for cam in self.cameras:
            img = np.ascontiguousarray(np.asarray(observation["video"][cam])[0, -1])  # (H, W, 3) uint8 RGB
            hw = self.image_hw.get(cam)
            if hw is not None and img.shape[:2] != hw:
                img = letterbox(img, hw)
            batch[IMAGE_KEY[cam]] = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        state = np.concatenate([np.asarray(observation["state"][k], np.float32)[0, -1].reshape(-1) for k in PARTS])
        batch[OBS_STATE] = torch.from_numpy(state).unsqueeze(0)
        text = ((observation.get("language") or {}).get(GR00T_LANGUAGE_KEY) or [[""]])[0][0]
        batch["task"] = [self.task or text or TASK]
        batch["robot_type"] = "deux"
        chunk = self._predict(batch)  # (T, 28) absolute targets
        self.calls += 1
        out = {k: v[None].astype(np.float32) for k, v in split_vector(chunk).items()}
        if self.calls % 50 == 1:
            log.info("get_action #%d: %d steps, %.0f ms", self.calls, chunk.shape[0], 1000 * (time.monotonic() - t0))
        return out, {}

    def _predict(self, batch: dict) -> np.ndarray:
        torch = self.torch
        if self.mode == "contract":
            from lerobot.inference.contracts import ExecutionMode
            from lerobot.inference.prediction import chunk_inference_context, predict_chunk

            with chunk_inference_context(ExecutionMode.CHUNK):
                prepared = self.pre(batch)
                pred = predict_chunk(self.policy, self.post, prepared, spec=self.spec, mode=ExecutionMode.CHUNK,
                                     canonical_action_dim=ACTION_DIM, model_action_dim=None, device=self.device)
            return pred.canonical_actions.detach().float().cpu().numpy().reshape(-1, ACTION_DIM)
        # queue fallback (observation-history policies)
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        with torch.inference_mode():
            prepared = dict(self.pre(batch))
            prepared.pop(ACTION, None)
            cfg = self.policy.config
            if cfg.image_features:
                if hasattr(self.policy, "_resize_images_in_batch"):
                    prepared = self.policy._resize_images_in_batch(prepared, list(cfg.image_features))
                prepared[OBS_IMAGES] = torch.stack([prepared[k] for k in cfg.image_features], dim=-4)
            self.policy.reset()
            self.policy._queues = populate_queues(self.policy._queues, prepared)
            chunk = self.policy.predict_action_chunk(prepared)
            if chunk.ndim == 2:
                chunk = chunk.unsqueeze(0)
            act = self.post(chunk)
        return act.detach().float().cpu().numpy().reshape(-1, ACTION_DIM)


def describe_checkpoint(path: str) -> dict:
    """Small summary of a LeRobot checkpoint folder without loading weights."""
    cfg = json.loads((Path(path) / "config.json").read_text())
    return {"type": cfg.get("type"), "input_features": list((cfg.get("input_features") or {}).keys()),
            "chunk_size": cfg.get("chunk_size"), "n_action_steps": cfg.get("n_action_steps")}
