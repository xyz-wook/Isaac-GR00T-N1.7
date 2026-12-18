"""Image size handling shared by the dataset tool and the policy server.

Some LeRobot policies (Diffusion) need every camera at the same resolution, while DEUX records the head
camera at 720x1280 and the hand cameras at 480x640. ``letterbox`` scales an image to fit the target
size keeping its aspect ratio and pads the rest with black, centred. The dataset tool applies it when
writing a uniform-size dataset (tools/flatten_dataset.py --uniform-size) and the server applies the same
function to live frames whenever a checkpoint expects a size other than the camera's.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def letterbox_geometry(src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """(new_h, new_w, top, left) of the scaled image inside the target."""
    sh, sw = src_hw
    dh, dw = dst_hw
    scale = min(dh / sh, dw / sw)
    nh, nw = max(1, round(sh * scale)), max(1, round(sw * scale))
    return nh, nw, (dh - nh) // 2, (dw - nw) // 2


def letterbox(img: np.ndarray, dst_hw: Tuple[int, int]) -> np.ndarray:
    """(H, W, 3) uint8 -> (dst_h, dst_w, 3) uint8, aspect kept, black padding."""
    import cv2

    if tuple(img.shape[:2]) == tuple(dst_hw):
        return img
    nh, nw, top, left = letterbox_geometry(img.shape[:2], dst_hw)
    interp = cv2.INTER_AREA if nh < img.shape[0] else cv2.INTER_LINEAR
    out = np.zeros((dst_hw[0], dst_hw[1], img.shape[2]), img.dtype)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return out


def padded_fraction(src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> float:
    """Share of the target area covered by the image (the rest is black padding)."""
    nh, nw, _, _ = letterbox_geometry(src_hw, dst_hw)
    return (nh * nw) / (dst_hw[0] * dst_hw[1])
