"""Deterministic RGB + grayscale inputs for the dual-encoder ablation.

The legacy branch names are retained for Dataset/model compatibility only.
All outputs are HWC float32 arrays in [0, 1]; do not normalize again.
"""

from numbers import Integral

import cv2
import numpy as np


def preprocess_rgb_gray_ablation(rgb_uint8, resized_image_shape=(128, 160)):
    """Convert a nonempty uint8 RGB image into RGB/RGB/grayscale branches.

    ``resized_image_shape`` is (height, width). RGB channel order is a
    caller contract: it cannot be inferred from the pixel values alone.
    The reconstruction target and RGB branch have independent storage.
    """
    if not isinstance(rgb_uint8, np.ndarray):
        raise TypeError("rgb_uint8 must be a numpy.ndarray")
    if rgb_uint8.dtype != np.uint8:
        raise TypeError("rgb_uint8 must have dtype np.uint8")
    if (rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3
            or rgb_uint8.shape[0] == 0 or rgb_uint8.shape[1] == 0):
        raise ValueError(
            "rgb_uint8 must be nonempty RGB [H,W,3], got %r"
            % (rgb_uint8.shape,)
        )
    try:
        shape = tuple(resized_image_shape)
    except TypeError as exc:
        raise ValueError("resized_image_shape must be (height, width)") from exc
    if (len(shape) != 2 or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Integral) or v <= 0 for v in shape)):
        raise ValueError("resized_image_shape must contain two positive integers")
    height, width = map(int, shape)

    normalized = rgb_uint8.astype(np.float32) / np.float32(255.0)
    original_rgb = np.ascontiguousarray(
        cv2.resize(normalized, (width, height), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    original_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "image": original_rgb,
        "surface_image": original_rgb.copy(),
        "marker_image": np.ascontiguousarray(
            original_gray[..., None], dtype=np.float32
        ),
    }
