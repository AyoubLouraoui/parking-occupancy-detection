"""Phase 1: Image loading, resizing, patch extraction, and illumination preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.parking_space_detection import ParkingSpace, extract_space_crop, scale_spaces


def load_image(image_path: str | Path) -> np.ndarray:
    """Load a BGR image from disk safely (supports Unicode Windows paths)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return image


def resize_image_and_spaces(
    image: np.ndarray,
    spaces: list[ParkingSpace],
    target_size: tuple[int, int] | list[int] | None,
) -> tuple[np.ndarray, list[ParkingSpace]]:
    """Resize full parking lot image to target_size=(width, height) and scale ROIs."""
    if target_size is None:
        return image, spaces

    target_w, target_h = int(target_size[0]), int(target_size[1])
    src_h, src_w = image.shape[:2]
    if src_w == target_w and src_h == target_h:
        return image, spaces

    interp = cv2.INTER_AREA if (target_w < src_w or target_h < src_h) else cv2.INTER_LINEAR
    resized = cv2.resize(image, (target_w, target_h), interpolation=interp)
    scaled_spaces = scale_spaces(spaces, src_size=(src_w, src_h), dst_size=(target_w, target_h))
    return resized, scaled_spaces


def preprocess_patch(patch: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Preprocess an individual parking-space crop for LBP and HOG feature extraction.

    Steps:
    1. Resize crop to canonical patch_size (e.g., 64x64) so feature vectors have fixed length.
    2. Convert to grayscale (optional, recommended for texture/gradient invariance).
    3. Apply CLAHE contrast normalization to handle Sunny/Cloudy/Rainy illumination shifts.
    4. Optionally apply Gaussian smoothing to suppress high-frequency rain/sensor noise.
    """
    if patch is None or patch.size == 0:
        raise ValueError("Cannot preprocess an empty parking-space patch.")

    pp_cfg = config.get("preprocessing", config)
    patch_w, patch_h = pp_cfg.get("patch_size", [64, 64])
    src_h, src_w = patch.shape[:2]

    interp = cv2.INTER_AREA if (patch_w < src_w or patch_h < src_h) else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (int(patch_w), int(patch_h)), interpolation=interp)

    if pp_cfg.get("use_grayscale", True):
        if resized.ndim == 3:
            processed = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            processed = resized.copy()
    else:
        processed = resized.copy()

    if pp_cfg.get("apply_clahe", True):
        clip_limit = float(pp_cfg.get("clahe_clip_limit", 2.0))
        tile_grid = tuple(int(v) for v in pp_cfg.get("clahe_tile_grid_size", [8, 8]))
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        if processed.ndim == 2:
            processed = clahe.apply(processed)
        else:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if pp_cfg.get("apply_gaussian_blur", False):
        k_w, k_h = [int(v) for v in pp_cfg.get("gaussian_kernel_size", [3, 3])]
        k_w = k_w if k_w % 2 == 1 else k_w + 1
        k_h = k_h if k_h % 2 == 1 else k_h + 1
        processed = cv2.GaussianBlur(processed, (k_w, k_h), 0)

    return processed


def preprocess_parking_lot_image(
    image: np.ndarray,
    spaces: list[ParkingSpace],
    config: dict[str, Any],
) -> tuple[np.ndarray, list[ParkingSpace], list[np.ndarray]]:
    """Run full Phase 1 preprocessing on a parking lot image and its ROI spaces.

    Returns (resized_image, aligned_spaces, preprocessed_patches).
    """
    pp_cfg = config.get("preprocessing", {})
    target_size = pp_cfg.get("target_image_size")
    crop_mode = pp_cfg.get("crop_mode", "rotated")

    proc_image, proc_spaces = resize_image_and_spaces(image, spaces, target_size)
    patches: list[np.ndarray] = []
    for space in proc_spaces:
        raw_crop = extract_space_crop(proc_image, space, crop_mode=crop_mode)
        patches.append(preprocess_patch(raw_crop, config))

    return proc_image, proc_spaces, patches
