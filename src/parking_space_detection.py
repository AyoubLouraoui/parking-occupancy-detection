"""Parking space coordinate definitions, PKLot XML/JSON ROI loading, and crop extraction."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ParkingSpace:
    """Represents an individual parking space Region of Interest (ROI)."""

    space_id: str | int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    polygon: list[tuple[int, int]] | None = None
    rotated_rect: dict[str, Any] | None = None
    occupied: int | None = None  # 0 = FREE, 1 = OCCUPIED, None = unlabeled
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ParkingSpace to a JSON-friendly dictionary."""
        return {
            "id": self.space_id,
            "bbox": list(self.bbox),
            "polygon": [list(pt) for pt in self.polygon] if self.polygon else None,
            "rotated_rect": self.rotated_rect,
            "occupied": self.occupied,
        }


def _polygon_to_bbox(points: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    """Compute axis-aligned bounding box (x, y, w, h) from polygon vertices."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return (int(x_min), int(y_min), max(1, int(x_max - x_min)), max(1, int(y_max - y_min)))


def _rotated_rect_to_polygon(cx: float, cy: float, w: float, h: float, angle: float) -> list[tuple[int, int]]:
    """Convert rotated rectangle parameters into 4 corner polygon points."""
    rect = ((float(cx), float(cy)), (float(w), float(h)), float(angle))
    box = cv2.boxPoints(rect)
    return [(int(round(pt[0])), int(round(pt[1]))) for pt in box]


def parse_pklot_xml(xml_path: str | Path) -> list[ParkingSpace]:
    """Parse a PKLot XML annotation file into a list of ParkingSpace objects.

    Supports standard PKLot XML format containing <space id="..." occupied="...">
    with <rotatedRect> and/or <contour><point x="..." y="..."/></contour>.
    """
    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(f"PKLot XML file not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()
    spaces: list[ParkingSpace] = []

    for idx, space_elem in enumerate(root.findall(".//space")):
        space_id = space_elem.attrib.get("id", str(idx + 1))
        occ_attr = space_elem.attrib.get("occupied")
        occupied = int(occ_attr) if occ_attr is not None and occ_attr != "" else None

        polygon: list[tuple[int, int]] | None = None
        contour_elem = space_elem.find("contour")
        if contour_elem is not None:
            pts = []
            for pt_elem in contour_elem.findall("point"):
                x_val = pt_elem.attrib.get("x")
                y_val = pt_elem.attrib.get("y")
                if x_val is not None and y_val is not None:
                    pts.append((int(round(float(x_val))), int(round(float(y_val)))))
            if len(pts) >= 3:
                polygon = pts

        rotated_rect: dict[str, Any] | None = None
        rrect_elem = space_elem.find("rotatedRect")
        if rrect_elem is not None:
            center_elem = rrect_elem.find("center")
            size_elem = rrect_elem.find("size")
            angle_elem = rrect_elem.find("angle")
            if center_elem is not None and size_elem is not None:
                cx = float(center_elem.attrib.get("x", 0))
                cy = float(center_elem.attrib.get("y", 0))
                rw = float(size_elem.attrib.get("w", 1))
                rh = float(size_elem.attrib.get("h", 1))
                angle = float(angle_elem.attrib.get("d", angle_elem.text or 0)) if angle_elem is not None else 0.0
                rotated_rect = {"center": [cx, cy], "size": [rw, rh], "angle": angle}
                if polygon is None:
                    polygon = _rotated_rect_to_polygon(cx, cy, rw, rh, angle)

        if polygon is not None:
            bbox = _polygon_to_bbox(polygon)
        elif rotated_rect is not None:
            cx, cy = rotated_rect["center"]
            rw, rh = rotated_rect["size"]
            bbox = (
                int(round(cx - rw / 2.0)),
                int(round(cy - rh / 2.0)),
                max(1, int(round(rw))),
                max(1, int(round(rh))),
            )
        else:
            continue

        spaces.append(
            ParkingSpace(
                space_id=space_id,
                bbox=bbox,
                polygon=polygon,
                rotated_rect=rotated_rect,
                occupied=occupied,
            )
        )

    return spaces


def load_roi_json(json_path: str | Path) -> tuple[list[ParkingSpace], tuple[int, int] | None]:
    """Load parking space ROIs from a JSON file.

    Returns (spaces, template_image_size) where template_image_size is (width, height) or None.
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"ROI JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    template_size: tuple[int, int] | None = None
    if isinstance(data, dict):
        if "image_width" in data and "image_height" in data:
            template_size = (int(data["image_width"]), int(data["image_height"]))
        raw_spaces = data.get("spaces", [])
    elif isinstance(data, list):
        raw_spaces = data
    else:
        raise ValueError(f"Unsupported ROI JSON structure in {path}")

    spaces: list[ParkingSpace] = []
    for idx, item in enumerate(raw_spaces):
        if isinstance(item, (list, tuple)) and len(item) == 4:
            x, y, w, h = [int(round(v)) for v in item]
            spaces.append(ParkingSpace(space_id=idx + 1, bbox=(x, y, max(1, w), max(1, h))))
            continue

        if not isinstance(item, dict):
            continue

        space_id = item.get("id", idx + 1)
        occupied = item.get("occupied")
        polygon = None
        if item.get("polygon"):
            polygon = [(int(round(p[0])), int(round(p[1]))) for p in item["polygon"]]
        elif item.get("points"):
            polygon = [(int(round(p[0])), int(round(p[1]))) for p in item["points"]]

        if "bbox" in item and len(item["bbox"]) == 4:
            x, y, w, h = [int(round(v)) for v in item["bbox"]]
            bbox = (x, y, max(1, w), max(1, h))
        elif all(k in item for k in ("x", "y", "w", "h")):
            bbox = (
                int(round(item["x"])),
                int(round(item["y"])),
                max(1, int(round(item["w"]))),
                max(1, int(round(item["h"]))),
            )
        elif polygon is not None:
            bbox = _polygon_to_bbox(polygon)
        else:
            continue

        spaces.append(
            ParkingSpace(
                space_id=space_id,
                bbox=bbox,
                polygon=polygon,
                rotated_rect=item.get("rotated_rect"),
                occupied=int(occupied) if occupied is not None else None,
            )
        )

    return spaces, template_size


def save_roi_json(
    spaces: list[ParkingSpace],
    output_path: str | Path,
    image_size: tuple[int, int] | None = None,
    name: str | None = None,
) -> Path:
    """Save a list of ParkingSpace objects to a JSON ROI coordinate file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "name": name or out.stem,
        "spaces": [s.to_dict() for s in spaces],
    }
    if image_size is not None:
        payload["image_width"] = int(image_size[0])
        payload["image_height"] = int(image_size[1])

    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out


def scale_spaces(
    spaces: list[ParkingSpace],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[ParkingSpace]:
    """Scale parking space coordinates proportionally from src_size=(W,H) to dst_size=(W,H)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return spaces

    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)

    scaled: list[ParkingSpace] = []
    for sp in spaces:
        x, y, w, h = sp.bbox
        new_bbox = (
            int(round(x * sx)),
            int(round(y * sy)),
            max(1, int(round(w * sx))),
            max(1, int(round(h * sy))),
        )
        new_poly = (
            [(int(round(px * sx)), int(round(py * sy))) for px, py in sp.polygon]
            if sp.polygon is not None
            else None
        )
        new_rrect = None
        if sp.rotated_rect is not None:
            cx, cy = sp.rotated_rect["center"]
            rw, rh = sp.rotated_rect["size"]
            new_rrect = {
                "center": [cx * sx, cy * sy],
                "size": [rw * sx, rh * sy],
                "angle": sp.rotated_rect["angle"],
            }
        scaled.append(
            ParkingSpace(
                space_id=sp.space_id,
                bbox=new_bbox,
                polygon=new_poly,
                rotated_rect=new_rrect,
                occupied=sp.occupied,
                metadata=dict(sp.metadata),
            )
        )
    return scaled


def load_parking_spaces(
    roi_source: str | Path,
    image_shape: tuple[int, int] | None = None,
) -> list[ParkingSpace]:
    """Load parking space ROIs from XML or JSON, scaling to image_shape=(H, W) if needed."""
    path = Path(roi_source)
    suffix = path.suffix.lower()
    template_size: tuple[int, int] | None = None

    if suffix == ".xml":
        spaces = parse_pklot_xml(path)
    elif suffix == ".json":
        spaces, template_size = load_roi_json(path)
    else:
        raise ValueError(f"Unsupported ROI format '{suffix}'. Expected .xml or .json.")

    if image_shape is not None and template_size is not None:
        img_h, img_w = image_shape[:2]
        spaces = scale_spaces(spaces, src_size=template_size, dst_size=(img_w, img_h))

    return spaces


def create_grid_rois(
    image_shape: tuple[int, int],
    rows: int = 2,
    cols: int = 5,
    margin_x: float = 0.08,
    margin_y: float = 0.14,
    row_gap: float = 0.12,
    col_gap: float = 0.015,
    margin_left: float | None = None,
    margin_right: float | None = None,
    margin_top: float | None = None,
    margin_bottom: float | None = None,
    inset_ratio: float = 0.0,
) -> list[ParkingSpace]:
    """Generate a structured grid of fixed parking space ROIs for custom overhead images.

    Supports asymmetric margins (left/right/top/bottom) and optional `inset_ratio`
    (0.0 to 0.35) to shrink each box away from painted parking border lines.
    """
    img_h, img_w = image_shape[:2]
    m_left = margin_x if margin_left is None else float(margin_left)
    m_right = margin_x if margin_right is None else float(margin_right)
    m_top = margin_y if margin_top is None else float(margin_top)
    m_bottom = margin_y if margin_bottom is None else float(margin_bottom)

    usable_w = max(10.0, img_w * (1.0 - m_left - m_right))
    usable_h = max(10.0, img_h * (1.0 - m_top - m_bottom))

    total_row_gap = max(0, rows - 1) * row_gap * img_h
    total_col_gap = max(0, cols - 1) * col_gap * img_w
    slot_w = max(8, int((usable_w - total_col_gap) / max(1, cols)))
    slot_h = max(8, int((usable_h - total_row_gap) / max(1, rows)))

    inset = max(0.0, min(0.35, float(inset_ratio)))
    pad_x = int(round(slot_w * inset))
    pad_y = int(round(slot_h * inset))

    spaces: list[ParkingSpace] = []
    space_idx = 1
    for r in range(rows):
        y = int(img_h * m_top + r * (slot_h + row_gap * img_h)) + pad_y
        for c in range(cols):
            x = int(img_w * m_left + c * (slot_w + col_gap * img_w)) + pad_x
            w_eff = max(4, slot_w - 2 * pad_x)
            h_eff = max(4, slot_h - 2 * pad_y)
            x_clamped = max(0, min(img_w - 2, x))
            y_clamped = max(0, min(img_h - 2, y))
            w_clamped = max(2, min(img_w - x_clamped, w_eff))
            h_clamped = max(2, min(img_h - y_clamped, h_eff))
            spaces.append(ParkingSpace(space_id=space_idx, bbox=(x_clamped, y_clamped, w_clamped, h_clamped)))
            space_idx += 1
    return spaces


def _extract_rotated_rect_crop(image: np.ndarray, rotated_rect: dict[str, Any]) -> np.ndarray | None:
    """Deskew and crop a rotated rectangle region using affine warping."""
    cx, cy = rotated_rect["center"]
    rw, rh = rotated_rect["size"]
    angle = float(rotated_rect["angle"])

    w_int = max(1, int(round(rw)))
    h_int = max(1, int(round(rh)))
    if w_int <= 1 or h_int <= 1:
        return None

    img_h, img_w = image.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    # Shift translation so the rotated rect center maps to the center of the output patch
    rot_mat[0, 2] += (w_int / 2.0) - cx
    rot_mat[1, 2] += (h_int / 2.0) - cy

    # Only warp the local neighborhood when image is large? Full warpAffine on 1280x720 into small (w,h)
    # output is already fast in OpenCV because dsize=(w_int, h_int) only computes output pixels!
    if cx < -rw or cy < -rh or cx > img_w + rw or cy > img_h + rh:
        return None

    crop = cv2.warpAffine(
        image,
        rot_mat,
        (w_int, h_int),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop


def extract_space_crop(
    image: np.ndarray,
    space: ParkingSpace,
    crop_mode: str = "rotated",
) -> np.ndarray:
    """Extract an individual parking-space image crop using its ROI definition.

    When crop_mode='rotated' and rotated_rect is present (standard in PKLot XML),
    an affine transform deskews the angled parking bay cleanly. Otherwise crops
    using the axis-aligned bounding box with safe boundary clamping.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if crop_mode == "rotated" and space.rotated_rect is not None:
        crop = _extract_rotated_rect_crop(image, space.rotated_rect)
        if crop is not None and crop.size > 0:
            return crop

    img_h, img_w = image.shape[:2]
    x, y, w, h = space.bbox
    x1 = max(0, min(img_w - 1, int(x)))
    y1 = max(0, min(img_h - 1, int(y)))
    x2 = max(x1 + 1, min(img_w, int(x + w)))
    y2 = max(y1 + 1, min(img_h, int(y + h)))

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"Empty crop produced for space {space.space_id} with bbox={space.bbox}")
    return crop.copy()
