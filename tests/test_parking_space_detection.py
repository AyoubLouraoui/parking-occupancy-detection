"""Unit tests for parking space ROI parsing, scaling, and crop extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.parking_space_detection import (
    ParkingSpace,
    create_grid_rois,
    extract_space_crop,
    load_parking_spaces,
    parse_pklot_xml,
    save_roi_json,
)

SAMPLE_PKLOT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<parking id="UFPR04">
  <space id="1" occupied="0">
    <rotatedRect>
      <center x="100" y="120" />
      <size w="40" h="70" />
      <angle d="-15.0" />
    </rotatedRect>
    <contour>
      <point x="75" y="85" />
      <point x="115" y="80" />
      <point x="125" y="150" />
      <point x="85" y="155" />
    </contour>
  </space>
  <space id="2" occupied="1">
    <rotatedRect>
      <center x="200" y="120" />
      <size w="42" h="72" />
      <angle d="0.0" />
    </rotatedRect>
    <contour>
      <point x="179" y="84" />
      <point x="221" y="84" />
      <point x="221" y="156" />
      <point x="179" y="156" />
    </contour>
  </space>
</parking>
"""


def test_parse_pklot_xml_and_crop(tmp_path: Path) -> None:
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(SAMPLE_PKLOT_XML, encoding="utf-8")

    spaces = parse_pklot_xml(xml_file)
    assert len(spaces) == 2
    assert spaces[0].space_id == "1"
    assert spaces[0].occupied == 0
    assert spaces[1].occupied == 1
    assert spaces[0].polygon is not None and len(spaces[0].polygon) == 4
    assert spaces[0].rotated_rect is not None

    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    crop_rot = extract_space_crop(img, spaces[0], crop_mode="rotated")
    assert crop_rot.shape[:2] == (70, 40)

    crop_bbox = extract_space_crop(img, spaces[1], crop_mode="bbox")
    assert crop_bbox.shape[0] > 0 and crop_bbox.shape[1] > 0


def test_roi_json_roundtrip_and_scaling(tmp_path: Path) -> None:
    spaces = [
        ParkingSpace(space_id=1, bbox=(100, 100, 80, 120)),
        ParkingSpace(space_id=2, bbox=(200, 100, 80, 120)),
    ]
    json_path = save_roi_json(spaces, tmp_path / "rois.json", image_size=(1000, 500), name="test")
    loaded = load_parking_spaces(json_path, image_shape=(250, 500))  # 0.5x scale

    assert len(loaded) == 2
    assert loaded[0].bbox == (50, 50, 40, 60)
    assert loaded[1].bbox == (100, 50, 40, 60)


def test_create_grid_rois() -> None:
    grid = create_grid_rois((720, 1280), rows=2, cols=5)
    assert len(grid) == 10
    for sp in grid:
        x, y, w, h = sp.bbox
        assert x >= 0 and y >= 0
        assert x + w <= 1280
        assert y + h <= 720

    inset_grid = create_grid_rois((720, 1280), rows=2, cols=5, inset_ratio=0.2)
    assert inset_grid[0].bbox[2] < grid[0].bbox[2]
    assert inset_grid[0].bbox[3] < grid[0].bbox[3]


def test_extract_space_crop_empty_image_raises() -> None:
    with pytest.raises(ValueError):
        extract_space_crop(np.empty((0, 0, 3), dtype=np.uint8), ParkingSpace(1, (0, 0, 10, 10)))
