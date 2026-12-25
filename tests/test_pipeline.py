"""Integration tests for dataset inspection, leakage-free splitting, training, and inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.dataset_loader import DatasetNotFoundError, inspect_dataset
from src.parking_space_detection import ParkingSpace, save_roi_json
from src.predict import ParkingOccupancyPredictor
from src.train import split_dataset_leakage_free, train_and_evaluate
from src.utils import load_config


def test_missing_dataset_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        inspect_dataset(tmp_path / "nonexistent_dir")


def test_leakage_free_group_split_has_zero_overlap() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 16)).astype(np.float32)
    y = np.array(([0, 1] * 30), dtype=np.int64)
    groups = np.array([f"seq_{i // 10}" for i in range(60)], dtype=object)
    meta = pd.DataFrame({"sequence_group": groups, "split": ["unspecified"] * 60})

    X_tr, X_te, y_tr, y_te, tr_meta, te_meta, strategy = split_dataset_leakage_free(
        X, y, groups, meta, test_size=0.3, random_state=42
    )
    assert strategy == "group_shuffle_split"
    assert len(X_tr) + len(X_te) == 60
    train_groups = set(tr_meta["sequence_group"].unique())
    test_groups = set(te_meta["sequence_group"].unique())
    assert train_groups.isdisjoint(test_groups)


def _create_synthetic_parking_fixture(raw_dir: Path) -> tuple[Path, Path]:
    """Create temporary XML-annotated parking images purely for pipeline unit testing."""
    lot_dir = raw_dir / "TESTLOT" / "Sunny"
    dates = ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]

    sample_img_path = None
    sample_xml_path = None

    for d_idx, date_str in enumerate(dates):
        day_dir = lot_dir / date_str
        day_dir.mkdir(parents=True, exist_ok=True)
        img = np.full((240, 320, 3), 110, dtype=np.uint8)
        # Space 1 (empty asphalt) vs Space 2 (high-texture vehicle block)
        cv2.rectangle(img, (20, 40), (100, 180), (115, 115, 115), -1)
        cv2.rectangle(img, (180, 40), (260, 180), (30, 60, 210), -1)
        cv2.rectangle(img, (192, 65), (248, 120), (200, 220, 240), -1)
        cv2.line(img, (185, 150), (255, 150), (255, 255, 255), 2)

        img_path = day_dir / f"{date_str}_10_00_00.jpg"
        xml_path = day_dir / f"{date_str}_10_00_00.xml"
        cv2.imwrite(str(img_path), img)
        xml_path.write_text(
            """<parking>
  <space id="1" occupied="0">
    <rotatedRect><center x="60" y="110"/><size w="80" h="140"/><angle d="0"/></rotatedRect>
  </space>
  <space id="2" occupied="1">
    <rotatedRect><center x="220" y="110"/><size w="80" h="140"/><angle d="0"/></rotatedRect>
  </space>
</parking>""",
            encoding="utf-8",
        )
        if d_idx == 0:
            sample_img_path = img_path
            sample_xml_path = xml_path

    assert sample_img_path is not None and sample_xml_path is not None
    return sample_img_path, sample_xml_path


def test_end_to_end_pipeline_on_tmp_fixture(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    raw_dir = tmp_path / "raw"
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    pred_dir = tmp_path / "preds"

    cfg["paths"]["raw_data_dir"] = str(raw_dir)
    cfg["paths"]["models_dir"] = str(models_dir)
    cfg["paths"]["evaluation_dir"] = str(eval_dir)
    cfg["paths"]["predictions_dir"] = str(pred_dir)
    cfg["model"]["calibration_cv"] = 2

    sample_img_path, sample_xml_path = _create_synthetic_parking_fixture(raw_dir)

    inspection = inspect_dataset(raw_dir)
    assert inspection.detected_format == "pklot_xml"
    assert inspection.num_images == 4

    result = train_and_evaluate(config=cfg, data_dir=raw_dir)
    assert Path(result["model_path"]).exists()
    assert (eval_dir / "evaluation_metrics.json").exists()
    assert (eval_dir / "confusion_matrix.png").exists()

    predictor = ParkingOccupancyPredictor(
        model_path=result["model_path"],
        metadata_path=result["metadata_path"],
        config=cfg,
    )
    img_res = predictor.predict_image_file(
        sample_img_path,
        sample_xml_path,
        output_path=pred_dir / "annotated.jpg",
    )
    assert img_res["total_spaces"] == 2
    assert (pred_dir / "annotated.jpg").exists()

    # Build a short 4-frame test video and verify video inference
    video_in = tmp_path / "test_lot.mp4"
    frame = cv2.imread(str(sample_img_path))
    writer = cv2.VideoWriter(str(video_in), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for _ in range(4):
        writer.write(frame)
    writer.release()

    roi_json = save_roi_json(
        [ParkingSpace(1, (20, 40, 80, 140)), ParkingSpace(2, (180, 40, 80, 140))],
        tmp_path / "rois.json",
        image_size=(320, 240),
    )
    vid_res = predictor.predict_video(video_in, roi_json, pred_dir / "out.mp4", frame_skip=2)
    assert vid_res["frames_written"] == 4
    assert vid_res["frames_classified"] == 2
    assert (pred_dir / "out.mp4").exists()
