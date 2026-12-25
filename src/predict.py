"""Phase 4: Image and video parking-space occupancy inference and visualization."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import joblib
import numpy as np

from src.feature_extraction import extract_features_batch
from src.parking_space_detection import ParkingSpace, load_parking_spaces
from src.preprocessing import load_image, preprocess_parking_lot_image
from src.utils import ensure_dir, load_config, load_json, resolve_path, setup_logger

logger = setup_logger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class ParkingOccupancyPredictor:
    """End-to-end predictor using fixed ROIs, LBP + HOG features, and trained Linear SVM."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        paths_cfg = self.config.get("paths", {})

        models_dir = resolve_path(paths_cfg.get("models_dir", "models"))
        self.model_path = Path(model_path) if model_path else models_dir / paths_cfg.get("model_filename", "parking_svm_model.joblib")
        self.metadata_path = Path(metadata_path) if metadata_path else models_dir / paths_cfg.get("metadata_filename", "model_metadata.json")

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                "Run training first (`python main.py train`) before running inference."
            )

        self.model = joblib.load(self.model_path)
        self.metadata: dict[str, Any] = {}
        if self.metadata_path.exists():
            self.metadata = load_json(self.metadata_path)
            # Align preprocessing & feature extraction config with the trained model
            trained_cfg = self.metadata.get("config", {})
            if "preprocessing" in trained_cfg:
                self.config["preprocessing"] = trained_cfg["preprocessing"]
            if "features" in trained_cfg:
                self.config["features"] = trained_cfg["features"]

    def _predict_patches(
        self,
        patches: list[np.ndarray],
        occupied_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract LBP + HOG features and return (predicted_labels, confidence_scores)."""
        if not patches:
            return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

        features = extract_features_batch(patches, self.config, show_progress=False)
        thr = float(occupied_threshold)

        if hasattr(self.model, "predict_proba"):
            try:
                probs = self.model.predict_proba(features)
                p_occ = probs[:, 1]
                preds = (p_occ >= thr).astype(np.int64)
                confidences = np.where(preds == 1, p_occ, 1.0 - p_occ).astype(np.float32)
                return preds, confidences
            except Exception:
                pass

        if hasattr(self.model, "decision_function"):
            try:
                margins = self.model.decision_function(features)
                p_occ = np.array([_sigmoid(float(m)) for m in margins], dtype=np.float32)
                preds = (p_occ >= thr).astype(np.int64)
                confidences = np.where(preds == 1, p_occ, 1.0 - p_occ).astype(np.float32)
                return preds, confidences
            except Exception:
                pass

        preds = self.model.predict(features).astype(np.int64)
        confidences = np.ones(len(preds), dtype=np.float32)
        return preds, confidences

    def annotate_image(
        self,
        image: np.ndarray,
        spaces: list[ParkingSpace],
        preds: np.ndarray,
        confidences: np.ndarray,
        draw_overlay_banner: bool = False,
    ) -> np.ndarray:
        """Draw green (FREE) and red (OCCUPIED) rectangles/polygons on the image."""
        inf_cfg = self.config.get("inference", {})
        free_bgr = tuple(int(c) for c in inf_cfg.get("free_color_bgr", [80, 200, 60]))
        occ_bgr = tuple(int(c) for c in inf_cfg.get("occupied_color_bgr", [60, 60, 235]))
        thickness = int(inf_cfg.get("box_thickness", 2))
        draw_labels = bool(inf_cfg.get("draw_labels", True))
        draw_ids = bool(inf_cfg.get("draw_space_ids", True))

        annotated = image.copy()
        overlay = image.copy()

        for space, pred, conf in zip(spaces, preds, confidences):
            is_occupied = int(pred) == 1
            color = occ_bgr if is_occupied else free_bgr

            if space.polygon and len(space.polygon) >= 3:
                pts = np.array(space.polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
                tx, ty = space.polygon[0]
            else:
                x, y, w, h = space.bbox
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness, lineType=cv2.LINE_AA)
                tx, ty = x + 3, max(14, y + 14)

            if draw_labels or draw_ids:
                if len(spaces) > 30:
                    # Keep dense 100-space lots uncluttered by showing compact space IDs inside boxes
                    label_txt = f"#{space.space_id}" if draw_ids else ("O" if is_occupied else "F")
                    font_scale = 0.30
                else:
                    status_txt = "OCC" if is_occupied else "FREE"
                    label_txt = f"#{space.space_id}" if (draw_ids and not draw_labels) else (
                        f"#{space.space_id} {status_txt}" if draw_ids else status_txt
                    )
                    font_scale = 0.45
                cv2.putText(
                    annotated,
                    label_txt,
                    (int(tx), int(ty)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Subtle translucent fill inside parking bays for crisp visual polish
        cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0.0, annotated)

        if draw_overlay_banner:
            total = len(preds)
            occupied = int((preds == 1).sum())
            free = total - occupied
            pct = (occupied / total * 100.0) if total > 0 else 0.0
            banner = f"Total: {total} | Free: {free} | Occupied: {occupied} | Occupancy: {pct:.1f}%"
            cv2.rectangle(annotated, (10, 10), (min(annotated.shape[1] - 10, 620), 42), (15, 23, 42), -1)
            cv2.putText(
                annotated,
                banner,
                (18, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def predict_image(
        self,
        image: np.ndarray,
        spaces: list[ParkingSpace],
        draw_overlay_banner: bool = False,
        occupied_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Classify all parking spaces in an image and return annotated image + counts."""
        if not spaces:
            raise ValueError("No parking space ROIs provided for inference.")

        proc_image, proc_spaces, patches = preprocess_parking_lot_image(image, spaces, self.config)
        preds, confidences = self._predict_patches(patches, occupied_threshold=occupied_threshold)
        annotated = self.annotate_image(
            proc_image,
            proc_spaces,
            preds,
            confidences,
            draw_overlay_banner=draw_overlay_banner,
        )

        total_spaces = len(proc_spaces)
        occupied_spaces = int((preds == 1).sum())
        free_spaces = total_spaces - occupied_spaces
        occupancy_rate = (occupied_spaces / total_spaces * 100.0) if total_spaces > 0 else 0.0

        per_space = []
        for sp, pred, conf in zip(proc_spaces, preds, confidences):
            per_space.append(
                {
                    "space_id": sp.space_id,
                    "bbox": list(sp.bbox),
                    "status": "OCCUPIED" if int(pred) == 1 else "FREE",
                    "label": int(pred),
                    "confidence": float(conf),
                }
            )

        return {
            "original_image": proc_image,
            "annotated_image": annotated,
            "total_spaces": total_spaces,
            "free_spaces": free_spaces,
            "occupied_spaces": occupied_spaces,
            "occupancy_rate": round(occupancy_rate, 2),
            "per_space": per_space,
        }

    def predict_image_file(
        self,
        image_path: str | Path,
        roi_source: str | Path,
        output_path: str | Path | None = None,
        draw_overlay_banner: bool = True,
        occupied_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Load image and ROI file from disk, run inference, and optionally save annotated image."""
        image = load_image(image_path)
        spaces = load_parking_spaces(roi_source, image_shape=image.shape[:2])
        result = self.predict_image(
            image,
            spaces,
            draw_overlay_banner=draw_overlay_banner,
            occupied_threshold=occupied_threshold,
        )

        if output_path is not None:
            out = Path(output_path)
            ensure_dir(out.parent)
            cv2.imwrite(str(out), result["annotated_image"])
            result["output_path"] = str(out)
        return result

    def predict_video(
        self,
        video_path: str | Path,
        roi_source: str | Path | list[ParkingSpace],
        output_path: str | Path,
        frame_skip: int | None = None,
        max_frames: int | None = None,
        draw_overlay_banner: bool = True,
        progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Process a parking lot video frame-by-frame and write an annotated video file."""
        v_path = Path(video_path)
        if not v_path.exists():
            raise FileNotFoundError(f"Video file not found: {v_path}")

        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {v_path}")

        vid_cfg = self.config.get("inference", {}).get("video", {})
        skip = max(1, int(frame_skip if frame_skip is not None else vid_cfg.get("frame_skip", 1)))
        reuse_prev = bool(vid_cfg.get("reuse_previous_when_skipped", True))

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        target_size = self.config.get("preprocessing", {}).get("target_image_size")
        out_w, out_h = (int(target_size[0]), int(target_size[1])) if target_size else (width, height)

        if isinstance(roi_source, list):
            spaces = roi_source
        else:
            spaces = load_parking_spaces(roi_source, image_shape=(height, width))

        out_path = Path(output_path)
        ensure_dir(out_path.parent)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(src_fps), (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")

        frame_idx = 0
        classified_frames = 0
        last_preds: np.ndarray | None = None
        last_confs: np.ndarray | None = None
        last_spaces: list[ParkingSpace] | None = None
        frame_stats: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames is not None and frame_idx >= int(max_frames):
                    break

                should_run = (frame_idx % skip == 0) or last_preds is None or not reuse_prev
                if should_run:
                    res = self.predict_image(frame, spaces, draw_overlay_banner=draw_overlay_banner)
                    annotated = res["annotated_image"]
                    last_preds = np.array([s["label"] for s in res["per_space"]], dtype=np.int64)
                    last_confs = np.array([s["confidence"] for s in res["per_space"]], dtype=np.float32)
                    last_spaces = spaces
                    classified_frames += 1
                    stat = {
                        "frame": frame_idx,
                        "total_spaces": res["total_spaces"],
                        "free_spaces": res["free_spaces"],
                        "occupied_spaces": res["occupied_spaces"],
                        "occupancy_rate": res["occupancy_rate"],
                    }
                else:
                    assert last_preds is not None and last_confs is not None and last_spaces is not None
                    proc_img, proc_spaces, _ = preprocess_parking_lot_image(frame, last_spaces, self.config)
                    annotated = self.annotate_image(
                        proc_img,
                        proc_spaces,
                        last_preds,
                        last_confs,
                        draw_overlay_banner=draw_overlay_banner,
                    )
                    total_s = len(last_preds)
                    occ_s = int((last_preds == 1).sum())
                    stat = {
                        "frame": frame_idx,
                        "total_spaces": total_s,
                        "free_spaces": total_s - occ_s,
                        "occupied_spaces": occ_s,
                        "occupancy_rate": round((occ_s / total_s * 100.0) if total_s else 0.0, 2),
                    }

                writer.write(annotated)
                frame_stats.append(stat)

                if progress_callback is not None:
                    progress_callback(frame_idx + 1, total_video_frames, stat)

                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        elapsed = time.perf_counter() - t0
        rates = [s["occupancy_rate"] for s in frame_stats]
        return {
            "output_path": str(out_path),
            "frames_written": frame_idx,
            "frames_classified": classified_frames,
            "fps": float(src_fps),
            "processing_time_sec": round(elapsed, 3),
            "effective_fps": round(frame_idx / elapsed, 2) if elapsed > 0 else 0.0,
            "avg_occupancy_rate": round(float(np.mean(rates)), 2) if rates else 0.0,
            "last_frame_stats": frame_stats[-1] if frame_stats else {},
            "frame_stats": frame_stats,
        }
