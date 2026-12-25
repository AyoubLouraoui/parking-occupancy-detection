"""CLI entrypoint for Smart Parking Space Occupancy Detection (Sujet 20)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.dataset_loader import DatasetNotFoundError, inspect_dataset, load_dataset_features
from src.evaluate import evaluate_model
from src.predict import ParkingOccupancyPredictor
from src.train import split_dataset_leakage_free, train_and_evaluate
from src.utils import load_config, load_json, resolve_path, setup_logger

logger = setup_logger("main")


def cmd_inspect(args: argparse.Namespace) -> int:
    try:
        info = inspect_dataset(args.data_dir)
    except DatasetNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(info.to_dict(), indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.max_images is not None:
        cfg.setdefault("dataset", {})["max_images"] = args.max_images
    if args.max_samples_per_class is not None:
        cfg.setdefault("dataset", {})["max_samples_per_class"] = args.max_samples_per_class

    try:
        result = train_and_evaluate(config=cfg, data_dir=args.data_dir)
    except DatasetNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    ev = result["evaluation"]
    print("\n=== Training & Evaluation Summary ===")
    print(f"Model saved : {result['model_path']}")
    print(f"Accuracy    : {ev['accuracy']:.4f}")
    print(f"Precision   : {ev['precision']:.4f}")
    print(f"Recall      : {ev['recall']:.4f}")
    print(f"F1-Score    : {ev['f1_score']:.4f}")
    print(f"Confusion Matrix:\n{ev['confusion_matrix']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    paths_cfg = cfg.get("paths", {})
    eval_json = resolve_path(paths_cfg.get("evaluation_dir", "outputs/evaluation")) / "evaluation_metrics.json"

    if args.data_dir is None and eval_json.exists() and not args.recompute:
        metrics = load_json(eval_json)
        print(json.dumps(metrics, indent=2))
        return 0

    import joblib

    models_dir = resolve_path(paths_cfg.get("models_dir", "models"))
    model_path = models_dir / paths_cfg.get("model_filename", "parking_svm_model.joblib")
    if not model_path.exists():
        logger.error("Trained model not found at %s. Train first with `python main.py train`.", model_path)
        return 1

    model = joblib.load(model_path)
    try:
        X, y, groups, metadata_df = load_dataset_features(cfg, data_dir=args.data_dir)
    except DatasetNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    _, X_test, _, y_test, _, test_meta, _ = split_dataset_leakage_free(
        X,
        y,
        groups,
        metadata_df,
        test_size=float(cfg.get("dataset", {}).get("test_size", 0.2)),
        random_state=int(cfg.get("project", {}).get("random_state", 42)),
    )
    metrics = evaluate_model(model, X_test, y_test, cfg, test_metadata=test_meta)
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_predict_image(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    predictor = ParkingOccupancyPredictor(config=cfg)
    out_path = args.output
    if out_path is None:
        pred_dir = resolve_path(cfg.get("paths", {}).get("predictions_dir", "outputs/predictions"))
        out_path = str(pred_dir / f"{Path(args.image).stem}_annotated.jpg")

    res = predictor.predict_image_file(
        image_path=args.image,
        roi_source=args.roi,
        output_path=out_path,
        draw_overlay_banner=not args.no_banner,
    )
    print(f"Annotated image saved to: {res.get('output_path')}")
    print(
        f"Total: {res['total_spaces']} | Free: {res['free_spaces']} | "
        f"Occupied: {res['occupied_spaces']} | Occupancy: {res['occupancy_rate']}%"
    )
    return 0


def cmd_predict_video(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    predictor = ParkingOccupancyPredictor(config=cfg)
    out_path = args.output
    if out_path is None:
        pred_dir = resolve_path(cfg.get("paths", {}).get("predictions_dir", "outputs/predictions"))
        out_path = str(pred_dir / f"{Path(args.video).stem}_annotated.mp4")

    res = predictor.predict_video(
        video_path=args.video,
        roi_source=args.roi,
        output_path=out_path,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames,
    )
    print(f"Annotated video saved to: {res['output_path']}")
    print(
        f"Frames written: {res['frames_written']} | Classified: {res['frames_classified']} | "
        f"Avg occupancy: {res['avg_occupancy_rate']}% | Elapsed: {res['processing_time_sec']}s "
        f"({res['effective_fps']} fps)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smart Parking Space Occupancy Detection (Sujet 20: LBP + HOG + Linear SVM)"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect PKLot dataset folder structure under data/raw.")
    p_inspect.add_argument("--data-dir", default=None, help="Override raw dataset directory.")
    p_inspect.set_defaults(func=cmd_inspect)

    p_train = sub.add_parser("train", help="Extract LBP+HOG features and train Linear SVM model.")
    p_train.add_argument("--data-dir", default=None, help="Override raw dataset directory.")
    p_train.add_argument("--max-images", type=int, default=None, help="Limit number of dataset images/patches.")
    p_train.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Cap samples per class (FREE/OCCUPIED) for faster prototyping.",
    )
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate trained Linear SVM and generate metrics/plots.")
    p_eval.add_argument("--data-dir", default=None, help="Override raw dataset directory.")
    p_eval.add_argument("--recompute", action="store_true", help="Re-run evaluation on dataset test split.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_img = sub.add_parser("predict-image", help="Run parking occupancy detection on a single image.")
    p_img.add_argument("--image", required=True, help="Path to input parking lot image.")
    p_img.add_argument("--roi", required=True, help="Path to ROI coordinates (.xml or .json).")
    p_img.add_argument("--output", default=None, help="Path to save annotated output image.")
    p_img.add_argument("--no-banner", action="store_true", help="Disable top summary banner on output image.")
    p_img.set_defaults(func=cmd_predict_image)

    p_vid = sub.add_parser("predict-video", help="Run parking occupancy detection on a video.")
    p_vid.add_argument("--video", required=True, help="Path to input parking lot video.")
    p_vid.add_argument("--roi", required=True, help="Path to ROI coordinates (.xml or .json).")
    p_vid.add_argument("--output", default=None, help="Path to save annotated output video (.mp4).")
    p_vid.add_argument("--frame-skip", type=int, default=None, help="Classify every Nth frame.")
    p_vid.add_argument("--max-frames", type=int, default=None, help="Optional maximum frames to process.")
    p_vid.set_defaults(func=cmd_predict_video)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
