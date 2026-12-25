"""Phase 3: Leakage-free train/test splitting and Linear SVM training on LBP + HOG features."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.dataset_loader import load_dataset_features
from src.evaluate import evaluate_model
from src.feature_extraction import get_feature_dimensions
from src.utils import ensure_dir, load_config, resolve_path, save_json, setup_logger

logger = setup_logger(__name__)


def split_dataset_leakage_free(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    metadata_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, str]:
    """Split samples into train and test sets while preventing temporal/sequence leakage.

    Priority order:
    1. If dataset folders explicitly define 'train' and 'test' splits, honor them.
    2. Otherwise use GroupShuffleSplit on parking sequence groups (lot/weather/date)
       so frames from the same recording day never appear in both train and test.
    3. If only 1 sequence group is present (e.g., tiny single-day subset), fall back
       to stratified split with an explicit warning.
    """
    if "split" in metadata_df.columns:
        splits = metadata_df["split"].astype(str).str.lower()
        has_train = (splits == "train").any()
        has_test = (splits == "test").any()
        if has_train and has_test:
            train_mask = splits.isin(["train", "valid"]).to_numpy()
            test_mask = (splits == "test").to_numpy()
            return (
                X[train_mask],
                X[test_mask],
                y[train_mask],
                y[test_mask],
                metadata_df.loc[train_mask].reset_index(drop=True),
                metadata_df.loc[test_mask].reset_index(drop=True),
                "explicit_folder_split",
            )

    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        # Try multiple seeds if needed to guarantee both classes appear in train & test
        for offset in range(10):
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=test_size,
                random_state=random_state + offset,
            )
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            if len(np.unique(y[train_idx])) == 2 and len(np.unique(y[test_idx])) == 2:
                return (
                    X[train_idx],
                    X[test_idx],
                    y[train_idx],
                    y[test_idx],
                    metadata_df.iloc[train_idx].reset_index(drop=True),
                    metadata_df.iloc[test_idx].reset_index(drop=True),
                    "group_shuffle_split",
                )

    logger.warning(
        "Only %d unique sequence group(s) available (or single-class group split). "
        "Falling back to stratified random split.",
        len(unique_groups),
    )
    stratify_arg = y if len(np.unique(y)) == 2 and np.bincount(y).min() >= 2 else None
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx],
        metadata_df.iloc[train_idx].reset_index(drop=True),
        metadata_df.iloc[test_idx].reset_index(drop=True),
        "stratified_fallback",
    )


def build_svm_pipeline(config: dict[str, Any], n_train_samples: int, min_class_count: int) -> Pipeline:
    """Create the Scikit-Learn StandardScaler + LinearSVC pipeline."""
    model_cfg = config.get("model", {})
    feat_cfg = config.get("features", {})
    random_state = int(config.get("project", {}).get("random_state", 42))

    base_svm = LinearSVC(
        C=float(model_cfg.get("C", 1.0)),
        class_weight=model_cfg.get("class_weight", "balanced"),
        max_iter=int(model_cfg.get("max_iter", 5000)),
        tol=float(model_cfg.get("tol", 1e-4)),
        random_state=random_state,
    )

    calibrate = bool(model_cfg.get("calibrate_probabilities", True))
    cv_folds = int(model_cfg.get("calibration_cv", 3))
    if calibrate and min_class_count >= cv_folds and n_train_samples >= cv_folds * 2:
        clf: Any = CalibratedClassifierCV(estimator=base_svm, cv=cv_folds, method="sigmoid")
    else:
        clf = base_svm

    steps: list[tuple[str, Any]] = []
    if feat_cfg.get("scale_features", True):
        steps.append(("scaler", StandardScaler()))
    steps.append(("svm", clf))
    return Pipeline(steps)


def train_and_evaluate(
    config: dict[str, Any] | None = None,
    config_path: str | Path = "config.yaml",
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full Phase 1-3 pipeline: load PKLot, extract LBP+HOG, train Linear SVM, evaluate."""
    cfg = config if config is not None else load_config(config_path)
    ds_cfg = cfg.get("dataset", {})
    paths_cfg = cfg.get("paths", {})
    random_state = int(cfg.get("project", {}).get("random_state", 42))

    start_time = time.perf_counter()
    X, y, groups, metadata_df = load_dataset_features(cfg, data_dir=data_dir)

    X_train, X_test, y_train, y_test, train_meta, test_meta, split_strategy = split_dataset_leakage_free(
        X=X,
        y=y,
        groups=groups,
        metadata_df=metadata_df,
        test_size=float(ds_cfg.get("test_size", 0.2)),
        random_state=random_state,
    )

    train_counts = np.bincount(y_train, minlength=2)
    logger.info(
        "Split strategy=%s | Train=%d (FREE=%d, OCCUPIED=%d) | Test=%d (FREE=%d, OCCUPIED=%d)",
        split_strategy,
        len(y_train),
        int(train_counts[0]),
        int(train_counts[1]),
        len(y_test),
        int((y_test == 0).sum()),
        int((y_test == 1).sum()),
    )

    pipeline = build_svm_pipeline(cfg, n_train_samples=len(y_train), min_class_count=int(train_counts.min()))
    logger.info("Training Linear SVM classifier on %d features...", X_train.shape[1])
    fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_duration = time.perf_counter() - fit_start

    models_dir = ensure_dir(resolve_path(paths_cfg.get("models_dir", "models")))
    model_path = models_dir / paths_cfg.get("model_filename", "parking_svm_model.joblib")
    metadata_path = models_dir / paths_cfg.get("metadata_filename", "model_metadata.json")

    joblib.dump(pipeline, model_path)
    logger.info("Saved trained Linear SVM pipeline to %s", model_path)

    eval_results = evaluate_model(pipeline, X_test, y_test, cfg, test_metadata=test_meta)
    total_duration = time.perf_counter() - start_time

    feat_dims = get_feature_dimensions(cfg)
    model_metadata = {
        "project": cfg.get("project", {}),
        "classifier": "LinearSVC (LBP + HOG)",
        "split_strategy": split_strategy,
        "feature_dimensions": feat_dims,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "train_class_distribution": {"FREE": int(train_counts[0]), "OCCUPIED": int(train_counts[1])},
        "test_class_distribution": eval_results["class_distribution"],
        "unique_sequence_groups": int(len(np.unique(groups))),
        "fit_duration_sec": round(fit_duration, 3),
        "total_duration_sec": round(total_duration, 3),
        "model_path": str(model_path),
        "config": {
            "preprocessing": cfg.get("preprocessing", {}),
            "features": cfg.get("features", {}),
            "model": cfg.get("model", {}),
        },
        "evaluation": {
            "accuracy": eval_results["accuracy"],
            "precision": eval_results["precision"],
            "recall": eval_results["recall"],
            "f1_score": eval_results["f1_score"],
            "roc_auc": eval_results["roc_auc"],
        },
    }
    save_json(model_metadata, metadata_path)

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "model_metadata": model_metadata,
        "evaluation": eval_results,
    }
