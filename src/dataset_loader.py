"""PKLot dataset inspection and adaptive feature loading (XML + Segmented formats)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.feature_extraction import extract_features_batch
from src.parking_space_detection import extract_space_crop, parse_pklot_xml
from src.preprocessing import load_image, preprocess_patch, resize_image_and_spaces
from src.utils import resolve_path, setup_logger

logger = setup_logger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
FREE_FOLDER_NAMES = {"empty", "free", "vacant", "0", "libre"}
OCCUPIED_FOLDER_NAMES = {"occupied", "busy", "1", "occupe", "occupée", "occupee"}
WEATHER_NAMES = {"sunny", "cloudy", "rainy", "overcast"}
DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the PKLot dataset cannot be found or has no valid samples."""


@dataclass
class DatasetInspection:
    """Summary of the discovered dataset structure under data/raw."""

    root_dir: Path
    detected_format: str
    num_images: int
    num_xml_files: int
    num_patch_files: int
    parking_lots: list[str]
    weather_conditions: list[str]
    dates: list[str]
    split_dirs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_dir": str(self.root_dir),
            "detected_format": self.detected_format,
            "num_images": self.num_images,
            "num_xml_files": self.num_xml_files,
            "num_patch_files": self.num_patch_files,
            "parking_lots": self.parking_lots,
            "weather_conditions": self.weather_conditions,
            "dates": self.dates,
            "split_dirs": self.split_dirs,
        }


def _extract_path_metadata(file_path: Path, root_dir: Path) -> dict[str, str]:
    """Infer parking_lot, weather, date, split, and sequence group from file path."""
    try:
        rel_parts = file_path.relative_to(root_dir).parts
    except ValueError:
        rel_parts = file_path.parts

    parking_lot = "unknown"
    weather = "unknown"
    date_str = "unknown"
    split_name = "unspecified"

    for part in rel_parts[:-1]:
        lower = part.lower()
        if lower in {"train", "training"}:
            split_name = "train"
        elif lower in {"val", "valid", "validation"}:
            split_name = "valid"
        elif lower in {"test", "testing"}:
            split_name = "test"
        elif lower in WEATHER_NAMES:
            weather = part.capitalize()
        elif DATE_PATTERN.fullmatch(part):
            date_str = part
        elif lower not in FREE_FOLDER_NAMES and lower not in OCCUPIED_FOLDER_NAMES and lower != "pklot":
            if parking_lot == "unknown" and not lower.startswith("pklot"):
                parking_lot = part

    if date_str == "unknown":
        match = DATE_PATTERN.search(file_path.stem)
        if match:
            date_str = match.group(1)

    sequence_group = f"{parking_lot}/{weather}/{date_str}"
    if sequence_group == "unknown/unknown/unknown":
        sequence_group = str(file_path.parent.relative_to(root_dir)) if file_path.is_relative_to(root_dir) else file_path.parent.name

    return {
        "parking_lot": parking_lot,
        "weather": weather,
        "date": date_str,
        "split": split_name,
        "sequence_group": sequence_group,
    }


def _find_xml_image_pairs(root_dir: Path) -> list[tuple[Path, Path]]:
    """Discover all (image_path, xml_path) pairs under root_dir."""
    pairs: list[tuple[Path, Path]] = []
    for xml_path in sorted(root_dir.rglob("*.xml")):
        for ext in IMAGE_EXTENSIONS:
            candidate = xml_path.with_suffix(ext)
            if candidate.exists():
                pairs.append((candidate, xml_path))
                break
            candidate_upper = xml_path.with_suffix(ext.upper())
            if candidate_upper.exists():
                pairs.append((candidate_upper, xml_path))
                break
    return pairs


def _find_segmented_patches(root_dir: Path) -> list[tuple[Path, int]]:
    """Discover pre-cropped patch images in Empty/Free vs Occupied directories."""
    samples: list[tuple[Path, int]] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parent_lower = path.parent.name.lower()
        if parent_lower in FREE_FOLDER_NAMES:
            samples.append((path, 0))
        elif parent_lower in OCCUPIED_FOLDER_NAMES:
            samples.append((path, 1))
    return samples


def inspect_dataset(data_dir: str | Path | None = None) -> DatasetInspection:
    """Inspect data/raw (or given directory) to determine actual PKLot layout."""
    root = resolve_path(data_dir or "data/raw")
    if not root.exists():
        raise DatasetNotFoundError(
            f"Dataset directory does not exist: {root}\n"
            "Please download the PKLot dataset and extract it into data/raw/PKLot "
            "(see data/README.md for exact instructions)."
        )

    xml_pairs = _find_xml_image_pairs(root)
    segmented_patches = _find_segmented_patches(root) if not xml_pairs else []

    lots: set[str] = set()
    weathers: set[str] = set()
    dates: set[str] = set()
    splits: set[str] = set()

    if xml_pairs:
        detected_format = "pklot_xml"
        for img_path, _ in xml_pairs:
            meta = _extract_path_metadata(img_path, root)
            if meta["parking_lot"] != "unknown":
                lots.add(meta["parking_lot"])
            if meta["weather"] != "unknown":
                weathers.add(meta["weather"])
            if meta["date"] != "unknown":
                dates.add(meta["date"])
            if meta["split"] != "unspecified":
                splits.add(meta["split"])
    elif segmented_patches:
        detected_format = "segmented_folders"
        for patch_path, _ in segmented_patches:
            meta = _extract_path_metadata(patch_path, root)
            if meta["parking_lot"] != "unknown":
                lots.add(meta["parking_lot"])
            if meta["weather"] != "unknown":
                weathers.add(meta["weather"])
            if meta["date"] != "unknown":
                dates.add(meta["date"])
            if meta["split"] != "unspecified":
                splits.add(meta["split"])
    else:
        detected_format = "none"

    return DatasetInspection(
        root_dir=root,
        detected_format=detected_format,
        num_images=len(xml_pairs),
        num_xml_files=len(xml_pairs),
        num_patch_files=len(segmented_patches),
        parking_lots=sorted(lots),
        weather_conditions=sorted(weathers),
        dates=sorted(dates),
        split_dirs=sorted(splits),
    )


def _select_group_key(meta: dict[str, str], group_by: str) -> str:
    if group_by == "lot":
        return meta["parking_lot"]
    if group_by == "date":
        return meta["date"]
    return meta["sequence_group"]


def load_dataset_features(
    config: dict[str, Any],
    data_dir: str | Path | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load PKLot dataset, preprocess crops, and extract LBP + HOG feature vectors.

    Returns:
        X: Feature matrix of shape (N, D)
        y: Binary labels array of shape (N,) where 0=FREE, 1=OCCUPIED
        groups: Sequence/date group IDs of shape (N,) to prevent train/test data leakage
        metadata_df: DataFrame with per-sample source metadata (lot, weather, date, split, etc.)
    """
    ds_cfg = config.get("dataset", {})
    pp_cfg = config.get("preprocessing", {})
    root = resolve_path(data_dir or config.get("paths", {}).get("raw_data_dir", "data/raw"))

    inspection = inspect_dataset(root)
    requested_fmt = ds_cfg.get("format", "auto")
    fmt = inspection.detected_format if requested_fmt == "auto" else requested_fmt

    if fmt == "none" or (inspection.num_images == 0 and inspection.num_patch_files == 0):
        raise DatasetNotFoundError(
            f"No PKLot XML image pairs or segmented Empty/Occupied patch folders found in: {root}\n"
            "Download PKLot from Kaggle (`platypus/pklot-dataset`) or UFPR "
            "(http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz) and extract it under data/raw/PKLot.\n"
            "See data/README.md for the exact supported folder layouts."
        )

    lot_filter = {s.lower() for s in ds_cfg["parking_lots"]} if ds_cfg.get("parking_lots") else None
    weather_filter = {s.lower() for s in ds_cfg["weather_conditions"]} if ds_cfg.get("weather_conditions") else None
    max_images = ds_cfg.get("max_images")
    max_per_class = ds_cfg.get("max_samples_per_class")
    group_by = ds_cfg.get("group_by", "sequence")

    feature_chunks: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    records: list[dict[str, Any]] = []
    class_counts: Counter[int] = Counter()

    if fmt == "pklot_xml":
        pairs = _find_xml_image_pairs(root)
        filtered_pairs: list[tuple[Path, Path, dict[str, str]]] = []
        for img_path, xml_path in pairs:
            meta = _extract_path_metadata(img_path, root)
            if lot_filter and meta["parking_lot"].lower() not in lot_filter:
                continue
            if weather_filter and meta["weather"].lower() not in weather_filter:
                continue
            filtered_pairs.append((img_path, xml_path, meta))

        if max_images is not None:
            filtered_pairs = filtered_pairs[: int(max_images)]

        if not filtered_pairs:
            raise DatasetNotFoundError(
                f"No PKLot image/XML pairs matched filters (lots={lot_filter}, weather={weather_filter}) in {root}"
            )

        logger.info("Loading %d PKLot XML-annotated images from %s", len(filtered_pairs), root)
        iterator = tqdm(filtered_pairs, desc="Processing PKLot images", unit="img") if show_progress else filtered_pairs
        target_size = pp_cfg.get("target_image_size")
        crop_mode = pp_cfg.get("crop_mode", "rotated")

        for img_path, xml_path, meta in iterator:
            spaces = parse_pklot_xml(xml_path)
            labeled_spaces = [sp for sp in spaces if sp.occupied in (0, 1)]
            if not labeled_spaces:
                continue

            image = load_image(img_path)
            image, labeled_spaces = resize_image_and_spaces(image, labeled_spaces, target_size)

            patches: list[np.ndarray] = []
            selected_spaces = []
            for sp in labeled_spaces:
                lbl = int(sp.occupied)  # type: ignore[arg-type]
                if max_per_class is not None and class_counts[lbl] >= int(max_per_class):
                    continue
                try:
                    raw_crop = extract_space_crop(image, sp, crop_mode=crop_mode)
                    proc_patch = preprocess_patch(raw_crop, config)
                except ValueError:
                    continue
                patches.append(proc_patch)
                selected_spaces.append(sp)
                class_counts[lbl] += 1

            if patches:
                feats = extract_features_batch(patches, config, show_progress=False)
                feature_chunks.append(feats)
                grp = _select_group_key(meta, group_by)
                for sp in selected_spaces:
                    lbl = int(sp.occupied)  # type: ignore[arg-type]
                    labels.append(lbl)
                    groups.append(grp)
                    records.append(
                        {
                            "image_path": str(img_path),
                            "space_id": str(sp.space_id),
                            "label": lbl,
                            "label_name": "OCCUPIED" if lbl == 1 else "FREE",
                            **meta,
                        }
                    )

            if max_per_class is not None and class_counts[0] >= int(max_per_class) and class_counts[1] >= int(max_per_class):
                break

    elif fmt == "segmented_folders":
        patch_items = _find_segmented_patches(root)
        filtered_items: list[tuple[Path, int, dict[str, str]]] = []
        for p_path, lbl in patch_items:
            meta = _extract_path_metadata(p_path, root)
            if lot_filter and meta["parking_lot"].lower() not in lot_filter:
                continue
            if weather_filter and meta["weather"].lower() not in weather_filter:
                continue
            filtered_items.append((p_path, lbl, meta))

        if max_images is not None:
            filtered_items = filtered_items[: int(max_images)]

        if not filtered_items:
            raise DatasetNotFoundError(f"No segmented patch images matched filters in {root}")

        logger.info("Loading %d segmented parking-space patches from %s", len(filtered_items), root)
        iterator = tqdm(filtered_items, desc="Processing PKLot patches", unit="patch") if show_progress else filtered_items

        batch_patches: list[np.ndarray] = []
        batch_meta: list[tuple[Path, int, dict[str, str]]] = []
        for p_path, lbl, meta in iterator:
            if max_per_class is not None and class_counts[lbl] >= int(max_per_class):
                continue
            try:
                img = load_image(p_path)
                proc_patch = preprocess_patch(img, config)
            except ValueError:
                continue
            batch_patches.append(proc_patch)
            batch_meta.append((p_path, lbl, meta))
            class_counts[lbl] += 1

            if len(batch_patches) >= 512:
                feature_chunks.append(extract_features_batch(batch_patches, config, show_progress=False))
                for m_path, m_lbl, m_dict in batch_meta:
                    labels.append(m_lbl)
                    groups.append(_select_group_key(m_dict, group_by))
                    records.append(
                        {
                            "image_path": str(m_path),
                            "space_id": m_path.stem,
                            "label": m_lbl,
                            "label_name": "OCCUPIED" if m_lbl == 1 else "FREE",
                            **m_dict,
                        }
                    )
                batch_patches.clear()
                batch_meta.clear()

            if max_per_class is not None and class_counts[0] >= int(max_per_class) and class_counts[1] >= int(max_per_class):
                break

        if batch_patches:
            feature_chunks.append(extract_features_batch(batch_patches, config, show_progress=False))
            for m_path, m_lbl, m_dict in batch_meta:
                labels.append(m_lbl)
                groups.append(_select_group_key(m_dict, group_by))
                records.append(
                    {
                        "image_path": str(m_path),
                        "space_id": m_path.stem,
                        "label": m_lbl,
                        "label_name": "OCCUPIED" if m_lbl == 1 else "FREE",
                        **m_dict,
                    }
                )
    else:
        raise ValueError(f"Unsupported dataset format: {fmt}")

    if not feature_chunks:
        raise DatasetNotFoundError(f"Dataset at {root} yielded 0 valid labeled parking-space crops.")

    X = np.vstack(feature_chunks).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    groups_arr = np.asarray(groups, dtype=object)
    metadata_df = pd.DataFrame(records)

    logger.info(
        "Loaded %d samples (FREE=%d, OCCUPIED=%d), feature_dim=%d, unique_groups=%d",
        len(y),
        int((y == 0).sum()),
        int((y == 1).sum()),
        X.shape[1],
        len(np.unique(groups_arr)),
    )
    return X, y, groups_arr, metadata_df
