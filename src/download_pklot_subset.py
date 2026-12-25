"""Download an authentic subset of the PKLot dataset from Voxel51/PKLot (Hugging Face).

Streams sample metadata from Voxel51/PKLot using HTTP Range requests (avoiding the
4.6 GB full tar.gz download) and saves images + standard PKLot XML annotations under
`data/raw/PKLot/<LOT>/<Weather>/<YYYY-MM-DD>/`.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from src.utils import ensure_dir, resolve_path, setup_logger

logger = setup_logger(__name__)

HF_BASE = "https://huggingface.co/datasets/Voxel51/PKLot/resolve/main"
SAMPLES_URL = f"{HF_BASE}/samples.json"


def stream_sample_records(max_bytes: int = 8_000_000) -> list[dict[str, Any]]:
    """Fetch and decode complete sample JSON records from the start of samples.json."""
    req = urllib.request.Request(SAMPLES_URL, headers={"Range": f"bytes=0-{max_bytes}"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw_text = resp.read().decode("utf-8", errors="ignore")

    marker = '"samples": ['
    idx = raw_text.find(marker)
    if idx == -1:
        raise RuntimeError("Unexpected samples.json header format from Voxel51/PKLot.")

    pos = raw_text.find("{", idx + len(marker))
    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    while pos != -1 and pos < len(raw_text):
        try:
            obj, end = decoder.raw_decode(raw_text, pos)
            records.append(obj)
            pos = raw_text.find("{", end)
        except json.JSONDecodeError:
            break
    return records


def select_diverse_samples(records: list[dict[str, Any]], num_images: int) -> list[dict[str, Any]]:
    """Select samples balanced across parking lots, weather conditions, and dates."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        lot = str(rec.get("source", "unknown")).upper()
        weather = str(rec.get("weather", {}).get("label", "unknown")).capitalize()
        date_str = str(rec.get("date", {}).get("$date", ""))[:10] or "unknown"
        polylines = rec.get("parking_spaces", {}).get("polylines", [])
        if polylines and rec.get("filepath"):
            buckets[(lot, weather, date_str)].append(rec)

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < num_images and keys:
        next_keys = []
        for k in keys:
            if buckets[k] and len(selected) < num_images:
                selected.append(buckets[k].pop(0))
            if buckets[k]:
                next_keys.append(k)
        keys = next_keys
        idx += 1
        if idx > 1000:
            break
    return selected


def write_pklot_xml(
    xml_path: Path,
    lot_id: str,
    polylines: list[dict[str, Any]],
    img_width: int,
    img_height: int,
) -> None:
    """Convert normalized FiftyOne polylines back into standard PKLot XML format."""
    root = ET.Element("parking", attrib={"id": lot_id})

    for idx, poly in enumerate(polylines):
        status = str(poly.get("occupancy_status", "")).lower()
        if status == "occupied":
            occ = "1"
        elif status in {"not occupied", "empty", "free"}:
            occ = "0"
        else:
            continue

        pts_list = poly.get("points", [])
        if not pts_list or not pts_list[0]:
            continue

        abs_pts = [
            (int(round(px * img_width)), int(round(py * img_height)))
            for px, py in pts_list[0]
        ]
        if len(abs_pts) < 3:
            continue

        space_el = ET.SubElement(
            root,
            "space",
            attrib={"id": str(poly.get("space_id", idx + 1)), "occupied": occ},
        )

        # Compute minimum-area rotated bounding rectangle
        contour_np = np.array(abs_pts, dtype=np.float32)
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(contour_np)
        rrect_el = ET.SubElement(space_el, "rotatedRect")
        ET.SubElement(rrect_el, "center", attrib={"x": str(int(round(cx))), "y": str(int(round(cy)))})
        ET.SubElement(rrect_el, "size", attrib={"w": str(max(1, int(round(rw)))), "h": str(max(1, int(round(rh))))})
        ET.SubElement(rrect_el, "angle", attrib={"d": f"{angle:.2f}"})

        contour_el = ET.SubElement(space_el, "contour")
        for x, y in abs_pts:
            ET.SubElement(contour_el, "point", attrib={"x": str(x), "y": str(y)})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def download_pklot_subset(
    output_dir: str | Path = "data/raw/PKLot",
    num_images: int = 90,
    metadata_bytes: int = 8_000_000,
) -> dict[str, Any]:
    """Download `num_images` real PKLot images and write paired PKLot XML files."""
    out_root = ensure_dir(resolve_path(output_dir))
    logger.info("Fetching PKLot sample index from Voxel51/PKLot (first %.1f MB)...", metadata_bytes / 1e6)
    records = stream_sample_records(max_bytes=metadata_bytes)
    selected = select_diverse_samples(records, num_images=num_images)
    logger.info("Selected %d diverse PKLot images across lots/weather/dates.", len(selected))

    downloaded = 0
    total_spaces = 0
    for rec in tqdm(selected, desc="Downloading PKLot subset", unit="img"):
        rel_fp = rec["filepath"]
        lot = str(rec.get("source", "PKLot")).upper()
        weather = str(rec.get("weather", {}).get("label", "Unknown")).capitalize()
        date_str = str(rec.get("date", {}).get("$date", ""))[:10] or "unknown"

        dest_dir = ensure_dir(out_root / lot / weather / date_str)
        img_name = Path(rel_fp).name
        img_path = dest_dir / img_name
        xml_path = dest_dir / f"{Path(img_name).stem}.xml"

        img_url = f"{HF_BASE}/{rel_fp}"
        try:
            if not img_path.exists():
                urllib.request.urlretrieve(img_url, img_path)
            img_data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            polylines = rec.get("parking_spaces", {}).get("polylines", [])
            write_pklot_xml(xml_path, lot, polylines, w, h)
            downloaded += 1
            total_spaces += len(polylines)
        except Exception as exc:
            logger.warning("Failed downloading %s: %s", img_url, exc)

    return {
        "output_dir": str(out_root),
        "images_downloaded": downloaded,
        "total_annotated_spaces": total_spaces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an authentic PKLot subset from Voxel51/PKLot.")
    parser.add_argument("--output-dir", default="data/raw/PKLot", help="Target directory under data/raw.")
    parser.add_argument("--num-images", type=int, default=90, help="Number of PKLot images to download.")
    parser.add_argument("--metadata-bytes", type=int, default=8_000_000, help="Bytes of samples.json to stream.")
    args = parser.parse_args()

    summary = download_pklot_subset(
        output_dir=args.output_dir,
        num_images=args.num_images,
        metadata_bytes=args.metadata_bytes,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
