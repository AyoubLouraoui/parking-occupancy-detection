# PKLot Dataset Instructions & Expected Structure

This project uses the **PKLot Dataset** (Federal University of Paraná — VRI Lab) for parking space occupancy detection.

## 1. How to Download PKLot

### Option A — Kaggle CLI
1. Install Kaggle CLI: `pip install kaggle`
2. Place your `kaggle.json` API token in `~/.kaggle/kaggle.json` (`%USERPROFILE%\.kaggle\kaggle.json` on Windows).
3. Download and extract into `data/raw/PKLot`:
   ```bash
   kaggle datasets download -d platypus/pklot-dataset -p data/raw --unzip
   ```
   *(Alternative Kaggle mirrors include `ammarnassanalhajali/pklot-dataset` or `blanderbuss/parking-lot-dataset`.)*

### Option B — Official UFPR Archive
Download directly from the UFPR VRI Laboratory:
- URL: http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz (~4.6 GB)
- Extract into `data/raw/PKLot/`.

### Option C — Segmented Patches (PKLotSegmented)
If using a pre-cropped patch dataset (`Empty` / `Occupied` folders), place it under `data/raw/PKLotSegmented/`.

---

## 2. Expected Folder Structures

`src/dataset_loader.py` automatically detects and adapts to any of the following layouts under `data/raw/`:

### Format 1: Standard PKLot (Full Lot Images + XML Annotations) — *Recommended*
```text
data/raw/PKLot/
├── PUCPR/
│   ├── Cloudy/
│   │   └── 2012-09-12/
│   │       ├── 2012-09-12_06_05_16.jpg
│   │       └── 2012-09-12_06_05_16.xml
│   ├── Rainy/
│   └── Sunny/
├── UFPR04/
│   ├── Cloudy/
│   ├── Rainy/
│   └── Sunny/
└── UFPR05/
    ├── Cloudy/
    ├── Rainy/
    └── Sunny/
```
Each `.xml` file contains `<space id="..." occupied="0|1">` tags with `<rotatedRect>` (`center`, `size`, `angle`) and `<contour>` (`<point x="..." y="..."/>`) coordinates.

### Format 2: Pre-Segmented Patches (`Empty` / `Occupied` or `0` / `1`)
```text
data/raw/PKLotSegmented/
├── Empty/      (or Free/ or 0/)
└── Occupied/   (or 1/)
```
Also supports nested `train/test/valid` splits with `Empty`/`Occupied` subfolders.
