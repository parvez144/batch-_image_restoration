# Employee Photo Restoration

Batch restoration pipeline for scanned employee passport photos. Automatically trims scanner margins, deskews tilted scans, removes staple holes and scan defects, corrects haze/exposure/color casts, upscales low-resolution photos, and flags edge cases for manual review.

## Features

- **Smart Crop & Deskew** (`restoration/crop.py`): Trims white scanner borders and dark frame lines without cutting white shirts or white backgrounds; detects true rectangular photo skew (`0.5°–5.0°`) and flags extreme skews.
- **Staple & Defect Removal** (`restoration/defects.py`):
  - **Pass A**: Cleans staple holes, tears, and dust across uniform studio backgrounds (blue, cyan, green, red, white/gray) using local 2D plane + grain reconstruction.
  - **Pass B**: Removes staple punctures on hair, hairlines, and colored hijabs while protecting eyes, faces, and decorative patterns.
- **Tone & Color Restoration** (`restoration/tone.py`): Dehazes washed-out scans, applies fairness-aware exposure correction, reduces magenta/yellow/green casts, upscales photos under `400px` width (`INTER_LANCZOS4`), denoises, and applies adaptive sharpening.
- **Safe Review & Reporting** (`restoration/pipeline.py`): Outputs high-quality JPEGs to `output/`, writes `output/restoration_report.csv`, and copies flagged photos into timestamped `review/<YYYYMMDD_HHMMSS>/` folders without overwriting existing files.

## Project Structure

```text
image_restoration/
├── main.py                 # CLI entrypoint and batch runner
├── requirements.txt
├── restoration/
│   ├── config.py           # Thresholds and default paths
│   ├── crop.py             # Border trimming and skew detection
│   ├── defects.py          # Background & crown staple removal
│   ├── tone.py             # Dehaze, exposure, color, upscale, sharpen
│   └── pipeline.py         # Single-image orchestration and flagging
├── Photos/                 # Default input folder
├── output/                 # Restored photos + restoration_report.csv
└── review/                 # Timestamped folders for flagged photos
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run with default folders (`Photos/` -> `output/` & `review/`):

```bash
python main.py
```

Custom options:

```bash
python main.py --input Photos --output output --review review --workers 8 --min-width 400 --quality 95 --executor process
```
