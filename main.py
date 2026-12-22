from __future__ import annotations

import argparse
import csv
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from restoration.config import RestorationConfig
from restoration.pipeline import process_single

REPORT_FIELDS = [
    "filename",
    "status",
    "flags",
    "orig_wh",
    "out_wh",
    "orig_lap",
    "out_lap",
    "staples_fixed",
    "actions",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch employee passport photo cropping, staple removal, and restoration."
    )
    parser.add_argument("--input", type=Path, default=Path("photos"), help="Input directory")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument("--review", type=Path, default=Path("review"), help="Base review directory")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    parser.add_argument("--min-width", type=int, default=400, help="Minimum output width (upscales smaller photos)")
    parser.add_argument("--quality", type=int, default=95, help="Output JPEG quality (1-100)")
    parser.add_argument(
        "--executor",
        choices=("process", "thread"),
        default="process",
        help="Parallel backend: process (default, best for large batches) or thread",
    )
    return parser.parse_args()


def _make_unique_review_dir(base_review_dir: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base_review_dir / stamp
    suffix = 1
    while candidate.exists():
        candidate = base_review_dir / f"{stamp}_{suffix}"
        suffix += 1
    return candidate


def run_batch(cfg: RestorationConfig) -> Path:
    if not cfg.input_dir.exists() or not cfg.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {cfg.input_dir}")
    if cfg.input_dir.resolve() in (cfg.output_dir.resolve(), cfg.review_dir.resolve()):
        raise SystemExit("Input folder must differ from output/review")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.review_dir.mkdir(parents=True, exist_ok=True)

    # Per-run unique timestamped review folder: NEVER deletes existing files in review/
    run_review_dir = _make_unique_review_dir(cfg.review_dir)
    report_path = cfg.output_dir / "restoration_report.csv"

    exts = set(cfg.extensions)
    files = sorted(
        p for p in cfg.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )
    if not files:
        print(f"No images found in {cfg.input_dir.resolve()}")
        return report_path

    # For very small batches, thread pool avoids Windows process spawn overhead
    use_process = cfg.executor == "process" and len(files) >= 16
    pool_cls = ProcessPoolExecutor if use_process else ThreadPoolExecutor
    workers = max(1, min(cfg.max_workers, len(files)))

    t0 = time.perf_counter()
    rows: list[dict] = []

    with pool_cls(max_workers=workers) as pool:
        futures = {pool.submit(process_single, src, cfg, run_review_dir): src for src in files}
        for idx, fut in enumerate(as_completed(futures), start=1):
            src = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                run_review_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, run_review_dir / src.name)
                res = {
                    "filename": src.name,
                    "status": "REVIEW",
                    "flags": f"ERROR:{type(exc).__name__}",
                    "orig_wh": "",
                    "out_wh": "",
                    "orig_lap": "",
                    "out_lap": "",
                    "staples_fixed": 0,
                    "actions": "",
                }
            rows.append(res)
            if idx % 200 == 0 or idx == len(files):
                elapsed = time.perf_counter() - t0
                print(f"Progress: {idx}/{len(files)} ({elapsed:.1f}s)")

    rows.sort(key=lambda r: r["filename"])
    with open(report_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    flagged = sum(1 for r in rows if r["status"] == "REVIEW")
    cropped_n = sum(1 for r in rows if "crop" in r["actions"])
    staples_n = sum(1 for r in rows if r["staples_fixed"] > 0)
    dehaze_n = sum(1 for r in rows if "dehaze" in r["actions"])
    color_n = sum(
        1 for r in rows
        if any(k in r["actions"] for k in ("demagenta", "deyellow", "degreen", "warm"))
    )
    upscaled_n = sum(1 for r in rows if "upscale" in r["actions"])

    elapsed = time.perf_counter() - t0
    backend = "ProcessPool" if use_process else "ThreadPool"
    print("\n=== RESTORATION SUMMARY ===")
    print(f"Total processed : {total} in {elapsed:.1f}s ({backend}, workers={workers})")
    print(f"OK              : {total - flagged}")
    print(f"Flagged (review): {flagged}" + (f" -> {run_review_dir.resolve()}" if flagged else ""))
    print(f"Cropped         : {cropped_n}")
    print(f"Staples cleaned : {staples_n} photos")
    print(f"Dehazed         : {dehaze_n}")
    print(f"Color corrected : {color_n}")
    print(f"Upscaled (<{cfg.min_target_width}w): {upscaled_n}")
    print(f"Report saved    : {report_path.resolve()}")
    return report_path


def main() -> None:
    args = parse_args()
    cfg = RestorationConfig(
        input_dir=args.input,
        output_dir=args.output,
        review_dir=args.review,
        min_target_width=args.min_width,
        jpeg_quality=args.quality,
        max_workers=args.workers,
        executor=args.executor,
    )
    run_batch(cfg)


if __name__ == "__main__":
    main()
