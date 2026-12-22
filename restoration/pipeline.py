from __future__ import annotations

import shutil
from pathlib import Path

import cv2

from .config import RestorationConfig
from .crop import smart_crop_and_deskew
from .defects import remove_staple_and_scan_defects
from .tone import compute_face_metrics, restore_tone_and_color, upscale_denoise_sharpen


def _copy_to_review(src: Path, run_review_dir: Path) -> None:
    run_review_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, run_review_dir / src.name)


def process_single(src: Path, cfg: RestorationConfig, run_review_dir: Path) -> dict:
    """Process one image end-to-end safely; never deletes anything from review/."""
    # Prevent OpenCV internal thread pool from contending with Process/ThreadPoolExecutor
    cv2.setNumThreads(1)

    img = cv2.imread(str(src))
    if img is None:
        _copy_to_review(src, run_review_dir)
        return {
            "filename": src.name,
            "status": "REVIEW",
            "flags": "READ_ERROR",
            "orig_wh": "",
            "out_wh": "",
            "orig_lap": "",
            "out_lap": "",
            "staples_fixed": 0,
            "actions": "",
        }

    h0, w0 = img.shape[:2]
    if min(h0, w0) < cfg.min_image_dim:
        _copy_to_review(src, run_review_dir)
        return {
            "filename": src.name,
            "status": "REVIEW",
            "flags": f"TOO_SMALL_IMAGE_{w0}x{h0}",
            "orig_wh": f"{w0}x{h0}",
            "out_wh": "",
            "orig_lap": "",
            "out_lap": "",
            "staples_fixed": 0,
            "actions": "",
        }

    # 1. Smart crop & accurate deskew
    cropped, crop_info = smart_crop_and_deskew(img, cfg)

    # 2. Remove staple holes & tears (studio backgrounds + hair/hijab crown)
    cleaned, staples_fixed, bg_info, edit_stats = remove_staple_and_scan_defects(cropped, cfg)
    face_box = edit_stats["face_box"]

    # 3. Measure pre-tone metrics using detected face_box
    before = compute_face_metrics(cropped, face_box)

    # 4. Adaptive dehaze / fairness-aware exposure / color-cast restoration
    toned, tone_actions = restore_tone_and_color(cleaned, before, bg_info, cfg, face_box)

    # 5. Upscale (if small), denoise, and adaptive sharpen
    final, sharp_actions = upscale_denoise_sharpen(toned, before["lap_128"], cfg)

    # 6. Post-restoration metrics (measured on the SAME scaled face_box for apples-to-apples comparison)
    s_x = final.shape[1] / float(max(1, cleaned.shape[1]))
    s_y = final.shape[0] / float(max(1, cleaned.shape[0]))
    scaled_face_box = (
        int(round(face_box[0] * s_x)),
        int(round(face_box[1] * s_y)),
        max(1, int(round(face_box[2] * s_x))),
        max(1, int(round(face_box[3] * s_y))),
    )
    after = compute_face_metrics(final, scaled_face_box)
    flags: list[str] = []
    if not edit_stats["face_detected"]:
        flags.append("NO_FACE_DETECTED")
    if before["lap_128"] < cfg.extreme_blur_lap:
        flags.append("EXTREME_BLUR")
    if crop_info["orig_wh"][0] < cfg.very_low_res_width:
        flags.append("VERY_LOW_RES")
    if crop_info["aspect"] > cfg.max_valid_aspect or crop_info["aspect"] < cfg.min_valid_aspect:
        flags.append(f"ODD_ASPECT_{crop_info['aspect']:.2f}")
    orig_w, orig_h = crop_info["orig_wh"]
    crop_w, crop_h = crop_info["crop_wh"]
    if (crop_w / float(max(1, orig_w))) < cfg.min_crop_keep_ratio or (
        crop_h / float(max(1, orig_h))
    ) < cfg.min_crop_keep_ratio:
        flags.append("TOO_MUCH_CROP")
    # Flag HIGH_SKEW using DETECTED skew (fires even when angle > max_auto_deskew_deg wasn't rotated!)
    if abs(crop_info["detected_skew"]) >= cfg.high_skew_flag_deg:
        flags.append(f"HIGH_SKEW_{crop_info['detected_skew']:+.1f}")
    # Flag HEAVY_EDIT when foreground/total inpainting is large so a human can double-check
    if (
        edit_stats["fg_edited_ratio"] > cfg.heavy_edit_fg_ratio
        or edit_stats["fg_fixed"] >= cfg.heavy_edit_fg_count
        or edit_stats["total_edited_ratio"] > cfg.heavy_edit_total_ratio
    ):
        flags.append(f"HEAVY_EDIT_{edit_stats['total_edited_ratio']*100:.1f}pct")

    out_path = cfg.output_dir / src.name
    ok = cv2.imwrite(str(out_path), final, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
    if not ok:
        flags.append("WRITE_ERROR")
        _copy_to_review(src, run_review_dir)
    elif flags:
        _copy_to_review(out_path, run_review_dir)

    all_actions: list[str] = []
    if crop_info["trimmed"]:
        all_actions.append("crop")
    if abs(crop_info["applied_deskew"]) >= cfg.min_auto_deskew_deg:
        all_actions.append(f"deskew({crop_info['applied_deskew']:+.1f})")
    if staples_fixed > 0:
        all_actions.append(f"staples({staples_fixed})")
    all_actions.extend(tone_actions)
    all_actions.extend(sharp_actions)

    return {
        "filename": src.name,
        "status": "REVIEW" if flags else "OK",
        "flags": "|".join(flags),
        "orig_wh": f"{crop_info['orig_wh'][0]}x{crop_info['orig_wh'][1]}",
        "out_wh": f"{final.shape[1]}x{final.shape[0]}" if ok else "",
        "orig_lap": before["lap_128"],
        "out_lap": after["lap_128"] if ok else "",
        "staples_fixed": staples_fixed,
        "actions": ",".join(all_actions),
    }
