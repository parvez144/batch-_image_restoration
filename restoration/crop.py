from __future__ import annotations

import cv2
import numpy as np

from .config import RestorationConfig


def _count_leading_true(mask_1d: np.ndarray) -> int:
    idx = np.flatnonzero(~mask_1d)
    return int(idx[0]) if len(idx) > 0 else len(mask_1d)


def estimate_skew_angle(img: np.ndarray) -> float:
    """
    Estimate photo skew angle (degrees, in [-45, +45]) strictly when a genuine
    rectangular photo boundary is present on the scanner bed.

    By requiring high rectangularity (area / minAreaRect >= 0.95) and sufficient
    coverage (>= 40% of image), straight white-background portraits with sloped
    shoulders return 0.0 instead of being falsely rotated.
    """
    h, w = img.shape[:2]
    if min(h, w) < 40:
        return 0.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 28) | (hsv[:, :, 2] < 218)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    largest = max(contours, key=cv2.contourArea)
    _, (rw, rh), ang = cv2.minAreaRect(largest)
    area = cv2.contourArea(largest)
    if rw * rh == 0 or (area / (rw * rh)) < 0.95 or area < 0.4 * h * w:
        return 0.0

    return float((ang + 45.0) % 90.0 - 45.0)


def _trim_outer_white_and_lines(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Trim scanner white margins and thin outer black frame lines safely."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    def is_margin_row(row_g: np.ndarray, row_s: np.ndarray) -> bool:
        bright_low_sat = (row_g >= 225) & (row_s <= 28)
        dark_line = (row_g <= 55) & (row_s <= 40)
        return (
            (bright_low_sat.mean() > 0.85)
            or (dark_line.mean() > 0.70)
            or ((bright_low_sat | dark_line).mean() > 0.92 and bright_low_sat.mean() > 0.40)
        )

    def find_bounds(arr_g: np.ndarray, arr_s: np.ndarray, length: int, axis_len: int):
        p1 = int(axis_len * 0.08)
        p2 = int(axis_len * 0.92)
        if p2 <= p1:
            p1, p2 = 0, axis_len

        flags = np.array(
            [is_margin_row(arr_g[i, p1:p2], arr_s[i, p1:p2]) for i in range(length)],
            dtype=bool,
        )
        return _count_leading_true(flags), _count_leading_true(flags[::-1])

    top, bot = find_bounds(gray, sat, h, w)
    left, right = find_bounds(gray.T, sat.T, w, h)

    # Extra safety for white-background passport photos: only trim truly pure paper
    y_s, y_e = int(h * 0.14), int(h * 0.26)
    l_patch = hsv[y_s:y_e, int(w * 0.14) : int(w * 0.24)]
    r_patch = hsv[y_s:y_e, int(w * 0.76) : int(w * 0.86)]
    if l_patch.size > 0 and r_patch.size > 0:
        bg_patches = np.concatenate([l_patch.reshape(-1, 3), r_patch.reshape(-1, 3)], axis=0)
        looks_white_bg = (np.median(bg_patches[:, 1]) < 32) and (np.median(bg_patches[:, 2]) > 185)
    else:
        looks_white_bg = False

    if looks_white_bg:
        pure_row = (gray.mean(axis=1) > 246) & ((gray > 238).mean(axis=1) > 0.96)
        pure_col = (gray.mean(axis=0) > 246) & ((gray > 238).mean(axis=0) > 0.96)
        top = min(top, _count_leading_true(pure_row))
        bot = min(bot, _count_leading_true(pure_row[::-1]))
        left = min(left, _count_leading_true(pure_col))
        right = min(right, _count_leading_true(pure_col[::-1]))

    # Bottom edge is especially prone to white shirts/hijabs in passport photos
    pure_bot_row = (
        (gray.mean(axis=1) > 243)
        & ((gray > 234).mean(axis=1) > 0.94)
        & ((sat < 22).mean(axis=1) > 0.93)
    )
    bot_pure = _count_leading_true(pure_bot_row[::-1])

    max_trim_y_top = int(h * 0.30)
    max_trim_y_bot = int(h * 0.16)
    max_trim_x = int(w * 0.48)
    top = min(top, max_trim_y_top)
    bot = min(bot, bot_pure, max_trim_y_bot)
    left = min(left, max_trim_x)
    right = min(right, max_trim_x)

    if (h - top - bot) < int(h * 0.45) or (w - left - right) < int(w * 0.40):
        return img, False

    cropped = (top > 1) or (bot > 1) or (left > 1) or (right > 1)
    if not cropped:
        return img, False

    return img[top : h - bot, left : w - right], True


def _trim_dark_frame_edges(img: np.ndarray) -> np.ndarray:
    """Trim thin outer scanner border lines or residual white slivers along edges."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    max_edge_y = min(22, int(h * 0.045))
    max_edge_x = min(22, int(w * 0.045))

    def is_edge_junk(g_line: np.ndarray, s_line: np.ndarray) -> bool:
        bright_low_sat = (g_line >= 228) & (s_line <= 28)
        dark_line = (g_line <= 45) & (s_line <= 40)
        return (
            bright_low_sat.mean() > 0.82
            or dark_line.mean() > 0.72
            or ((bright_low_sat | dark_line).mean() > 0.90 and bright_low_sat.mean() > 0.45)
        )

    top = 0
    while top < max_edge_y and is_edge_junk(gray[top, :], hsv[top, :, 1]):
        top += 1
    bot = 0
    while bot < max_edge_y and is_edge_junk(gray[h - 1 - bot, :], hsv[h - 1 - bot, :, 1]):
        bot += 1
    left = 0
    while left < max_edge_x and is_edge_junk(gray[:, left], hsv[:, left, 1]):
        left += 1
    right = 0
    while right < max_edge_x and is_edge_junk(gray[:, w - 1 - right], hsv[:, w - 1 - right, 1]):
        right += 1

    if (h - top - bot) < int(h * 0.8) or (w - left - right) < int(w * 0.8):
        return img
    return img[top : h - bot, left : w - right]


def smart_crop_and_deskew(img: np.ndarray, cfg: RestorationConfig) -> tuple[np.ndarray, dict]:
    """
    Estimate true skew angle BEFORE trimming corners, deskew accurately for mild tilts,
    flag high skews even when not auto-rotated, and crop scanner borders without
    cutting white shirts or white backgrounds.
    """
    h0, w0 = img.shape[:2]
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Measure true skew on UN-TRIMMED image so tilted photo edges are fully intact
    detected_skew = estimate_skew_angle(img)
    applied_deskew = 0.0
    work = img

    if cfg.min_auto_deskew_deg <= abs(detected_skew) <= cfg.max_auto_deskew_deg:
        center = (w0 / 2.0, h0 / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, detected_skew, 1.0)
        work = cv2.warpAffine(
            work,
            rot_mat,
            (w0, h0),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        applied_deskew = float(detected_skew)

    # 2. Trim outer white scanner margins cleanly
    work, did_trim = _trim_outer_white_and_lines(work)
    hw, ww = work.shape[:2]

    # 3. Contour-based crop for colored-background photos with uneven margins/slivers
    hsv_curr = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mask = ((hsv_curr[:, :, 1] > 28) | (hsv_curr[:, :, 2] < 215)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    used_contour = False

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(hw * ww)
        x, y, cw, ch = cv2.boundingRect(largest)
        bbox_ratio = (cw * ch) / float(hw * ww)

        if (
            area_ratio >= 0.45
            and bbox_ratio >= 0.50
            and bbox_ratio < 0.95
            and 0.58 <= (cw / max(1, ch)) <= 1.15
        ):
            y1s, y2s = int(ch * 0.12), int(ch * 0.25)
            lx1, lx2 = int(cw * 0.12), int(cw * 0.22)
            rx1, rx2 = int(cw * 0.78), int(cw * 0.88)
            sub = hsv_curr[
                min(hw - 1, y + y1s) : min(hw, y + y2s),
                min(ww - 1, x + lx1) : min(ww, x + lx2),
            ]
            sub_r = hsv_curr[
                min(hw - 1, y + y1s) : min(hw, y + y2s),
                min(ww - 1, x + rx1) : min(ww, x + rx2),
            ]
            if sub.size > 0 and sub_r.size > 0:
                patches = np.concatenate([sub.reshape(-1, 3), sub_r.reshape(-1, 3)], axis=0)
                is_colored_bg = np.median(patches[:, 1]) >= 35
                if is_colored_bg:
                    x1 = min(ww - 2, x + 1)
                    y1 = min(hw - 2, y + 1)
                    x2 = max(x1 + 2, x + cw - 1)
                    y2_raw = max(y1 + 2, y + ch - 1)
                    if y2_raw < int(hw * 0.85):
                        y2 = hw
                    elif y2_raw < hw - 2:
                        below_strip = work[y2_raw:, x1:x2]
                        below_hsv = cv2.cvtColor(below_strip, cv2.COLOR_BGR2HSV)
                        is_pure_paper = (
                            (below_hsv[:, :, 2] >= 246) & (below_hsv[:, :, 1] <= 16)
                        ).mean() > 0.96
                        y2 = y2_raw if is_pure_paper else hw
                    else:
                        y2 = y2_raw
                    work = work[y1:y2, x1:x2]
                    used_contour = True

    work = _trim_dark_frame_edges(work)

    if work.shape[0] < int(h0 * 0.40) or work.shape[1] < int(w0 * 0.35):
        work = img.copy()
        did_trim = False
        used_contour = False
        applied_deskew = 0.0

    h1, w1 = work.shape[:2]
    aspect = w1 / max(1.0, h1)
    border_trimmed = did_trim or used_contour or (h1 < h0 - 3) or (w1 < w0 - 3)

    return work, {
        "trimmed": border_trimmed,
        "detected_skew": round(detected_skew, 2),
        "applied_deskew": round(applied_deskew, 2),
        "orig_wh": (w0, h0),
        "crop_wh": (w1, h1),
        "aspect": round(aspect, 3),
        "white_ratio_orig": round(float((gray0 >= 238).mean()), 3),
    }
