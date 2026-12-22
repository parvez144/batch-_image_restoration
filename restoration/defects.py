from __future__ import annotations

import cv2
import numpy as np

from .config import RestorationConfig


def circular_hue_mean_180(hue_values: np.ndarray) -> float:
    """Compute circular mean of OpenCV Hue values in [0, 180) so red (0/179) wraps cleanly."""
    if hue_values.size == 0:
        return 0.0
    angles = hue_values.astype(np.float64) * (2.0 * np.pi / 180.0)
    mean_angle = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    val = float((mean_angle * (180.0 / (2.0 * np.pi))) % 180.0)
    return 0.0 if val >= 180.0 else val


def detect_studio_background(img: np.ndarray) -> dict:
    """
    Detect any uniform studio passport background (blue, cyan, purple-blue, green,
    red, white/light-gray, etc.) from upper-left and upper-right interior side patches.
    Uses circular mean for Hue so red studio backgrounds never average to cyan (90).
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    y1, y2 = int(h * 0.06), int(h * 0.36)
    l_lab = lab[y1:y2, int(w * 0.04) : int(w * 0.16)].reshape(-1, 3)
    r_lab = lab[y1:y2, int(w * 0.84) : int(w * 0.96)].reshape(-1, 3)
    l_hsv = hsv[y1:y2, int(w * 0.04) : int(w * 0.16)].reshape(-1, 3)
    r_hsv = hsv[y1:y2, int(w * 0.84) : int(w * 0.96)].reshape(-1, 3)

    all_lab = np.concatenate([l_lab, r_lab], axis=0)
    all_hsv = np.concatenate([l_hsv, r_hsv], axis=0)
    if all_lab.size == 0:
        return {"valid": False}

    med_lab = np.median(all_lab, axis=0)
    d_lab = all_lab - med_lab
    de_samples = np.sqrt(d_lab[:, 0] ** 2 + 1.5 * (d_lab[:, 1] ** 2) + 1.5 * (d_lab[:, 2] ** 2))
    mad_de = float(np.median(de_samples))
    p75_de = float(np.percentile(de_samples, 75))

    sat_med = float(np.median(all_hsv[:, 1]))
    val_med = float(np.median(all_hsv[:, 2]))
    # Circular mean for Hue (handles red wrapping across 0/179 correctly!)
    hue_med = circular_hue_mean_180(all_hsv[:, 0])
    is_white_bg = (sat_med < 36.0) and (val_med > 180.0)
    is_uniform = (mad_de < 14.0) and (p75_de < 26.0)

    return {
        "valid": is_uniform,
        "med_lab": med_lab,
        "mad_de": max(2.0, mad_de),
        "sat_med": sat_med,
        "val_med": val_med,
        "hue_med": hue_med,
        "is_white_bg": is_white_bg,
    }


def estimate_face_box(
    img: np.ndarray, person_mask: np.ndarray | None = None
) -> tuple[tuple[int, int, int, int], bool]:
    """
    Lightweight skin-region face box estimator (compatible with OpenCV 4 & 5 without
    external model weights). Returns (face_box, face_detected); falls back to standard
    portrait geometry with face_detected=False if skin isn't cleanly localized.
    """
    h, w = img.shape[:2]
    default_box = (int(w * 0.25), int(h * 0.18), int(w * 0.50), int(h * 0.46))

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    # Broad inclusive skin-tone range in YCrCb (covers light to very dark South Asian skin)
    skin = (
        (ycrcb[:, :, 0] >= 35)
        & (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 185)
        & (ycrcb[:, :, 2] >= 75)
        & (ycrcb[:, :, 2] <= 135)
    )
    # Restrict search to upper 72% (head/face region, excluding hands/shirts)
    skin[int(h * 0.72) :, :] = False
    if person_mask is not None and person_mask.any():
        skin &= person_mask

    k_sz = max(3, int(round(min(h, w) * 0.015)) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    skin_clean = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, k)
    skin_clean = cv2.morphologyEx(skin_clean, cv2.MORPH_CLOSE, k)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(skin_clean, connectivity=8)
    best_box = None
    best_score = 0.0
    min_face_area = w * h * 0.025
    max_face_area = w * h * 0.45

    for lbl in range(1, num_l):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_face_area or area > max_face_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        # Prefer centered, upper-middle face-like component
        center_bonus = 1.0 - min(0.8, abs(cx - w * 0.5) / max(1.0, w * 0.5))
        if cy > h * 0.65:
            continue
        score = area * (0.4 + 0.6 * center_bonus)
        if score > best_score:
            best_score = score
            best_box = (x, y, bw, bh)

    if best_box is not None:
        return best_box, True
    return default_box, False


def _fill_bg_patch_clean(
    img: np.ndarray,
    defect_mask: np.ndarray,
    clean_bg_mask: np.ndarray,
    person_mask: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """
    Reconstruct background staple holes cleanly by fitting a local 2D color plane
    + subtle scan-paper grain to strictly verified clean studio-background pixels.

    Returns (reconstructed_img, actually_filled_count, edited_pixel_count).
    """
    h, w = img.shape[:2]
    S = min(h, w)
    out = img.astype(np.float32)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(defect_mask, connectivity=8)
    pad = max(14, int(round(S * 0.055)))
    excl_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    feather_sigma = max(1.2, S * 0.0035)

    filled_count = 0
    edited_pixels = 0

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)

        comp = (labels[y1:y2, x1:x2] == lbl).astype(np.uint8)
        excl = cv2.dilate(comp, excl_k, iterations=1) > 0
        local_clean = clean_bg_mask[y1:y2, x1:x2] & (~excl) & (~person_mask[y1:y2, x1:x2])

        ph, pw = comp.shape
        cy_coords, cx_coords = np.nonzero(local_clean)
        if len(cy_coords) < 20:
            local_clean = clean_bg_mask[y1:y2, x1:x2] & (comp == 0)
            cy_coords, cx_coords = np.nonzero(local_clean)
        if len(cy_coords) < 8:
            # Truly skipped -> do NOT count toward filled_count
            continue

        patch_bgr = out[y1:y2, x1:x2]
        samples = patch_bgr[cy_coords, cx_coords]

        med_bgr = np.median(samples, axis=0)
        dist = np.linalg.norm(samples - med_bgr, axis=1)
        keep = dist <= max(12.0, float(np.percentile(dist, 80)))
        if keep.sum() >= 15:
            cy_coords = cy_coords[keep]
            cx_coords = cx_coords[keep]
            samples = samples[keep]

        if len(cy_coords) >= 30:
            step = max(1, len(cy_coords) // 1500)
            sx = cx_coords[::step].astype(np.float32) / max(1.0, pw)
            sy = cy_coords[::step].astype(np.float32) / max(1.0, ph)
            A = np.stack([np.ones_like(sx), sx, sy], axis=1)
            coeffs, _, _, _ = np.linalg.lstsq(A, samples[::step], rcond=None)
            yy, xx = np.mgrid[0:ph, 0:pw]
            gx = xx.astype(np.float32) / max(1.0, pw)
            gy = yy.astype(np.float32) / max(1.0, ph)
            plane = (
                coeffs[0][None, None, :]
                + coeffs[1][None, None, :] * gx[:, :, None]
                + coeffs[2][None, None, :] * gy[:, :, None]
            )
            lo = np.percentile(samples, 5, axis=0)
            hi = np.percentile(samples, 95, axis=0)
            recon = np.clip(plane, lo, hi)
            residuals = samples[::step] - (A @ coeffs)
            grain_std = np.clip(np.median(np.abs(residuals), axis=0) * 1.15, 0.0, 6.5)
            if float(grain_std.mean()) > 0.8:
                rng = np.random.default_rng(1000 + lbl * 31 + x + y)
                noise = rng.normal(0.0, 1.0, size=(ph, pw, 1)).astype(np.float32) * grain_std[None, None, :]
                recon = np.clip(recon + noise, 0.0, 255.0)
        else:
            recon = np.broadcast_to(med_bgr[None, None, :], (ph, pw, 3)).copy()

        alpha = cv2.GaussianBlur(comp.astype(np.float32), (0, 0), sigmaX=feather_sigma)
        alpha = np.where(comp > 0, 1.0, np.clip(alpha * 1.4, 0.0, 1.0))
        alpha[person_mask[y1:y2, x1:x2]] = 0.0

        out[y1:y2, x1:x2] = patch_bgr * (1.0 - alpha[:, :, None]) + recon * alpha[:, :, None]
        filled_count += 1
        edited_pixels += int((alpha > 0.5).sum())

    return np.clip(out, 0, 255).astype(np.uint8), filled_count, edited_pixels


def remove_staple_and_scan_defects(
    img: np.ndarray, cfg: RestorationConfig
) -> tuple[np.ndarray, int, dict, dict]:
    """
    Two-pass scale-aware staple hole & scan-defect remover:
      Pass A: Universal studio background cleanup (blue, cyan, purple, green, red, white)
              with 2D plane + grain reconstruction (zero bruises) and accurate fill count.
      Pass B: High-confidence staple punctures on hair / hairline / top-hijab crown,
              dynamically positioned above the detected face/eye band.
    """
    h, w = img.shape[:2]
    S = min(h, w)
    bg_info = detect_studio_background(img)

    out = img.copy()
    bg_filled = 0
    bg_edited_px = 0
    fg_fixed = 0
    fg_edited_px = 0

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    person_mask = np.zeros((h, w), dtype=bool)
    bg_mask = np.zeros((h, w), dtype=bool)

    # ------------------------------------------------------------------
    # PASS A: Universal Studio Background Staple / Tear / Crease Removal
    # ------------------------------------------------------------------
    if bg_info.get("valid", False):
        med_lab = bg_info["med_lab"]
        mad_de = bg_info["mad_de"]
        is_white_bg = bg_info["is_white_bg"]

        dL = lab[:, :, 0] - med_lab[0]
        da = lab[:, :, 1] - med_lab[1]
        db = lab[:, :, 2] - med_lab[2]
        if is_white_bg:
            delta_e = np.sqrt(dL**2 + 1.8 * (da**2) + 1.8 * (db**2))
            bg_thresh = max(17.0, mad_de * 4.5)
        else:
            delta_e = np.sqrt(dL**2 + 1.6 * (da**2) + 1.6 * (db**2))
            bg_thresh = max(19.0, mad_de * 4.6)

        bg_mask = delta_e <= bg_thresh
        fg_raw = (~bg_mask).astype(np.uint8)

        open_k_sz = max(5, int(round(S * 0.022))) | 1
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k_sz, open_k_sz))
        fg_opened = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, open_k)

        num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_opened, connectivity=8)
        anchor = np.zeros((h, w), dtype=bool)
        anchor[int(h * 0.24) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)] = True
        anchor[int(h * 0.78) :, int(w * 0.18) : int(w * 0.82)] = True

        person_core = np.zeros((h, w), dtype=np.uint8)
        min_person_part = int(w * h * 0.015)
        for lbl in range(1, num_fg):
            if int(fg_stats[lbl, cv2.CC_STAT_AREA]) < min_person_part:
                continue
            comp = fg_labels == lbl
            if (comp & anchor).any():
                person_core[comp] = 1

        re_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k_sz, open_k_sz))
        person_restored = (cv2.dilate(person_core, re_k, iterations=1) > 0) & (fg_raw > 0)
        _, pr_labels = cv2.connectedComponents(person_restored.astype(np.uint8), connectivity=8)
        person_clean = np.zeros((h, w), dtype=bool)
        core_labels = set(np.unique(pr_labels[person_core > 0])) - {0}
        for cl in core_labels:
            person_clean |= pr_labels == cl

        buf_k_sz = max(3, int(round(S * 0.006))) | 1
        person_mask = (
            cv2.dilate(
                person_clean.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buf_k_sz, buf_k_sz)),
                iterations=1,
            )
            > 0
        )

        bg_zone = (~person_mask) & (np.arange(h)[:, None] < int(h * 0.78))
        defect_cand = (fg_raw > 0) & bg_zone

        # Build unified rim mask (top, left, AND right) so neither raw defects nor blackhat re-add edge junk
        rim = max(2, int(round(S * 0.005)))
        interior_mask = np.ones((h, w), dtype=bool)
        interior_mask[:rim, :] = False
        interior_mask[:, :rim] = False
        interior_mask[:, w - rim :] = False

        defect_no_rim = defect_cand & interior_mask

        if is_white_bg:
            bh_k = max(11, int(round(S * 0.045))) | 1
            gray_L = lab[:, :, 0].astype(np.uint8)
            blackhat = cv2.morphologyEx(
                gray_L,
                cv2.MORPH_BLACKHAT,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k)),
            )
            defect_no_rim |= (blackhat >= 16) & bg_zone & interior_mask

        num_d, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(
            defect_no_rim.astype(np.uint8), connectivity=8
        )

        min_area = max(6, int(w * h * 0.00004))
        max_area = int(w * h * 0.025)
        bg_defect_mask = np.zeros((h, w), dtype=np.uint8)

        halo_thresh = max(7.5, mad_de * 2.2)
        halo_mask_all = (delta_e > halo_thresh) & (~person_mask)
        halo_grow_r = max(5, int(round(S * 0.024))) | 1
        halo_grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_grow_r, halo_grow_r))
        dil_r = max(5, int(round(S * 0.014))) | 1
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r, dil_r))

        has_candidates = False
        for lbl in range(1, num_d):
            area = int(d_stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x = int(d_stats[lbl, cv2.CC_STAT_LEFT])
            y = int(d_stats[lbl, cv2.CC_STAT_TOP])
            bw = int(d_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(d_stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw > int(w * 0.30) or bh > int(h * 0.32):
                continue

            comp = d_labels == lbl
            peak_de = float(np.percentile(delta_e[comp], 90))
            if peak_de < bg_thresh * 1.05:
                continue

            pad_c = max(10, int(round(S * 0.03)))
            x1, y1 = max(0, x - pad_c), max(0, y - pad_c)
            x2, y2 = min(w, x + bw + pad_c), min(h, y + bh + pad_c)
            local_comp = comp[y1:y2, x1:x2]
            local_bg = bg_mask[y1:y2, x1:x2] & (~local_comp) & (~person_mask[y1:y2, x1:x2])
            if local_bg.mean() < 0.18:
                continue

            comp_u8 = comp.astype(np.uint8)
            near_zone = cv2.dilate(comp_u8, halo_grow_k, iterations=1) > 0
            swallowed = (comp_u8 > 0) | (near_zone & halo_mask_all)
            expanded = cv2.dilate(swallowed.astype(np.uint8), dil_k, iterations=1)
            if x <= rim + 3:
                expanded[max(0, y - 3) : min(h, y + bh + 3), : rim + 2] = 1
            if x + bw >= w - rim - 3:
                expanded[max(0, y - 3) : min(h, y + bh + 3), w - rim - 2 :] = 1
            if y <= rim + 3:
                expanded[: rim + 2, max(0, x - 3) : min(w, x + bw + 3)] = 1

            expanded[person_mask] = 0
            bg_defect_mask = cv2.bitwise_or(bg_defect_mask, expanded)
            has_candidates = True

        if has_candidates:
            out, bg_filled, bg_edited_px = _fill_bg_patch_clean(
                out, bg_defect_mask, bg_mask, person_mask
            )

    # Estimate face box dynamically so Pass B adapts to tight / off-center crops
    face_box, face_detected = estimate_face_box(out, person_mask if person_mask.any() else None)
    fx, fy, fw, fh = face_box

    # ------------------------------------------------------------------
    # PASS B: High-Confidence Staple Punctures ON Hair / Top-Hijab Crown
    # ------------------------------------------------------------------
    hsv2 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    sat2 = hsv2[:, :, 1]
    val2 = hsv2[:, :, 2]

    # Dynamic crown ceiling: strictly ABOVE the estimated eyebrow/eye line (fy + 0.30 * fh)
    # Lower floor (10%) protects eyes even on very tight top crops!
    eye_safe_y = int(np.clip(fy + fh * 0.30, h * 0.10, h * 0.30))
    left_side_x = max(int(w * 0.12), int(fx - fw * 0.12))
    right_side_x = min(int(w * 0.88), int(fx + fw * 1.12))

    yy_grid, xx_grid = np.mgrid[0:h, 0:w]
    in_crown_band = yy_grid < eye_safe_y
    in_outer_side = (yy_grid < int(h * 0.42)) & ((xx_grid < left_side_x) | (xx_grid > right_side_x))
    fg_search_zone = (in_crown_band | in_outer_side) & (yy_grid >= 2)

    th_k_sz = max(17, int(round(S * 0.055))) | 1
    th_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (th_k_sz, th_k_sz))
    tophat = cv2.morphologyEx(val2, cv2.MORPH_TOPHAT, th_k)

    top_hijab_zone = (yy_grid < min(int(h * 0.16), eye_safe_y)) | in_outer_side
    bright_core = (
        ((tophat >= 45) & (sat2 <= 42) & (val2 >= 95))
        | ((val2 >= 205) & (sat2 <= 32) & in_crown_band)
        | ((val2 >= 215) & (sat2 <= 72) & top_hijab_zone)
    ) & fg_search_zone

    if bg_info.get("valid", False):
        bright_core &= ~bg_mask

    num_c, c_labels, c_stats, _ = cv2.connectedComponentsWithStats(
        bright_core.astype(np.uint8), connectivity=8
    )

    min_fg_area = max(8, int(w * h * 0.000035))
    max_fg_area = int(w * h * 0.0075)
    ring_inner_r = max(5, int(round(S * 0.014))) | 1
    ring_outer_r = max(15, int(round(S * 0.045))) | 1
    ring_inner_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_inner_r, ring_inner_r))
    ring_outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_outer_r, ring_outer_r))

    fg_hole_mask = np.zeros((h, w), dtype=np.uint8)

    for lbl in range(1, num_c):
        area = int(c_stats[lbl, cv2.CC_STAT_AREA])
        if area < min_fg_area or area > max_fg_area:
            continue
        x = int(c_stats[lbl, cv2.CC_STAT_LEFT])
        y = int(c_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(c_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(c_stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw > int(w * 0.08) or bh > int(h * 0.08):
            continue

        pad_f = ring_outer_r + 4
        x1, y1 = max(0, x - pad_f), max(0, y - pad_f)
        x2, y2 = min(w, x + bw + pad_f), min(h, y + bh + pad_f)

        local_comp = (c_labels[y1:y2, x1:x2] == lbl).astype(np.uint8)
        inner = cv2.dilate(local_comp, ring_inner_k, iterations=1) > 0
        outer = cv2.dilate(local_comp, ring_outer_k, iterations=1) > 0
        ring = outer & (~inner)
        if ring.sum() < 20:
            continue

        core_v = val2[y1:y2, x1:x2][local_comp > 0]
        core_s = sat2[y1:y2, x1:x2][local_comp > 0]
        ring_v = val2[y1:y2, x1:x2][ring]
        ring_s = sat2[y1:y2, x1:x2][ring]

        core_v90 = float(np.percentile(core_v, 90))
        core_vmax = float(core_v.max())
        core_s25 = float(np.percentile(core_s, 25))
        ring_v_med = float(np.median(ring_v))
        ring_s_med = float(np.median(ring_s))

        on_dark_hair = (
            (ring_v_med < 105)
            and (core_v90 >= 180)
            and (core_vmax >= 210)
            and (core_v90 - ring_v_med >= 92)
            and (core_s25 <= 28)
        )

        adj_v = val2[y1:y2, x1:x2][inner & (local_comp == 0)]
        dark_shadow_thresh = min(130.0, core_v90 - 115.0)
        near_dark_shadow = (adj_v < dark_shadow_thresh).sum() >= 6
        on_hairline = (
            (y + bh < eye_safe_y)
            and (ring_s_med >= 50)
            and (core_v90 >= 235)
            and (core_s25 <= 20)
            and near_dark_shadow
        )

        if (not on_hairline) and (ring_v_med > 168 and ring_s_med < 85):
            continue

        on_colored_hijab = (
            (y < min(int(h * 0.16), eye_safe_y) or x < left_side_x or x + bw > right_side_x)
            and (ring_s_med >= 120)
            and (ring_s_med - core_s25 >= 85)
            and (core_v90 >= 218)
            and (core_s25 <= 72)
        )

        if not (on_dark_hair or on_hairline or on_colored_hijab):
            continue

        full_comp = (c_labels == lbl).astype(np.uint8)
        fg_dil_r = max(5, int(round(S * 0.015))) | 1
        fg_dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fg_dil_r, fg_dil_r))
        near = cv2.dilate(full_comp, fg_dil_k, iterations=1) > 0

        if ring_v_med >= 105:
            shadow_touch = near & (val2 < max(125, int(ring_v_med * 0.72)))
            combined = (full_comp > 0) | shadow_touch
        else:
            gray_rim = near & (val2 > ring_v_med + 25) & (sat2 <= 85)
            combined = (full_comp > 0) | gray_rim

        pad_k_sz = max(5, int(round(S * 0.012))) | 1
        expanded = cv2.dilate(
            combined.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_k_sz, pad_k_sz)),
            iterations=1,
        )
        fg_hole_mask = cv2.bitwise_or(fg_hole_mask, expanded)
        fg_fixed += 1

    if fg_fixed > 0:
        inpaint_r = max(6, int(round(S * 0.018)))
        out = cv2.inpaint(out, fg_hole_mask, inpaintRadius=inpaint_r, flags=cv2.INPAINT_TELEA)
        fg_edited_px = int((fg_hole_mask > 0).sum())

    total_px = float(max(1, h * w))
    edit_stats = {
        "bg_fixed": bg_filled,
        "fg_fixed": fg_fixed,
        "bg_edited_ratio": round(bg_edited_px / total_px, 5),
        "fg_edited_ratio": round(fg_edited_px / total_px, 5),
        "total_edited_ratio": round((bg_edited_px + fg_edited_px) / total_px, 5),
        "face_box": face_box,
        "face_detected": face_detected,
    }
    return out, bg_filled + fg_fixed, bg_info, edit_stats
