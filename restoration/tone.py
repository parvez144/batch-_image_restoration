from __future__ import annotations

import cv2
import numpy as np

from .config import RestorationConfig


def compute_face_metrics(
    img: np.ndarray, face_box: tuple[int, int, int, int] | None = None
) -> dict:
    """Compute scale-normalized sharpness, exposure, and color-cast metrics using face_box."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    if face_box is not None:
        fx, fy, fw, fh = face_box
        fx1 = max(0, min(w - 1, fx))
        fy1 = max(0, min(h - 1, fy))
        fx2 = max(fx1 + 1, min(w, fx + fw))
        fy2 = max(fy1 + 1, min(h, fy + fh))
    else:
        fx1, fy1, fx2, fy2 = int(w * 0.25), int(h * 0.18), int(w * 0.75), int(h * 0.65)

    face_gray = gray[fy1:fy2, fx1:fx2]
    if face_gray.size == 0:
        face_gray = gray
    face_128 = cv2.resize(face_gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_128 = float(cv2.Laplacian(face_128, cv2.CV_64F).var())

    # Central skin sub-box inside face_box
    cw = fx2 - fx1
    ch = fy2 - fy1
    sx1, sx2 = fx1 + int(cw * 0.18), fx1 + int(cw * 0.82)
    sy1, sy2 = fy1 + int(ch * 0.18), fy1 + int(ch * 0.82)
    face_lab = lab[sy1:sy2, sx1:sx2]
    if face_lab.size == 0:
        face_lab = lab
    face_L = float(np.median(face_lab[:, :, 0]))
    face_a = float(np.median(face_lab[:, :, 1])) - 128.0
    face_b = float(np.median(face_lab[:, :, 2])) - 128.0

    p2 = float(np.percentile(gray, 2))
    p5 = float(np.percentile(gray, 5))
    p90 = float(np.percentile(gray, 90))
    p95 = float(np.percentile(gray, 95))
    p98 = float(np.percentile(gray, 98))
    dyn_range = p95 - p5

    return {
        "lap_128": round(lap_128, 1),
        "face_L": round(face_L, 1),
        "face_a": round(face_a, 1),
        "face_b": round(face_b, 1),
        "p2": round(p2, 1),
        "p5": round(p5, 1),
        "p90": round(p90, 1),
        "p95": round(p95, 1),
        "p98": round(p98, 1),
        "dyn_range": round(dyn_range, 1),
    }


def restore_tone_and_color(
    img: np.ndarray,
    metrics: dict,
    bg_info: dict,
    cfg: RestorationConfig,
    face_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Adaptively fix hazy/faded contrast, genuine under/over-exposure, and strong
    magenta/yellow casts while preserving natural dark skin tones and studio backdrops.
    """
    actions: list[str] = []
    out = img.copy()

    # 1. Dehaze / gentle levels stretch for faded or low-contrast scans
    p5, dyn = metrics["p5"], metrics["dyn_range"]
    is_hazy = (p5 > cfg.hazy_p5_thresh) or (dyn < cfg.hazy_dyn_range_thresh)
    if is_hazy:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)

        l_p2 = float(np.percentile(L, 2))
        l_p98 = float(np.percentile(L, 98))
        target_low = max(10.0, l_p2 * 0.35)
        target_high = min(248.0, max(l_p98, 228.0))
        if (l_p98 - l_p2) > 25:
            stretched = (L - l_p2) * (target_high - target_low) / (l_p98 - l_p2) + target_low
            strength = 0.65 if p5 > 80 or dyn < 105 else 0.45
            L_new = np.clip(L * (1.0 - strength) + stretched * strength, 0, 255).astype(np.uint8)
        else:
            L_new = lab[:, :, 0]

        clip = 1.8 if dyn < 110 else 1.4
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(6, 6))
        L_clahe = clahe.apply(L_new)
        lab[:, :, 0] = np.clip(L_new * 0.65 + L_clahe * 0.35, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        actions.append("dehaze")

    # 2. Fairness-aware gamma correction: distinguish underexposed photo from naturally dark skin
    if is_hazy:
        m_curr = compute_face_metrics(out, face_box)
        face_L = m_curr["face_L"]
        p90 = m_curr["p90"]
    else:
        face_L = metrics["face_L"]
        p90 = metrics["p90"]

    photo_is_underexposed = p90 < cfg.underexposed_p90_L

    gamma = 1.0
    if face_L < cfg.dark_face_L and photo_is_underexposed:
        gamma = float(np.clip(np.log(138.0 / 255.0) / np.log(max(30.0, face_L) / 255.0), 0.75, 0.94))
        actions.append(f"brighten(g={gamma:.2f})")
    elif face_L > cfg.overexposed_face_L:
        gamma = float(np.clip(np.log(178.0 / 255.0) / np.log(min(248.0, face_L) / 255.0), 1.06, 1.38))
        actions.append(f"darken(g={gamma:.2f})")

    if abs(gamma - 1.0) > 0.03:
        lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    # 3. Gentle color-cast correction in LAB (protects any colored studio backdrop, incl. red)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = out.shape[:2]
    if face_box is not None:
        fx, fy, fw, fh = face_box
        face_roi = lab[
            max(0, fy + int(fh * 0.18)) : min(h, fy + int(fh * 0.82)),
            max(0, fx + int(fw * 0.18)) : min(w, fx + int(fw * 0.82)),
        ]
    else:
        face_roi = lab[int(h * 0.26) : int(h * 0.56), int(w * 0.35) : int(w * 0.65)]
    if face_roi.size == 0:
        face_roi = lab

    fa = float(np.median(face_roi[:, :, 1])) - 128.0
    fb = float(np.median(face_roi[:, :, 2])) - 128.0

    shift_a = 0.0
    shift_b = 0.0
    if fa > cfg.magenta_a_thresh:
        excess = fa - 17.5
        shift_a = -float(np.clip(excess * 0.62, 0.0, 18.0))
        actions.append(f"demagenta({shift_a:.1f})")
    elif fa < cfg.green_a_thresh:
        shift_a = float(np.clip((10.0 - fa) * 0.45, 0.0, 7.0))
        actions.append(f"degreen(+{shift_a:.1f})")

    if fb > cfg.yellow_b_thresh:
        excess = fb - 18.0
        shift_b = -float(np.clip(excess * 0.55, 0.0, 15.0))
        actions.append(f"deyellow({shift_b:.1f})")
    elif fb < cfg.cold_b_thresh:
        shift_b = float(np.clip((5.0 - fb) * 0.45, 0.0, 8.0))
        actions.append(f"warm(+{shift_b:.1f})")

    if shift_a != 0.0 or shift_b != 0.0:
        if bg_info.get("valid", False) and not bg_info.get("is_white_bg", True):
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            bh = float(bg_info["hue_med"])
            hue_f = hsv[:, :, 0].astype(np.float32)
            hd = np.minimum(np.abs(hue_f - bh), 180.0 - np.abs(hue_f - bh))
            bg_protect = (hd <= 22.0) & (hsv[:, :, 1] >= 60)
            weight = np.where(bg_protect, 0.25, 1.0).astype(np.float32)
            weight = cv2.GaussianBlur(weight, (15, 15), 0)
        else:
            weight = 1.0
        lab[:, :, 1] = np.clip(lab[:, :, 1] + shift_a * weight, 0, 255)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + shift_b * weight, 0, 255)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    if (not is_hazy) and dyn < 165:
        lab_u8 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.15, tileGridSize=(6, 6))
        L_c = clahe.apply(lab_u8[:, :, 0])
        lab_u8[:, :, 0] = np.clip(lab_u8[:, :, 0] * 0.80 + L_c * 0.20, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2BGR)
        actions.append("polish")

    return out, actions


def upscale_denoise_sharpen(
    img: np.ndarray, lap_128: float, cfg: RestorationConfig
) -> tuple[np.ndarray, list[str]]:
    """Upscale tiny images with Lanczos4, mild bilateral denoise, and adaptive unsharp mask."""
    actions: list[str] = []
    out = img
    h, w = out.shape[:2]

    if w < cfg.min_target_width:
        scale = cfg.min_target_width / float(w)
        new_w = cfg.min_target_width
        new_h = int(round(h * scale))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        actions.append(f"upscale({w}->{new_w})")

    if w < 260 or lap_128 < 70:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=22, sigmaSpace=22)
        actions.append("denoise")
    else:
        out = cv2.bilateralFilter(out, d=3, sigmaColor=14, sigmaSpace=14)

    if lap_128 < 45:
        amount, sigma = 0.85, 1.8
        actions.append("sharpen_strong")
    elif lap_128 < 110:
        amount, sigma = 0.55, 1.3
        actions.append("sharpen_med")
    elif lap_128 < 260 or w < 300:
        amount, sigma = 0.30, 1.0
        actions.append("sharpen_light")
    else:
        amount, sigma = 0.0, 0.0

    if amount > 0.0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        blurred = cv2.GaussianBlur(L, (0, 0), sigmaX=sigma)
        sharp_L = np.clip(L + amount * (L - blurred), 0, 255).astype(np.uint8)
        lab[:, :, 0] = sharp_L
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return out, actions
