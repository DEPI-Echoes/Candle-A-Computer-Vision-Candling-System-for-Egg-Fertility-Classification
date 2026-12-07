"""Measurable OpenCV image-quality checks for full candling frames and detected egg ROIs.

Note: These metrics assess technical photographic quality (exposure, saturation,
contrast, blur, bounding-box coverage, border clipping, and background interference)
only. They NEVER constitute biological or anatomical fertility evidence.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

_RECOMMENDATION_BY_ISSUE = {
    "empty_image": "Provide a valid non-empty RGB image.",
    "low_resolution": "Use a higher-resolution camera or move closer so the image is at least 160px wide/tall.",
    "severely_underexposed": "Increase candling lamp brightness behind the egg so shell transmission is visible.",
    "bright_background": "Candle in a darker room with minimal ambient light so background pixels stay dark.",
    "overexposed_glare": "Reduce direct glare or diffuse the candling lamp to prevent blown-out highlights.",
    "roi_overexposed": "Lower lamp intensity or increase camera distance to avoid overexposing the egg shell.",
    "roi_saturated": "Reduce exposure/ISO or diffuse the light source so color channels do not clip at 255.",
    "roi_underexposed": "Increase candling illumination directly against the wide end of the egg.",
    "roi_low_contrast": "Improve contrast by darkening ambient room light and sealing light leaks around the lamp.",
    "roi_blurry": "Hold the camera and egg steady and wait for focus lock before capturing.",
    "blurry": "Stabilize the camera and refocus on the egg shell before capturing.",
    "low_contrast": "Darken the room and ensure strong light passes solely through the egg.",
    "egg_too_small": "Move the egg closer to the camera so it occupies a larger portion of the frame.",
    "partial_visibility": "Center the full egg inside the frame so none of its edges are clipped.",
    "background_interference": "Remove bright background objects, hands, or light leaks outside the egg.",
}


def assess_image_quality(
    image_bgr: np.ndarray,
    box_xyxy: Optional[Sequence[int]] = None,
    *,
    min_dim: int = 160,
    blur_threshold: float = 40.0,
    roi_blur_threshold: float = 25.0,
    underexposed_mean: float = 12.0,
    overexposed_frac_limit: float = 0.25,
    roi_overexposed_warn: float = 0.12,
    roi_overexposed_poor: float = 0.28,
    roi_saturated_warn: float = 0.20,
    roi_saturated_poor: float = 0.40,
    roi_contrast_warn: float = 14.0,
    min_box_area_ratio: float = 0.03,
    bg_interference_warn: float = 0.25,
    bg_interference_poor: float = 0.45,
    analysis_mode: str = "scientific",
) -> Dict[str, Any]:
    """Compute technical image-quality metrics for full frame and optional egg bounding box."""
    flexible = str(analysis_mode or "scientific").lower() in ("flexible", "debug")
    if image_bgr is None or image_bgr.size == 0:
        issues = ["empty_image"]
        return {
            "status": "poor",
            "suitable_for_candling": False,
            "width": 0,
            "height": 0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "blur_laplacian_var": 0.0,
            "dark_fraction": 0.0,
            "overexposed_fraction": 0.0,
            "underexposed_fraction": 1.0,
            "roi_checked": False,
            "roi_overexposed_fraction": None,
            "roi_saturated_fraction": None,
            "roi_underexposed_fraction": None,
            "roi_contrast_std": None,
            "roi_blur_laplacian_var": None,
            "bbox_area_ratio": None,
            "partial_visibility": False,
            "background_interference_fraction": None,
            "issues": issues,
            "recommendations": [_RECOMMENDATION_BY_ISSUE["empty_image"]],
        }

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = gray[::2, ::2] if min(h, w) >= 160 else gray

    brightness_mean = float(small.mean())
    contrast_std = float(small.std())
    dark_fraction = float((small < 40).mean())
    underexposed_fraction = float((small < 15).mean())
    overexposed_fraction = float((small > 245).mean())
    blur_var = float(cv2.Laplacian(small, cv2.CV_64F).var())

    issues: List[str] = []
    severe_issues: set[str] = set()

    if min(h, w) < min_dim:
        issues.append("low_resolution")
    if box_xyxy is None and brightness_mean < underexposed_mean:
        issues.append("severely_underexposed")
        if not flexible or brightness_mean < 6.0:
            severe_issues.add("severely_underexposed")
    if dark_fraction < 0.10:
        issues.append("bright_background")
        if not flexible:
            severe_issues.add("bright_background")
    if overexposed_fraction > overexposed_frac_limit:
        issues.append("overexposed_glare")
    if blur_var < blur_threshold:
        issues.append("blurry")
    if contrast_std < 12.0:
        issues.append("low_contrast")

    roi_checked = False
    roi_overexposed: Optional[float] = None
    roi_saturated: Optional[float] = None
    roi_underexposed: Optional[float] = None
    roi_contrast: Optional[float] = None
    roi_blur: Optional[float] = None
    bbox_area_ratio: Optional[float] = None
    partial_visibility = False
    bg_interference: Optional[float] = None

    if box_xyxy is not None and len(box_xyxy) == 4:
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        cx1, cy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        cx2, cy2 = max(cx1 + 1, min(w, x2)), max(cy1 + 1, min(h, y2))

        roi_bgr = image_bgr[cy1:cy2, cx1:cx2]
        roi_gray = gray[cy1:cy2, cx1:cx2]
        if roi_gray.size > 0:
            roi_checked = True
            roi_overexposed = float((roi_gray > 245).mean())
            # Multi-channel clipping (>=2 channels >= 245) avoids flagging valid single-channel red glow as severe clipping
            roi_saturated = float(((roi_bgr >= 245).sum(axis=2) >= 2).mean())
            roi_underexposed = float((roi_gray < 20).mean())
            roi_contrast = float(roi_gray.std())
            roi_blur = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
            bbox_area_ratio = float((cx2 - cx1) * (cy2 - cy1)) / float(max(w * h, 1))

            margin = 3
            partial_visibility = (cx1 <= margin) or (cy1 <= margin) or (cx2 >= w - margin) or (cy2 >= h - margin)

            bg_mask = np.ones((h, w), dtype=bool)
            bg_mask[cy1:cy2, cx1:cx2] = False
            bg_pixels = gray[bg_mask]
            if bg_pixels.size > 0:
                bg_interference = float((bg_pixels > 75).mean())

            if roi_overexposed > roi_overexposed_poor:
                issues.append("roi_overexposed")
                if not flexible or roi_overexposed > 0.75:
                    severe_issues.add("roi_overexposed")
            elif roi_overexposed > roi_overexposed_warn:
                issues.append("roi_overexposed")

            if roi_saturated > roi_saturated_poor:
                issues.append("roi_saturated")
                if not flexible or roi_saturated > 0.65:
                    severe_issues.add("roi_saturated")
            elif roi_saturated > roi_saturated_warn:
                issues.append("roi_saturated")

            if roi_underexposed > 0.70 or float(roi_gray.mean()) < 18.0:
                issues.append("roi_underexposed")
                if not flexible or (roi_underexposed > 0.85 and float(roi_gray.mean()) < 10.0):
                    severe_issues.add("roi_underexposed")

            if roi_contrast < roi_contrast_warn:
                issues.append("roi_low_contrast")

            if roi_blur < roi_blur_threshold:
                issues.append("roi_blurry")

            if bbox_area_ratio < min_box_area_ratio:
                issues.append("egg_too_small")
                if not flexible:
                    severe_issues.add("egg_too_small")

            if partial_visibility:
                issues.append("partial_visibility")

            if bg_interference is not None:
                if bg_interference > bg_interference_poor:
                    issues.append("background_interference")
                    if not flexible:
                        severe_issues.add("background_interference")
                elif bg_interference > bg_interference_warn:
                    issues.append("background_interference")

    dedup_issues = list(dict.fromkeys(issues))
    if severe_issues:
        status = "poor"
    elif dedup_issues:
        status = "warning"
    else:
        status = "good"

    recommendations = [_RECOMMENDATION_BY_ISSUE[code] for code in dedup_issues if code in _RECOMMENDATION_BY_ISSUE]

    return {
        "status": status,
        "suitable_for_candling": status != "poor",
        "width": int(w),
        "height": int(h),
        "brightness_mean": round(brightness_mean, 2),
        "contrast_std": round(contrast_std, 2),
        "blur_laplacian_var": round(blur_var, 2),
        "dark_fraction": round(dark_fraction, 4),
        "overexposed_fraction": round(overexposed_fraction, 4),
        "underexposed_fraction": round(underexposed_fraction, 4),
        "roi_checked": roi_checked,
        "roi_overexposed_fraction": round(roi_overexposed, 4) if roi_overexposed is not None else None,
        "roi_saturated_fraction": round(roi_saturated, 4) if roi_saturated is not None else None,
        "roi_underexposed_fraction": round(roi_underexposed, 4) if roi_underexposed is not None else None,
        "roi_contrast_std": round(roi_contrast, 2) if roi_contrast is not None else None,
        "roi_blur_laplacian_var": round(roi_blur, 2) if roi_blur is not None else None,
        "bbox_area_ratio": round(bbox_area_ratio, 4) if bbox_area_ratio is not None else None,
        "partial_visibility": partial_visibility,
        "background_interference_fraction": round(bg_interference, 4) if bg_interference is not None else None,
        "issues": dedup_issues,
        "recommendations": recommendations,
    }
