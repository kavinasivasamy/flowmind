"""
Satellite & Aerial Image Flood-Region Analysis Module for FloodMind.

- Supports standard RGB images (PNG/JPG/JPEG) via OpenCV + NumPy, clearly labelled
  as APPROXIMATE VISUAL ANALYSIS (not spectral NDWI).
- Supports multispectral GeoTIFF images when tifffile is installed AND both Green
  and NIR bands are present, computing true NDWI = (Green - NIR) / (Green + NIR).
"""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import tifffile
    TIFFFILE_AVAILABLE = True
except ImportError:
    TIFFFILE_AVAILABLE = False


def generate_synthetic_demo_scene() -> bytes:
    """
    Generate a clean synthetic aerial river + flooded lowland RGB PNG in memory
    so users can test image segmentation without needing an external file.
    """
    h, w = 360, 540
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Land / vegetation background (muted green/olive)
    img[:, :] = (65, 110, 58)

    # Urban grid blocks (light grey rooftops & roads)
    for y in range(20, 145, 32):
        for x in range(25, 220, 42):
            cv2.rectangle(img, (x, y), (x + 26, y + 18), (185, 188, 192), -1)
    for y in range(210, 330, 34):
        for x in range(320, 510, 44):
            cv2.rectangle(img, (x, y), (x + 28, y + 20), (178, 182, 188), -1)

    # Winding river channel (deep blue-teal water)
    pts = np.array(
        [[0, 220], [110, 195], [210, 165], [310, 150], [420, 115], [540, 95]],
        dtype=np.int32,
    )
    cv2.polylines(img, [pts], isClosed=False, color=(28, 108, 158), thickness=42)

    # Flooded overflow pocket (turbid teal-blue/silty standing water)
    cv2.ellipse(img, (215, 235), (85, 42), 12, 0, 360, (48, 118, 146), -1)
    cv2.ellipse(img, (395, 185), (58, 28), -18, 0, 360, (42, 112, 148), -1)

    # Add slight natural texture
    rng = np.random.default_rng(42)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(img, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _normalize_band(arr: np.ndarray) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    min_v = float(np.nanmin(arr_f))
    max_v = float(np.nanmax(arr_f))
    if max_v - min_v < 1e-6:
        return np.zeros_like(arr_f, dtype=np.float32)
    return (arr_f - min_v) / (max_v - min_v)


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert an arbitrary 2D/3D raster into an 8-bit RGB preview image."""
    if arr.ndim == 2:
        norm = (_normalize_band(arr) * 255.0).astype(np.uint8)
        return cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3:
        # Handle (bands, H, W) vs (H, W, bands)
        if arr.shape[0] <= 12 and arr.shape[1] > 16 and arr.shape[2] > 16:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] >= 3:
            rgb = np.stack([_normalize_band(arr[:, :, i]) for i in range(3)], axis=-1)
            return (rgb * 255.0).astype(np.uint8)
        norm = (_normalize_band(arr[:, :, 0]) * 255.0).astype(np.uint8)
        return cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    raise ValueError("Unsupported raster dimensions for preview.")


def _analyze_rgb_visual(
    rgb_img: np.ndarray,
    sensitivity: float = 0.5,
) -> Dict[str, Any]:
    """
    Approximate visual water/flood segmentation for ordinary RGB imagery using OpenCV.
    Explicitly labelled as approximate heuristic analysis (not spectral NDWI).
    """
    # Resize very large images gently for responsive dashboard rendering
    h, w = rgb_img.shape[:2]
    max_dim = 1000
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        rgb_img = cv2.resize(rgb_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    r = rgb_img[:, :, 0].astype(np.int16)
    g = rgb_img[:, :, 1].astype(np.int16)
    b = rgb_img[:, :, 2].astype(np.int16)

    # Sensitivity shifts threshold permissiveness cleanly
    delta = int((sensitivity - 0.5) * 30)

    # 1. Blue/cyan open water heuristic (OpenCV Hue 0..179; blue-cyan ~80..130)
    lower_blue = np.array([max(70, 82 - delta), max(25, 42 - delta), 30], dtype=np.uint8)
    upper_blue = np.array([min(145, 132 + delta), 255, 245], dtype=np.uint8)
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 2. Blue-dominant / dark reflective standing-water heuristic
    blue_dom = ((b > r + max(4, 10 - delta // 2)) & (b >= g - 8) & (b > 45)).astype(np.uint8) * 255

    # 3. Turbid/silty water heuristic (optional mild boost when sensitivity > 0.55)
    if sensitivity > 0.55:
        lower_turbid = np.array([12, 30, 55], dtype=np.uint8)
        upper_turbid = np.array([34, 150, 190], dtype=np.uint8)
        turbid_mask = cv2.inRange(hsv, lower_turbid, upper_turbid)
        combined = cv2.bitwise_or(blue_mask, blue_dom)
        combined = cv2.bitwise_or(combined, turbid_mask)
    else:
        combined = cv2.bitwise_or(blue_mask, blue_dom)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(25, int(cleaned.shape[0] * cleaned.shape[1] * 0.0005))
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    filtered_mask = np.zeros_like(cleaned)
    cv2.drawContours(filtered_mask, valid_contours, -1, 255, thickness=-1)

    total_pixels = float(filtered_mask.shape[0] * filtered_mask.shape[1])
    water_pixels = float(np.count_nonzero(filtered_mask))
    water_pct = round((water_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
    largest_pct = (
        round((max(cv2.contourArea(c) for c in valid_contours) / total_pixels) * 100.0, 2)
        if valid_contours
        else 0.0
    )

    # Create translucent cyan overlay + red boundary contours
    overlay = rgb_img.copy()
    mask_bool = filtered_mask > 0
    overlay[mask_bool] = (
        0.52 * rgb_img[mask_bool].astype(np.float32) + 0.48 * np.array([20, 184, 166], dtype=np.float32)
    ).astype(np.uint8)
    cv2.drawContours(overlay, valid_contours, -1, (220, 38, 38), 2)

    return {
        "mode": "Approximate Visual Water/Surface Analysis (RGB Heuristic Only)",
        "is_ndwi": False,
        "original_preview": rgb_img,
        "overlay_image": overlay,
        "mask_image": filtered_mask,
        "water_coverage_pct": water_pct,
        "largest_region_pct": largest_pct,
        "region_count": len(valid_contours),
        "notes": (
            "Ordinary RGB images lack Near-Infrared (NIR) bands, so spectral NDWI cannot be computed. "
            "Highlighted regions reflect color/brightness heuristics only and may include shadows, "
            "blue rooftops, or wet asphalt."
        ),
    }


def _analyze_ndwi(
    green_band: np.ndarray,
    nir_band: np.ndarray,
    preview_rgb: np.ndarray,
    ndwi_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Compute true Normalized Difference Water Index: NDWI = (Green - NIR) / (Green + NIR)."""
    g = green_band.astype(np.float32)
    n = nir_band.astype(np.float32)
    denom = g + n
    ndwi = np.where(np.abs(denom) > 1e-6, (g - n) / (denom + 1e-8), 0.0)
    ndwi = np.clip(ndwi, -1.0, 1.0)

    water_bool = ndwi > float(ndwi_threshold)
    mask_u8 = (water_bool.astype(np.uint8)) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_pixels = float(mask_u8.size)
    water_pixels = float(np.count_nonzero(mask_u8))
    water_pct = round((water_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0
    largest_pct = (
        round((max(cv2.contourArea(c) for c in contours) / total_pixels) * 100.0, 2)
        if contours
        else 0.0
    )

    # Render NDWI heatmap preview (normalized -1..1 -> 0..255)
    ndwi_u8 = np.clip(((ndwi + 1.0) * 0.5) * 255.0, 0, 255).astype(np.uint8)
    ndwi_cmap_bgr = cv2.applyColorMap(ndwi_u8, cv2.COLORMAP_OCEAN)
    ndwi_cmap_rgb = cv2.cvtColor(ndwi_cmap_bgr, cv2.COLOR_BGR2RGB)

    # Ensure preview_rgb matches mask spatial dims
    if preview_rgb.shape[:2] != mask_u8.shape[:2]:
        preview_rgb = cv2.resize(preview_rgb, (mask_u8.shape[1], mask_u8.shape[0]))

    overlay = preview_rgb.copy()
    mask_bool = mask_u8 > 0
    overlay[mask_bool] = (
        0.5 * preview_rgb[mask_bool].astype(np.float32) + 0.5 * np.array([20, 184, 166], dtype=np.float32)
    ).astype(np.uint8)

    return {
        "mode": "Multispectral NDWI Water Index Analysis",
        "is_ndwi": True,
        "original_preview": preview_rgb,
        "overlay_image": overlay,
        "mask_image": ndwi_cmap_rgb,
        "water_coverage_pct": water_pct,
        "largest_region_pct": largest_pct,
        "region_count": len(contours),
        "notes": (
            f"Computed spectral NDWI = (Green - NIR) / (Green + NIR) with threshold > {ndwi_threshold:.2f}. "
            "Accuracy still depends on cloud cover, sensor radiometry, and mixed urban pixels."
        ),
    }


def inspect_uploaded_raster(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Inspect uploaded image or GeoTIFF metadata without running full segmentation yet."""
    lower = (filename or "").lower()
    if lower.endswith((".tif", ".tiff")):
        if not TIFFFILE_AVAILABLE:
            return {
                "ok": False,
                "is_tiff": True,
                "band_count": 0,
                "error": "GeoTIFF support library (tifffile) is not installed in this environment.",
            }
        try:
            arr = tifffile.imread(io.BytesIO(file_bytes))
            if arr.ndim == 2:
                band_count = 1
                shape_desc = f"{arr.shape[0]} x {arr.shape[1]} (1 band)"
            elif arr.ndim == 3:
                if arr.shape[0] <= 15 and arr.shape[1] > 16 and arr.shape[2] > 16:
                    arr = np.transpose(arr, (1, 2, 0))
                band_count = arr.shape[2]
                shape_desc = f"{arr.shape[0]} x {arr.shape[1]} ({band_count} bands)"
            else:
                return {
                    "ok": False,
                    "is_tiff": True,
                    "band_count": 0,
                    "error": f"Unsupported TIFF array dimensions: {arr.shape}",
                }
            return {
                "ok": True,
                "is_tiff": True,
                "band_count": band_count,
                "shape_desc": shape_desc,
                "array": arr,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "is_tiff": True,
                "band_count": 0,
                "error": f"Could not decode TIFF file ({exc}). Try exporting as standard uncompressed/deflate GeoTIFF or PNG/JPG.",
            }

    try:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        arr = np.array(pil_img)
        return {
            "ok": True,
            "is_tiff": False,
            "band_count": 3,
            "shape_desc": f"{arr.shape[0]} x {arr.shape[1]} (RGB)",
            "array": arr,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "is_tiff": False,
            "band_count": 0,
            "error": f"Could not open uploaded image ({exc}).",
        }


def analyze_satellite_image(
    inspected: Dict[str, Any],
    sensitivity: float = 0.5,
    use_ndwi: bool = False,
    green_band_idx: Optional[int] = None,
    nir_band_idx: Optional[int] = None,
    ndwi_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Run either multispectral NDWI (if >=4 bands / selected Green+NIR) or approximate RGB visual analysis."""
    if not inspected.get("ok"):
        raise ValueError(inspected.get("error") or "Invalid image input.")

    arr = inspected["array"]
    band_count = int(inspected.get("band_count", 1))

    if (
        use_ndwi
        and inspected.get("is_tiff")
        and band_count >= 4
        and green_band_idx is not None
        and nir_band_idx is not None
        and 0 <= green_band_idx < band_count
        and 0 <= nir_band_idx < band_count
        and green_band_idx != nir_band_idx
    ):
        preview_rgb = _to_uint8_rgb(arr)
        return _analyze_ndwi(
            green_band=arr[:, :, green_band_idx],
            nir_band=arr[:, :, nir_band_idx],
            preview_rgb=preview_rgb,
            ndwi_threshold=ndwi_threshold,
        )

    preview_rgb = _to_uint8_rgb(arr)
    result = _analyze_rgb_visual(preview_rgb, sensitivity=sensitivity)
    if use_ndwi and band_count < 4:
        result["notes"] = (
            f"Uploaded image has only {band_count} band(s) without a separate NIR band; "
            "fell back to approximate RGB visual analysis instead of NDWI. "
            + result["notes"]
        )
    return result
