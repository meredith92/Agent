import os
import base64
import cv2
import numpy as np


def mask_to_base64_png(mask: np.ndarray) -> str:
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    ok, buf = cv2.imencode(".png", mask_u8)
    if not ok:
        raise RuntimeError("Failed to encode mask as PNG.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def base64_png_to_mask(mask_base64: str) -> np.ndarray:
    img_bytes = base64.b64decode(mask_base64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError("Failed to decode base64 mask.")
    return (mask > 0).astype(np.uint8)


def save_mask_and_overlay(image_rgb: np.ndarray, mask: np.ndarray, out_dir: str, stem: str):
    os.makedirs(out_dir, exist_ok=True)

    mask_u8 = (mask > 0).astype(np.uint8) * 255

    mask_path = os.path.join(out_dir, f"{stem}_mask.png")
    overlay_path = os.path.join(out_dir, f"{stem}_overlay.png")

    cv2.imwrite(mask_path, mask_u8)

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    overlay = image_bgr.copy()

    red = np.zeros_like(image_bgr)
    red[:, :, 2] = 255

    alpha = 0.4
    blended = cv2.addWeighted(image_bgr, 1 - alpha, red, alpha, 0)

    mask_bool = mask_u8 > 0
    overlay[mask_bool] = blended[mask_bool]

    cv2.imwrite(overlay_path, overlay)

    return mask_path, overlay_path