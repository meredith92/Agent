import cv2
import numpy as np


def extract_mask_features(mask: np.ndarray) -> dict:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape

    area = int(mask.sum())
    ratio = float(area / (h * w))

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {
            "valid_mask": False,
            "mask_area": 0,
            "mask_ratio": 0.0,
            "bbox_width": 0,
            "bbox_height": 0,
            "center_x": None,
            "center_y": None,
            "offset_x": None,
            "offset_y": None,
            "aspect_ratio": None,
            "num_connected_components": 0,
            "touches_border": False,
            "summary": "No valid segmented target detected."
        }

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    bbox_w = int(x_max - x_min + 1)
    bbox_h = int(y_max - y_min + 1)

    center_x = float(xs.mean())
    center_y = float(ys.mean())

    offset_x = float(center_x - w / 2)
    offset_y = float(center_y - h / 2)

    num_labels, _ = cv2.connectedComponents(mask)
    num_components = int(num_labels - 1)

    touches_border = bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )

    aspect_ratio = float(bbox_w / (bbox_h + 1e-6))

    return {
        "valid_mask": True,
        "mask_area": area,
        "mask_ratio": ratio,
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "center_x": center_x,
        "center_y": center_y,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "aspect_ratio": aspect_ratio,
        "num_connected_components": num_components,
        "touches_border": touches_border,
        "summary": (
            f"Mask detected with area ratio {ratio:.4f}, "
            f"offset ({offset_x:.1f}, {offset_y:.1f}), "
            f"{num_components} connected component(s)."
        )
    }