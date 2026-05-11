import cv2
import numpy as np

EPS = 1e-6


def _empty_features() -> dict:
    return {
        "valid_mask": False,
        "mask_area": 0,
        "mask_ratio": 0.0,
        "bbox_width": 0,
        "bbox_height": 0,
        "bbox_area": 0,
        "extent": None,
        "center_x": None,
        "center_y": None,
        "offset_x": None,
        "offset_y": None,
        "normalized_offset_x": None,
        "normalized_offset_y": None,
        "center_distance_norm": None,
        "aspect_ratio": None,
        "perimeter": None,
        "compactness": None,
        "contour_complexity": None,
        "solidity": None,
        "num_connected_components": 0,
        "largest_component_area": 0,
        "largest_component_ratio": None,
        "small_component_count": 0,
        "hole_count": 0,
        "hole_area_ratio": None,
        "touches_border": False,
        "summary": "No valid segmented target detected."
    }


def _component_features(mask: np.ndarray, area: int) -> dict:
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component_areas = [int(stats[label_id, cv2.CC_STAT_AREA]) for label_id in range(1, num_labels)]

    if not component_areas:
        return {
            "num_connected_components": 0,
            "largest_component_area": 0,
            "largest_component_ratio": 0.0,
            "small_component_count": 0,
        }

    largest_component_area = max(component_areas)
    small_area_threshold = max(10, int(0.01 * area))

    return {
        "num_connected_components": len(component_areas),
        "largest_component_area": int(largest_component_area),
        "largest_component_ratio": float(largest_component_area / (area + EPS)),
        "small_component_count": int(sum(component_area < small_area_threshold for component_area in component_areas)),
    }


def _boundary_features(mask: np.ndarray, area: int) -> dict:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            "perimeter": 0.0,
            "compactness": 0.0,
            "contour_complexity": 0.0,
            "solidity": 0.0,
        }

    perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
    compactness = float(4 * np.pi * area / ((perimeter ** 2) + EPS))
    contour_complexity = float(perimeter / (np.sqrt(area) + EPS))

    all_points = np.vstack(contours)
    hull = cv2.convexHull(all_points)
    hull_mask = np.zeros_like(mask)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    convex_hull_area = float(hull_mask.sum())
    solidity = float(area / (convex_hull_area + EPS)) if convex_hull_area > 0 else 0.0

    return {
        "perimeter": perimeter,
        "compactness": compactness,
        "contour_complexity": contour_complexity,
        "solidity": solidity,
    }


def _hole_features(mask: np.ndarray, area: int) -> dict:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole_count = 0
    hole_area = 0.0

    if hierarchy is not None:
        for index, hierarchy_info in enumerate(hierarchy[0]):
            parent_index = hierarchy_info[3]
            if parent_index != -1:
                hole_count += 1
                hole_area += cv2.contourArea(contours[index])

    return {
        "hole_count": int(hole_count),
        "hole_area_ratio": float(hole_area / (area + EPS)),
    }


def extract_mask_features(mask: np.ndarray) -> dict:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape

    area = int(mask.sum())
    ratio = float(area / (h * w))

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return _empty_features()

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    bbox_w = int(x_max - x_min + 1)
    bbox_h = int(y_max - y_min + 1)
    bbox_area = int(bbox_w * bbox_h)
    extent = float(area / (bbox_area + EPS))

    center_x = float(xs.mean())
    center_y = float(ys.mean())

    offset_x = float(center_x - w / 2)
    offset_y = float(center_y - h / 2)
    normalized_offset_x = float(offset_x / (w + EPS))
    normalized_offset_y = float(offset_y / (h + EPS))
    center_distance_norm = float(np.sqrt(normalized_offset_x ** 2 + normalized_offset_y ** 2))

    touches_border = bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )

    aspect_ratio = float(bbox_w / (bbox_h + EPS))

    features = {
        "valid_mask": True,
        "mask_area": area,
        "mask_ratio": ratio,
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "bbox_area": bbox_area,
        "extent": extent,
        "center_x": center_x,
        "center_y": center_y,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "normalized_offset_x": normalized_offset_x,
        "normalized_offset_y": normalized_offset_y,
        "center_distance_norm": center_distance_norm,
        "aspect_ratio": aspect_ratio,
        "touches_border": touches_border,
    }
    features.update(_component_features(mask, area))
    features.update(_boundary_features(mask, area))
    features.update(_hole_features(mask, area))
    features["summary"] = (
        f"Mask detected with area ratio {ratio:.4f}, "
        f"normalized center distance {center_distance_norm:.4f}, "
        f"largest component ratio {features['largest_component_ratio']:.4f}, "
        f"compactness {features['compactness']:.4f}, "
        f"solidity {features['solidity']:.4f}, "
        f"and {features['hole_count']} internal hole(s)."
    )

    return features
