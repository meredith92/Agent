import json
import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["PASS", "REWORK", "FAIL"]
        },
        "confidence": {
            "type": "number"
        },
        "reason": {
            "type": "string"
        },
        "suggestion": {
            "type": "string"
        }
    },
    "required": ["decision", "confidence", "reason", "suggestion"]
}


def fallback_rule(features: dict) -> dict:
    if not features.get("valid_mask", False):
        return {
            "decision": "FAIL",
            "confidence": 0.99,
            "reason": "No valid target detected.",
            "suggestion": "Check image quality or target presence."
        }

    center_distance = features.get("center_distance_norm")
    if center_distance is None:
        ox = abs(features.get("offset_x") or 0)
        oy = abs(features.get("offset_y") or 0)
        severe_offset = ox > 30 or oy > 30
    else:
        severe_offset = center_distance > 0.15

    if severe_offset:
        return {
            "decision": "FAIL",
            "confidence": 0.90,
            "reason": "Severe positional offset.",
            "suggestion": "Realign the target."
        }

    largest_component_ratio = features.get("largest_component_ratio")
    if largest_component_ratio is not None and largest_component_ratio < 0.85:
        return {
            "decision": "FAIL",
            "confidence": 0.88,
            "reason": "Severe fragmentation across connected components.",
            "suggestion": "Inspect the target for missing or disconnected regions."
        }

    if features.get("small_component_count", 0) >= 3:
        return {
            "decision": "REWORK",
            "confidence": 0.82,
            "reason": "Multiple small isolated mask fragments were detected.",
            "suggestion": "Check for noise, debris, or partial segmentation errors."
        }

    if features.get("num_connected_components", 0) > 1:
        return {
            "decision": "REWORK",
            "confidence": 0.80,
            "reason": "Fragmented target mask.",
            "suggestion": "Inspect shape integrity."
        }

    if features.get("solidity") is not None and features.get("solidity") < 0.75:
        return {
            "decision": "REWORK",
            "confidence": 0.78,
            "reason": "Low solidity suggests concavity, missing regions, or irregular shape.",
            "suggestion": "Inspect the target boundary and possible material loss."
        }

    if features.get("compactness") is not None and features.get("compactness") < 0.20:
        return {
            "decision": "REWORK",
            "confidence": 0.76,
            "reason": "Low compactness suggests an elongated or irregular boundary.",
            "suggestion": "Check whether the target shape matches the expected geometry."
        }

    if features.get("hole_area_ratio") is not None and features.get("hole_area_ratio") > 0.05:
        return {
            "decision": "REWORK",
            "confidence": 0.76,
            "reason": "Unexpected internal holes were detected in the mask.",
            "suggestion": "Inspect for missing regions or segmentation gaps."
        }

    return {
        "decision": "PASS",
        "confidence": 0.75,
        "reason": "Position and shape are acceptable.",
        "suggestion": "Proceed to next step."
    }


def judge_with_ollama(features: dict, model: str = "qwen2.5:7b-instruct") -> dict:
    prompt = f"""
You are an industrial visual inspection agent.

Task:
Given segmentation-derived features, classify the sample into exactly one of:
PASS, REWORK, FAIL.

Rules:
- PASS: target position, size, shape, topology, and boundary quality are acceptable
- REWORK: minor offset, small fragments, mild boundary irregularity, low solidity, or small unexpected holes
- FAIL: no valid target, severe offset, severe fragmentation, or major missing/disconnected regions

Feature meanings:
- mask_ratio: target area divided by image area.
- extent: mask area divided by bounding-box area; lower values can indicate sparse, thin, or incomplete shapes.
- normalized_offset_x/y: centroid offset normalized by image width/height.
- center_distance_norm: normalized distance from the image center or expected center proxy.
- largest_component_ratio: fraction of mask area in the largest connected component; lower values indicate fragmentation.
- small_component_count: number of small isolated components, often noise or fragments.
- compactness: 4*pi*area/perimeter^2; lower values indicate elongated or irregular shapes.
- contour_complexity: perimeter/sqrt(area); higher values indicate complex boundaries.
- solidity: area divided by convex-hull area; lower values indicate concavity, missing regions, or fragmentation.
- hole_area_ratio: internal hole area divided by mask area.

Decision hints:
- FAIL if valid_mask is false.
- FAIL if center_distance_norm is very large or largest_component_ratio is low.
- REWORK if small_component_count is high, compactness or solidity is moderately abnormal, or hole_area_ratio is non-zero but small.
- PASS if position, size, shape, topology, and boundary quality are within acceptable ranges.

Input features:
{json.dumps(features, ensure_ascii=False, indent=2)}

Return ONLY one JSON object with exactly these keys:
{{
  "decision": "PASS",
  "confidence": 0.95,
  "reason": "short explanation",
  "suggestion": "short action suggestion"
}}

Do not use keys like classification, label, explanation, or advice.
Use exactly:
decision, confidence, reason, suggestion

Do not add extra text.
Do not use markdown.
"""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m"
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()

        raw = data.get("response", "").strip()
        print("=== OLLAMA RAW RESPONSE ===")
        print(raw)

        parsed = json.loads(raw)
        print("=== OLLAMA PARSED ===")
        print(parsed)

        decision = str(
            parsed.get("decision")
            or parsed.get("classification")
            or parsed.get("label")
            or "REWORK"
        ).upper().strip()

        if decision not in {"PASS", "REWORK", "FAIL"}:
            decision = "REWORK"

        confidence = parsed.get("confidence", 0.5)
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.5

        reason = str(
            parsed.get("reason")
            or parsed.get("explanation")
            or "No reason provided."
        ).strip()

        suggestion = str(
            parsed.get("suggestion")
            or parsed.get("advice")
            or "Manual review recommended."
        ).strip()

        return {
            "decision": decision,
            "confidence": confidence,
            "reason": reason,
            "suggestion": suggestion
        }

    except Exception as e:
        print(f"[OLLAMA ERROR] {e}")
        return fallback_rule(features)