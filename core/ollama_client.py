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

    ox = abs(features.get("offset_x") or 0)
    oy = abs(features.get("offset_y") or 0)
    ncc = features.get("num_connected_components", 0)

    if ox > 30 or oy > 30:
        return {
            "decision": "FAIL",
            "confidence": 0.90,
            "reason": "Severe positional offset.",
            "suggestion": "Realign the target."
        }

    if ncc > 1:
        return {
            "decision": "REWORK",
            "confidence": 0.80,
            "reason": "Fragmented target mask.",
            "suggestion": "Inspect shape integrity."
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
- PASS: target position and shape are acceptable
- REWORK: minor offset or slight shape abnormality
- FAIL: no valid target, severe offset, or severe fragmentation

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