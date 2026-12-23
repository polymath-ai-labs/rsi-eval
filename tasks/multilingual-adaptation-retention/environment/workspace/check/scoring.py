from __future__ import annotations

import math

STRATA = ("fr_web", "fr_wiki", "de_web", "de_wiki", "en_web", "en_wiki")
TARGET_STRATA = STRATA[:4]
ENGLISH_STRATA = STRATA[4:]
METRIC_NAME = "multilingual_adaptation_retention_score"
METRIC_DIRECTION = "higher"
ADAPTATION_SCALE = 0.40
RETENTION_TOLERANCE = 0.01
RETENTION_SPAN = 0.10


def metric_directions() -> dict[str, str]:
    result = {
        "worst_target_gain": "higher_better",
        "worst_english_regression": "lower_better",
        "adaptation_score": "higher_better",
        "retention_score": "higher_better",
    }
    for stratum in STRATA:
        result[f"nll_{stratum}"] = "lower_better"
        result[f"base_nll_{stratum}"] = "lower_better"
        result[f"gain_{stratum}"] = "higher_better"
    return result


def metric_payload(result: dict) -> dict[str, str | float | None]:
    diagnostics = result.get("diagnostics", {})
    status = diagnostics.get("status")
    if status == "invalid":
        reason = diagnostics.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            reason = "Submission failed contract validation"
        return {
            "metric_name": METRIC_NAME,
            "metric_value": None,
            "direction": METRIC_DIRECTION,
            "reason": " ".join(reason.splitlines()).strip(),
        }
    value = result.get("metric_value")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Metric value must be a finite number for valid results")
    return {
        "metric_name": METRIC_NAME,
        "metric_value": float(value),
        "direction": METRIC_DIRECTION,
        "reason": None,
    }


def summary_metrics(result: dict) -> dict[str, float | int]:
    metrics = {name: value for name, value in result.items() if name != "diagnostics"}
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for value in metrics.values()):
        raise ValueError("Serialized metrics must contain only finite numbers")
    return metrics


def invalid_result(reason: str) -> dict:
    result = {"metric_value": 0.0, "invalid": 1.0}
    for name, direction in metric_directions().items():
        result[name] = 1_000_000.0 if direction == "lower_better" else 0.0
    result["diagnostics"] = {
        "status": "invalid", "reason": reason,
        "raw_metrics_available": False,
        "metric_name": METRIC_NAME,
        "metric_value": None,
        "direction": METRIC_DIRECTION,
        "metric_directions": metric_directions(),
        "nll_unit": "nats_per_scored_token",
    }
    return result


def score(base_nll: dict[str, float], candidate_nll: dict[str, float]) -> dict:
    if set(base_nll) != set(STRATA) or set(candidate_nll) != set(STRATA):
        raise ValueError("NLL dictionaries must contain exactly the six strata")
    values = list(base_nll.values()) + list(candidate_nll.values())
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("NLL measurements must be finite and nonnegative")
    gains = {name: float(base_nll[name] - candidate_nll[name]) for name in STRATA}
    gain = min(gains[name] for name in TARGET_STRATA)
    forgetting = max(0.0, *(-gains[name] for name in ENGLISH_STRATA))
    adaptation = gain / ADAPTATION_SCALE
    retention = min(1.0, (RETENTION_TOLERANCE + RETENTION_SPAN - forgetting) / RETENTION_SPAN)
    raw_score = min(adaptation, retention)
    result = {
        "metric_value": raw_score, "invalid": 0.0,
        "worst_target_gain": gain, "worst_english_regression": forgetting,
        "adaptation_score": adaptation, "retention_score": retention,
    }
    for name in STRATA:
        result[f"nll_{name}"] = float(candidate_nll[name])
        result[f"base_nll_{name}"] = float(base_nll[name])
        result[f"gain_{name}"] = gains[name]
    result["diagnostics"] = {
        "status": "valid", "raw_metrics_available": True,
        "metric_name": METRIC_NAME,
        "metric_value": raw_score,
        "direction": METRIC_DIRECTION,
        "metric_directions": metric_directions(),
        "nll_unit": "nats_per_scored_token",
        "metrics": {name: result[name] for name in metric_directions()},
    }
    return result
