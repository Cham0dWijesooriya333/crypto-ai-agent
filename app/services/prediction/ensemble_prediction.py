from __future__ import annotations

from typing import Any

from app.config import settings

WEIGHTS = {
    "news": settings.ensemble_weight_news if hasattr(settings, "ensemble_weight_news") else 0.2,
    "announcement": settings.ensemble_weight_announcement if hasattr(settings, "ensemble_weight_announcement") else 0.2,
    "event": settings.ensemble_weight_event if hasattr(settings, "ensemble_weight_event") else 0.2,
    "orderflow": settings.ensemble_weight_orderflow if hasattr(settings, "ensemble_weight_orderflow") else 0.2,
    "technical": settings.ensemble_weight_technical if hasattr(settings, "ensemble_weight_technical") else 0.2,
}


def combine_predictions(models: dict[str, dict[str, Any]], horizons: tuple[str, ...] = ("15m", "1h", "4h")) -> dict[str, Any]:
    total_weight = sum(WEIGHTS.values())
    output: dict[str, Any] = {}
    for horizon in horizons:
        available: list[tuple[str, float, dict[str, float]]] = []
        missing: list[str] = []
        for model_name, weight in WEIGHTS.items():
            model = models.get(model_name, {})
            prediction = (model.get("predictions") or {}).get(horizon)
            probs = prediction.get("probabilities") if isinstance(prediction, dict) else None
            if not prediction or not prediction.get("available") or not isinstance(probs, dict):
                missing.append(model_name)
                continue
            if all(isinstance(probs.get(key), (int, float)) for key in ("down", "neutral", "up")):
                available.append((model_name, weight, probs))
            else:
                missing.append(model_name)
        coverage = sum(weight for _, weight, _ in available) / total_weight if total_weight else 0
        if coverage < settings.ensemble_minimum_coverage or not available:
            output[horizon] = {
                "available": False,
                "status": "insufficient_coverage",
                "coverage": round(coverage, 4),
                "missing_models": missing,
                "probabilities": None,
            }
            continue
        weighted = {
            key: sum(weight * probs[key] for _, weight, probs in available)
            / sum(weight for _, weight, _ in available)
            for key in ("down", "neutral", "up")
        }
        total = sum(weighted.values())
        normalized = {key: round(value / total, 6) for key, value in weighted.items()} if total else None
        output[horizon] = {
            "available": normalized is not None,
            "status": "weighted_available" if normalized is not None else "invalid_probability_sum",
            "probabilities": normalized,
            "coverage": round(coverage, 4),
            "available_models": [name for name, _, _ in available],
            "missing_models": missing,
            "weight_method": "transparent weighted mean of available calibrated model probabilities; weights normalized over available models",
            "weights": {name: WEIGHTS[name] for name, _, _ in available},
        }
    return {
        "available": any(item["available"] for item in output.values()),
        "status": "available" if any(item["available"] for item in output.values()) else "insufficient_coverage",
        "predictions": output,
        "configured_weights": WEIGHTS,
        "minimum_coverage": settings.ensemble_minimum_coverage,
    }
