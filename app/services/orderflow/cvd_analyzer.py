from __future__ import annotations

from typing import Any

import numpy as np


def analyze_cvd(price_values: list[float], cvd_values: list[float]) -> dict[str, Any]:
    if len(price_values) != len(cvd_values):
        raise ValueError("Price and CVD series must have matching lengths.")
    if len(price_values) < 2:
        return {"available": False, "status": "insufficient_data", "message": "At least two aligned observations are required."}
    price_change = float(price_values[-1] - price_values[0])
    cvd_change = float(cvd_values[-1] - cvd_values[0])
    divergence = (
        "price_up_cvd_down" if price_change > 0 and cvd_change < 0
        else "price_down_cvd_up" if price_change < 0 and cvd_change > 0
        else "aligned" if price_change * cvd_change >= 0
        else "mixed"
    )
    slope = float(np.polyfit(np.arange(len(cvd_values)), cvd_values, 1)[0])
    return {
        "available": True,
        "price_change": price_change,
        "cvd_change": cvd_change,
        "cvd_slope": slope,
        "divergence": divergence,
        "bars": len(price_values),
    }
