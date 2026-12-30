from __future__ import annotations
import math
from typing import Any


def candidate_setups(price: float, atr: float | None) -> dict[str, Any]:
    volatility = atr if atr and atr > 0 else price * 0.01
    pad = volatility * 0.12
    long_entry = [round(price - pad, 10), round(price + pad, 10)]
    short_entry = [round(price - pad, 10), round(price + pad, 10)]
    return {
        "long": {
            "entry_zone": long_entry,
            "stop_loss_reference": round(price - 1.5 * volatility, 10),
            "take_profit_references": [round(price + 1.5 * volatility, 10), round(price + 2.5 * volatility, 10)],
        },
        "short": {
            "entry_zone": short_entry,
            "stop_loss_reference": round(price + 1.5 * volatility, 10),
            "take_profit_references": [round(price - 1.5 * volatility, 10), round(price - 2.5 * volatility, 10)],
        },
        "basis": "Illustrative ATR-based reference levels, not backtested trade signals.",
    }


def validate_and_calculate(decision: dict[str, Any], price: float, equity: float | None, risk_pct: float, min_rr: float, atr: float | None = None):
    action = str(decision.get("action", "WAIT")).upper()
    if action not in {"LONG", "SHORT", "WAIT"}:
        return _force_wait(decision, "The model returned an unsupported action."), {}
    if action == "WAIT":
        decision.update({"action": "WAIT", "entry_zone_low": None, "entry_zone_high": None,
                         "stop_loss": None, "take_profits": [], "risk_reward": None})
        decision["take_profit_levels"] = []
        decision["risk_reward_ratio"] = None
        validation = decision.get("risk_validation")
        if not isinstance(validation, dict) or not validation.get("status"):
            decision["risk_validation"] = {
                "status": "not_required", "valid": True,
                "message": "WAIT decision has no proposed trade levels to validate.",
            }
        return decision, {}

    try:
        if not math.isfinite(price) or price <= 0:
            raise ValueError("Current market price is missing or invalid.")
        if atr is None or not math.isfinite(float(atr)) or float(atr) <= 0:
            raise ValueError("A valid ATR value is required to validate a trade setup.")
        low = float(decision["entry_zone_low"])
        high = float(decision["entry_zone_high"])
        stop = float(decision["stop_loss"])
        targets = decision.get("take_profits") or []
        if not isinstance(targets, list) or len(targets) < 3:
            raise ValueError("Three take-profit levels are required for a trade setup.")
        target_prices = [float(item["price"]) for item in targets]
        first_target = target_prices[0]
        if not all(math.isfinite(value) for value in [low, high, stop, *target_prices]):
            raise ValueError("Entry, stop and target prices must be finite numbers.")
        if not (0 < low < high and stop > 0 and all(target > 0 for target in target_prices)):
            raise ValueError("Entry, stop and target prices must be positive and entry low must be below entry high.")
        mid = (low + high) / 2
        risk = abs(mid - stop)
        reward = abs(first_target - mid)
        if risk <= 0:
            raise ValueError("Stop loss cannot equal entry price.")
        rr = reward / risk
        if action == "LONG" and not (stop < low < high and all(target > high for target in target_prices)):
            raise ValueError("LONG levels must satisfy stop loss < entry range < all take-profit levels.")
        if action == "SHORT" and not (all(target < low for target in target_prices) and low < high < stop):
            raise ValueError("SHORT levels must satisfy all take-profit levels < entry range < stop loss.")
        if action == "LONG" and any(target_prices[i] >= target_prices[i + 1] for i in range(len(target_prices) - 1)):
            raise ValueError("LONG take-profit levels must be ordered from nearest to farthest.")
        if action == "SHORT" and any(target_prices[i] <= target_prices[i + 1] for i in range(len(target_prices) - 1)):
            raise ValueError("SHORT take-profit levels must be ordered from nearest to farthest.")
        atr_value = float(atr)
        if abs(mid - price) > 2.5 * atr_value:
            raise ValueError("Entry zone is too far from the latest market price relative to ATR.")
        if risk > 5 * atr_value:
            raise ValueError("Stop-loss distance is too wide relative to ATR.")
        if any(abs(target - price) > 10 * atr_value for target in target_prices):
            raise ValueError("A take-profit level is too far from the latest market price relative to ATR.")
        if rr < min_rr:
            raise ValueError(f"First target risk/reward ({rr:.2f}) is below configured minimum ({min_rr:.2f}).")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return _force_wait(decision, f"Trade setup rejected by risk validation: {exc}"), {}

    decision["risk_reward"] = round(rr, 2)
    decision["risk_reward_ratio"] = round(rr, 2)
    decision["entry_midpoint"] = round(mid, 10)
    decision["risk_validation"] = {
        "status": "validated", "valid": True,
        "message": f"{action} entry, stop, targets, distance and minimum risk/reward checks passed.",
        "minimum_risk_reward": min_rr,
        "validated_risk_reward": round(rr, 2),
    }
    sizing = {}
    if equity is not None and equity > 0:
        risk_amount = equity * (risk_pct / 100)
        quantity = risk_amount / risk
        sizing = {
            "account_equity_usdt": round(equity, 2),
            "risk_per_trade_pct": risk_pct,
            "risk_amount_usdt": round(risk_amount, 2),
            "stop_distance_per_unit_usdt": round(risk, 10),
            "estimated_quantity_base_asset": round(quantity, 8),
            "estimated_notional_usdt": round(quantity * mid, 2),
            "note": "Position-size estimate before fees, slippage, funding, leverage, and contract constraints. Not an order instruction.",
        }
    else:
        sizing = {
            "available": False,
            "risk_per_trade_pct": risk_pct,
            "note": "Absolute size is unavailable without account equity. Risk budget = equity × configured risk percentage; estimated quantity = risk budget ÷ entry-to-stop distance.",
        }
    return decision, sizing


def _force_wait(decision: dict[str, Any], reason: str) -> dict[str, Any]:
    reasons = decision.get("risk_flags") if isinstance(decision.get("risk_flags"), list) else []
    decision.update({
        "action": "WAIT", "entry_zone_low": None, "entry_zone_high": None,
        "stop_loss": None, "take_profits": [], "risk_reward": None,
        "take_profit_levels": [], "risk_reward_ratio": None,
        "summary": (str(decision.get("summary") or "") + " " + reason).strip(),
        "risk_flags": (reasons + [reason])[:12],
        "reasoning": (str(decision.get("reasoning") or decision.get("summary") or "") + " " + reason).strip(),
        "warnings": (decision.get("warnings") if isinstance(decision.get("warnings"), list) else []) + [reason],
        "risk_validation": {"status": "rejected", "valid": False, "message": reason},
    })
    return decision
