from __future__ import annotations
import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    close, high, low = data["close"], data["high"], data["low"]

    data["ema_9"] = close.ewm(span=9, adjust=False).mean()
    data["ema_20"] = close.ewm(span=20, adjust=False).mean()
    data["ema_21"] = close.ewm(span=21, adjust=False).mean()
    data["ema_50"] = close.ewm(span=50, adjust=False).mean()
    data["ema_200"] = close.ewm(span=200, adjust=False).mean()
    data["sma_20"] = close.rolling(20).mean()
    data["sma_50"] = close.rolling(50).mean()
    data["volume_sma_20"] = data["volume"].rolling(20).mean()
    data["volume_ratio_20"] = data["volume"] / data["volume_sma_20"].replace(0, np.nan)
    data["momentum_10_pct"] = close.pct_change(10) * 100
    data["volatility_20_pct"] = close.pct_change().rolling(20).std(ddof=0) * np.sqrt(20) * 100

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_histogram"] = data["macd"] - data["macd_signal"]

    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    data["atr_14"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    data["atr_pct"] = data["atr_14"] / close * 100

    data["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    data["bb_upper"] = data["bb_mid"] + 2 * bb_std
    data["bb_lower"] = data["bb_mid"] - 2 * bb_std

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["adx_14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    data["plus_di"] = plus_di
    data["minus_di"] = minus_di

    data["return_1"] = close.pct_change()
    data["return_3"] = close.pct_change(3)
    data["volume_change"] = data["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    return data.replace([np.inf, -np.inf], np.nan)


def _clean(value):
    return None if pd.isna(value) else round(float(value), 8)


def latest_indicator_values(data: pd.DataFrame) -> dict:
    row = data.iloc[-1]
    keys = [
        "ema_9", "ema_20", "ema_21", "ema_50", "ema_200", "sma_20", "sma_50",
        "volume_sma_20", "volume_ratio_20", "momentum_10_pct", "volatility_20_pct",
        "rsi_14", "macd", "macd_signal",
        "macd_histogram", "atr_14", "atr_pct", "bb_upper", "bb_mid",
        "bb_lower", "adx_14", "plus_di", "minus_di",
    ]
    return {key: _clean(row.get(key)) for key in keys}


def technical_assessment(data: pd.DataFrame, ml: dict) -> dict:
    row = data.iloc[-1]
    price = float(row["close"])
    score = 0
    factors = []
    if price > row["ema_50"]:
        score += 1
        factors.append("Price is above EMA 50")
    else:
        score -= 1
        factors.append("Price is below EMA 50")
    if row["ema_9"] > row["ema_21"]:
        score += 1
        factors.append("EMA 9 is above EMA 21")
    else:
        score -= 1
        factors.append("EMA 9 is below EMA 21")
    if row["ema_20"] > row["ema_50"] > row["ema_200"]:
        factors.append("EMA 20/50/200 are in bullish alignment")
        score += 1
    elif row["ema_20"] < row["ema_50"] < row["ema_200"]:
        factors.append("EMA 20/50/200 are in bearish alignment")
        score -= 1
    if row["macd"] > row["macd_signal"]:
        score += 1
        factors.append("MACD is above its signal line")
    else:
        score -= 1
        factors.append("MACD is below its signal line")
    rsi = float(row["rsi_14"]) if pd.notna(row["rsi_14"]) else 50.0
    if rsi >= 70:
        factors.append("RSI is overbought; upside may be extended")
        score -= 1
    elif rsi <= 30:
        factors.append("RSI is oversold; downside may be extended")
        score += 1
    else:
        factors.append("RSI is not at an extreme level")

    p_up = ml.get("probability_up") if ml.get("available") else None
    if p_up is not None:
        if p_up >= 0.55:
            score += 1
        elif p_up <= 0.45:
            score -= 1

    bias = "bullish" if score >= 2 else "bearish" if score <= -2 else "neutral"
    trend = "uptrend" if price > row["ema_50"] > row["ema_200"] else (
        "downtrend" if price < row["ema_50"] < row["ema_200"] else "mixed"
    )
    return {
        "bias": bias,
        "market_trend": trend,
        "score": score,
        "max_score": 6,
        "factors": factors,
        "momentum_10_pct": _clean(row.get("momentum_10_pct")),
        "volatility_20_pct": _clean(row.get("volatility_20_pct")),
        "volume_ratio_20": _clean(row.get("volume_ratio_20")),
        "support_resistance": {
            "recent_support": round(float(data["low"].tail(40).min()), 8),
            "recent_resistance": round(float(data["high"].tail(40).max()), 8),
        },
        "note": "Rule-based indicator summary; not a validated trading strategy.",
    }
