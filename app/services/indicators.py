from __future__ import annotations
import numpy as np
import pandas as pd

TECHNICAL_MODEL_FEATURES = (
    "rsi_14", "stochastic_rsi_14", "return_1", "return_3",
    "roc_10_pct", "roc_20_pct", "volume_change", "volume_ratio_20",
    "macd_histogram_pct", "price_to_ema_20_pct", "price_to_ema_50_pct",
    "price_to_ema_200_pct", "ema_20_slope_5_pct", "ema_50_slope_5_pct",
    "ema_200_slope_5_pct", "atr_pct", "adx_14", "plus_di", "minus_di",
    "momentum_10_pct", "volatility_20_pct", "realized_volatility_20_pct",
    "bb_width_pct", "bb_position", "candle_range_pct",
    "trend_alignment_score", "obv_slope_10", "vwap_deviation_pct",
    "breakout_up_20", "breakout_down_20", "failed_breakout_up_20",
    "failed_breakout_down_20", "higher_high_5", "lower_high_5",
    "higher_low_5", "lower_low_5", "range_20_pct",
)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    close, high, low = data["close"], data["high"], data["low"]

    data["ema_9"] = close.ewm(span=9, adjust=False).mean()
    data["ema_20"] = close.ewm(span=20, adjust=False).mean()
    data["ema_21"] = close.ewm(span=21, adjust=False).mean()
    data["ema_50"] = close.ewm(span=50, adjust=False).mean()
    data["ema_100"] = close.ewm(span=100, adjust=False).mean()
    data["ema_200"] = close.ewm(span=200, adjust=False).mean()
    data["sma_20"] = close.rolling(20).mean()
    data["sma_50"] = close.rolling(50).mean()
    data["sma_200"] = close.rolling(200).mean()
    data["volume_sma_20"] = data["volume"].rolling(20).mean()
    data["volume_ema_20"] = data["volume"].ewm(span=20, adjust=False).mean()
    data["volume_ratio_20"] = data["volume"] / data["volume_sma_20"].replace(0, np.nan)
    data["momentum_10_pct"] = close.pct_change(10) * 100
    data["volatility_20_pct"] = close.pct_change().rolling(20).std(ddof=0) * np.sqrt(20) * 100

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi_14"] = 100 - (100 / (1 + rs))
    rsi_low = data["rsi_14"].rolling(14).min()
    rsi_high = data["rsi_14"].rolling(14).max()
    data["stochastic_rsi_14"] = (
        (data["rsi_14"] - rsi_low) / (rsi_high - rsi_low).replace(0, np.nan) * 100
    )
    data["roc_10_pct"] = close.pct_change(10) * 100
    data["roc_20_pct"] = close.pct_change(20) * 100
    high_14 = high.rolling(14).max()
    low_14 = low.rolling(14).min()
    data["williams_r_14"] = (
        -100 * (high_14 - close) / (high_14 - low_14).replace(0, np.nan)
    )
    typical_price = (high + low + close) / 3
    typical_sma_20 = typical_price.rolling(20).mean()
    mean_deviation_20 = typical_price.rolling(20).apply(
        lambda values: np.mean(np.abs(values - values.mean())), raw=True,
    )
    data["cci_20"] = (
        (typical_price - typical_sma_20) / (0.015 * mean_deviation_20).replace(0, np.nan)
    )

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_histogram"] = data["macd"] - data["macd_signal"]
    data["macd_histogram_pct"] = data["macd_histogram"] / close.replace(0, np.nan) * 100

    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    data["atr_14"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    data["atr_pct"] = data["atr_14"] / close * 100
    for span in (9, 20, 21, 50, 100, 200):
        ema = data[f"ema_{span}"]
        data[f"ema_{span}_slope_5_pct"] = ema.pct_change(5) * 100
        data[f"price_to_ema_{span}_pct"] = (close / ema - 1) * 100

    data["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    data["bb_upper"] = data["bb_mid"] + 2 * bb_std
    data["bb_lower"] = data["bb_mid"] - 2 * bb_std
    bb_width = (data["bb_upper"] - data["bb_lower"]).replace(0, np.nan)
    data["bb_width_pct"] = bb_width / data["bb_mid"].replace(0, np.nan) * 100
    data["bb_position"] = (close - data["bb_lower"]) / bb_width
    log_returns = np.log(close.where(close > 0)).diff()
    data["realized_volatility_20_pct"] = (
        log_returns.rolling(20).std(ddof=0) * np.sqrt(20) * 100
    )
    volatility_10 = log_returns.rolling(10).std(ddof=0)
    volatility_20 = log_returns.rolling(20).std(ddof=0).replace(0, np.nan)
    data["volatility_expansion_ratio"] = volatility_10 / volatility_20
    data["candle_range_pct"] = (high - low) / close.replace(0, np.nan) * 100
    data["donchian_upper_20"] = high.rolling(20).max()
    data["donchian_lower_20"] = low.rolling(20).min()
    data["keltner_middle_20"] = close.ewm(span=20, adjust=False).mean()
    data["keltner_upper_20"] = data["keltner_middle_20"] + 2 * data["atr_14"]
    data["keltner_lower_20"] = data["keltner_middle_20"] - 2 * data["atr_14"]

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

    positive_flow = typical_price * data["volume"]
    typical_change = typical_price.diff()
    positive_money_flow = positive_flow.where(typical_change > 0, 0.0).rolling(14).sum()
    negative_money_flow = positive_flow.where(typical_change < 0, 0.0).rolling(14).sum()
    money_flow_ratio = positive_money_flow / negative_money_flow.replace(0, np.nan)
    data["mfi_14"] = 100 - 100 / (1 + money_flow_ratio)
    data.loc[(negative_money_flow == 0) & (positive_money_flow > 0), "mfi_14"] = 100
    data.loc[(negative_money_flow == 0) & (positive_money_flow == 0), "mfi_14"] = 50
    signed_volume = np.sign(close.diff()).fillna(0) * data["volume"]
    data["obv"] = signed_volume.cumsum()
    rolling_volume_10 = data["volume"].rolling(10).sum().replace(0, np.nan)
    data["obv_slope_10"] = (data["obv"] - data["obv"].shift(10)) / rolling_volume_10
    typical_volume = typical_price * data["volume"]
    rolling_volume_20 = data["volume"].rolling(20).sum().replace(0, np.nan)
    data["vwap_20"] = typical_volume.rolling(20).sum() / rolling_volume_20
    data["vwap_deviation_pct"] = (close / data["vwap_20"] - 1) * 100

    data["ema_9_21_cross_up"] = (
        (data["ema_9"] > data["ema_21"])
        & (data["ema_9"].shift(1) <= data["ema_21"].shift(1))
    ).astype(float)
    data["ema_9_21_cross_down"] = (
        (data["ema_9"] < data["ema_21"])
        & (data["ema_9"].shift(1) >= data["ema_21"].shift(1))
    ).astype(float)
    data["trend_alignment_score"] = (
        (close > data["ema_20"]).astype(int)
        + (data["ema_20"] > data["ema_50"]).astype(int)
        + (data["ema_50"] > data["ema_200"]).astype(int)
    )

    # Structure levels use only bars closed before the current observation.
    prior_resistance = high.shift(1).rolling(20).max()
    prior_support = low.shift(1).rolling(20).min()
    data["prior_resistance_20"] = prior_resistance
    data["prior_support_20"] = prior_support
    data["breakout_up_20"] = (close > prior_resistance).astype(float).where(prior_resistance.notna())
    data["breakout_down_20"] = (close < prior_support).astype(float).where(prior_support.notna())
    data["failed_breakout_up_20"] = (
        (close.shift(1) > prior_resistance.shift(1)) & (close < prior_resistance)
    ).astype(float).where(prior_resistance.notna())
    data["failed_breakout_down_20"] = (
        (close.shift(1) < prior_support.shift(1)) & (close > prior_support)
    ).astype(float).where(prior_support.notna())
    recent_high = high.shift(1).rolling(5).max()
    prior_high = high.shift(6).rolling(5).max()
    recent_low = low.shift(1).rolling(5).min()
    prior_low = low.shift(6).rolling(5).min()
    data["higher_high_5"] = (recent_high > prior_high).astype(float).where(prior_high.notna())
    data["lower_high_5"] = (recent_high < prior_high).astype(float).where(prior_high.notna())
    data["higher_low_5"] = (recent_low > prior_low).astype(float).where(prior_low.notna())
    data["lower_low_5"] = (recent_low < prior_low).astype(float).where(prior_low.notna())
    data["range_20_pct"] = (
        (high.rolling(20).max() - low.rolling(20).min()) / close.replace(0, np.nan) * 100
    )
    data["consolidation_range_atr_ratio"] = data["range_20_pct"] / data["atr_pct"].replace(0, np.nan)

    data["return_1"] = close.pct_change()
    data["return_3"] = close.pct_change(3)
    data["volume_change"] = data["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    data["volume_change_pct"] = data["volume_change"] * 100
    return data.replace([np.inf, -np.inf], np.nan)


def _clean(value):
    return None if pd.isna(value) else round(float(value), 8)


def latest_indicator_values(data: pd.DataFrame) -> dict:
    row = data.iloc[-1]
    keys = [
        "ema_9", "ema_20", "ema_21", "ema_50", "ema_100", "ema_200",
        "sma_20", "sma_50", "sma_200", "volume_sma_20", "volume_ema_20",
        "volume_ratio_20", "momentum_10_pct", "volatility_20_pct",
        "return_1", "return_3",
        "rsi_14", "stochastic_rsi_14", "roc_10_pct", "roc_20_pct",
        "williams_r_14", "cci_20", "mfi_14", "macd", "macd_signal",
        "macd_histogram", "macd_histogram_pct", "atr_14", "atr_pct",
        "bb_upper", "bb_mid", "bb_lower", "bb_width_pct", "bb_position",
        "realized_volatility_20_pct", "volatility_expansion_ratio",
        "candle_range_pct", "adx_14", "plus_di", "minus_di",
        "ema_9_slope_5_pct", "ema_20_slope_5_pct", "ema_21_slope_5_pct",
        "ema_50_slope_5_pct", "ema_100_slope_5_pct", "ema_200_slope_5_pct",
        "price_to_ema_20_pct", "price_to_ema_50_pct", "price_to_ema_200_pct",
        "ema_9_21_cross_up", "ema_9_21_cross_down", "trend_alignment_score",
        "obv_slope_10", "vwap_deviation_pct", "prior_resistance_20",
        "prior_support_20", "breakout_up_20", "breakout_down_20",
        "failed_breakout_up_20", "failed_breakout_down_20", "higher_high_5",
        "lower_high_5", "higher_low_5", "lower_low_5", "range_20_pct",
        "consolidation_range_atr_ratio",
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
