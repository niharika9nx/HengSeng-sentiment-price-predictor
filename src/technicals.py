"""Step 4: join sentiment to price bars, add levels, a position idea and n+1 targets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config_loader import Config


def direction(score: float, threshold: float) -> str:
    if pd.isna(score):
        return "NO DATA"
    return "BULLISH" if score > threshold else "BEARISH" if score < -threshold else "NEUTRAL"


def combined_signal(df: pd.DataFrame, social_weight: float) -> pd.Series:
    """Blend social and news sentiment. If one is missing, the other counts fully."""
    social, news = df["social_sentiment_weighted"], df["news_sentiment_mean"]
    both = social_weight * social + (1 - social_weight) * news
    return both.fillna(social).fillna(news)


def suggest_position(signal: float, room_up: float, room_down: float, threshold: float, min_room: float) -> str:
    """LONG needs bullish sentiment and space below resistance; SHORT is the mirror image."""
    if signal > threshold and room_up >= min_room:
        return "LONG"
    if signal < -threshold and room_down >= min_room:
        return "SHORT"
    return "NEUTRAL"  # also covers a NaN signal or a warm-up row without levels


def build_features(cfg: Config, prices: dict[str, pd.DataFrame], daily: pd.DataFrame) -> pd.DataFrame:
    pos = cfg.ini["position"]
    frames = []
    for t in cfg.tickers:
        df = prices[t.symbol].sort_index().rename(columns=str.lower)
        df = df.rename_axis("date").reset_index()
        df.insert(0, "ticker", t.symbol)
        df.insert(1, "exchange", t.exchange.code)

        df["return_1d"] = df["close"].pct_change()
        # The window ends at today's finished bar, so it never looks forward.
        df["support"] = df["low"].rolling(cfg.rolling_window).min()
        df["resistance"] = df["high"].rolling(cfg.rolling_window).max()
        df["dist_to_support"] = (df["close"] - df["support"]) / df["close"]
        df["dist_to_resistance"] = (df["resistance"] - df["close"]) / df["close"]

        # Targets: the only columns that look ahead. The last row stays NaN for inference.
        df["target_date"] = df["date"].shift(-1)
        df["target_close_next"] = df["close"].shift(-1)
        df["target_return_next"] = df["target_close_next"] / df["close"] - 1

        own = daily[daily["ticker"] == t.symbol].drop(columns="ticker").copy()
        own["effective_date"] = own["effective_date"].astype(df["date"].dtype)
        df = df.merge(own, how="left", left_on="date", right_on="effective_date").drop(columns="effective_date")
        df["social_mentions"] = df["social_mentions"].fillna(0).astype(int)
        df["news_count"] = df["news_count"].fillna(0).astype(int)

        df["combined_sentiment"] = combined_signal(df, pos.getfloat("social_weight"))
        df["sentiment_direction"] = [direction(x, cfg.direction_threshold) for x in df["combined_sentiment"]]
        df["position"] = [
            suggest_position(s, up, down, pos.getfloat("signal_threshold"), pos.getfloat("min_room"))
            for s, up, down in zip(df["combined_sentiment"], df["dist_to_resistance"], df["dist_to_support"])]
        frames.append(df)
    return pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
