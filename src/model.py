"""Step 5: walk-forward validation and the live n+1 prediction.

One model is trained on all tickers pooled, because ~25 bars per ticker is far too
little to fit ten separate models. It predicts the next session's RETURN; the price
follows as close * (1 + return), which makes HKD and KRW names comparable.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config_loader import Config

PRICE_FEATURES = ["return_1d", "dist_to_support", "dist_to_resistance"]
SENTIMENT_FEATURES = ["social_sentiment_weighted", "bullish_ratio", "log_mentions", "news_sentiment_mean"]
FEATURES = PRICE_FEATURES + SENTIMENT_FEATURES
NAIVE = "Naive (no change; usual direction)"


def model_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up rows and fill days without text with neutral constants.

    Constants, not column means: a mean would be computed over future rows."""
    df = features.dropna(subset=PRICE_FEATURES).copy()
    df["log_mentions"] = np.log1p(df["social_mentions"])
    df["bullish_ratio"] = df["bullish_ratio"].fillna(0.5)
    for c in ("social_sentiment_weighted", "news_sentiment_mean"):
        df[c] = df[c].fillna(0.0)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def make_model(cfg: Config, kind: str | None = None):
    m = cfg.ini["model"]
    kind, seed = kind or m["type"], m.getint("random_state")
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=m.getfloat("ridge_alpha")))
    if kind == "random_forest":
        return RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=8, random_state=seed)
    if kind == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.05,
                                         min_samples_leaf=8, random_state=seed)
    raise ValueError(f"Unknown model type: {kind}")


def walk_forward(cfg: Config, data: pd.DataFrame, columns: list[str], kind: str | None = None) -> pd.DataFrame:
    """Out-of-sample predictions from TimeSeriesSplit over session DATES.

    Splitting on dates, not rows, keeps one day's tickers on the same side of the split.
    A training row is also dropped unless its target was already known before the test
    session (target_date < test date). Otherwise the previous day's row would carry the
    test day's own close into training, e.g. Hong Kong's 16:00 close into a 15:30 Seoul
    prediction."""
    known = data.dropna(subset=["target_return_next"])
    dates = np.sort(known["date"].unique())
    m = cfg.ini["model"]
    split = TimeSeriesSplit(n_splits=m.getint("n_splits"), test_size=m.getint("test_size"))
    parts = []
    for train_idx, test_idx in split.split(dates):
        test_dates = dates[test_idx]
        train = known[known["date"].isin(dates[train_idx]) & (known["target_date"] < test_dates[0])]
        test = known[known["date"].isin(test_dates)]
        fitted = make_model(cfg, kind).fit(train[columns], train["target_return_next"])
        part = test[["ticker", "exchange", "date", "target_date", "close", "target_close_next",
                     "target_return_next", "social_mentions"]].copy()
        part["predicted_return"] = fitted.predict(test[columns])
        part["majority_up"] = (train["target_return_next"] > 0).mean() >= 0.5
        part["train_end"] = train["target_date"].max()
        parts.append(part)
    oos = pd.concat(parts, ignore_index=True)
    oos["predicted_close"] = oos["close"] * (1 + oos["predicted_return"])
    return oos


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a hit rate. Same-day tickers move together, so the real
    uncertainty is wider still."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = hits / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def score(name: str, actual: pd.Series, predicted: pd.Series, up: pd.Series | None = None) -> dict:
    """MAE and RMSE in return space (percentage points), plus directional accuracy."""
    err = actual - predicted
    moved = actual != 0  # an unchanged close has no direction to get right
    up = predicted > 0 if up is None else up
    hits, n = int((up == (actual > 0))[moved].sum()), int(moved.sum())
    low, high = wilson_interval(hits, n)
    return {"model": name, "n": len(actual), "mae_pct": 100 * err.abs().mean(),
            "rmse_pct": 100 * math.sqrt((err ** 2).mean()) if len(err) else float("nan"),
            "directional_accuracy": hits / n if n else float("nan"), "da_low": low, "da_high": high}


def evaluate(cfg: Config, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the configured model against baselines on exactly the same test rows."""
    main = cfg.ini["model"]["type"]
    oos = walk_forward(cfg, data, FEATURES)
    actual = oos["target_return_next"]
    price_only = walk_forward(cfg, data, PRICE_FEATURES)
    rows = [
        score(f"{main} (price + sentiment)", actual, oos["predicted_return"]),
        score(f"{main} (price only)", actual, price_only["predicted_return"]),
        # Price error: assume no change. Direction: the more common one in the training data.
        score(NAIVE, actual, pd.Series(0.0, index=oos.index), up=oos["majority_up"]),
    ]
    for kind in ("ridge", "random_forest", "gradient_boosting"):
        if kind != main:
            rows.append(score(f"{kind} (price + sentiment)", actual,
                              walk_forward(cfg, data, FEATURES, kind)["predicted_return"]))
    seen = oos[oos["social_mentions"] > 0]
    if len(seen):
        rows.append(score(f"{main}, only days with posts", seen["target_return_next"], seen["predicted_return"]))
    return oos, pd.DataFrame(rows)


def predict_next(cfg: Config, data: pd.DataFrame) -> pd.DataFrame:
    """Train on every row with a known outcome, then predict each ticker's latest bar."""
    known = data.dropna(subset=["target_return_next"])
    latest = data.sort_values("date").groupby("ticker").tail(1).copy()
    fitted = make_model(cfg).fit(known[FEATURES], known["target_return_next"])
    latest["predicted_return"] = fitted.predict(latest[FEATURES])
    latest["predicted_close"] = latest["close"] * (1 + latest["predicted_return"])
    latest["predicted_direction"] = np.where(latest["predicted_return"] > 0, "UP", "DOWN")
    # Next weekday; a public holiday would push the real session later.
    latest["expected_session"] = latest["date"] + pd.offsets.BDay(1)
    return latest[["ticker", "date", "close", "predicted_return", "predicted_close",
                   "predicted_direction", "expected_session"]].reset_index(drop=True)


def still_open(cfg: Config, predictions: pd.DataFrame, now_utc: pd.Timestamp) -> pd.DataFrame:
    """Keep predictions whose session has not closed yet.

    Cached or late prices can make the pipeline "predict" a session that is already over.
    Logging that as a live prediction would make the track record dishonest."""
    exchange = {t.symbol: t.exchange for t in cfg.tickers}
    keep = [pd.Timestamp.combine(r.expected_session.date(), exchange[r.ticker].market_close)
            .tz_localize(exchange[r.ticker].timezone) > now_utc for r in predictions.itertuples()]
    return predictions[keep]


def update_prediction_log(path: Path, predictions: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Store live predictions and fill in the real outcome once it is known.

    This is the only fully honest test: the prediction is on file before the event.
    A prediction whose outcome is already known is never rewritten."""
    cols = ["ticker", "as_of", "close", "predicted_return", "predicted_close", "predicted_direction",
            "actual_session", "actual_close", "actual_return", "direction_correct"]
    new = predictions.rename(columns={"date": "as_of"}).reindex(columns=cols)
    if path.exists():
        old = pd.read_csv(path, parse_dates=["as_of", "actual_session"])
        settled = old[old["actual_close"].notna()]
        done = set(zip(settled["ticker"], settled["as_of"]))
        fresh = [k not in done for k in zip(new["ticker"], new["as_of"])]
        table = pd.concat([old.astype(object), new[fresh].astype(object)]).drop_duplicates(
            ["ticker", "as_of"], keep="last")
    else:
        table = new.astype(object)
    table = table.reset_index(drop=True)

    outcome = features.dropna(subset=["target_close_next"]).set_index(["ticker", "date"])
    for i, row in table[table["actual_close"].isna()].iterrows():
        key = (row["ticker"], pd.Timestamp(row["as_of"]))
        if key in outcome.index:
            o = outcome.loc[key]
            table.loc[i, ["actual_session", "actual_close", "actual_return", "direction_correct"]] = [
                o["target_date"], o["target_close_next"], o["target_return_next"],
                (row["predicted_direction"] == "UP") == (o["target_return_next"] > 0)]
    table = table.sort_values(["as_of", "ticker"]).reset_index(drop=True)
    for c in ("as_of", "actual_session"):
        table[c] = pd.to_datetime(table[c])
    table.to_csv(path, index=False, date_format="%Y-%m-%d")
    return table
