"""Deterministic sample data for `--mock`. No network and no API keys.

It writes the same files as live ingestion, so every later step runs unchanged.
Sentiment here follows the SAME day's return and is not planted to predict the next
day, so a good-looking mock score would be luck, not evidence of skill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config_loader import Config, Ticker
from .ingestion import news_path, price_path, social_path, write_json

ANCHOR = pd.Timestamp("2026-12-11")  # last mock session (a Friday)
START_PRICE = {"0700.HK": 600, "9988.HK": 150, "3690.HK": 100, "1299.HK": 80, "0941.HK": 85,
               "005930.KS": 100000, "000660.KS": 550000, "035420.KS": 250000,
               "005380.KS": 260000, "051910.KS": 380000}
TEXTS = {
    "HKEX": {1: ["{n} 業績理想，繼續買入", "睇好{n}，準備突破創新高", "{n} 大升，大戶掃貨"],
             -1: ["{n} 又插水，快啲止蝕", "唔好掂{n}，睇淡", "{n} 大跌，仲有排跌"],
             0: ["{n} 今日幾時出公告？", "有冇人知{n}派息日期"]},
    "KRX": {1: ["{n} 실적 호조, 매수 추천", "{n} 신고가 돌파 가자", "{n} 상승 추세, 목표가 상향"],
            -1: ["{n} 폭락 시작, 손절", "{n} 하락 계속, 매도", "{n} 급락, 악재만 나온다"],
            0: ["{n} 공시 언제 나오나요?", "{n} 배당일 아시는 분"]},
}
HEADLINES = {1: ["{n} shares surge as earnings beat estimates", "Analysts upgrade {n} on strong growth"],
             -1: ["{n} shares slump on weak outlook", "{n} downgraded amid regulatory probe"],
             0: ["{n} to hold investor briefing next week", "{n} announces board meeting date"]}


def _tone(rng: np.random.Generator, ret: float) -> int:
    """Crowd mood: noisy, leaning towards the session's own return."""
    x = 25 * ret + rng.normal(0, 0.8)
    return 1 if x > 0.35 else -1 if x < -0.35 else 0


def _write_ticker(cfg: Config, t: Ticker, rng: np.random.Generator) -> None:
    dates = pd.bdate_range(end=ANCHOR, periods=cfg.price_history_days)
    returns = rng.normal(0, 0.02, len(dates))
    close = START_PRICE.get(t.symbol, 100) * np.cumprod(1 + returns)
    open_ = close / (1 + returns) * (1 + rng.normal(0, 0.004, len(dates)))
    bars = pd.DataFrame({
        "Open": open_,
        "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(dates))),
        "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(dates))),
        "Close": close,
        "Volume": rng.integers(5_000_000, 40_000_000, len(dates)),
    }, index=dates).round(2)
    bars.index.name = "Date"
    bars.to_csv(price_path(cfg, t), date_format="%Y-%m-%d")

    by_day = dict(zip(dates, returns))
    local_name = t.keywords[0]
    popularity = rng.uniform(4, 16)
    posts, news = [], []
    for day in pd.date_range(end=ANCHOR, periods=cfg.lookback_days + 1):  # includes weekends
        ret = by_day.get(day, 0.0)
        for s in t.exchange.sources:
            for _ in range(rng.poisson({"telegram": 3, "aastocks": 2}.get(s.kind, popularity))):
                ts = (day + pd.Timedelta(minutes=int(rng.integers(0, 24 * 60)))).tz_localize(t.exchange.timezone)
                text = rng.choice(TEXTS[t.exchange.code][_tone(rng, ret)]).format(n=local_name)
                telegram = s.kind == "telegram"
                posts.append({
                    "id": f"{s.key}:mock{len(posts)}", "ticker": t.symbol, "source": s.label,
                    "source_key": s.key, "timestamp": ts.isoformat(), "text": text,
                    "likes": int(rng.pareto(1.5) * 5), "reposts": None,
                    "views": None if s.kind in ("lihkg", "aastocks") else int(rng.pareto(1.2) * 200),
                    "author_followers": int(rng.integers(5_000, 100_000)) if telegram else None,
                    "replies": int(rng.poisson(8)) if s.kind == "lihkg" else None,
                    "holder_verified": bool(rng.random() < 0.5) if s.kind == "naver" else None,
                    "crowd_vote": round(float(np.clip(rng.normal(0.3 + 8 * ret, 0.2), -1, 1)), 2) if s.kind == "aastocks" else None,
                    "url": None,
                })
        for _ in range(rng.poisson(1.2)):
            # One in three articles is date-only, like many real Exa results.
            ts = day if rng.random() < 1 / 3 else day + pd.Timedelta(minutes=int(rng.integers(1, 24 * 60)))
            title = rng.choice(HEADLINES[_tone(rng, ret)]).format(n=t.name)
            news.append({"id": f"mock{len(news)}", "ticker": t.symbol,
                         "published_date": ts.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                         "title": title, "text": title, "url": None})
    write_json(social_path(cfg, t), posts)
    write_json(news_path(cfg, t), news)


def write_mock_data(cfg: Config) -> None:
    for i, t in enumerate(cfg.tickers):
        _write_ticker(cfg, t, np.random.default_rng([2026, i]))
