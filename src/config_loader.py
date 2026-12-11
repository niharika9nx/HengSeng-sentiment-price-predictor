"""Typed access to settings.ini, plus API keys from .env."""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from datetime import time
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
PLACEHOLDER_MARKERS = ("your_", "placeholder", "changeme")


@dataclass(frozen=True)
class Source:
    key: str
    kind: str  # aastocks | lihkg | naver | telegram: selects the input builder and the parser
    label: str
    actor_id: str
    max_items: int
    channels: tuple[str, ...] = ()
    min_votes: int = 0
    vote_baseline: float = 0.0


@dataclass(frozen=True)
class Exchange:
    code: str
    timezone: str
    market_close: time
    currency: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class Ticker:
    symbol: str
    name: str
    exchange: Exchange
    keywords: tuple[str, ...]
    search: tuple[str, ...]
    news_query: str


@dataclass(frozen=True)
class Config:
    raw_dir: Path
    processed_dir: Path
    reports_dir: Path
    tickers: tuple[Ticker, ...]
    ini: configparser.ConfigParser
    mock: bool = False

    @property
    def lookback_days(self) -> int:
        return self.ini.getint("pipeline", "lookback_days")

    @property
    def price_history_days(self) -> int:
        return self.ini.getint("pipeline", "price_history_days")

    @property
    def rolling_window(self) -> int:
        return self.ini.getint("pipeline", "rolling_window")

    @property
    def direction_threshold(self) -> float:
        return self.ini.getfloat("sentiment", "direction_threshold")

    @property
    def exchanges(self) -> list[Exchange]:
        return list({t.exchange.code: t.exchange for t in self.tickers}.values())


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def load_config(
    mock: bool = False,
    only: list[str] | None = None,
    ini_path: Path = BASE_DIR / "settings.ini",
) -> Config:
    """Read settings.ini. Mock runs get their own sub-folders so that sample data
    can never be mixed with, or mistaken for, real data."""
    ini = configparser.ConfigParser(interpolation=None)
    if not ini.read(ini_path, encoding="utf-8"):
        raise FileNotFoundError(f"Missing configuration file: {ini_path}")

    def source(key: str) -> Source:
        s = ini[f"source:{key}"]
        return Source(key, s["kind"], s["label"], s["actor_id"], s.getint("max_items"),
                      _split(s.get("channels", "")), s.getint("min_votes", 0),
                      s.getfloat("vote_baseline", 0.0))

    tickers = []
    for section in (s for s in ini.sections() if s.startswith("exchange:")):
        ex = ini[section]
        exchange = Exchange(
            code=section.split(":", 1)[1],
            timezone=ex["timezone"],
            market_close=time.fromisoformat(ex["market_close"]),
            currency=ex["currency"],
            sources=tuple(source(k) for k in _split(ex["social_sources"])),
        )
        for symbol in _split(ex["tickers"]):
            t = ini[f"ticker:{symbol}"]
            tickers.append(Ticker(symbol, t["name"], exchange, _split(t["keywords"]),
                                  _split(t.get("search", "")), t["news_query"]))

    if only:
        unknown = set(only) - {t.symbol for t in tickers}
        if unknown:
            raise ValueError(f"Unknown ticker(s), not in settings.ini: {sorted(unknown)}")
        tickers = [t for t in tickers if t.symbol in only]

    dirs = []
    for key in ("raw_dir", "processed_dir", "reports_dir"):
        path = BASE_DIR / ini["paths"][key]  # an absolute path in the ini also works
        dirs.append(path / "mock" if mock else path)
        dirs[-1].mkdir(parents=True, exist_ok=True)
    return Config(*dirs, tickers=tuple(tickers), ini=ini, mock=mock)


def load_api_keys() -> dict[str, str]:
    """Return APIFY_TOKEN and EXA_API_KEY, or stop with instructions. Never logs values."""
    load_dotenv(BASE_DIR / ".env")
    keys = {name: (os.getenv(name) or "").strip() for name in ("APIFY_TOKEN", "EXA_API_KEY")}
    missing = [n for n, v in keys.items()
               if not v or any(m in v.lower() for m in PLACEHOLDER_MARKERS)]
    if missing:
        raise RuntimeError(
            f"{' and '.join(missing)} not set. Copy .env.example to .env and fill in the "
            "keys, or run `python main.py --mock` to use sample data."
        )
    return keys
