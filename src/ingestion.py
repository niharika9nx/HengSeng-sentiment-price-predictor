"""Step 1: collect prices (yfinance), social posts (Apify) and news (Exa).

Every raw API response is written to disk before it is parsed, so a parsing bug or a
re-run never costs API credits twice:

    data/raw_data/{ticker}_prices.csv     daily OHLCV
    data/raw_data/{ticker}_social.json    normalised posts, accumulated across runs
    data/raw_data/{ticker}_news.json      normalised news, accumulated across runs
    data/raw_data/api_responses/          untouched Apify / Exa payloads
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config_loader import Config, Source, Ticker

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
URL_RE = re.compile(r"(?:https?://|www\.)\S+")


# ---------------------------------------------------------------- file helpers
def price_path(cfg: Config, t: Ticker) -> Path:
    return cfg.raw_dir / f"{t.symbol}_prices.csv"


def social_path(cfg: Config, t: Ticker) -> Path:
    return cfg.raw_dir / f"{t.symbol}_social.json"


def news_path(cfg: Config, t: Ticker) -> Path:
    return cfg.raw_dir / f"{t.symbol}_news.json"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def merge_records(path: Path, new: list[dict]) -> int:
    """Add records to a cache file, newest scrape winning on duplicate ids.

    Accumulating matters: busy boards return only their newest posts, so the only way
    to get full day coverage is to keep what earlier runs collected."""
    merged = {r["id"]: r for r in read_json(path)}
    merged.update({r["id"]: r for r in new})
    write_json(path, sorted(merged.values(), key=lambda r: str(r.get("timestamp") or r.get("published_date"))))
    return len(merged)


# ---------------------------------------------------------------------- prices
def clean_prices(df: pd.DataFrame, t: Ticker, now_utc: datetime, settle_minutes: int) -> pd.DataFrame:
    """Flatten columns, use YYYY-MM-DD dates, and drop today's bar if it is not final.

    A half-finished bar has a "Close" that is really the last trade, which would
    corrupt both the features and the training target."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df[PRICE_COLUMNS].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    # The bar's own (exchange-local) calendar date. Converting to UTC would shift it a day back.
    df.index = pd.to_datetime([d.strftime("%Y-%m-%d") for d in df.index])
    df.index.name = "Date"

    now_local = now_utc.astimezone(ZoneInfo(t.exchange.timezone))
    final_at = datetime.combine(now_local.date(), t.exchange.market_close, now_local.tzinfo)
    if now_local < final_at + timedelta(minutes=settle_minutes):
        df = df[df.index < pd.Timestamp(now_local.date())]
    return df


def fetch_prices(cfg: Config, t: Ticker) -> None:
    import yfinance as yf

    raw = yf.download(t.symbol, period=f"{cfg.price_history_days}d", interval="1d",
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no bars for {t.symbol}")
    df = clean_prices(raw, t, datetime.now(timezone.utc),
                      cfg.ini.getint("pipeline", "bar_settle_minutes"))
    df.to_csv(price_path(cfg, t), date_format="%Y-%m-%d")
    log.info("%s: %d daily bars, last %s", t.symbol, len(df), df.index[-1].date())


# ---------------------------------------------------------------------- social
def mentions(text: str, keywords: tuple[str, ...]) -> bool:
    """True if the text names the asset. URLs are ignored (news.naver.com is not NAVER),
    and Latin or numeric keywords must stand alone (AIA must not match "Malaysia")."""
    text = URL_RE.sub(" ", text)
    for kw in keywords:
        if kw.isascii():
            if re.search(rf"(?<![A-Za-z0-9.]){re.escape(kw)}(?![A-Za-z0-9])", text, re.IGNORECASE):
                return True
        elif kw in text:
            return True
    return False


def actor_input(cfg: Config, t: Ticker, s: Source) -> dict:
    since = datetime.now(ZoneInfo(t.exchange.timezone)) - timedelta(days=cfg.lookback_days)
    if s.kind == "lihkg":
        return {"mode": "search", "keywords": list(t.search), "order": "desc_create_time",
                "dateFrom": f"{cfg.lookback_days}d", "maxItems": s.max_items}
    if s.kind == "naver":
        return {"stocks": [t.symbol.split(".")[0]], "dateFrom": since.strftime("%Y-%m-%d"),
                "maxResults": s.max_items}
    if s.kind == "telegram":
        return {"channels": list(s.channels), "keywords": list(t.keywords),
                "lastNDays": cfg.lookback_days, "maxMessages": s.max_items,
                "includeChannelInfo": True}
    raise ValueError(f"Unknown source kind: {s.kind}")


def _post(t: Ticker, s: Source, post_id, timestamp, text, **extra) -> dict:
    record = {
        "id": f"{s.key}:{post_id}", "ticker": t.symbol, "source": s.label, "source_key": s.key,
        "timestamp": timestamp, "text": (text or "").strip(),
        # None means "this source does not publish it"; it is weighted as 0 later.
        "likes": None, "reposts": None, "views": None, "author_followers": None,
        "replies": None, "holder_verified": None, "url": None,
    }
    record.update(extra)
    return record


def normalise_posts(items: list[dict], t: Ticker, s: Source) -> list[dict]:
    """Map each actor's own output fields onto one common post schema."""
    posts = []
    if s.kind == "lihkg":
        for i in items:
            if i.get("thread_id"):
                body = i.get("own_text") or i.get("content") or ""
                posts.append(_post(t, s, i["thread_id"], i.get("created_at"),
                                   f"{i.get('title') or ''}\n{body}", likes=i.get("like_count"),
                                   replies=i.get("reply_count"), url=i.get("thread_url")))
        posts = [p for p in posts if mentions(p["text"], t.keywords + t.search)]
    elif s.kind == "naver":
        # The board belongs to the stock, so no keyword check is needed.
        for i in items:
            if i.get("type") == "post":
                posts.append(_post(t, s, i["postId"], i.get("writtenAt"),
                                   f"{i.get('title') or ''}\n{i.get('text') or ''}",
                                   likes=i.get("likes"), views=i.get("views"),
                                   holder_verified=i.get("isHolderVerified"), url=i.get("url")))
    elif s.kind == "telegram":
        # Channel profile rows carry the subscriber count; message rows do not.
        info = [i for i in items if i.get("rowType") != "message" and i.get("subscribers") is not None]
        subscribers = {str(i.get("channelUsername") or i.get("username") or "").lower(): i["subscribers"]
                       for i in info}
        titles = {i.get("title"): i["subscribers"] for i in info if i.get("title")}
        for i in items:
            if i.get("rowType") == "message":
                channel = i.get("channelUsername") or ""
                followers = subscribers.get(channel.lower(), titles.get(i.get("channelTitle")))
                posts.append(_post(t, s, f"{channel}/{i['messageId']}", i.get("date"), i.get("text"),
                                   likes=i.get("totalReactions"), views=i.get("views"),
                                   author_followers=followers, url=i.get("url")))
        posts = [p for p in posts if mentions(p["text"], t.keywords)]
    return [p for p in posts if p["text"] and p["timestamp"]]


def fetch_social(cfg: Config, t: Ticker, token: str) -> None:
    from apify_client import ApifyClient

    client = ApifyClient(token)
    for s in t.exchange.sources:
        run = client.actor(s.actor_id).call(
            run_input=actor_input(cfg, t, s),
            max_total_charge_usd=Decimal(cfg.ini["apify"]["max_charge_usd_per_run"]),
            run_timeout=timedelta(seconds=cfg.ini.getint("apify", "run_timeout_secs")),
            logger=None,
        )
        if run is None:
            raise RuntimeError(f"{s.actor_id} did not return a run")
        items = list(client.dataset(run.default_dataset_id).iterate_items())
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        write_json(cfg.raw_dir / "api_responses" / f"{t.symbol}_{s.key}_{stamp}.json", items)
        # A run stopped by the spending cap or timeout still has usable items.
        status = str(getattr(run.status, "value", run.status))
        if status != "SUCCEEDED":
            log.warning("%s / %s: run ended %s, keeping its %d items", t.symbol, s.label, status, len(items))
        posts = normalise_posts(items, t, s)
        total = merge_records(social_path(cfg, t), posts)
        log.info("%s / %s: %d items, %d relevant posts (cache: %d)",
                 t.symbol, s.label, len(items), len(posts), total)


# ------------------------------------------------------------------------ news
def fetch_news(cfg: Config, t: Ticker, api_key: str) -> None:
    from exa_py import Exa

    since = datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)
    response = Exa(api_key).search(
        t.news_query, type="auto", category="news",
        num_results=cfg.ini.getint("exa", "num_results"),
        start_published_date=since.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        contents={"text": {"max_characters": cfg.ini.getint("exa", "max_characters")}},
    )
    raw = [{"id": r.url, "ticker": t.symbol, "published_date": r.published_date,
            "title": r.title, "text": r.text, "url": r.url} for r in response.results]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(cfg.raw_dir / "api_responses" / f"{t.symbol}_exa_{stamp}.json", raw)
    # An article without a date cannot be placed in time, so it cannot be used safely.
    news = [r for r in raw if r["published_date"]
            and mentions(f"{r['title']} {r['text']}", t.keywords + (t.name,))]
    total = merge_records(news_path(cfg, t), news)
    log.info("%s / Exa: %d results, %d relevant (cache: %d)", t.symbol, len(raw), len(news), total)


# ---------------------------------------------------------------- orchestration
def run_ingestion(cfg: Config, keys: dict[str, str]) -> list[str]:
    """Fetch everything. One failing source never stops the others: the pipeline
    continues on cached data, and the problem is returned so the report can show it."""
    problems = []
    for t in cfg.tickers:
        for label, job in (
            ("prices", lambda: fetch_prices(cfg, t)),
            ("social", lambda: fetch_social(cfg, t, keys["APIFY_TOKEN"])),
            ("news", lambda: fetch_news(cfg, t, keys["EXA_API_KEY"])),
        ):
            try:
                job()
            except Exception as exc:  # third-party clients raise many unrelated types
                log.error("%s: %s fetch failed (%s: %s)", t.symbol, label, type(exc).__name__, exc)
                problems.append(f"{t.symbol}: {label} fetch failed ({type(exc).__name__}); cached data used if present")
    return problems


def load_raw(cfg: Config) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Read the cache back: prices per ticker, all posts, all news."""
    prices, posts, news = {}, [], []
    for t in cfg.tickers:
        if not price_path(cfg, t).exists():
            raise FileNotFoundError(
                f"No cached prices for {t.symbol}. Run once without --skip-scrape, or use --mock.")
        prices[t.symbol] = pd.read_csv(price_path(cfg, t), index_col="Date", parse_dates=True)
        posts += read_json(social_path(cfg, t))
        news += read_json(news_path(cfg, t))
    post_cols = ["id", "ticker", "source", "source_key", "timestamp", "text", "likes", "reposts",
                 "views", "author_followers", "replies", "holder_verified", "url"]
    news_cols = ["id", "ticker", "published_date", "title", "text", "url"]
    return prices, pd.DataFrame(posts, columns=post_cols), pd.DataFrame(news, columns=news_cols)
