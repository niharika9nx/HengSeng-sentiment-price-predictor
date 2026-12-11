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

from .config_loader import Config, Exchange, Source, Ticker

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


def repair_last_bar(df: pd.DataFrame, t: Ticker, quote: dict) -> pd.DataFrame:
    """Fill a blank newest bar from the exchange quote.

    Yahoo sometimes publishes the day's row with empty prices for hours after the close,
    while its quote already has the official one. The quote is used only if it was taken
    on that same date and at or after the market close."""
    if df.empty or not pd.isna(df["Close"].iloc[-1]):
        return df
    values = [quote.get(k) for k in ("open", "high", "low", "close")]
    quoted_at = pd.Timestamp(quote["time"]).tz_convert(t.exchange.timezone)
    if (quoted_at.date() == df.index[-1].date() and quoted_at.time() >= t.exchange.market_close
            and all(v is not None and v > 0 for v in values)):
        df = df.copy()
        df.loc[df.index[-1], ["Open", "High", "Low", "Close"]] = values
        log.info("%s: blank %s bar filled from the closing quote", t.symbol, df.index[-1].date())
    return df


def missing_session(last_bar: pd.Timestamp, t: Ticker, now_utc: datetime, settle_minutes: int):
    """The newest weekday that should have a bar by now but does not, else None."""
    now_local = pd.Timestamp(now_utc).tz_convert(t.exchange.timezone)
    final_at = pd.Timestamp.combine(now_local.date(), t.exchange.market_close).tz_localize(
        t.exchange.timezone) + pd.Timedelta(minutes=settle_minutes)
    day = pd.Timestamp(now_local.date()) - pd.Timedelta(days=0 if now_local >= final_at else 1)
    expected = pd.offsets.BDay().rollback(day)
    return expected if last_bar < expected else None


def fetch_prices(cfg: Config, t: Ticker) -> list[str]:
    import yfinance as yf

    handle = yf.Ticker(t.symbol)
    raw = handle.history(period=f"{cfg.price_history_days}d", interval="1d", auto_adjust=True)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no bars for {t.symbol}")
    if pd.isna(raw["Close"].iloc[-1]):
        q, meta = handle.fast_info, handle.history_metadata
        raw = repair_last_bar(raw, t, {"open": q.open, "high": q.day_high, "low": q.day_low,
                                       "close": q.last_price, "time": meta["regularMarketTime"]})
    now, settle = datetime.now(timezone.utc), cfg.ini.getint("pipeline", "bar_settle_minutes")
    df = clean_prices(raw, t, now, settle)
    df.to_csv(price_path(cfg, t), date_format="%Y-%m-%d")
    log.info("%s: %d daily bars, last %s", t.symbol, len(df), df.index[-1].date())
    gap = missing_session(df.index[-1], t, now, settle)
    return [f"{t.symbol}: no price bar for {gap.date()} (a holiday, or late data). The prediction may be "
            "for a session that is already over"] if gap is not None else []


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


# Runs inside Apify. Each item is one headline plus the readers' votes on it.
AASTOCKS_PAGE_FUNCTION = """
async function pageFunction({ $, request }) {
  const votes = (el, name) => parseInt($(el).find('.' + name + ' .value').first().text().replace(/\\D/g, '') || '0', 10);
  return $('div[ref]').has('.div_VoteTotal').map((_, el) => ({
    news_id: $(el).attr('ref'),
    time_hkt: $(el).find('.div_VoteTotal').attr('data-nt'),
    title: $(el).find('.newshead4 a').first().text().trim(),
    snippet: $(el).find('.newscontent4').first().text().trim(),
    path: $(el).find('.newshead4 a').first().attr('href'),
    recommend: votes(el, 'divRecommend'), bullish: votes(el, 'divBullish'), bearish: votes(el, 'divBearish'),
  })).get();
}
"""


def actor_input(cfg: Config, t: Ticker, s: Source) -> dict:
    """Input for the sources that are scraped one ticker at a time."""
    since = datetime.now(ZoneInfo(t.exchange.timezone)) - timedelta(days=cfg.lookback_days)
    if s.kind == "lihkg":
        return {"mode": "search", "keywords": list(t.search), "order": "desc_create_time",
                "dateFrom": f"{cfg.lookback_days}d", "maxItems": s.max_items}
    if s.kind == "naver":
        return {"stocks": [t.symbol.split(".")[0]], "dateFrom": since.strftime("%Y-%m-%d"),
                "maxResults": s.max_items}
    if s.kind == "aastocks":
        code = t.symbol.split(".")[0].zfill(5)
        return {"startUrls": [{"url": f"https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{code}/0/hk-stock-news/1"}],
                "pageFunction": AASTOCKS_PAGE_FUNCTION, "maxRequestsPerCrawl": 1,
                "proxyConfiguration": {"useApifyProxy": True}}
    raise ValueError(f"Unknown source kind: {s.kind}")


def telegram_input(cfg: Config, channel: str, keywords: list[str], s: Source) -> dict:
    return {"channels": [channel], "keywords": keywords, "lastNDays": cfg.lookback_days,
            "maxMessages": s.max_items, "includeChannelInfo": True}


def _post(t: Ticker, s: Source, post_id, timestamp, text, **extra) -> dict:
    record = {
        "id": f"{s.key}:{post_id}", "ticker": t.symbol, "source": s.label, "source_key": s.key,
        "timestamp": timestamp, "text": (text or "").strip(),
        # None means "this source does not publish it"; it is weighted as 0 later.
        "likes": None, "reposts": None, "views": None, "author_followers": None,
        "replies": None, "holder_verified": None, "crowd_vote": None, "url": None,
    }
    record.update(extra)
    return record


def normalise_posts(items: list[dict], t: Ticker, s: Source) -> list[dict]:
    """Map each actor's own output fields onto one common post schema."""
    posts = []
    if s.kind == "aastocks":
        for i in items:
            if i.get("news_id") and i.get("time_hkt"):
                bull, bear = i.get("bullish") or 0, i.get("bearish") or 0
                total = bull + bear + (i.get("recommend") or 0)
                posts.append(_post(
                    t, s, i["news_id"], pd.to_datetime(i["time_hkt"], format="%Y%m%d%H%M").tz_localize("Asia/Hong_Kong").isoformat(),
                    f"{i.get('title') or ''}\n{i.get('snippet') or ''}", likes=total,
                    # What readers voted beats guessing the tone from the headline.
                    crowd_vote=(bull - bear) / (bull + bear) if bull + bear >= s.min_votes else None,
                    url=f"https://www.aastocks.com{i['path']}" if i.get("path") else None))
    elif s.kind == "lihkg":
        for i in items:
            # Other boards are noise: "中移動" there is mostly people comparing phone plans.
            if i.get("thread_id") and i.get("category") == "財經台":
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


def run_actor(cfg: Config, client, actor_id: str, run_input: dict, tag: str) -> tuple[list[dict], list[str]]:
    """Run one actor, save its untouched output, and report anything suspicious."""
    run = client.actor(actor_id).call(
        run_input=run_input,
        max_total_charge_usd=Decimal(cfg.ini["apify"]["max_charge_usd_per_run"]),
        run_timeout=timedelta(seconds=cfg.ini.getint("apify", "run_timeout_secs")),
        # Least privilege: no actor here needs access to the rest of the Apify account.
        force_permission_level="LIMITED_PERMISSIONS",
        logger=None,
    )
    if run is None:
        raise RuntimeError(f"{actor_id} did not return a run")
    items = list(client.dataset(run.default_dataset_id).iterate_items())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(cfg.raw_dir / "api_responses" / f"{tag}_{stamp}.json", items)

    # A run stopped by the spending cap or timeout still has usable items, and a run that
    # "succeeded" may have found nothing. Neither should pass silently.
    status = str(getattr(run.status, "value", run.status))
    message = getattr(run, "status_message", None) or ""
    problems = []
    if status != "SUCCEEDED" or not items:
        problems.append(f"{tag}: scrape ended {status} with {len(items)} items. {message}".strip())
    elif message:
        log.info("%s: %s", tag, message)
    return items, problems


def fetch_social(cfg: Config, exchange: Exchange, s: Source, client) -> list[str]:
    tickers = [t for t in cfg.tickers if t.exchange.code == exchange.code]
    problems = []

    def store(t: Ticker, items: list[dict], origin: str) -> None:
        posts = normalise_posts(items, t, s)
        total = merge_records(social_path(cfg, t), posts)
        log.info("%s / %s: %d relevant posts (cache: %d)", t.symbol, origin, len(posts), total)

    # Telegram: read each channel once for all tickers. The actor stops early when few
    # messages match, so a shared keyword list reads further back and costs less.
    units = [(c, None) for c in s.channels] if s.kind == "telegram" else [(None, t) for t in tickers]
    for channel, t in units:
        if s.kind == "lihkg" and not t.search:
            continue
        tag = f"{s.key}_{channel or t.symbol}"
        try:
            run_input = (telegram_input(cfg, channel, [k for x in tickers for k in x.keywords], s)
                         if channel else actor_input(cfg, t, s))
            items, notes = run_actor(cfg, client, s.actor_id, run_input, tag)
            if s.kind == "lihkg" and not items:
                # The actor words a search without hits as a failure, so say what it can mean.
                notes = [f"{tag}: no matching thread titles in the last {cfg.lookback_days} days, or LIHKG refused the request"]
            problems += notes
            for each in (tickers if channel else [t]):
                store(each, items, f"{s.label} {channel}" if channel else s.label)
        except Exception as exc:  # third-party clients raise many unrelated types
            log.error("%s: fetch failed (%s: %s)", tag, type(exc).__name__, exc)
            problems.append(f"{tag}: fetch failed ({type(exc).__name__}); cached data used if present")
    return problems


# ------------------------------------------------------------------------ news
def fetch_news(cfg: Config, t: Ticker, api_key: str) -> list[str]:
    """Search in separate time windows. One search over ten days returns mostly the last two."""
    from exa_py import Exa

    client, opts, raw = Exa(api_key), cfg.ini["exa"], {}
    iso = "%Y-%m-%dT%H:%M:%S.000Z"
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=cfg.lookback_days)
    while start < now:
        end = min(start + timedelta(days=opts.getint("window_days")), now)
        response = client.search(
            t.news_query, type="auto", category="news", num_results=opts.getint("num_results"),
            start_published_date=start.strftime(iso), end_published_date=end.strftime(iso),
            contents={"text": {"max_characters": opts.getint("max_characters")}},
        )
        for r in response.results:
            raw[r.url] = {"id": r.url, "ticker": t.symbol, "published_date": r.published_date,
                          "title": r.title, "text": r.text, "url": r.url}
        start = end
    write_json(cfg.raw_dir / "api_responses" / f"exa_{t.symbol}_{now:%Y%m%dT%H%M%SZ}.json", list(raw.values()))
    # An article without a date cannot be placed in time, so it cannot be used safely.
    news = [r for r in raw.values() if r["published_date"]
            and mentions(f"{r['title']} {r['text']}", t.keywords + (t.name,))]
    total = merge_records(news_path(cfg, t), news)
    log.info("%s / Exa: %d results, %d relevant (cache: %d)", t.symbol, len(raw), len(news), total)
    return [] if news else [f"{t.symbol}: no relevant news found"]


# ---------------------------------------------------------------- orchestration
def run_ingestion(cfg: Config, keys: dict[str, str]) -> list[str]:
    """Fetch everything. One failing source never stops the others: the pipeline
    continues on cached data, and the problem is returned so the report can show it."""
    from apify_client import ApifyClient

    problems = []
    for t in cfg.tickers:
        for label, job in (("prices", lambda: fetch_prices(cfg, t)),
                           ("news", lambda: fetch_news(cfg, t, keys["EXA_API_KEY"]))):
            try:
                problems += job() or []
            except Exception as exc:
                log.error("%s: %s fetch failed (%s: %s)", t.symbol, label, type(exc).__name__, exc)
                problems.append(f"{t.symbol}: {label} fetch failed ({type(exc).__name__}); cached data used if present")
    client = ApifyClient(keys["APIFY_TOKEN"])
    for exchange in cfg.exchanges:
        for s in exchange.sources:
            problems += fetch_social(cfg, exchange, s, client)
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
                 "views", "author_followers", "replies", "holder_verified", "crowd_vote", "url"]
    news_cols = ["id", "ticker", "published_date", "title", "text", "url"]
    return prices, pd.DataFrame(posts, columns=post_cols), pd.DataFrame(news, columns=news_cols)
