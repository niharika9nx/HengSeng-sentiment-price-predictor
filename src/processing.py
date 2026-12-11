"""Step 2: place every post and article in the trading session that could have known it.

The rule: text published after a session's close belongs to the next session. A
prediction made at the close of session t therefore only ever sees text from <= t.
"""
from __future__ import annotations

from datetime import time

import pandas as pd

from .config_loader import Config


def to_utc(values: pd.Series) -> pd.Series:
    """Parse mixed ISO timestamps to aware UTC. Unparseable values become NaT."""
    return pd.to_datetime(values, utc=True, errors="coerce", format="ISO8601")


def end_of_day_if_date_only(ts_utc: pd.Series, tz: str) -> pd.Series:
    """Treat an exact 00:00:00 UTC stamp as "some time that day".

    Exa often knows only the date. Read literally, midnight UTC is 08:00 in Hong Kong,
    so an article from that evening would leak into the same day's session. Assuming the
    last second of the local day is the safe choice: it can only delay an article."""
    date_only = ts_utc.notna() & (ts_utc == ts_utc.dt.normalize())
    end_of_day = (ts_utc.dt.tz_localize(None) + pd.Timedelta(hours=23, minutes=59, seconds=59)
                  ).dt.tz_localize(tz).dt.tz_convert("UTC")
    return ts_utc.where(~date_only, end_of_day)


def align_to_sessions(ts_utc: pd.Series, tz: str, close: time, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Return local_time, effective_date and status for each UTC timestamp.

    `sessions` are the dates that really have a price bar, so weekends, public holidays
    and typhoon closures are all handled without a holiday calendar. status is:
      aligned  effective_date is a known session
      pending  the session has not closed yet; kept for a later run, not used now
      too_old  published before the price history starts
      invalid  no usable timestamp"""
    local = ts_utc.dt.tz_convert(tz)
    day = local.dt.tz_localize(None).dt.normalize()
    after_close = local.dt.time > close
    earliest = day + pd.to_timedelta(after_close.astype(int), unit="D")

    out = pd.DataFrame({"local_time": local, "effective_date": pd.NaT, "status": "invalid"}, index=ts_utc.index)
    out["effective_date"] = out["effective_date"].astype("datetime64[ns]")
    sessions = sessions.sort_values()
    for i, d in earliest.items():
        if pd.isna(ts_utc[i]):
            continue
        pos = sessions.searchsorted(d)  # first session on or after d
        if d < sessions[0]:
            out.loc[i, "status"] = "too_old"
        elif pos < len(sessions):
            out.loc[i, ["effective_date", "status"]] = [sessions[pos], "aligned"]
        else:
            # Best guess (next weekday). The real session is known once its bar exists.
            out.loc[i, ["effective_date", "status"]] = [pd.offsets.BDay().rollforward(d), "pending"]
    return out


def align(cfg: Config, frame: pd.DataFrame, time_col: str, prices: dict[str, pd.DataFrame],
          date_only: bool = False) -> pd.DataFrame:
    """Add timestamp_utc, local_time, effective_date and status columns."""
    parts = []
    for t in cfg.tickers:
        sub = frame[frame["ticker"] == t.symbol].copy()
        if sub.empty:
            continue
        ts = to_utc(sub[time_col])
        if date_only:
            ts = end_of_day_if_date_only(ts, t.exchange.timezone)
        aligned = align_to_sessions(ts, t.exchange.timezone, t.exchange.market_close, prices[t.symbol].index)
        sub["timestamp_utc"] = ts
        sub["local_time"] = aligned["local_time"].astype(str)  # exchanges differ in time zone
        sub["effective_date"] = aligned["effective_date"]
        sub["status"] = aligned["status"]
        parts.append(sub)
    if not parts:
        return frame.assign(timestamp_utc=pd.Series(dtype="datetime64[ns, UTC]"), local_time="",
                            effective_date=pd.Series(dtype="datetime64[ns]"), status="")
    return pd.concat(parts, ignore_index=True)


def source_coverage(cfg: Config, posts: pd.DataFrame) -> pd.DataFrame:
    """Per ticker and source: how much of the lookback window did we really get?

    Busy boards and channels return only their newest posts. If a limit was hit, the raw
    count says nothing about popularity, so a daily rate is estimated from the time span.
    The limit applies per channel on Telegram and per stock or search elsewhere."""
    rows = []
    for t in cfg.tickers:
        for s in t.exchange.sources:
            own = posts[(posts["ticker"] == t.symbol) & (posts["source_key"] == s.key)].dropna(subset=["timestamp_utc"])
            feed = own["id"].str.split("/").str[0] if s.kind == "telegram" else own["source_key"]
            # A Telegram limit is shared by every ticker of the exchange, so count across them.
            whole = posts[posts["source_key"] == s.key].dropna(subset=["timestamp_utc"]).drop_duplicates("id")
            channel_rows = whole["id"].str.split("/").str[0].value_counts() if s.kind == "telegram" else None
            capped_spans, rate = [], 0.0
            for name, ts in own.groupby(feed)["timestamp_utc"]:
                span = (ts.max() - ts.min()) / pd.Timedelta(days=1)
                returned = len(ts) if channel_rows is None else channel_rows[name]
                capped = returned >= s.max_items and span < cfg.lookback_days - 1
                if capped:
                    capped_spans.append(span)
                rate += len(ts) / (max(span, 1 / 24) if capped else cfg.lookback_days)
            rows.append({"ticker": t.symbol, "source": s.label, "posts": len(own), "capped": bool(capped_spans),
                         "days_covered": min(capped_spans, default=float(cfg.lookback_days)), "posts_per_day": rate})
    return pd.DataFrame(rows)
