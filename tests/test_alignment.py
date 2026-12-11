"""No look-ahead: text must never reach a session that closed before it was published."""
from datetime import datetime, time, timezone

import numpy as np
import pandas as pd
import pytest

from src import ingestion, processing, sentiment, technicals
from src.mock_data import write_mock_data

# Fri 4 Dec, Mon 7, Tue 8, [Wed 9 closed], Thu 10
SESSIONS = pd.DatetimeIndex(["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-10"])


def place(local, tz="Asia/Hong_Kong", close=time(16, 0)):
    ts = pd.Series([pd.Timestamp(local, tz=tz).tz_convert("UTC")])
    row = processing.align_to_sessions(ts, tz, close, SESSIONS).iloc[0]
    return (None if pd.isna(row["effective_date"]) else f"{row['effective_date']:%m-%d}"), row["status"]


@pytest.mark.parametrize("local, expected", [
    ("2026-12-07 10:00", ("12-07", "aligned")),
    ("2026-12-07 16:00:00", ("12-07", "aligned")),
    ("2026-12-07 16:00:01", ("12-08", "aligned")),
    ("2026-12-04 18:00", ("12-07", "aligned")),   # Friday evening
    ("2026-12-05 12:00", ("12-07", "aligned")),   # Saturday
    ("2026-12-08 20:00", ("12-10", "aligned")),   # evening before a holiday
    ("2026-12-09 11:00", ("12-10", "aligned")),   # on the holiday
    ("2026-12-10 17:00", ("12-11", "pending")),
    ("2026-12-12 09:00", ("12-14", "pending")),   # Saturday, next bar unknown
    ("2026-12-01 09:00", (None, "too_old")),
])
def test_hkex_sessions(local, expected):
    assert place(local) == expected


def test_krx_closes_half_an_hour_earlier():
    assert place("2026-12-07 15:45", "Asia/Seoul", time(15, 30)) == ("12-08", "aligned")
    assert place("2026-12-07 15:45") == ("12-07", "aligned")


def test_date_only_news_waits_for_the_next_session():
    ts = processing.to_utc(pd.Series(["2026-12-07T00:00:00.000Z", "2026-12-07T01:00:00.000Z", "junk", None]))
    fixed = processing.end_of_day_if_date_only(ts, "Asia/Hong_Kong")
    out = processing.align_to_sessions(fixed, "Asia/Hong_Kong", time(16), SESSIONS)
    assert list(out["effective_date"].dt.strftime("%m-%d"))[:2] == ["12-08", "12-07"]
    assert list(out["status"])[2:] == ["invalid", "invalid"]


def test_mixed_offsets_become_utc():
    ts = processing.to_utc(pd.Series(["2026-12-07T15:29:55+09:00", "2026-12-07T06:29:55.123Z", "2026-12-07T06:29:55"]))
    assert ts.notna().all() and set(ts.dt.hour) == {6}


def run_features(cfg, posts=None):
    prices, cached, news = ingestion.load_raw(cfg)
    posts = cached if posts is None else posts
    posts = processing.align(cfg, posts, "timestamp", prices)
    news = processing.align(cfg, news, "published_date", prices, date_only=True)
    posts, news, _ = sentiment.score_all(cfg, posts, news, "lexicon")
    return technicals.build_features(cfg, prices, sentiment.daily_features(cfg, posts, news)), posts


def test_every_aligned_post_precedes_its_session_close(cfg):
    write_mock_data(cfg)
    _, posts = run_features(cfg)
    for t in cfg.tickers:
        p = posts[(posts["ticker"] == t.symbol) & (posts["status"] == "aligned")]
        close = (p["effective_date"] + pd.Timedelta(hours=t.exchange.market_close.hour,
                                                    minutes=t.exchange.market_close.minute)
                 ).dt.tz_localize(t.exchange.timezone)
        assert len(p) and (p["timestamp_utc"] <= close + pd.Timedelta(seconds=59)).all()


def test_changing_the_future_does_not_change_past_features(cfg):
    write_mock_data(cfg)
    before, _ = run_features(cfg)
    cut = pd.Timestamp("2026-12-08")
    for t in cfg.tickers:
        path = ingestion.price_path(cfg, t)
        df = pd.read_csv(path, index_col="Date", parse_dates=True)
        df.loc[df.index > cut, ["Open", "High", "Low", "Close"]] *= 3
        df.to_csv(path)
    _, posts, _ = ingestion.load_raw(cfg)
    late = processing.to_utc(posts["timestamp"]) > pd.Timestamp("2026-12-08 08:00", tz="UTC")
    posts.loc[late, "text"] = "폭락 slump 大跌"
    after, _ = run_features(cfg, posts)
    cols = [c for c in before.columns if not c.startswith("target")]
    past = before["date"] <= cut
    pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols])
    assert not np.allclose(before.loc[~past, "close"], after.loc[~past, "close"])


def test_unfinished_bar_is_dropped(cfg, ticker):
    days = pd.DatetimeIndex(["2026-12-10", "2026-12-11"], tz="Asia/Hong_Kong")
    raw = pd.DataFrame(1.0, index=days, columns=pd.MultiIndex.from_product([ingestion.PRICE_COLUMNS, ["0700.HK"]]))
    clean = lambda h, m: ingestion.clean_prices(raw, ticker("0700.HK"), datetime(2026, 12, 11, h, m, tzinfo=timezone.utc), 30)
    assert len(clean(6, 0)) == 1      # 14:00 in Hong Kong
    assert len(clean(8, 29)) == 1     # closed, but not settled
    done = clean(8, 30)
    assert list(done.index.strftime("%Y-%m-%d")) == ["2026-12-10", "2026-12-11"]
    assert list(done.columns) == ingestion.PRICE_COLUMNS


def test_capped_sources_are_flagged_with_a_daily_rate(cfg, ticker):
    t = ticker("005930.KS")
    naver, telegram = t.exchange.sources
    end = pd.Timestamp("2026-12-11 09:00", tz="UTC")
    rows = [{"ticker": t.symbol, "source_key": naver.key, "id": f"naver:{i}",
             "timestamp_utc": end - pd.Timedelta(hours=12 * i / (naver.max_items - 1))} for i in range(naver.max_items)]
    rows += [{"ticker": t.symbol, "source_key": telegram.key, "id": f"telegram_kr:chan{i % 5}/{i}",
              "timestamp_utc": end - pd.Timedelta(hours=i)} for i in range(50)]  # 10 per channel: below the limit
    cov = processing.source_coverage(cfg, pd.DataFrame(rows)).set_index(["ticker", "source"]).loc[t.symbol]
    assert list(cov["capped"]) == [True, False]
    assert cov["posts_per_day"].iloc[0] == pytest.approx(2 * naver.max_items)
    assert cov["days_covered"].iloc[0] == pytest.approx(0.5)


def test_blank_last_bar_is_repaired_only_from_a_closing_quote(ticker):
    t = ticker("0700.HK")
    days = pd.DatetimeIndex(["2026-12-10", "2026-12-11"], tz="Asia/Hong_Kong")
    raw = pd.DataFrame({"Open": [1.0, np.nan], "High": [1.0, np.nan], "Low": [1.0, np.nan], "Close": [1.0, np.nan],
                        "Volume": [5, 6]}, index=days)
    quote = lambda when: {"open": 2.0, "high": 4.0, "low": 1.5, "close": 3.0, "time": pd.Timestamp(when, tz="Asia/Hong_Kong")}
    assert ingestion.repair_last_bar(raw, t, quote("2026-12-11 16:08"))["Close"].iloc[-1] == 3.0
    for stale in ("2026-12-11 15:10", "2026-12-10 16:08"):
        assert np.isnan(ingestion.repair_last_bar(raw, t, quote(stale))["Close"].iloc[-1])


@pytest.mark.parametrize("now_utc, last, missing", [
    ("2026-12-11 16:00", "2026-12-10", "2026-12-11"),
    ("2026-12-11 16:00", "2026-12-11", None),
    ("2026-12-11 06:00", "2026-12-10", None),   # the market is still open
    ("2026-12-13 03:00", "2026-12-11", None),   # Sunday
    ("2026-12-14 01:00", "2026-12-11", None),   # Monday morning
])
def test_missing_session_is_noticed(ticker, now_utc, last, missing):
    got = ingestion.missing_session(pd.Timestamp(last), ticker("0700.HK"), pd.Timestamp(now_utc, tz="UTC"), 30)
    assert got == (pd.Timestamp(missing) if missing else None)
