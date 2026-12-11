"""Parsing, using the record shapes documented by each Apify actor."""
import json
from types import SimpleNamespace

import exa_py
import pytest

from src import config_loader, ingestion


@pytest.mark.parametrize("text, symbol, expected", [
    ("https://n.news.naver.com/article/1 삼성전자 상승", "035420.KS", False),
    ("네이버 신고가", "035420.KS", True),
    ("Malaysia AIAs", "1299.HK", False),
    ("AIA回購", "1299.HK", True),
    ("手機賣1299元", "1299.HK", False),
    ("$0700 to the moon", "0700.HK", True),
    ("raised $700 million", "0700.HK", False),
    ("融资9988.5万", "0700.HK", False),
])
def test_mentions(ticker, text, symbol, expected):
    assert ingestion.mentions(text, ticker(symbol).keywords) is expected


NAVER = [{"type": "post", "postId": "1", "title": "가자", "text": "매수", "writtenAt": "2026-12-08T15:29:55+09:00",
          "views": 30, "likes": 1, "isHolderVerified": True, "url": "https://m.stock.naver.com/1"},
         {"type": "notice", "code": "invalid_input", "message": "x"}]
LIHKG = [{"thread_id": "9", "title": "騰訊大升", "content": None, "own_text": None, "like_count": 4, "reply_count": 12,
          "created_at": "2026-12-08T03:00:00Z", "category": "財經台", "thread_url": "https://lihkg.com/thread/9"},
         {"thread_id": "10", "title": "今晚食咩", "category": "財經台", "created_at": "2026-12-08T03:00:00Z"},
         {"thread_id": "11", "title": "騰訊電競", "category": "遊戲台", "created_at": "2026-12-08T03:00:00Z"}]
AASTOCKS = [{"news_id": "N1", "time_hkt": "202612111756", "title": "加倉騰訊", "snippet": "", "path": "/tc/x",
             "recommend": 12, "bullish": 15, "bearish": 5},
            {"news_id": "N2", "time_hkt": "202612111800", "title": "少人投票", "recommend": 0, "bullish": 2, "bearish": 0}]
TELEGRAM = [{"rowType": "profile", "title": "Feed", "username": "Jin10Data", "subscribers": 11900},
            {"rowType": "message", "messageId": 5, "channelUsername": "jin10data", "channelTitle": "Feed",
             "date": "2026-12-08T02:00:00+00:00", "text": "腾讯控股涨超3%", "views": 900, "totalReactions": 7},
            {"rowType": "message", "messageId": 6, "channelUsername": "jin10data", "date": "2026-12-08T02:00:00+00:00",
             "text": None, "views": 1}]


def source(t, kind):
    return next(s for s in t.exchange.sources if s.kind == kind)


def test_normalise_each_source(ticker):
    t = ticker("005930.KS")
    (p,) = ingestion.normalise_posts(NAVER, t, source(t, "naver"))
    assert (p["id"], p["likes"], p["views"], p["holder_verified"]) == ("naver:1", 1, 30, True)
    t = ticker("0700.HK")
    (p,) = ingestion.normalise_posts(LIHKG, t, source(t, "lihkg"))
    assert (p["text"], p["likes"], p["replies"]) == ("騰訊大升", 4, 12)
    voted, few = ingestion.normalise_posts(AASTOCKS, t, source(t, "aastocks"))
    assert (voted["crowd_vote"], voted["likes"], voted["timestamp"]) == (0.5, 32, "2026-12-11T17:56:00+08:00")
    assert few["crowd_vote"] is None  # too few votes to trust
    (p,) = ingestion.normalise_posts(TELEGRAM, t, source(t, "telegram"))
    assert (p["id"], p["author_followers"], p["likes"]) == ("telegram_hk:jin10data/5", 11900, 7)


def test_fetch_social_caches_raw_then_merges(cfg, ticker):
    calls = []

    class FakeApify:
        def __init__(self, token): pass
        def actor(self, actor_id):
            self.actor_id = actor_id
            return self
        def call(self, **kw):
            calls.append((self.actor_id, kw))
            return SimpleNamespace(default_dataset_id="d", status="SUCCEEDED", status_message="")
        def dataset(self, _):
            return self
        def iterate_items(self):
            return iter(LIHKG if "lihkg" in self.actor_id else TELEGRAM if "telegram" in self.actor_id else [])

    t, problems = ticker("0700.HK"), []
    for _ in range(2):  # the same posts again must not duplicate
        for s in t.exchange.sources:
            problems += ingestion.fetch_social(cfg, t.exchange, s, FakeApify("tok"))
    assert len(ingestion.read_json(ingestion.social_path(cfg, t))) == 2
    assert list((cfg.raw_dir / "api_responses").glob("lihkg_0700.HK_*.json"))
    assert len(problems) == 10 and "aastocks_0700.HK: scrape ended SUCCEEDED with 0 items" in problems[0]
    assert all(kw["max_total_charge_usd"] > 0 for _, kw in calls)
    assert "tok" not in json.dumps([kw["run_input"] for _, kw in calls])


def test_fetch_news_drops_undated_and_unrelated(cfg, ticker, monkeypatch):
    def result(url, date, title):
        return SimpleNamespace(url=url, published_date=date, title=title, text="")

    class FakeExa:
        def __init__(self, key): pass
        def search(self, query, **kw):
            assert kw["start_published_date"].endswith("Z")
            return SimpleNamespace(results=[result("a", "2026-12-08T00:00:00.000Z", "Tencent beats"),
                                            result("b", None, "Tencent undated"),
                                            result("c", "2026-12-08T00:00:00.000Z", "Weather")])

    monkeypatch.setattr(exa_py, "Exa", FakeExa)
    t = ticker("0700.HK")
    ingestion.fetch_news(cfg, t, "key")
    assert [n["id"] for n in ingestion.read_json(ingestion.news_path(cfg, t))] == ["a"]


def test_one_failing_source_does_not_stop_the_run(cfg, monkeypatch):
    def boom(*_):
        raise RuntimeError("429 rate limited")
    done = []
    monkeypatch.setattr(ingestion, "run_actor", boom)
    monkeypatch.setattr(ingestion, "fetch_prices", lambda c, t: done.append(t.symbol))
    monkeypatch.setattr(ingestion, "fetch_news", boom)
    problems = ingestion.run_ingestion(cfg, {"APIFY_TOKEN": "a", "EXA_API_KEY": "b"})
    # 10 news + 5 AAStocks + 5 LIHKG + 5 Naver + 3 and 5 Telegram channels
    assert len(done) == 10 and len(problems) == 33


def test_missing_or_placeholder_keys_are_rejected(monkeypatch):
    monkeypatch.setattr(config_loader, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("APIFY_TOKEN", "your_apify_token_here")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="APIFY_TOKEN and EXA_API_KEY"):
        config_loader.load_api_keys()


def test_assignment_scope(cfg):
    for e in cfg.exchanges:
        assert len({s.kind for s in e.sources}) >= 2
        assert sum(t.exchange.code == e.code for t in cfg.tickers) == 5
