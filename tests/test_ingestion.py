"""Parsing, using the record shapes documented by each Apify actor."""
import json
from types import SimpleNamespace

import apify_client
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
          "created_at": "2026-12-08T03:00:00Z", "thread_url": "https://lihkg.com/thread/9"},
         {"thread_id": "10", "title": "今晚食咩", "created_at": "2026-12-08T03:00:00Z"}]
TELEGRAM = [{"rowType": "channel", "title": "Feed", "channelUsername": "Jin10Data", "subscribers": 11900},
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
    (p,) = ingestion.normalise_posts(TELEGRAM, t, source(t, "telegram"))
    assert (p["id"], p["author_followers"], p["likes"]) == ("telegram_hk:jin10data/5", 11900, 7)


def test_fetch_social_caches_raw_then_merges(cfg, ticker, monkeypatch):
    calls = []

    class FakeApify:
        def __init__(self, token): pass
        def actor(self, actor_id):
            self.actor_id = actor_id
            return self
        def call(self, **kw):
            calls.append((self.actor_id, kw))
            return SimpleNamespace(default_dataset_id="d", status="SUCCEEDED")
        def dataset(self, _):
            return self
        def iterate_items(self):
            return iter(LIHKG if "lihkg" in self.actor_id else TELEGRAM)

    monkeypatch.setattr(apify_client, "ApifyClient", FakeApify)
    t = ticker("0700.HK")
    ingestion.fetch_social(cfg, t, "tok")
    ingestion.fetch_social(cfg, t, "tok")  # the same posts again must not duplicate
    assert len(ingestion.read_json(ingestion.social_path(cfg, t))) == 2
    assert list((cfg.raw_dir / "api_responses").glob("0700.HK_lihkg_*.json"))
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
    monkeypatch.setattr(ingestion, "fetch_social", boom)
    monkeypatch.setattr(ingestion, "fetch_prices", lambda c, t: done.append(t.symbol))
    monkeypatch.setattr(ingestion, "fetch_news", lambda *_: None)
    problems = ingestion.run_ingestion(cfg, {"APIFY_TOKEN": "a", "EXA_API_KEY": "b"})
    assert len(done) == len(problems) == 10


def test_missing_or_placeholder_keys_are_rejected(monkeypatch):
    monkeypatch.setattr(config_loader, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("APIFY_TOKEN", "your_apify_token_here")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="APIFY_TOKEN and EXA_API_KEY"):
        config_loader.load_api_keys()


def test_assignment_scope(cfg):
    for e in cfg.exchanges:
        assert len({s.kind for s in e.sources}) == 2
        assert sum(t.exchange.code == e.code for t in cfg.tickers) == 5
