import numpy as np
import pandas as pd
import pytest

from src import model, reporting, sentiment, technicals


def panel(signal: float, seed=0, days=25, tickers=10):
    """Synthetic model matrix where sentiment drives the next return by `signal`."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-11", periods=days)
    frames = []
    for k in range(tickers):
        s = rng.uniform(-1, 1, days)
        nxt = signal * s + rng.normal(0, 0.005, days)
        ret = np.r_[0, nxt[:-1]]
        close = 100 * np.cumprod(1 + ret)
        f = pd.DataFrame({"ticker": f"T{k}", "exchange": "X", "date": dates, "target_date": pd.Series(dates).shift(-1),
                          "close": close, "target_return_next": nxt, "social_mentions": 5, "return_1d": ret,
                          "dist_to_support": .01, "dist_to_resistance": .01, "social_sentiment_weighted": s,
                          "bullish_ratio": .5, "log_mentions": 1.0, "news_sentiment_mean": 0.0})
        f["target_close_next"] = f["close"] * (1 + f["target_return_next"])
        f.loc[days - 1, ["target_return_next", "target_close_next"]] = np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_training_only_uses_outcomes_known_before_the_test_session(cfg):
    oos = model.walk_forward(cfg, panel(0.02), model.FEATURES)
    assert len(oos) == 100 and (oos["train_end"] < oos["date"]).all()


def test_positive_control_finds_a_planted_signal(cfg):
    _, metrics = model.evaluate(cfg, panel(0.02))
    full, price_only, naive = (metrics.iloc[i] for i in range(3))
    assert full["directional_accuracy"] > 0.8
    assert full["mae_pct"] < price_only["mae_pct"] and full["mae_pct"] < naive["mae_pct"]


def test_negative_control_finds_nothing_in_noise(cfg):
    hits = [model.evaluate(cfg, panel(0, seed=s))[1].iloc[0]["directional_accuracy"] for s in range(5)]
    assert 0.4 < np.mean(hits) < 0.6


def test_live_prediction_uses_the_row_without_a_target(cfg):
    p = model.predict_next(cfg, panel(0.02))
    assert len(p) == 10 and (p["date"] == pd.Timestamp("2026-12-11")).all()
    assert np.allclose(p["predicted_close"], p["close"] * (1 + p["predicted_return"]))
    assert (p["expected_session"] == pd.Timestamp("2026-12-14")).all()


def test_prediction_log_fills_outcomes_and_never_rewrites_them(tmp_path):
    path, day, nxt = tmp_path / "log.csv", pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11")
    pred = lambda d, r: pd.DataFrame({"ticker": ["A"], "date": [d], "close": [100.0], "predicted_return": [r],
                                      "predicted_close": [100 * (1 + r)], "predicted_direction": ["UP" if r > 0 else "DOWN"]})
    feats = lambda tgt: pd.DataFrame({"ticker": ["A"], "date": [day], "target_date": [nxt],
                                      "target_close_next": [tgt], "target_return_next": [tgt / 100 - 1]})
    log = model.update_prediction_log(path, pred(day, 0.01), feats(np.nan))
    assert log["actual_close"].isna().all()
    log = model.update_prediction_log(path, pred(nxt, -0.01), feats(103.0))
    assert len(log) == 2 and log.loc[0, "actual_close"] == 103 and log.loc[0, "direction_correct"]
    log = model.update_prediction_log(path, pred(day, -0.5), feats(103.0))  # replaying an old day
    assert len(log) == 2 and log.loc[0, "predicted_return"] == pytest.approx(0.01)


def test_engagement_weight_formula():
    posts = pd.DataFrame({"likes": [10, None], "reposts": [5, None], "views": [1000, None], "author_followers": [2000, None]})
    assert np.allclose(sentiment.engagement_weight(posts), [1 + np.log1p(10 + 10 + 10 + 2), 1.0])


def test_position_rules():
    f = lambda s, up, down: technicals.suggest_position(s, up, down, 0.1, 0.01)
    assert [f(.3, .05, .05), f(.3, .001, .05), f(-.3, .05, .05), f(-.3, .05, .001), f(0, .05, .05), f(np.nan, .05, .05)] == \
        ["LONG", "NEUTRAL", "SHORT", "NEUTRAL", "NEUTRAL", "NEUTRAL"]


def test_lexicon_handles_all_three_languages():
    s = sentiment.lexicon_scores(["騰訊大升，買入", "하이닉스 폭락, 손절", "shares surge", "shares slump", "hello"])
    assert s[0] > 0 > s[1] and s[2] > 0 > s[3] and s[4] == 0


def test_scraped_text_is_escaped_in_the_report():
    s = pd.Series({"ticker": "A"})
    posts = pd.DataFrame({"ticker": ["A"], "source": ["x"], "sentiment": [0.1], "weight": [1], "text": ["<script>alert(1)</script>"]})
    news = pd.DataFrame({"ticker": ["A"], "sentiment": [0.1], "timestamp_utc": [1], "title": ["<b>hi"], "url": ["javascript:alert(1)"]})
    html = reporting.evidence(s, posts, news)
    assert "<script>" not in html and "javascript:" not in html and "&lt;b&gt;hi" in html


def test_votes_replace_text_scores_relative_to_the_usual_level(cfg):
    posts = pd.DataFrame({"text": ["大跌", "大跌"], "source_key": ["aastocks", "aastocks"], "crowd_vote": [0.5, None],
                          "likes": 1, "reposts": 0, "views": 0, "author_followers": 0})
    news = pd.DataFrame({"title": [], "text": []}, dtype=object)
    scored, _, _ = sentiment.score_all(cfg, posts, news, "lexicon")
    assert scored["sentiment"].iloc[0] == pytest.approx(0.2) and scored["sentiment"].iloc[1] < 0


def test_closed_sessions_are_not_logged_as_predictions(cfg):
    p = pd.DataFrame({"ticker": ["0700.HK", "005930.KS"], "expected_session": pd.to_datetime(["2026-12-14"] * 2)})
    at = lambda t: list(model.still_open(cfg, p, pd.Timestamp(t, tz="UTC"))["ticker"])
    assert at("2026-12-14 06:00") == ["0700.HK", "005930.KS"]
    assert at("2026-12-14 07:00") == ["0700.HK"]  # Seoul has closed, Hong Kong has not
    assert at("2026-12-14 09:00") == []


def test_each_distinct_text_is_scored_once(cfg, monkeypatch):
    seen = []
    def fake(texts, *_):
        seen.extend(texts)
        return np.array([len(t) / 10 for t in texts])
    monkeypatch.setattr(sentiment, "transformer_scores", fake)
    first, _ = sentiment.score_texts(cfg, ["ccc", "a", "ccc"], "hf")
    again, _ = sentiment.score_texts(cfg, ["a", "bb", "ccc"], "hf")
    assert np.allclose(first, [.3, .1, .3]) and np.allclose(again, [.1, .2, .3])
    assert seen == ["a", "ccc", "bb"]
