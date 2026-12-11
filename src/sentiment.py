"""Step 3: score text from -1 (bearish) to +1 (bullish) and build daily features."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config_loader import Config
from .ingestion import URL_RE

log = logging.getLogger(__name__)

# Small finance word lists for the offline scorer. Matching is by substring, which
# suits Chinese and Korean (no spaces, many word endings).
BULLISH = """surge soar jump climb rise gain beat upgrade bullish record high outperform growth strong
買入 买入 睇好 看好 大升 上升 上漲 上涨 涨超 升逾 創新高 创新高 突破 掃貨 理想 超預期 超预期 回購 回购
매수 상승 급등 호조 신고가 돌파 상향 최고 가즈아 강세 흑자 호재""".split()
BEARISH = """slump plunge fall drop slide miss downgrade bearish weak probe loss underperform decline cut
沽出 卖出 睇淡 看淡 大跌 下跌 跌逾 跌超 插水 止蝕 止损 出貨 排跌 仆街 蟹 虧損 亏损 唔好掂
매도 하락 급락 폭락 손절 악재 적자 하향 약세 물렸 지옥 신저가""".split()


def lexicon_scores(texts: list[str]) -> np.ndarray:
    scores = []
    for text in texts:
        low = text.lower()
        pos, neg = sum(w in low for w in BULLISH), sum(w in low for w in BEARISH)
        scores.append((pos - neg) / (pos + neg + 1))
    return np.array(scores, dtype=float)


def transformer_scores(texts: list[str], model: str, batch_size: int, max_tokens: int) -> np.ndarray:
    """P(positive) - P(negative), so an unsure prediction lands near 0."""
    from transformers import pipeline
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    classify = pipeline("text-classification", model=model, top_k=None, truncation=True, max_length=max_tokens)
    scores = []
    for start in range(0, len(texts), batch_size):
        for result in classify(texts[start:start + batch_size], batch_size=batch_size):
            p = {r["label"].lower(): r["score"] for r in result}
            scores.append(p["positive"] - p["negative"])
        if start and start // batch_size % 20 == 0:
            log.info("  scored %d of %d texts", len(scores), len(texts))
    return np.array(scores, dtype=float)


def cached_transformer_scores(texts: list[str], cache: Path, model: str, batch_size: int, max_tokens: int) -> np.ndarray:
    """Score each distinct text once, ever. The same Telegram post often names several
    stocks, and most texts come back on the next run."""
    key = {t: hashlib.sha256(f"{model}|{max_tokens}|{t}".encode()).hexdigest() for t in set(texts)}
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    # Similar lengths together: a batch is padded to its longest text.
    todo = sorted((t for t in key if key[t] not in known), key=len)
    if todo:
        log.info("Scoring %d new texts (%d already cached)", len(todo), len(key) - len(todo))
        for t, x in zip(todo, transformer_scores(todo, model, batch_size, max_tokens)):
            known[key[t]] = round(float(x), 6)
        cache.write_text(json.dumps(known), encoding="utf-8")
    return np.array([known[key[t]] for t in texts], dtype=float)


def score_texts(cfg: Config, texts: list[str], engine: str) -> tuple[np.ndarray, str]:
    """Return scores and the name of the engine that really produced them."""
    texts = [URL_RE.sub(" ", t).strip() or "." for t in texts]
    if engine == "hf" and texts:
        s = cfg.ini["sentiment"]
        try:
            return (cached_transformer_scores(texts, cfg.processed_dir / "sentiment_cache.json", s["hf_model"],
                                              s.getint("batch_size"), s.getint("max_tokens")), s["hf_model"])
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            log.warning("Transformer unavailable (%s: %s). Using the lexicon scorer instead.",
                        type(exc).__name__, exc)
            return lexicon_scores(texts), "lexicon (transformer unavailable)"
    return lexicon_scores(texts), "lexicon"


def engagement_weight(posts: pd.DataFrame) -> pd.Series:
    """1 + log1p(likes + 2*reposts + 0.01*views + 0.001*author_followers).

    The log keeps one viral post from drowning out everyone else."""
    def col(name: str) -> pd.Series:
        return pd.to_numeric(posts[name], errors="coerce").fillna(0).clip(lower=0)

    return 1 + np.log1p(col("likes") + 2 * col("reposts") + 0.01 * col("views") + 0.001 * col("author_followers"))


def score_all(cfg: Config, posts: pd.DataFrame, news: pd.DataFrame, engine: str):
    """Add `sentiment` (and `weight` for posts). Both are scored in one model load."""
    posts, news = posts.copy(), news.copy()
    news_text = news["title"].fillna("") + ". " + news["text"].fillna("").str.slice(0, 600)
    scores, used = score_texts(cfg, posts["text"].tolist() + news_text.tolist(), engine)
    posts["sentiment"], news["sentiment"] = scores[:len(posts)], scores[len(posts):]
    # Where readers voted bullish or bearish, use their verdict instead of the text score.
    posts["text_sentiment"] = posts["sentiment"]
    baseline = {s.key: s.vote_baseline for e in cfg.exchanges for s in e.sources}
    votes = pd.to_numeric(posts["crowd_vote"], errors="coerce") - posts["source_key"].map(baseline).astype(float)
    posts["sentiment"] = votes.clip(-1, 1).fillna(posts["sentiment"])
    posts["weight"] = engagement_weight(posts)
    return posts, news, used


def daily_features(cfg: Config, posts: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, effective_date), from aligned text only."""
    keys = ["ticker", "effective_date"]
    thr = cfg.direction_threshold
    p = posts[posts["status"] == "aligned"].copy()
    n = news[news["status"] == "aligned"]

    p["weighted"] = p["sentiment"] * p["weight"]
    p["bull"] = p["sentiment"] > thr
    p["bear"] = p["sentiment"] < -thr
    g = p.groupby(keys).agg(
        social_mentions=("id", "size"), social_sentiment_mean=("sentiment", "mean"),
        _ws=("weighted", "sum"), _w=("weight", "sum"), _bull=("bull", "sum"), _bear=("bear", "sum"))
    g["social_sentiment_weighted"] = g["_ws"] / g["_w"]
    # Share of opinionated posts that are bullish; undefined (NaN) if nobody took a side.
    g["bullish_ratio"] = g["_bull"] / (g["_bull"] + g["_bear"]).replace(0, np.nan)
    g = g.drop(columns=["_ws", "_w", "_bull", "_bear"])

    m = n.groupby(keys).agg(news_count=("id", "size"), news_sentiment_mean=("sentiment", "mean"))
    return g.join(m, how="outer").reset_index()
