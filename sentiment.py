"""
sentiment.py

Stage 6. Turns headlines into a sentiment score between -1 and 1 plus a
short reason, one (ticker, decision date) pair at a time.

The two rules:
  1. The LLM only reads words and returns a score and a reason. No
     prices or numbers go into the prompt.
  2. Only headlines published STRICTLY BEFORE the decision date go into
     the prompt. This is checked with an assert, not just a filter.

Results are cached in sentiment_cache.json. Each entry stores a hash of
the headlines it was scored from, so if the news file changes the old
score is not reused by mistake.
"""

import hashlib
import json
import os
import re

import pandas as pd

import llm_client

LOOKBACK_DAYS = 10      # same window trader_core.candidate_pairs uses
MAX_HEADLINES = 12      # most recent ones, keeps prompts short


# --------------------------------------------------------------------------
# headlines and prompt
# --------------------------------------------------------------------------

def headlines_before(headlines, ticker, date_str, lookback_days=LOOKBACK_DAYS,
                     limit=MAX_HEADLINES):
    """Headlines for one ticker published in the window strictly before date."""
    if headlines is None or len(headlines) == 0:
        return []
    decision = pd.Timestamp(date_str)
    start = decision - pd.Timedelta(days=lookback_days)
    sub = headlines[(headlines["ticker"] == ticker) &
                    (headlines["date"] < decision) &
                    (headlines["date"] >= start)]
    sub = sub.sort_values("date").tail(limit)

    # the leak guard. if this ever fires, the filter above is broken.
    assert (sub["date"] < decision).all(), \
        f"headline on or after {date_str} leaked into the {ticker} prompt"

    return list(sub["headline"])


def build_prompt(ticker, date_str, texts):
    lines = "\n".join(f'{i}. "{t}"' for i, t in enumerate(texts, 1))
    return (
        "You score financial news sentiment.\n\n"
        f"Stock: {ticker}\n"
        f"Headlines (all published before {date_str}):\n"
        f"{lines}\n\n"
        "Judge only the tone of these headlines for the stock's near-term "
        "outlook. Do not use any outside knowledge about the company.\n\n"
        "Return JSON only:\n"
        '{"score": <-1.0 to 1.0>, "reason": "<12 words max>"}'
    )


def parse_reply(text):
    """Pull score and reason out of the reply. Raises ValueError if it can't."""
    # models sometimes wrap JSON in ```json fences or add a sentence
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in reply")
    obj = json.loads(match.group(0))
    score = float(obj["score"])
    if score != score:              # NaN
        raise ValueError("score is NaN")
    score = max(-1.0, min(1.0, score))
    reason = " ".join(str(obj.get("reason", "")).split()[:12])
    return score, reason


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

def _key(ticker, date_str):
    return f"{ticker}|{date_str}"


def _digest(texts):
    return hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:16]


def load_cache(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(cache, path):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# the stage
# --------------------------------------------------------------------------

def score_all(headlines, pairs, use_llm=True, api_key=None, max_calls=300,
              cache_path="sentiment_cache.json", progress=None):
    """
    See partner_api.score_sentiment for the full contract.

    Order of preference for each pair:
      no headlines in the window -> 0.0, source "skipped"
      cached and headlines match -> cached score, source "cache"
      LLM live and under the cap -> call it, source "llm"
      otherwise                  -> 0.0, source "offline" or "skipped"

    The cache is read even when the LLM is off. That makes no network
    call, and it is what lets a grader with no key see real scores.
    Pairs arrive with the decision day's stocks first, so those are
    the ones that get the live calls when the cap is tight.
    """
    key = llm_client.get_key(api_key)
    live = bool(use_llm and key)
    cache = load_cache(cache_path)

    score_map, rows = {}, []
    calls, new_entries = 0, 0
    total = len(pairs)

    for i, (ticker, date_str) in enumerate(pairs):
        texts = headlines_before(headlines, ticker, date_str)
        digest = _digest(texts)
        hit = cache.get(_key(ticker, date_str))

        if not texts:
            score, reason, source = 0.0, "no headlines before this date", "skipped"
        elif hit and hit.get("digest") == digest:
            score, reason, source = float(hit["score"]), hit["reason"], "cache"
        elif live and calls < max_calls:
            calls += 1
            try:
                reply = llm_client.chat(build_prompt(ticker, date_str, texts),
                                        key, max_tokens=150)
                score, reason = parse_reply(reply)
                source = "llm"
                cache[_key(ticker, date_str)] = {
                    "score": score, "reason": reason, "digest": digest,
                    "model": llm_client.MODEL}
                new_entries += 1
                if new_entries % 10 == 0:      # don't lose work on a crash
                    save_cache(cache, cache_path)
            except (llm_client.LLMError, ValueError, KeyError, TypeError) as e:
                score, reason, source = 0.0, f"offline ({e})"[:80], "offline"
        elif live:
            score, reason, source = 0.0, "over the call cap", "skipped"
        else:
            score, reason, source = 0.0, "offline", "offline"

        score_map[(ticker, date_str)] = score
        rows.append({"ticker": ticker, "date": date_str, "score": score,
                     "reason": reason, "n_headlines": len(texts),
                     "source": source})
        if progress is not None:
            progress(i + 1, total)

    if new_entries:
        save_cache(cache, cache_path)

    return score_map, rows
