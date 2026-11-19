"""
make_headlines.py

Builds the news file. The professor did not give us one, so this makes
a synthetic headlines CSV that matches whatever price file I feed it.

    python make_headlines.py sample_prices.csv headlines.csv

Output columns: date, ticker, headline

THE ONE RULE THIS FILE HAS TO FOLLOW
Every headline is written from what the price ALREADY DID, looking
backward only. Never from the forward return.

That matters more than it sounds. If I wrote headlines off the next 20
days, the sentiment score would be a copy of the label wearing a
disguise, the network would hit 90 percent direction accuracy, and the
whole thing would be leak number four from the walkthrough baked into
the data file itself. A grader could not even see it by reading my
code, only by reading this generator. So: trailing 5 day move, plus
noise, and nothing else.

The noise is on purpose too. Real headlines are only loosely about the
price, so I flip the tone some of the time. That keeps the sentiment
feature from being a perfect echo of ret_5, which the network already
has as feature 1.
"""

import sys
import numpy as np
import pandas as pd


# roughly how many trading days between news events for one stock.
# 15 means each stock gets news about once every three weeks.
DAYS_BETWEEN_EVENTS = 15

# how often the headline tone disagrees with the trailing price move
NOISE_RATE = 0.30

SEED = 7


GOOD = [
    "{t} raises full-year outlook",
    "{t} beats quarterly revenue estimates",
    "Analysts upgrade {t} on stronger margins",
    "{t} announces expanded buyback program",
    "{t} wins multi-year supply agreement",
    "{t} opens second plant ahead of schedule",
    "{t} dividend increased for fourth straight year",
    "New {t} product line sells out in first week",
    "{t} names veteran operator as new COO",
    "{t} settles patent dispute on favorable terms",
]

BAD = [
    "{t} cuts guidance for the coming quarter",
    "{t} misses on earnings, shares slide",
    "Regulator opens inquiry into {t} billing practices",
    "{t} recalls flagship product over defect reports",
    "Strike at {t} supplier enters third week",
    "{t} delays launch, cites component shortage",
    "Two directors resign from {t} board",
    "{t} warns of softer demand in core market",
    "Class action filed against {t} over disclosures",
    "{t} writes down value of recent acquisition",
]

NEUTRAL = [
    "{t} to present at industry conference next month",
    "{t} names new head of investor relations",
    "{t} completes previously announced debt refinancing",
    "{t} files routine annual report with regulator",
    "{t} relocates regional office",
    "Coverage of {t} initiated with a hold rating",
    "{t} schedules earnings call for later this month",
    "{t} updates supplier code of conduct",
]


def pick_tone(trailing_move, rng):
    """
    Tone comes from the trailing 5 day move, then gets scrambled some of
    the time so the news is not a perfect copy of a feature the model
    already has.
    """
    if trailing_move > 0.02:
        tone = "good"
    elif trailing_move < -0.02:
        tone = "bad"
    else:
        tone = "neutral"

    if rng.random() < NOISE_RATE:
        tone = rng.choice(["good", "bad", "neutral"])

    return tone


def headlines_for(tone, ticker, n, rng):
    pool = {"good": GOOD, "bad": BAD, "neutral": NEUTRAL}[tone]
    picks = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[i].format(t=ticker) for i in picks]


def build(price_path, out_path, seed=SEED):
    rng = np.random.default_rng(seed)

    df = pd.read_csv(price_path)
    df.columns = [c.lower().strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df.sort_values(["ticker", "date"])

    rows = []

    for ticker, g in df.groupby("ticker", sort=True):
        g = g.sort_values("date").reset_index(drop=True)

        # trailing 5 day move. shift(1) keeps today out of its own window,
        # same discipline as the features in trader_core.
        trailing = g["close"].pct_change(5).shift(1)

        # start past the first week so trailing is not NaN
        i = 10
        while i < len(g):
            move = trailing.iloc[i]
            if pd.notna(move):
                tone = pick_tone(float(move), rng)
                how_many = int(rng.integers(1, 4))  # 1 to 3 headlines
                for text in headlines_for(tone, ticker, how_many, rng):
                    rows.append({
                        "date": g["date"].iloc[i].date().isoformat(),
                        "ticker": ticker,
                        "headline": text,
                    })

            # jitter the gap so every stock does not have news on the same days
            i += int(rng.integers(DAYS_BETWEEN_EVENTS - 5,
                                  DAYS_BETWEEN_EVENTS + 6))

    out = pd.DataFrame(rows).sort_values(["date", "ticker"])
    out.to_csv(out_path, index=False)
    return out


def main():
    if len(sys.argv) < 3:
        print("usage: python make_headlines.py <prices.csv> <headlines.csv>")
        sys.exit(1)

    out = build(sys.argv[1], sys.argv[2])
    print(f"wrote {len(out)} headlines to {sys.argv[2]}")
    print(f"  stocks:     {out['ticker'].nunique()}")
    print(f"  date range: {out['date'].min()} to {out['date'].max()}")
    print(f"  per stock:  about {len(out) // max(out['ticker'].nunique(), 1)}")


if __name__ == "__main__":
    main()
