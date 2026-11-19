"""
trader_core.py

This is my Assignment 2 picker_core with the four changes the project
needs. No GUI code in here on purpose.

What changed from Assignment 2:
  1. The label is the actual forward return now, not up/down. One line,
     but it turns the whole thing from classification into regression.
  2. The split is three ways (train / validation / test) instead of two,
     with the 20 day embargo at BOTH boundaries, not just one.
  3. Features get normalized using training statistics only. Assignment 2
     did not need this because a forest does not care about scale. A
     neural network cares a lot.
  4. There is a seventh feature now, the LLM sentiment score. It sits
     next to the six price features and gets normalized with them.

The leak rules from the walkthrough that this file is responsible for:
  - every feature uses only days strictly before the date it belongs to
  - the split is by date, never shuffled
  - the embargo drops rows whose forward label would peek across a boundary
  - the scaler is fit on training rows only
"""

import numpy as np
import pandas as pd


# how far ahead the label looks. 20 trading days is about one month.
HORIZON = 20

# the six price features, same as Assignment 2
PRICE_FEATURES = [
    "ret_5",           # return over last 5 days
    "ret_20",          # return over last 20 days
    "px_over_ma50",    # close / 50-day moving average
    "ma20_over_ma50",  # 20-day MA / 50-day MA
    "vol_ratio",       # today volume / avg volume last 20 days
    "volatility",      # std of daily returns over last 20 days
]

# the seventh one, the only thing the LLM puts into the prediction
SENTIMENT_COL = "sentiment"

# what actually goes into the network: 6 + 1 = 7
ALL_FEATURES = PRICE_FEATURES + [SENTIMENT_COL]


# ==========================================================================
# loading
# ==========================================================================

def _match_columns(df, wanted):
    """
    Column names in these CSVs are never spelled the same way twice, so I
    match them loosely. wanted is a dict: my name -> list of things it
    might be called. Returns the rename map.
    """
    lower = {c.lower().strip(): c for c in df.columns}
    found, missing = {}, []
    for mine, aliases in wanted.items():
        hit = None
        for a in aliases:
            if a in lower:
                hit = lower[a]
                break
        if hit is None:
            missing.append(mine)
        else:
            found[hit] = mine
    if missing:
        raise ValueError(
            "CSV is missing these columns: " + ", ".join(missing) +
            ". Found: " + ", ".join(df.columns))
    return found


def load_prices(path):
    """
    Read the price CSV and return a tidy frame sorted by ticker then date.
    Expected columns: date, ticker, close, volume
    """
    df = pd.read_csv(path)
    rename = _match_columns(df, {
        "date": ["date", "day", "timestamp"],
        "ticker": ["ticker", "symbol", "stock", "name"],
        "close": ["close", "adj close", "adj_close", "price", "closing price"],
        "volume": ["volume", "vol"],
    })
    df = df.rename(columns=rename)[["date", "ticker", "close", "volume"]].copy()

    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=["date", "ticker", "close"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_headlines(path):
    """
    Read the news CSV. Expected columns: date, ticker, headline.

    The date here is the PUBLISH date. Nothing downstream is allowed to
    use a headline whose publish date is on or after the decision date,
    and that is the fourth leak on the walkthrough list.
    """
    df = pd.read_csv(path)
    rename = _match_columns(df, {
        "date": ["date", "published", "publish_date", "timestamp", "day"],
        "ticker": ["ticker", "symbol", "stock"],
        "headline": ["headline", "title", "text", "news"],
    })
    df = df.rename(columns=rename)[["date", "ticker", "headline"]].copy()

    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df.dropna(subset=["date", "ticker"])
    df = df[df["headline"] != ""]
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def basic_info(df):
    """Summary of the price file for the 'show what you loaded' step."""
    return {
        "n_stocks": int(df["ticker"].nunique()),
        "n_rows": int(len(df)),
        "start": df["date"].min().date().isoformat(),
        "end": df["date"].max().date().isoformat(),
    }


def headline_info(hdf):
    """Summary of the news file, including the per symbol count."""
    if hdf is None or len(hdf) == 0:
        return {"n_headlines": 0, "n_stocks": 0, "start": "-", "end": "-",
                "per_ticker": {}}
    per = hdf.groupby("ticker").size().sort_values(ascending=False)
    return {
        "n_headlines": int(len(hdf)),
        "n_stocks": int(hdf["ticker"].nunique()),
        "start": hdf["date"].min().date().isoformat(),
        "end": hdf["date"].max().date().isoformat(),
        "per_ticker": {k: int(v) for k, v in per.items()},
    }


# ==========================================================================
# features and the label
# ==========================================================================

def build_features(df):
    """
    One row per stock per date. Six features built from past days only,
    plus the label.

    THE CHANGE FROM ASSIGNMENT 2 IS THE LABEL. It used to be
        (future_close > close)  ->  1 or 0
    and now it is
        (future_close / close) - 1  ->  something like 0.031

    Everything downstream follows from that. The forest becomes a
    regressor, accuracy stops meaning anything on its own, and the
    network has a number to predict instead of a vote to copy.
    """
    out = []

    for ticker, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        close = g["close"]
        volume = g["volume"]
        daily_ret = close.pct_change()

        feats = pd.DataFrame({"date": g["date"], "ticker": ticker})

        # today's close rides along so the portfolio step has a price.
        # it is NOT a model feature, only for sizing the buy.
        feats["close"] = close.values

        feats["ret_5"] = close.pct_change(5)
        feats["ret_20"] = close.pct_change(20)

        # shift(1) so "today" is not inside its own moving average.
        # that keeps every feature strictly from days before this date.
        ma20 = close.rolling(20).mean().shift(1)
        ma50 = close.rolling(50).mean().shift(1)
        prev_close = close.shift(1)

        feats["px_over_ma50"] = prev_close / ma50
        feats["ma20_over_ma50"] = ma20 / ma50

        avg_vol20 = volume.rolling(20).mean().shift(1)
        feats["vol_ratio"] = volume.shift(1) / avg_vol20

        feats["volatility"] = daily_ret.rolling(20).std().shift(1)

        # the label: how much did it return over the next HORIZON days
        future_close = close.shift(-HORIZON)
        feats["label"] = (future_close / close) - 1.0

        out.append(feats)

    allf = pd.concat(out, ignore_index=True)
    allf = allf.dropna(subset=PRICE_FEATURES + ["label"]).reset_index(drop=True)

    # the seventh feature starts at zero for every row. the sentiment
    # step fills in the rows it actually has news for, and the rest stay
    # neutral. a stock with no headlines on a date is not bad news, it is
    # no news, and zero is the right number for that.
    allf[SENTIMENT_COL] = 0.0

    return allf.sort_values("date").reset_index(drop=True)


def attach_sentiment(feat, score_map):
    """
    Fill the sentiment column from a dict keyed (ticker, date-as-string).

    score_map comes out of sentiment.py. Rows with no entry keep 0.0.
    Returns a new frame, does not touch the one passed in.
    """
    out = feat.copy()
    if not score_map:
        return out

    keys = list(zip(out["ticker"], out["date"].dt.strftime("%Y-%m-%d")))
    out[SENTIMENT_COL] = [float(score_map.get(k, 0.0)) for k in keys]
    return out


def zero_sentiment(feat):
    """
    For the ablation run the walkthrough requires. Same rows, same split,
    same everything, with feature 7 flattened to zero. Run it this way
    once and the normal way once, and report both.
    """
    out = feat.copy()
    out[SENTIMENT_COL] = 0.0
    return out


# ==========================================================================
# splitting
# ==========================================================================

def split_three_way(feat, val_start, test_start):
    """
    Cut by date into train / validation / test, then embargo both seams.

    train = everything before val_start
    val   = val_start up to test_start
    test  = test_start onward

    The embargo: my label looks HORIZON days forward, so the last HORIZON
    days of train have labels that land inside validation, and the last
    HORIZON days of validation have labels that land inside test. Both
    get dropped. Assignment 2 only had one seam to worry about.

    Returns (train, val, test, ranges) where ranges is for display.
    """
    val_start = pd.to_datetime(val_start)
    test_start = pd.to_datetime(test_start)

    if val_start >= test_start:
        raise ValueError("Validation start has to come before test start.")

    gap = pd.tseries.offsets.BDay(HORIZON)

    train = feat[feat["date"] < val_start].copy()
    val = feat[(feat["date"] >= val_start) & (feat["date"] < test_start)].copy()
    test = feat[feat["date"] >= test_start].copy()

    # the embargo itself
    train = train[train["date"] < val_start - gap].copy()
    val = val[val["date"] < test_start - gap].copy()

    for name, part in [("training", train), ("validation", val), ("test", test)]:
        if len(part) == 0:
            raise ValueError(
                f"The {name} split came out empty. Move the split dates "
                "inside the data range and leave room for the 20 day gap.")

    ranges = {
        "train": _range_of(train),
        "val": _range_of(val),
        "test": _range_of(test),
        "embargo_days": HORIZON,
        "gap_before_val": f"{(val_start - gap).date()} to {val_start.date()}",
        "gap_before_test": f"{(test_start - gap).date()} to {test_start.date()}",
    }
    return train, val, test, ranges


def _range_of(part):
    return {
        "start": part["date"].min().date().isoformat(),
        "end": part["date"].max().date().isoformat(),
        "rows": int(len(part)),
    }


# ==========================================================================
# normalizing
# ==========================================================================

def fit_scaler(train, cols=None):
    """
    Mean and standard deviation from TRAINING ROWS ONLY.

    This is leak number one on the walkthrough list, and it is the easy
    one to get wrong, because scaling the whole frame first and splitting
    after feels harmless. It is not. The training rows would then carry
    information about the test period.

    A std of 0 would divide by zero, so those columns get 1.0 instead,
    which leaves the column as a constant offset and the network ignores it.
    """
    cols = cols or ALL_FEATURES
    mean = train[cols].mean()
    std = train[cols].std().replace(0.0, 1.0).fillna(1.0)
    return {"mean": mean, "std": std, "cols": list(cols)}


def apply_scaler(part, scaler):
    """Apply a fitted scaler. Same numbers for train, val and test."""
    cols = scaler["cols"]
    out = part.copy()
    out[cols] = (out[cols] - scaler["mean"]) / scaler["std"]
    return out


def scaler_report(scaler, train, val, test):
    """
    Proof for the GUI that I did this right. The walkthrough says to
    print the means and confirm I reused them, so this hands back the
    training mean/std next to what each split looks like after scaling.
    A correctly scaled training set has mean 0 and std 1. Validation and
    test do not, and should not, because they were not fit on.
    """
    rows = []
    for col in scaler["cols"]:
        rows.append({
            "feature": col,
            "train_mean": float(scaler["mean"][col]),
            "train_std": float(scaler["std"][col]),
            "scaled_train_mean": float(((train[col] - scaler["mean"][col])
                                        / scaler["std"][col]).mean()),
            "scaled_val_mean": float(((val[col] - scaler["mean"][col])
                                      / scaler["std"][col]).mean()),
            "scaled_test_mean": float(((test[col] - scaler["mean"][col])
                                       / scaler["std"][col]).mean()),
        })
    return pd.DataFrame(rows)


# ==========================================================================
# pulling out what the model needs
# ==========================================================================

def xy(part, use_sentiment=True):
    """
    Feature matrix and label vector.

    use_sentiment=False drops the seventh column instead of zeroing it,
    so the "6 features" model in the comparison table really has six
    inputs, not seven with one of them dead.
    """
    cols = ALL_FEATURES if use_sentiment else PRICE_FEATURES
    return part[cols].values.astype(float), part["label"].values.astype(float)


def last_day_rows(part):
    """
    The final date in the test set. That is the day I am pretending to
    trade on, so this is the slice I rank and allocate from.
    """
    if len(part) == 0:
        return part.copy()
    last = part["date"].max()
    return part[part["date"] == last].copy()


# ==========================================================================
# which (ticker, date) pairs are worth asking the LLM about
# ==========================================================================

def candidate_pairs(feat, headlines, lookback_days=10, max_pairs=300,
                    must_include=None, seed=0):
    """
    Pick the rows the sentiment step should actually score.

    Why this exists: feature 7 is supposed to be filled in for training
    rows too, not just for the stocks I end up buying. But a five year
    file has thousands of rows with news attached, and the Gemini free
    tier runs about 15 requests a minute. Scoring everything would take
    hours and the grader would never sit through it.

    So I score a capped sample and leave the rest at 0.0. The sample is
    drawn with a fixed seed, so two runs of the app give the same
    answer, and the GUI reports how many pairs were scored out of how
    many were available. That is honest, and it is reproducible, which
    matters more here than coverage.

    A pair is a candidate when at least one headline for that ticker was
    published in the lookback_days before that date, STRICTLY BEFORE.
    "Recent headlines" in the assignment means recent as of the decision
    date, never after it.

    must_include : pairs that get scored no matter what the cap says.
                   The final test day's stocks go here, because those
                   are the ones I am actually deciding on.

    Returns (chosen_pairs, n_available).
    """
    must_include = list(must_include or [])

    if headlines is None or len(headlines) == 0:
        return must_include, len(must_include)

    window = pd.Timedelta(days=int(lookback_days))

    # for each feature row, is there news for that ticker in the window
    # just before it. merge_asof does this in one pass instead of a loop
    # over 25,000 rows.
    left = feat[["date", "ticker"]].sort_values("date")
    right = (headlines[["date", "ticker"]]
             .rename(columns={"date": "news_date"})
             .sort_values("news_date"))

    merged = pd.merge_asof(
        left, right,
        left_on="date", right_on="news_date",
        by="ticker",
        allow_exact_matches=False,   # strictly before, this is the leak guard
        direction="backward",
    )

    has_news = merged[merged["news_date"].notna()].copy()
    has_news = has_news[has_news["date"] - has_news["news_date"] <= window]

    available = [(t, d.date().isoformat())
                 for t, d in zip(has_news["ticker"], has_news["date"])]
    available = sorted(set(available))

    n_available = len(available)

    # keep the must-include ones, then sample the rest up to the cap
    forced = set(must_include)
    rest = [p for p in available if p not in forced]

    room = max(int(max_pairs) - len(forced), 0)
    if room < len(rest):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rest), size=room, replace=False)
        rest = [rest[i] for i in sorted(idx)]

    return list(forced) + rest, n_available
