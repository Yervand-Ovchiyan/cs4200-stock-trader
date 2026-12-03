# Stock Trader: CS 4200.02 Class Project

Assignment 1 and Assignment 2 joined into one application, with the
random forest replaced by a neural network and an LLM added for the
parts that numbers cannot reach. It looks at price history, predicts
each stock's 20-day return, reads the news, builds a goal portfolio,
plans the cheapest trades to get there, and explains the plan in plain
English.

## Run it

Needs Python 3.10 or newer.

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install pandas numpy scipy scikit-learn yfinance
```

Get the data (real prices from Yahoo Finance, then matching headlines):

```
python download_prices.py
python make_headlines.py sample_prices.csv headlines.csv
```

Start the app:

```
python app.py
```

In the window:

1. **Load prices…** → `sample_prices.csv`
2. **Load news…** → `headlines.csv`
3. Leave the defaults or change them, then press **▶ Run pipeline**.

The pipeline bar at the top lights up as each stage runs, the four
summary cards fill in, and the tabs show the detail. Click a stage in
the bar to jump to its results.

`tkinter` ships with most Python installs. If you get
`No module named tkinter`:

| Platform | Fix |
|---|---|
| Windows / Mac, python.org build | already included |
| Debian / Ubuntu | `sudo apt-get install python3-tk` |
| Fedora | `sudo dnf install python3-tkinter` |

## Offline mode (no API key needed)

**Leave "Use the LLM (Gemini)" unchecked and everything runs with no
API key and no network calls.** This is the default. All nine stages
still complete.

Sentiment scores come from `sentiment_cache.json`, which ships with this
submission and holds real Gemini scores from earlier runs, so the
offline run still shows real scores and reasons. A stock/date pair that
is not in the cache scores 0.0 with the reason "offline". The
explanation tab shows a paragraph assembled by plain string formatting,
plus the prompt that would have been sent.

## Supplying an API key

The LLM half uses Google's Gemini. Get a free key at
`aistudio.google.com` (no credit card).

**Option 1, a `.env` file (recommended).** Create a file called `.env`
in the project folder:

```
GEMINI_API_KEY=your-key-here
```

The app reads it on startup. `.env` is in `.gitignore`, so the key is
never committed.

**Option 2, an environment variable** for the current terminal only:

```
# Mac / Linux
export GEMINI_API_KEY="your-key-here"

# Windows PowerShell
$env:GEMINI_API_KEY="your-key-here"
```

Then tick **Use the LLM (Gemini)**. The note under the checkbox turns
green when the key is found. If no key is set, the app runs offline
instead of crashing.

**Speed.** Gemini's free tier allows roughly 15 requests a minute, so
the app spaces calls about 4 seconds apart. **Max LLM calls** caps how
many stock/date pairs get scored per run: 20 takes about 1.5 minutes,
300 about 20 minutes. Every score is saved to `sentiment_cache.json`,
so later runs reuse it at no cost.

**Model and provider.** The default model is `gemini-3.5-flash-lite`.
To change it, or to use any other OpenAI-compatible provider, add these
to `.env` (all optional):

```
GEMINI_MODEL=gemini-3.8-flash
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

If the sentiment reasons show `offline (HTTP 404)`, the model name has
been retired; pick a current one from Google AI Studio.

## The input files

**Prices**: columns `date, ticker, close, volume`. Column names are
matched loosely, so `symbol` or `adj close` also work.
`download_prices.py` writes this file for 20 large US stocks across
tech, finance, health, energy, consumer and industrials, 2019 to 2025.
Prices are split and dividend adjusted, so a stock split does not look
like a crash. Edit `TICKERS` at the top of the script to change the
stocks.

**News**: columns `date, ticker, headline`, where `date` is the
publish date. No news source was supplied, so `make_headlines.py`
generates a synthetic file matching whatever price file you give it.

Every generated headline is written from the trailing 5 day price move,
looking backward only, never from the forward return, and 30 percent
have their tone deliberately flipped. Writing them off the future would
make the sentiment score a copy of the label in disguise, which is leak
number four baked into the data file.

The default split dates (validation from 2024-07-01, test from
2025-01-01) fit the downloaded data. With a different price file, set
both dates inside its range.

## The pipeline

| Stage | What happens | Where it came from |
|---|---|---|
| 1 Load | Prices and headlines in, basic info shown | new |
| 2 Features | 6 past-only features, continuous forward return label | Assignment 2 |
| 3 Split | Train / validation / test by date, embargo at both seams | Assignment 2, extended |
| 4 Normalize | Mean and std from training rows only | new |
| 5 Train | 32-16 ReLU network, linear output, MSE, Adam, early stopping | new |
| 5b Compare | Baseline, forest, network, network + sentiment | new |
| 6 Sentiment | LLM scores recent headlines, −1 to +1 plus a reason | new |
| 7 Rank | Predicted return blended with sentiment, top N, cash split | Assignment 2 |
| 8 Plan | Cheapest trade sequence by A\* | Assignment 1 |
| 9 Explain | LLM writes it up, raw prompt shown beside it | new |

## Files

| File | What it is |
|---|---|
| `app.py` | The window: settings sidebar, pipeline bar, summary cards, five tabs, loss plot |
| `pipeline.py` | The nine stages with no GUI around them |
| `trader_core.py` | Loading, features, label, split, normalize |
| `models.py` | Baseline, forest, network, metrics |
| `planner_core.py` | Assignment 1 search with the window taken off |
| `partner_api.py` | The four functions the pipeline calls for stages 6 to 9 |
| `sentiment.py` | Gemini sentiment scoring, headline filtering, the cache |
| `explain.py` | The plan explainer and the invented-number check |
| `llm_client.py` | Sends requests to Gemini; reads `.env`; rate spacing and retries |
| `download_prices.py` | Downloads the price file from Yahoo Finance |
| `make_headlines.py` | Builds the synthetic news file |
| `sentiment_cache.json` | Saved Gemini scores, so offline runs show real sentiment |

`pipeline.py` never imports `tkinter`, so the whole run can be driven
from a terminal with `pipeline.PrintHooks()` instead of the window.

## The two rules the LLM has to follow

1. **The LLM handles words, the code handles numbers.** It returns a
   sentiment score and a short reason, nothing else. Every price, share
   count, total and percentage is computed by the code. The explainer
   gets finished figures handed to it and only writes prose around
   them, which is why the raw prompt is displayed next to the
   paragraph: you can check that no number in the prose was invented.
   The app also compares them and flags, in red, any number in the
   paragraph that is not in the prompt.

2. **No headline published on or after the decision date.** Headlines
   are filtered by publish date before the prompt is built, and the
   code asserts it.

## Reading the comparison table

Direction accuracy is how often a model gets up vs down right on the
test period. Honest results on this kind of data land close to the
baseline, roughly 52 to 58 percent. The baseline always predicts the
training average; in a year when most stocks rose, such as 2025, that
alone can score close to 59 percent and is hard to beat. A network that
comes in behind the forest, or behind the baseline, is a normal outcome
on tabular data this size, and it is reported straight rather than
tuned until it wins. The verdict box under the table says so in words.

**Anything above 80 percent direction accuracy is a bug, not a
discovery.** The app flags it on screen when it happens. The four
things to check, in order:

1. Normalizing over the whole dataset instead of training rows only
2. A random split instead of a date cut
3. No embargo at a split seam
4. A headline from after the decision date

The app guards all four: the scaler is fit on `train` alone and the
means are printed, the split is strictly by date with the ranges shown,
the embargo drops 20 trading days at each seam, and headline filtering
is strictly before the decision date, so a same-day headline cannot
slip in.

## Required ablation

Every run trains the network twice, once on the six price features and
once with the sentiment feature added, holding everything else
identical. Both rows appear in the comparison table. If removing the
LLM changes nothing, the verdict line says so. That is a finding, and
the walkthrough asks for it either way.
