# Stock Trader: CS 4200.02 Class Project

Assignment 1 and Assignment 2 joined into one application, with the
random forest replaced by a neural network and an LLM added for the
parts that numbers cannot reach.

## What is left to do

The project is split in two. Stages 1 to 6 and the GUI are done. Stages
6 to 9 are the LLM half and live behind `partner_api.py`, which has four
stub functions waiting to be filled in.

**Start by running the app in offline mode.** Everything already works
end to end with the stubs, so you can watch the whole pipeline run
before writing anything.

| # | Function in `partner_api.py` | What it still needs |
|---|---|---|
| 1 | `score_sentiment` | Build the prompt from headlines published strictly before the decision date, call Gemini, parse the JSON, clamp the score to [-1, 1], cache to `sentiment_cache.json`. Right now it returns 0.0 for everything. |
| 2 | `rank_and_allocate` | Working already, equal dollar weighting. Replace the sizing if you want something better. Keep the column names. |
| 3 | `plan_trades` | Done. It wraps the Assignment 1 A\* search in `planner_core.py`. |
| 4 | `explain_plan` | Send the finished numbers to Gemini and get a paragraph back. Return the raw prompt too, the GUI displays it beside the paragraph. Right now it formats the paragraph with plain string formatting. |

So the real work is 1 and 4. The signatures and return shapes are the
contract, and the docstrings in `partner_api.py` spell out both. Do not
change the names or the return shapes, because `pipeline.py` calls these
four and nothing else.

### Two rules that are not optional

1. **The LLM handles words, the code handles numbers.** Never put a
   price, share count or total into a prompt and ask for it back. The
   sentiment call returns a score and a short reason, nothing else.
2. **No headline published on or after the decision date.** This is the
   fourth leak on the walkthrough's list and it will not throw an error,
   it will just make the test score look great. Filter by publish date
   before building the prompt.

If the comparison table ever shows direction accuracy above 80 percent,
one of those two got broken.

### How to know you are done

- Sentiment scores and reasons show up in tab 3 with the LLM on
- The explanation tab shows a written paragraph and its raw prompt
- `sentiment_cache.json` is committed so the grader's offline run shows
  real scores instead of zeros
- Direction accuracy still lands somewhere around 52 to 55 percent

## Run it

```
pip install pandas numpy scipy scikit-learn
python app.py
```

`tkinter` ships with most Python installs. If you get
`No module named tkinter`:

| Platform | Fix |
|---|---|
| Windows / Mac, python.org build | already included |
| Debian / Ubuntu | `sudo apt-get install python3-tk` |
| Fedora | `sudo dnf install python3-tkinter` |

Load a price CSV and a headlines CSV, set your options, press
**Run pipeline**. The five tabs fill in as it goes.

### Offline mode

**Leave the "Use the LLM" box unchecked and everything runs with no API
key at all.** Sentiment comes back 0.0 with the reason "offline", and
all nine stages still complete. This is the default, so the app works
out of the box for anyone grading it.

### Supplying an API key

The LLM half uses Google's Gemini through its OpenAI compatible
endpoint. Get a free key at `aistudio.google.com` (no credit card),
then set it before launching:

```
# Mac / Linux
export GEMINI_API_KEY="your-key-here"
python app.py

# Windows PowerShell
$env:GEMINI_API_KEY="your-key-here"
python app.py
```

Then tick **Use the LLM**. If the variable is not set, the box behaves
as if it were unchecked rather than crashing.

Gemini's free tier is roughly 15 requests per minute, so the
**Max LLM calls** box caps how many stock/date pairs get scored per
run. Scored results are cached to `sentiment_cache.json`, which ships
with this submission, so a second run costs nothing.

Gemini speaks the OpenAI chat format at
`https://generativelanguage.googleapis.com/v1beta/openai/`, so pointing
at OpenAI or any other provider instead is a one line change of
`base_url` in `sentiment.py`.

## The input files

**Prices**: columns `date, ticker, close, volume`. Column names are
matched loosely, so `symbol` or `adj close` also work.

**News**: columns `date, ticker, headline`, where `date` is the
publish date. The professor did not supply one, so `make_headlines.py`
generates a synthetic file matching whatever price file you give it:

```
python make_headlines.py sample_prices.csv headlines.csv
```

Every generated headline is written from the trailing 5 day price move,
looking backward only, never from the forward return. Writing them off
the future would make the sentiment score a copy of the label in
disguise, which is leak number four baked into the data file.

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

| File | What it is | Whose half |
|---|---|---|
| `app.py` | The window. Controls, five tabs, loss plot | mine |
| `pipeline.py` | The nine stages with no GUI around them | mine |
| `trader_core.py` | Loading, features, label, split, normalize | mine |
| `models.py` | Baseline, forest, network, metrics | mine |
| `planner_core.py` | Assignment 1 search with the window taken off | mine |
| `partner_api.py` | The four functions the LLM half provides | the seam |
| `sentiment.py` | Gemini sentiment scoring | partner's |
| `explain.py` | The plan explainer | partner's |
| `make_headlines.py` | Builds the synthetic news file | mine |

`pipeline.py` never imports `tkinter`, so the whole run can be driven
from a terminal with `pipeline.PrintHooks()` instead of the window.
That is how it was debugged.

## The two rules the LLM has to follow

1. **The LLM handles words, the code handles numbers.** It returns a
   sentiment score and a short reason, nothing else. Every price, share
   count, total and percentage is computed here. The explainer gets
   finished figures handed to it and only writes prose around them,
   which is why the raw prompt is displayed next to the paragraph: you
   can check that no number in the prose was invented.

2. **No headline published on or after the decision date.** Filtered by
   publish date before the prompt is built.

## Reading the comparison table

Honest results on this kind of data land around 52 to 55 percent
direction accuracy. A network that comes in slightly behind the forest
is a normal outcome on tabular data this size, and it is reported
straight rather than tuned until it wins.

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
uses `allow_exact_matches=False` so a same-day headline cannot slip in.

## Required ablation

Every run trains the network twice, once on the six price features and
once with the sentiment feature added, holding everything else
identical. Both rows appear in the comparison table. If removing the
LLM changes nothing, the verdict line says so. That is a finding, and
the walkthrough asks for it either way.
