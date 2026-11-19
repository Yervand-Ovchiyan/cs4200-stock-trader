"""
partner_api.py

THE SEAM BETWEEN THE TWO HALVES OF THE PROJECT.

I am doing stages 1 to 6 (load, features, split, normalize, train the
network, comparison table) plus the whole GUI. My partner is doing
stages 6 to 9 (sentiment, ranking and allocation, hooking up the
Assignment 1 planner, the explainer).

The GUI calls the four functions below and nothing else. Right now they
are stubs that return something sane so the app runs end to end today.
When my partner's real code lands, they replace the bodies and keep the
signatures, and the GUI does not change at all.

If you are my partner reading this: the contract is the docstrings. The
return shapes matter, the function names matter, and the two rules
below matter. Everything inside is yours.

TWO RULES THAT COME FROM THE WALKTHROUGH, NOT FROM ME

1. The LLM handles words, my code handles numbers.
   Never put a price, a share count, a date calculation or a total into
   a prompt and ask for it back. The sentiment call returns a score
   between -1 and 1 and a short reason, and that is all. The explainer
   gets finished numbers handed to it and only writes prose around them.

2. Headlines published on or after the decision date are off limits.
   That is leak number four on the walkthrough's list, and it is the one
   that will not show up as an error, only as a suspiciously good test
   score. Filter by publish date before you build the prompt, and assert
   it in code.

Anything above 80 percent direction accuracy in the comparison table
means one of us broke a rule.
"""

import os


# ==========================================================================
# 1. SENTIMENT                                               stage 6
# ==========================================================================

def score_sentiment(headlines, pairs, use_llm=True, api_key=None,
                    max_calls=300, cache_path="sentiment_cache.json",
                    progress=None):
    """
    Turn headlines into feature number 7.

    headlines : DataFrame with columns date, ticker, headline.
                date is the PUBLISH date.
    pairs     : list of (ticker, "YYYY-MM-DD") the caller wants scored.
                The date is the DECISION date. Only headlines published
                strictly BEFORE it may go in the prompt.
    use_llm   : False means do not call out at all. Everything comes
                back 0.0 / "offline". This is the LLM toggle in the GUI
                and it is also the ablation switch, so it has to work.
    api_key   : Gemini key. None means read GEMINI_API_KEY from the
                environment. Missing key behaves exactly like use_llm
                False, because the walkthrough says graders may not have
                one and the app still has to run.
    max_calls : hard cap on API calls. Free tier is around 15 requests
                per minute, and a five year file has well over a
                thousand news days, so scoring every one of them is not
                realistic. Score up to this many, pick which ones with a
                FIXED SEED so runs are repeatable, leave the rest at 0.0,
                and say in the returned rows which ones were skipped.
    cache_path: scored pairs get written here so the second run is free
                and the grader's offline run still shows real numbers.
                Ship this file with the submission.
    progress  : optional callback(done, total) for the GUI status bar.

    Returns (score_map, rows):

      score_map : {(ticker, "YYYY-MM-DD"): float between -1 and 1}
                  This goes straight into trader_core.attach_sentiment.

      rows      : list of dicts, one per pair, for the GUI table:
                  {"ticker", "date", "score", "reason", "n_headlines",
                   "source"}
                  source is "llm", "cache", "offline" or "skipped".
                  The reason string is display only. Show it so a human
                  can sanity check the number, which is the whole point
                  of having it.

    The prompt shape the walkthrough specifies:

        You score financial news sentiment.

        Stock: KO
        Headlines (all published before 2024-03-14):
        1. "Coca-Cola raises full-year outlook"
        2. "Bottling partner strike enters third week"

        Return JSON only:
        {"score": <-1.0 to 1.0>, "reason": "<12 words max>"}

    Parse the JSON, clamp the score to [-1, 1]. On any failure, whether
    that is no key, a bad parse, a timeout or a rate limit, the answer
    is 0.0 with reason "offline" and the app keeps going. Never let an
    API problem take down the run.

    Gemini speaks the OpenAI chat format at
        https://generativelanguage.googleapis.com/v1beta/openai/
    so point an OpenAI client at that base_url with the Gemini key and
    one provider swap is one line.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    live = bool(use_llm and key)

    score_map = {}
    rows = []

    for ticker, date_str in pairs:
        # STUB. The real version filters headlines, builds the prompt,
        # calls Gemini, parses the JSON and clamps. Until then everything
        # is neutral, which is exactly what offline mode has to do anyway.
        n = 0
        if headlines is not None and len(headlines) > 0:
            before = headlines[(headlines["ticker"] == ticker) &
                               (headlines["date"] < date_str)]
            n = int(len(before))

        score_map[(ticker, date_str)] = 0.0
        rows.append({
            "ticker": ticker,
            "date": date_str,
            "score": 0.0,
            "reason": "offline" if not live else "stub, not wired up yet",
            "n_headlines": n,
            "source": "offline",
        })

    if progress is not None:
        progress(len(pairs), len(pairs))

    return score_map, rows


# ==========================================================================
# 2. RANK AND ALLOCATE                                       stage 7
# ==========================================================================

def rank_and_allocate(day_rows, predictions, score_map,
                      sentiment_weight=0.0, top_n=5, cash=10000.0):
    """
    Decide what to own, then size it.

    day_rows    : DataFrame of the final test day, one row per stock.
                  Columns include ticker, date, close.
    predictions : array of predicted returns, same order as day_rows.
    score_map   : what score_sentiment returned.
    sentiment_weight : how much the sentiment score moves the final
                  ranking score. The assignment requires this control in
                  the GUI even though the walkthrough feeds sentiment in
                  as feature 7 instead. We do both, so at weight 0 the
                  ranking is purely the network's predicted return.
    top_n       : how many stocks to hold.
    cash        : dollars available.

    Returns (ranked, portfolio, leftover):

      ranked    : DataFrame sorted best first, columns
                  ticker, price, pred_return, sentiment, score
      portfolio : DataFrame of the top N, columns
                  ticker, price, shares, dollars, weight, pred_return,
                  sentiment
      leftover  : cash left after whole share purchases, as a float

    Whole shares only, no leverage, no shorts. The Assignment 1 planner
    can only trade in lots of 1, 10 and 100, so three digit share counts
    get expensive to reach. Mention that to the planner step rather than
    fighting it here.

    The stub below is equal dollar weighting, which is what my
    Assignment 2 did. Replace it with whatever sizing you want, just
    keep the column names.
    """
    import pandas as pd

    out = day_rows[["ticker", "close"]].copy()
    out = out.rename(columns={"close": "price"})
    out["pred_return"] = list(predictions)

    date_str = day_rows["date"].iloc[0].date().isoformat() if len(day_rows) else ""
    out["sentiment"] = [float(score_map.get((t, date_str), 0.0))
                        for t in out["ticker"]]

    # the blended score. my code does this arithmetic, not the LLM.
    out["score"] = out["pred_return"] + float(sentiment_weight) * out["sentiment"]

    ranked = out.sort_values("score", ascending=False).reset_index(drop=True)

    picks = ranked.head(int(top_n)).copy()
    if len(picks) == 0 or cash <= 0:
        empty = pd.DataFrame(columns=["ticker", "price", "shares", "dollars",
                                      "weight", "pred_return", "sentiment"])
        return ranked, empty, float(cash)

    budget_each = float(cash) / len(picks)
    rows, spent = [], 0.0
    for _, r in picks.iterrows():
        price = float(r["price"])
        shares = int(budget_each // price) if price > 0 else 0
        dollars = shares * price
        spent += dollars
        rows.append({
            "ticker": r["ticker"],
            "price": round(price, 2),
            "shares": shares,
            "dollars": round(dollars, 2),
            "pred_return": float(r["pred_return"]),
            "sentiment": float(r["sentiment"]),
        })

    portfolio = pd.DataFrame(rows)
    total = portfolio["dollars"].sum()
    portfolio["weight"] = (portfolio["dollars"] / total).round(4) if total > 0 else 0.0

    return ranked, portfolio, round(float(cash) - spent, 2)


# ==========================================================================
# 3. PLAN THE TRADES                                         stage 8
# ==========================================================================

def plan_trades(portfolio, cash, fee, start_holdings=None,
                tolerance_pct=5.0, algorithm="A* (lot heuristic)"):
    """
    Feed the goal portfolio into the Assignment 1 planner.

    This one is already done. planner_core.py is my Assignment 1 with
    the window taken off, and plan_from_portfolio does the conversion.
    The wrapper is here so every stage of the pipeline is called the
    same way from the GUI.

    Returns (rows, total_fee_dollars, summary_dict) where rows is the
    step by step replay and summary has trades, nodes expanded, seconds,
    goal_reached and a note if the search gave up.

    ONE THING TO WATCH. Lots are 1, 10 and 100. A pick like 158 shares
    takes nine trades on its own, and five picks that size pushes the
    search deep enough to hang the window. That is what tolerance_pct is
    for, and why it defaults to 5 here instead of 0. If a run ever
    stalls, that is the first dial to turn.
    """
    import planner_core as pc

    goal_rows = [{"ticker": r["ticker"], "price": r["price"],
                  "shares": int(r["shares"])}
                 for _, r in portfolio.iterrows() if int(r["shares"]) > 0]

    if not goal_rows:
        return [], 0.0, {"trades": 0, "goal_reached": True,
                         "note": "Nothing to buy, so there is nothing to plan."}

    problem, result = pc.plan_from_portfolio(
        goal_rows, cash_dollars=cash, fee_dollars=fee,
        start_holdings=start_holdings, tolerance_pct=tolerance_pct,
        algorithm=algorithm)

    if result.plan is None:
        note = ("The search hit its node limit. Raise the tolerance or "
                "pick fewer stocks." if result.hit_limit else
                "No legal plan exists from this starting point.")
        return [], 0.0, {"trades": 0, "goal_reached": False,
                         "expanded": result.expanded,
                         "seconds": result.seconds, "note": note}

    rows, reached = pc.replay(problem, result.plan)
    total_fee = len(result.plan) * problem.fee / 100.0

    return rows, total_fee, {
        "trades": len(result.plan),
        "expanded": result.expanded,
        "seconds": result.seconds,
        "goal_reached": reached,
        "algorithm": algorithm,
        "tolerance_pct": tolerance_pct,
        "note": "",
    }


# ==========================================================================
# 4. EXPLAIN                                                 stage 9
# ==========================================================================

def explain_plan(context, use_llm=True, api_key=None):
    """
    Hand the finished plan to the LLM and get a paragraph back.

    context : dict of everything already computed. Numbers only, all of
              them produced by our code:
              {"as_of": "2025-12-31",
               "cash": 10000.0, "fee": 5.0,
               "picks": [{"ticker","shares","price","dollars",
                          "pred_return","sentiment","reason"}, ...],
               "trades": ["SELL 10 QQQ", "BUY 100 PPP", ...],
               "total_fee": 70.0,
               "model_note": "ANN, 54.3% direction accuracy on test"}

    Returns (paragraph, raw_prompt). BOTH get displayed. Showing the
    prompt next to the paragraph is what lets a reader confirm every
    number in the prose was handed in rather than invented, and the
    assignment asks for it by name.

    The LLM must not do arithmetic here. Do not ask it for totals,
    percentages or anything it would have to work out. Put the finished
    figures in the prompt and ask for sentences around them.

    Offline, with no key, or on any failure: return a plain paragraph
    assembled from the same context by string formatting, and a prompt
    string that says the LLM was off. The run never dies here. This
    stage is marked optional in the assignment, so a clean offline
    version is a perfectly good submission on its own.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    live = bool(use_llm and key)

    picks = context.get("picks", [])
    names = ", ".join(f"{p['shares']} {p['ticker']}" for p in picks) or "nothing"
    n_trades = len(context.get("trades", []))

    prompt = (
        "(LLM is off, so this is the offline summary. The real version "
        "sends the block below and asks for a short paragraph.)\n\n"
        f"As of: {context.get('as_of', '-')}\n"
        f"Cash: ${context.get('cash', 0):,.2f}\n"
        f"Fee per trade: ${context.get('fee', 0):,.2f}\n"
        f"Picks: {names}\n"
        f"Trades: {n_trades}\n"
        f"Total fees: ${context.get('total_fee', 0):,.2f}\n"
        f"Model: {context.get('model_note', '-')}\n"
    )

    paragraph = (
        f"As of {context.get('as_of', '-')}, the plan puts "
        f"${context.get('cash', 0):,.2f} into {len(picks)} positions: {names}. "
        f"Getting there takes {n_trades} trades at "
        f"${context.get('fee', 0):,.2f} each, "
        f"${context.get('total_fee', 0):,.2f} in fees total. "
        f"{context.get('model_note', '')}"
    ).strip()

    if live:
        paragraph += ("\n\n[The explainer is still a stub. The key is set, "
                      "so this is where the Gemini paragraph will go.]")

    return paragraph, prompt
