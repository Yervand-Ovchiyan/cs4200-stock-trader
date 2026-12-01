"""
pipeline.py

The nine stages, start to finish, with no window around them.

Same habit as Assignment 1 and 2: the logic does not know the GUI
exists. app.py hands this a Hooks object, this calls back into it, and
the window draws whatever shows up. That means I can run the entire
pipeline from a terminal with no display, which is the only way to
debug it without fighting Tkinter at the same time.

Stages 1 to 5 are mine and run on trader_core and models. Stages 6 to 9
go through partner_api, which is my partner's half.
"""

import models as md
import partner_api as pa
import trader_core as tc


class Hooks:
    """
    What the pipeline calls as it goes. The default does nothing, so a
    test can subclass and override only the parts it cares about.

    app.py's version marshals every one of these back onto the UI
    thread, because the pipeline runs in a worker thread and Tkinter
    widgets can only be touched from the main one.
    """

    def log(self, text):
        pass

    def status(self, text):
        pass

    def loss_reset(self):
        pass

    def on_epoch(self, epoch, train_loss, val_loss):
        pass

    def comparison(self, rows, verdict):
        pass

    def predictions(self, ranked, reasons, decision_date):
        pass

    def portfolio(self, portfolio_df):
        pass

    def plan(self, plan_rows, summary, total_fee):
        pass

    def explanation(self, paragraph, prompt):
        pass


class PrintHooks(Hooks):
    """Everything to stdout. This is what the headless test uses."""

    def log(self, text):
        print(text, end="")

    def comparison(self, rows, verdict):
        print("\n  VERDICT: " + verdict + "\n")


def run(prices, news, settings, hooks=None, feat=None):
    """
    prices   : frame from tc.load_prices
    news     : frame from tc.load_headlines, or None
    settings : the dict app.py's read_settings builds
    hooks    : a Hooks subclass
    feat     : already built features, to skip stage 2 on a repeat run

    Returns a dict of everything the run produced, so the caller can
    hold on to it. The hooks get called along the way for anything the
    user should see while it is still running.
    """
    h = hooks or Hooks()
    s = settings
    out = {}

    # ---------------------------------------------- stage 2: features
    h.status("Building features...")
    h.log("\n=== Stage 2: features and labels ===\n")
    if feat is None:
        feat = tc.build_features(prices)
    h.log(f"  {len(feat):,} rows, {len(tc.PRICE_FEATURES)} price features "
          f"+ 1 sentiment slot\n"
          f"  label: return over the next {tc.HORIZON} trading days "
          f"(mean {feat['label'].mean():+.4f})\n"
          f"  every feature is shifted so it uses days strictly before "
          f"its own date\n")
    out["feat_base"] = feat

    # ---------------------------------------------- stage 3: the split
    h.status("Splitting by date...")
    h.log("\n=== Stage 3: train / validation / test ===\n")
    train, val, test, ranges = tc.split_three_way(
        feat, s["val_start"], s["test_start"])
    for part in ("train", "val", "test"):
        r = ranges[part]
        h.log(f"  {part:<5} {r['start']} to {r['end']}   ({r['rows']:,} rows)\n")
    h.log(f"  embargo: {ranges['embargo_days']} trading days dropped at "
          f"each seam\n"
          f"    before validation: {ranges['gap_before_val']}\n"
          f"    before test:       {ranges['gap_before_test']}\n")
    out["ranges"] = ranges

    # ---------------------------------------------- stage 6a: sentiment
    h.status("Scoring sentiment...")
    h.log("\n=== Stage 6: sentiment ===\n")
    day = tc.last_day_rows(test)
    decision_date = day["date"].iloc[0].date().isoformat()
    must = [(t, decision_date) for t in day["ticker"]]

    pairs, n_available = tc.candidate_pairs(
        feat, news, max_pairs=s["max_calls"], must_include=must)
    h.log(f"  decision day: {decision_date} ({len(must)} stocks)\n"
          f"  rows with recent news: {n_available:,}, scoring {len(pairs):,} "
          f"of them (cap {s['max_calls']:,})\n"
          f"  LLM: {'ON' if s['use_llm'] else 'OFF (offline mode)'}\n")

    score_map, sent_rows = pa.score_sentiment(
        news, pairs, use_llm=s["use_llm"], max_calls=s["max_calls"],
        progress=lambda done, total: h.status(
            f"Scoring sentiment... {done}/{total}"))
    nonzero = sum(1 for v in score_map.values() if abs(v) > 1e-9)
    by_source = {}
    for r in sent_rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    h.log(f"  got {len(score_map):,} scores back, {nonzero:,} of them "
          f"not zero\n"
          f"  sources: " + ", ".join(f"{k} {v:,}" for k, v in
                                     sorted(by_source.items())) + "\n")

    # feature 7 goes in, then the split gets redone off the same dates.
    # splitting does not depend on sentiment, so this lands in exactly
    # the same rows as before, now with the column filled.
    feat = tc.attach_sentiment(feat, score_map)
    train, val, test, _ = tc.split_three_way(
        feat, s["val_start"], s["test_start"])

    reasons = {(r["ticker"], r["date"]): r.get("reason", "") for r in sent_rows}
    out["score_map"] = score_map
    out["sent_rows"] = sent_rows
    out["decision_date"] = decision_date

    # ---------------------------------------------- stage 4: normalize
    h.status("Normalizing...")
    h.log("\n=== Stage 4: normalize on training stats only ===\n")
    scaler = tc.fit_scaler(train)
    tr = tc.apply_scaler(train, scaler)
    va = tc.apply_scaler(val, scaler)
    te = tc.apply_scaler(test, scaler)

    rep = tc.scaler_report(scaler, train, val, test)
    h.log(f"  {'feature':<16}{'train mean':>12}{'train std':>12}"
          f"{'tr after':>11}{'val after':>11}{'test after':>11}\n")
    for _, r in rep.iterrows():
        h.log(f"  {r['feature']:<16}{r['train_mean']:>12.5f}"
              f"{r['train_std']:>12.5f}{r['scaled_train_mean']:>11.3f}"
              f"{r['scaled_val_mean']:>11.3f}{r['scaled_test_mean']:>11.3f}\n")
    h.log("  training columns come out at mean 0. validation and test do not,"
          "\n  and should not, because they were not fit on.\n")
    out["scaler_report"] = rep

    # ---------------------------------------------- stage 5: training
    h.status("Training...")
    h.log("\n=== Stage 5: training ===\n")
    X_tr, y_tr = tc.xy(tr)
    X_va, y_va = tc.xy(va)
    X_te, y_te = tc.xy(te)
    X_tr6, _ = tc.xy(tr, use_sentiment=False)
    X_va6, _ = tc.xy(va, use_sentiment=False)
    X_te6, _ = tc.xy(te, use_sentiment=False)

    baseline = md.train_baseline(y_tr)
    h.log(f"  baseline: always predicts {baseline['constant']:+.5f}\n")

    forest = md.train_forest(X_tr, y_tr, n_trees=s["trees"],
                             max_depth=s["depth"])
    h.log(f"  forest: {s['trees']} trees, depth "
          f"{s['depth'] if s['depth'] else 'none'}\n")

    hidden_txt = "-".join(str(x) for x in s["hidden"])
    h.log(f"  network: {hidden_txt}, ReLU, linear output, MSE, Adam at "
          f"lr {s['lr']}, up to {s['epochs']} epochs\n")

    def on_epoch(epoch, train_loss, val_loss):
        h.on_epoch(epoch, train_loss, val_loss)
        if epoch % 10 == 0:
            h.status(f"Training... epoch {epoch}  val loss {val_loss:.6f}")

    # the ablation the walkthrough requires: once without the sentiment
    # feature, once with it, everything else held identical.
    h.log("\n  run A: 6 price features, no sentiment\n")
    h.loss_reset()
    ann6 = md.train_ann(X_tr6, y_tr, X_va6, y_va, hidden=s["hidden"],
                        lr=s["lr"], epochs=s["epochs"], on_epoch=on_epoch,
                        name=f"ANN {hidden_txt}, 6 features")
    h.log(f"    ran {ann6['epochs_run']} epochs, best was {ann6['best_epoch']} "
          f"(val loss {ann6['best_val_loss']:.6f})"
          f"{', stopped early' if ann6['stopped_early'] else ''}\n")

    h.log("\n  run B: the same 6 plus the LLM sentiment feature\n")
    h.loss_reset()
    ann7 = md.train_ann(X_tr, y_tr, X_va, y_va, hidden=s["hidden"],
                        lr=s["lr"], epochs=s["epochs"], on_epoch=on_epoch,
                        name=f"ANN {hidden_txt}, 6 features + sentiment")
    h.log(f"    ran {ann7['epochs_run']} epochs, best was {ann7['best_epoch']} "
          f"(val loss {ann7['best_val_loss']:.6f})"
          f"{', stopped early' if ann7['stopped_early'] else ''}\n")

    # ---------------------------------------------- stage 5b: compare
    h.status("Scoring on the test set...")
    h.log("\n=== Stage 5b: the comparison table ===\n")
    rows = md.compare([baseline, forest], X_te, y_te)
    rows += md.compare([ann6], X_te6, y_te)
    rows += md.compare([ann7], X_te, y_te)
    for r in rows:
        h.log(f"  {r['model']:<42} rmse {r['rmse']:.4f}  "
              f"direction {r['direction']*100:5.2f}%  "
              f"rank {r['rank_corr']:+.3f}\n")

    flags = md.sanity_check(rows)
    for f in flags:
        h.log(f"  !! {f}\n")

    # cached scores count too: the LLM box can be off and the
    # sentiment feature still filled from sentiment_cache.json
    verdict = make_verdict(rows, flags, nonzero > 0)
    h.log(f"\n  {verdict}\n")
    h.comparison(rows, verdict)
    out["comparison"] = rows
    out["verdict"] = verdict
    out["flags"] = flags

    # ---------------------------------------------- stage 7: allocate
    h.status("Ranking and allocating...")
    h.log("\n=== Stage 7: rank and allocate ===\n")
    day = tc.last_day_rows(te)
    preds = ann7["predict"](day[tc.ALL_FEATURES].values.astype(float))

    ranked, portfolio, leftover = pa.rank_and_allocate(
        day, preds, score_map, sentiment_weight=s["sent_weight"],
        top_n=s["top_n"], cash=s["cash"])

    h.log(f"  ranking {len(ranked)} stocks by predicted return "
          f"+ {s['sent_weight']} x sentiment\n"
          f"  top {s['top_n']} get ${s['cash']:,.2f}, "
          f"${leftover:,.2f} left over\n")
    h.predictions(ranked, reasons, decision_date)
    h.portfolio(portfolio)
    out["ranked"] = ranked
    out["portfolio"] = portfolio
    out["leftover"] = leftover

    # ---------------------------------------------- stage 8: the trades
    h.status("Planning trades...")
    h.log("\n=== Stage 8: plan the trades ===\n")
    plan_rows, total_fee, summary = pa.plan_trades(
        portfolio, cash=s["cash"], fee=s["fee"], tolerance_pct=s["tolerance"])

    if summary.get("note"):
        h.log(f"  {summary['note']}\n")
    else:
        h.log(f"  {summary['trades']} trades, ${total_fee:,.2f} in fees\n"
              f"  {summary['algorithm']}, {summary['expanded']:,} nodes, "
              f"{summary['seconds']:.3f}s, tolerance "
              f"{summary['tolerance_pct']}%\n"
              f"  goal reached: {summary['goal_reached']}\n")
    h.plan(plan_rows, summary, total_fee)
    out["plan_rows"] = plan_rows
    out["plan_summary"] = summary
    out["total_fee"] = total_fee

    # ---------------------------------------------- stage 9: explain
    h.status("Writing the explanation...")
    h.log("\n=== Stage 9: explanation ===\n")
    best = max(rows, key=lambda r: r["direction"])
    picks_row = rows[-1]          # the network the picks actually came from
    context = {
        "as_of": decision_date,
        "cash": s["cash"],
        "fee": s["fee"],
        "picks": [{"ticker": r["ticker"], "shares": int(r["shares"]),
                   "price": float(r["price"]), "dollars": float(r["dollars"]),
                   "pred_return": float(r["pred_return"]),
                   "sentiment": float(r["sentiment"]),
                   "reason": reasons.get((r["ticker"], decision_date), "")}
                  for _, r in portfolio.iterrows()],
        "trades": [r["trade"] for r in plan_rows if r["trade"]],
        "total_fee": total_fee,
        # say which model made the picks AND which one scored best, because
        # on this data they are often not the same model, and pretending
        # otherwise is the kind of thing the walkthrough warns about.
        "model_note": (f"Picks come from {picks_row['model']}, which scored "
                       f"{picks_row['direction']*100:.1f}% direction accuracy "
                       f"on the test set. Best row in the table was "
                       f"{best['model']} at {best['direction']*100:.1f}%."),
    }
    paragraph, prompt = pa.explain_plan(context, use_llm=s["use_llm"])
    h.explanation(paragraph, prompt)
    h.log("  written, see the Explanation tab\n")
    out["explanation"] = paragraph
    out["prompt"] = prompt
    out["context"] = context

    h.log("\nDone.\n")
    h.status("Done.")
    return out


def make_verdict(rows, flags, used_llm):
    """
    One honest sentence about what the comparison table says.

    This is the part I most want to get right, because the walkthrough
    is explicit that I am graded on whether the evaluation is honest,
    not on the score. So when nothing beats the baseline, it says so
    plainly instead of hunting for a kind way to phrase it.
    """
    if flags:
        return ("Those numbers are too good to be real. Check the four leaks "
                "before reading anything into this table.")

    base = rows[0]["direction"]
    best_row = max(rows[1:], key=lambda r: r["direction"])
    gap = (best_row["direction"] - base) * 100

    if gap <= 0:
        head = (f"Nothing beat the baseline. Best was {best_row['model']} at "
                f"{abs(gap):.1f} points below it. On this data there is no "
                f"usable signal, and that is a result worth reporting as it "
                f"stands.")
    elif gap < 1.0:
        head = (f"{best_row['model']} is {gap:.1f} points over baseline. That "
                f"is inside the noise. Treat it as no real edge.")
    else:
        head = (f"{best_row['model']} beats baseline by {gap:.1f} points on "
                f"direction accuracy.")

    with_s = next((r for r in rows if "+ sentiment" in r["model"]), None)
    without_s = next((r for r in rows if r["model"].endswith("6 features")),
                     None)
    if not (with_s and without_s):
        return head

    diff = (with_s["direction"] - without_s["direction"]) * 100
    if not used_llm:
        tail = (" No sentiment scores were available for this run (LLM off "
                "and nothing cached), so the sentiment feature was 0.0 "
                "everywhere and the two network rows should match. Run it "
                "again with the LLM on for the real ablation.")
    elif abs(diff) < 0.3:
        tail = (f" Adding the sentiment feature moved direction accuracy by "
                f"{diff:+.1f} points, which is nothing. On this data the LLM "
                f"did not help, and that is the finding.")
    else:
        tail = (f" Adding the sentiment feature moved direction accuracy by "
                f"{diff:+.1f} points.")

    return head + tail
